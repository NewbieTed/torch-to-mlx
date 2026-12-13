"""Validate recognized attention and select the MLX fast replacement."""

from __future__ import annotations

from typing import Literal, cast

import mlx.core as mx
import torch
from torch.fx import Graph, Node

from ..patterns.attention import match_attention
from ..types import AttentionRewriteMatch, SourceTensorMap, PatternSet, RewriteMatch, Shape
from ..metadata import tensor_dtype, tensor_shape
from .utils import rewrite_graph


def fused_attention(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    scale: float,
    mask: mx.array | Literal['causal'] | None,
) -> mx.array:
    """Execute recognized eager attention with its fully masked-row semantics.

    Inputs:
        query: Resolved MLX queries [batch, query_heads, query_tokens, width].
        key: Resolved MLX keys [batch, kv_heads, key_tokens, width].
        value: Resolved MLX values with the validated key layout.
        scale: Constant multiplier applied to query/key scores.
        mask: Additive MLX mask, "causal" for implicit masking, or None for unmasked attention.

    Output:
        mx.array: Attention result with the validated query shape.
        Fully masked additive rows: Return NaNs to match decomposed eager softmax semantics.
    """
    result = mx.fast.scaled_dot_product_attention(  # Fuse scores, masking, softmax, and value reduction.
        query, key, value, scale=scale, mask=mask,
    )
    if isinstance(mask, mx.array):
        # Eager softmax produces NaNs for rows made entirely of negative infinity.
        fully_masked = mx.all(mask == -float("inf"), axis=-1, keepdims=True)
        result = mx.where(fully_masked, float("nan"), result)  # Preserve PyTorch's fully masked row result.
    return result


def _select_attention(node: Node, patterns: PatternSet, buffers: SourceTensorMap) -> AttentionRewriteMatch | None:
    """Return fast-attention arguments only for compatible FP32 head layouts.  Pattern recognition
        supplies the mathematical structure. These checks verify that grouped KV heads, feature
        widths, output shape, and mask broadcasting satisfy this replacement's requirements.

    Inputs:
        node: Candidate model FX output anchor for decomposed attention.
        patterns: Prepared named matchers from one complete pattern-build snapshot.
        buffers: Exported placeholder names mapped to known source buffers and tensor constants.

    Output:
        AttentionRewriteMatch: Ordered original FX arguments and internal nodes eligible for
            cleanup.
        None: Structure, FP32 dtypes, grouped-head layout, output shape, or mask broadcasting is
            ineligible.
    """
    match = match_attention(node, patterns, buffers)
    if match is None:
        return None
    values, matched = match
    query, key, value = values["query"], values["key"], values["value"]
    repeated_key, repeated_value = values["repeated_key"], values["repeated_value"]
    scale, mask = values["scale"], values["mask"]
    tensors = (query, key, value, repeated_key, repeated_value, node, *matched)
    if any(tensor_dtype(tensor) != torch.float32 for tensor in tensors):
        return None  # Retain the precision contract validated for this eager-attention replacement.
    if mask is not None and tensor_dtype(mask) != torch.float32:
        return None
    q, k, v = map(tensor_shape, (query, key, value))
    if any(shape is None or len(shape) != 4 for shape in (q, k, v)):
        return None
    q, k, v = cast(tuple[Shape, Shape, Shape], (q, k, v))
    batch, heads, queries, width = q
    _, kv_heads, keys, _ = k
    if (
        k != v or k != (batch, kv_heads, keys, width) or heads % kv_heads
        or tensor_shape(repeated_key) != (batch, heads, keys, width)
        or tensor_shape(repeated_value) != (batch, heads, keys, width)
        or tensor_shape(node) != q
    ):
        return None
    if mask is not None:
        # Attention scores have [batch, query_heads, query_tokens, key_tokens]
        # axes. Each supplied mask extent must broadcast to the corresponding axis.
        mask_shape = tensor_shape(mask)
        score_shape = (batch, heads, queries, keys)
        if not mask_shape or len(mask_shape) > 4 or any(
            part not in (1, dest) for part, dest in zip(reversed(mask_shape), reversed(score_shape))
        ):
            return None
    return (query, key, value, float(scale), mask), matched


def fuse_attention(
    graph: Graph,
    patterns: PatternSet,
    constant_buffers: SourceTensorMap | None = None,
) -> tuple[Graph, int]:
    """Apply attention selection and return the rewritten graph and site count.  Captured constant
        buffers can prove a mask is exactly causal. Runtime masks keep their supplied values
        because they may encode additional restrictions.

    Inputs:
        graph: FX model graph to copy and optimize.
        patterns: Prepared named matchers from one complete pattern-build snapshot.
        constant_buffers: Optional known source tensor map; None disables proofs requiring
            stored tensor contents.

    Output:
        graph: Rewritten copy; input graph is preserved.
        count: Number of attention output sites replaced; zero if none are eligible.
    """
    buffers = {} if constant_buffers is None else constant_buffers
    causal = {}

    def match_causal(node: Node) -> RewriteMatch | None:
        """Choose implicit causal masking only after verifying the captured mask.

        Inputs:
            node: Candidate FX attention output anchor inspected with enclosing patterns and
                buffers.

        Output:
            RewriteMatch: Validated attention arguments and original cleanup nodes.
            Causal case: Uses literal "causal" only when a known square mask is proven exactly
                causal.
            None: Candidate is not eligible for fast attention.

        Side effects:
            causal: Memoizes proofs by source mask placeholder name within this rewrite pass.
        """
        matched = _select_attention(node, patterns, buffers)
        if matched is None:
            return None
        (query, key, value, scale, mask), removed = matched
        query_shape, key_shape = cast(Shape, tensor_shape(query)), cast(Shape, tensor_shape(key))
        if mask is not None and mask.name in buffers and query_shape[-2] == key_shape[-2]:
            # Check a captured constant once. A runtime mask may encode arbitrary restrictions.
            if mask.name not in causal:
                # Cache the proof when several attention layers share this buffer.
                tensor = buffers[mask.name]
                shape = tuple(tensor.shape)
                causal[mask.name] = (
                    tensor.dtype == torch.float32 and 2 <= tensor.ndim <= 4
                    and all(dim == 1 for dim in shape[:-2]) and shape[-2] == shape[-1]
                    and torch.equal(tensor, torch.full_like(tensor, -torch.inf).triu(1))
                )
            if causal[mask.name] and cast(Shape, tensor_shape(mask))[-2:] == (
                query_shape[-2], key_shape[-2]
            ):
                return (query, key, value, scale, "causal"), removed  # Replace the verified dense mask.
        return matched

    graph, counts = rewrite_graph(graph, ((match_causal, fused_attention),))
    return graph, counts[fused_attention.__name__]
