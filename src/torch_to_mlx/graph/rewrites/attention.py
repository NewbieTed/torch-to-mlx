"""Recognize decomposed inference attention in exported FX graphs."""

from math import isfinite

import mlx.core as mx
import torch

from .patterns import op, rewrite_graph, tensor_shape


def fused_attention(query, key, value, scale, mask):
    result = mx.fast.scaled_dot_product_attention(  # Fuse scores, masking, softmax, and value reduction.
        query, key, value, scale=scale, mask=mask,
    )
    if isinstance(mask, mx.array):
        # Eager softmax produces NaNs for rows made entirely of negative infinity.
        fully_masked = mx.all(mask == -float("inf"), axis=-1, keepdims=True)
        result = mx.where(fully_masked, float("nan"), result)  # Preserve PyTorch's fully masked row result.
    return result


def _kv_source(node):
    """Undo only a proven contiguous repeat of each head along axis 1."""
    if not (op(node, "reshape.default", 2) or op(node, "view.default", 2)):
        return node, ()
    expand = node.args[0]
    if not op(expand, "expand.default", 2):
        return node, ()
    unsqueeze = expand.args[0]
    if not op(unsqueeze, "unsqueeze.default", 2) or unsqueeze.args[1] not in (2, -3):
        return node, ()
    source = unsqueeze.args[0]
    shape, expanded = tensor_shape(source), tensor_shape(expand)
    if shape is None or len(shape) != 4 or expanded is None or len(expanded) != 5:
        return node, ()
    batch, heads, length, width = shape
    group = expanded[2]
    if (
        expanded != (batch, heads, group, length, width)
        or tensor_shape(node) != (batch, heads * group, length, width)
    ):
        return node, ()
    return source, (node, expand, unsqueeze)  # Give grouped attention the original KV heads.


def _constant_scale(value, buffers):
    """Read a positive scalar only when its value is fixed by the capture."""
    if type(value) in (float, int):
        return float(value)
    if tensor_shape(value) != ():
        return None
    if value.name in buffers:
        return float(buffers[value.name].item())
    if (
        str(value.target) == "aten.full.default" and len(value.args) == 2
        and value.args[0] == [] and type(value.args[1]) in (float, int)
    ):
        # Scalar tensors retain FP32 rounding before their reciprocal is used as the scale.
        return float(torch.tensor(value.args[1], dtype=torch.float32).item())
    return None


def _score_scale(node, buffers):
    """Fold constant multiplication and division chains ahead of the score matmul."""
    scale, matched = 1.0, []
    while op(node, "mul.Tensor", 2) or op(node, "div.Tensor", 2) or op(node, "div.Scalar", 2):
        scores, factor = node.args
        constant = _constant_scale(factor, buffers)
        if constant is None and op(node, "mul.Tensor", 2):
            scores, factor = factor, scores
            constant = _constant_scale(factor, buffers)
        if constant is None or not isfinite(constant) or constant <= 0:
            return None
        scale *= constant if op(node, "mul.Tensor", 2) else 1.0 / constant
        matched.append(node)
        if hasattr(factor, "meta"):
            matched.append(factor)
        node = scores
    if not isfinite(scale) or scale <= 0 or not op(node, "matmul.default", 2):
        return None
    return node, scale, matched


def _match(node, buffers):
    """Match backward from the value matmul to the query-key score calculation."""
    if not op(node, "matmul.default", 2):
        return None
    probs, repeated_value = node.args
    matched = []
    if op(probs, "dropout.default", 3) and probs.args[2] is False:
        matched.append(probs)
        probs = probs.args[0]
    if op(probs, "to.dtype", 2) and probs.args[1] == torch.float32:
        matched.append(probs)
        probs = probs.args[0]
    if (
        not op(probs, "softmax.int", 2, 3) or probs.args[1] not in (-1, 3)
        or (len(probs.args) == 3 and probs.args[2] not in (None, torch.float32))
    ):
        return None
    matched.append(probs)
    scaled = probs.args[0]
    mask = None
    if op(scaled, "add.Tensor", 2):
        matched.append(scaled)
        scaled, mask = scaled.args
    score_match = _score_scale(scaled, buffers)
    if score_match is None:
        return None
    scores, scale, scale_chain = score_match
    query, transposed = scores.args
    if not op(transposed, "transpose.int", 3) or {
        dim % 4 for dim in transposed.args[1:] if type(dim) is int and -4 <= dim < 4
    } != {2, 3}:
        return None
    repeated_key = transposed.args[0]
    key, key_chain = _kv_source(repeated_key)
    value, value_chain = _kv_source(repeated_value)
    q, k, v = map(tensor_shape, (query, key, value))
    if any(shape is None or len(shape) != 4 for shape in (q, k, v)):
        return None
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
        mask_shape = tensor_shape(mask)
        score_shape = (batch, heads, queries, keys)
        if not mask_shape or len(mask_shape) > 4 or any(
            part not in (1, dest) for part, dest in zip(reversed(mask_shape), reversed(score_shape))
        ):
            return None
    matched.extend((*scale_chain, scores, transposed, *key_chain, *value_chain))
    return (query, key, value, float(scale), mask), matched


def fuse_attention(graph, constant_buffers=None):
    """Return a rewritten graph and the number of substituted attention sites."""
    buffers = {} if constant_buffers is None else constant_buffers
    causal = {}

    def match_causal(node):
        matched = _match(node, buffers)
        if matched is None:
            return None
        (query, key, value, scale, mask), removed = matched
        if mask is not None and mask.name in buffers and tensor_shape(query)[-2] == tensor_shape(key)[-2]:
            # Check a captured constant once. A runtime mask may encode arbitrary restrictions.
            if mask.name not in causal:
                tensor = buffers[mask.name]
                shape = tuple(tensor.shape)
                causal[mask.name] = (
                    tensor.dtype == torch.float32 and 2 <= tensor.ndim <= 4
                    and all(dim == 1 for dim in shape[:-2]) and shape[-2] == shape[-1]
                    and torch.equal(tensor, torch.full_like(tensor, -torch.inf).triu(1))
                )
            if causal[mask.name] and tensor_shape(mask)[-2:] == (
                tensor_shape(query)[-2], tensor_shape(key)[-2]
            ):
                return (query, key, value, scale, "causal"), removed  # Replace the verified dense mask.
        return matched

    graph, counts = rewrite_graph(graph, ((match_causal, fused_attention),))
    return graph, counts[fused_attention.__name__]
