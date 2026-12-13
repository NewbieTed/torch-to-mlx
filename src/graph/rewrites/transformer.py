"""Fuse normalization, rotary application, and gated activation in exported graphs."""

from __future__ import annotations

from functools import cache, partial
from math import isfinite
from typing import cast

import mlx.core as mx
import torch
from torch.fx import Graph, Node

from ..types import FusionCounts, MetalKernel, PatternMatcher, PatternRewriteRule, PatternSet, RewriteMatch
from .softcap import select_softcap_mask, softcap_mask
from ..metadata import tensor_dtype, tensor_shape
from .utils import rewrite_graph


def rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    """Run the recognized normalization with MLX's fused last-axis primitive.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        weight: Learned MLX scale along the final feature axis.
        eps: Positive finite normalization epsilon selected during conversion.

    Output:
        mx.array: RMS-normalized and weighted result with x.shape.
    """
    return mx.fast.rms_norm(x, weight, eps)  # Replace square, mean, rsqrt, and scaling with one kernel.


@cache
def _swiglu_kernel() -> MetalKernel:
    """Create one reusable Metal kernel that computes each gated output element.

    Inputs:
        None: Takes no explicit arguments.

    Output:
        MetalKernel: Reusable callable computing SiLU(gate) * up in one elementwise pass.
        Repeated calls: functools.cache reuses the created kernel callable.
    """
    return cast(MetalKernel, mx.fast.metal_kernel(
        name="torch_mlx_swiglu",
        input_names=["gate", "up", "size"], output_names=["out"],
        source="""
            uint i = thread_position_in_grid.x;
            if (i >= size) return;
            float g = gate[i];
            out[i] = (g * (1.0f / (1.0f + metal::exp(-g)))) * up[i];
        """,
    ))


def swiglu(gate: mx.array, up: mx.array) -> mx.array:
    """Execute equal-shaped gate and up tensors in a single elementwise pass.

    Inputs:
        gate: Resolved MLX gating tensor.
        up: Resolved MLX up-projection tensor with gate.shape.

    Output:
        mx.array: SiLU(gate) * up with the same shape.
        CPU device: Uses ordinary MLX expressions instead of the custom Metal kernel.
    """
    if mx.default_device() == mx.cpu:
        return (gate * mx.sigmoid(gate)) * up  # Use the same gate math on CPU.
    # Export preserves this custom kernel. A compiled Python expression is traced as separate ops.
    (out,) = _swiglu_kernel()(  # Fuse the SiLU activation and the multiply in one Metal pass.
        inputs=[gate, up, gate.size], output_shapes=[gate.shape], output_dtypes=[gate.dtype],
        grid=(gate.size, 1, 1), threadgroup=(min(gate.size, 256), 1, 1),
    )
    return out


@cache
def _rotary_kernel() -> MetalKernel:
    """Create the half-rotation kernel, sharing per-token angles across heads.

    Inputs:
        None: Takes no explicit arguments.

    Output:
        MetalKernel: Reusable callable rotating paired half-vector features and blending angle
            tables.
        Repeated calls: functools.cache reuses the created kernel callable.
    """
    return cast(MetalKernel, mx.fast.metal_kernel(
        name="torch_mlx_rotary_half",
        input_names=["x", "cosines", "sines", "heads", "length", "width", "size"],
        output_names=["out"],
        source="""
            uint i = thread_position_in_grid.x;
            if (i >= size) return;
            uint d = i % width;
            uint half_width = width / 2;
            uint row = i / width;
            uint trig = ((row / (heads * length)) * length + row % length) * width + d; // Share angles across heads.
            float rotated = d < half_width ? -x[i + half_width] : x[i - half_width]; // Rotate [-second, first].
            out[i] = x[i] * cosines[trig] + rotated * sines[trig];
        """,
    ))


def rotary_half(x: mx.array, cosines: mx.array, sines: mx.array) -> mx.array:
    """Rotate [batch, heads, tokens, features] using supplied sine/cosine tables.  Selection has
        checked an even feature width and angle-table shapes of [batch, 1, tokens, features].
        Each output reads its paired feature directly, avoiding a separately materialized
        rotated tensor.

    Inputs:
        x: MLX tensor [batch, heads, tokens, even_features].
        cosines: Cosine table [batch, 1, tokens, features], shared across heads.
        sines: Sine table with the same shape as cosines.

    Output:
        mx.array: Half-vector rotary result with x.shape.
        CPU device: Uses splitting/concatenation expressions instead of the custom Metal kernel.
    """
    if mx.default_device() == mx.cpu:
        first, second = mx.split(x, 2, axis=-1)
        return x * cosines + mx.concatenate([-second, first], axis=-1) * sines  # CPU expansion.
    _, heads, length, width = x.shape
    (out,) = _rotary_kernel()(  # Replace half slicing, negation, concatenation, and blending.
        inputs=[x, cosines, sines, heads, length, width, x.size],
        output_shapes=[x.shape], output_dtypes=[x.dtype],
        grid=(x.size, 1, 1), threadgroup=(min(x.size, 256), 1, 1),
    )
    return out


def _rms_norm(node: Node, *, pattern: PatternMatcher) -> RewriteMatch | None:
    """Validate a function-derived RMSNorm match before selecting the MLX primitive.

    Inputs:
        node: Candidate original model FX output anchor.
        pattern: Prepared mathematical template matcher for this replacement.

    Output:
        RewriteMatch: Ordered original FX inputs/literals and consumer-first internal cleanup
            nodes, excluding the anchor.
        None: Pattern matching fails or FP32 structure, matching last-axis weights, and positive
            finite scalar epsilon requirements are not met.
    """
    match = pattern.match(node)
    if match is None:
        return None
    values, matched = match
    # A scalar tensor epsilon can match structurally, but this MLX replacement
    # takes a positive finite Python scalar, which is checked below.
    x, weight = values["x"], values["weight"]
    if any(tensor_dtype(value) != torch.float32 for value in (x, weight, *matched)):
        return None  # Precision eligibility is checked separately from graph structure and shape.
    epsilon = cast(int | float, values["epsilon"])
    shape = tensor_shape(x)
    if (
        shape and tensor_shape(weight) == (shape[-1],) and tensor_shape(node) == shape
        and type(epsilon) in (int, float) and isfinite(epsilon) and epsilon > 0
    ):
        return (x, weight, float(epsilon)), matched[1:]  # Select the existing fast RMSNorm lowering.
    return None


def _swiglu(node: Node, *, pattern: PatternMatcher) -> RewriteMatch | None:
    """Select the elementwise kernel when both captured branches have equal shapes.

    Inputs:
        node: Candidate original model FX output anchor.
        pattern: Prepared mathematical template matcher for this replacement.

    Output:
        RewriteMatch: Ordered original FX inputs/literals and consumer-first internal cleanup
            nodes, excluding the anchor.
        None: Pattern matching fails or FP32 structure and equal nonempty gate/up/output shapes
            requirements are not met.
    """
    match = pattern.match(node)
    if match is None:
        return None
    values, matched = match
    gate, up = values["gate"], values["up"]
    if any(tensor_dtype(value) != torch.float32 for value in (gate, up, *matched)):
        return None  # This custom kernel's validated arithmetic is FP32.
    shape = tensor_shape(gate)
    if shape and shape == tensor_shape(up) == tensor_shape(node):
        return (gate, up), matched[1:]  # Select the fused SiLU and gate multiplication kernel.
    return None


def _rotary_half(node: Node, *, pattern: PatternMatcher) -> RewriteMatch | None:
    """Check the vector pairing and head-broadcast angle layout required by Metal.

    Inputs:
        node: Candidate original model FX output anchor.
        pattern: Prepared mathematical template matcher for this replacement.

    Output:
        RewriteMatch: Ordered original FX inputs/literals and consumer-first internal cleanup
            nodes, excluding the anchor.
        None: Pattern matching fails or FP32 structure, four-dimensional input, even feature width, and
            head-broadcast angle shapes requirements are not met.
    """
    match = pattern.match(node)
    if match is None:
        return None
    values, matched = match
    x, cosines, sines = values["x"], values["cosines"], values["sines"]
    if any(tensor_dtype(value) != torch.float32 for value in (x, cosines, sines, *matched)):
        return None  # The kernel reads feature and angle buffers as Metal float values.
    shape = tensor_shape(x)
    if not shape or len(shape) != 4 or shape[-1] % 2 or tensor_shape(node) != shape:
        return None
    batch, _, length, width = shape
    if tensor_shape(cosines) != (batch, 1, length, width) or tensor_shape(sines) != tensor_shape(cosines):
        return None
    return (x, cosines, sines), matched[1:]  # Select the half-rotation Metal kernel with supplied angles.


# Keep recognition/validation paired with the exact implementation inserted into
# the graph. operators.py registers these same callables for execution.
TRANSFORMER_RULES: tuple[PatternRewriteRule, ...] = (
    (_rms_norm, rms_norm), (_rotary_half, rotary_half), (_swiglu, swiglu),
    (select_softcap_mask, softcap_mask),
)


def fuse_transformer_ops(graph: Graph, patterns: PatternSet) -> tuple[Graph, FusionCounts]:
    """Bind prepared pattern graphs to their selectors and apply the replacements.

    Inputs:
        graph: FX model graph copied before rewrites.
        patterns: Prepared named matchers from one complete pattern-build snapshot.

    Output:
        graph: Rewritten copy with eligible transformer computations fused.
        counts: Number of sites replaced by each registered implementation, including zeros.
    """
    # Patterns are a complete build snapshot prepared before graph optimization.
    rules = tuple(
        (partial(matcher, pattern=patterns[implementation.__name__]), implementation)
        for matcher, implementation in TRANSFORMER_RULES
    )
    return rewrite_graph(graph, rules)
