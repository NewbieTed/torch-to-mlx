"""Fuse normalization, rotary application, and gated activation in exported graphs."""

from functools import cache
from math import isfinite

import mlx.core as mx
import torch

from .patterns import op, rewrite_graph, tensor_shape
from .softcap import match_softcap_mask, softcap_mask


def rms_norm(x, weight, eps):
    return mx.fast.rms_norm(x, weight, eps)  # Replace square, mean, rsqrt, and scaling with one kernel.


@cache
def _swiglu_kernel():
    return mx.fast.metal_kernel(
        name="torch_mlx_swiglu",
        input_names=["gate", "up", "size"], output_names=["out"],
        source="""
            uint i = thread_position_in_grid.x;
            if (i >= size) return;
            float g = gate[i];
            out[i] = (g * (1.0f / (1.0f + metal::exp(-g)))) * up[i];
        """,
    )


def swiglu(gate, up):
    if mx.default_device() == mx.cpu:
        return (gate * mx.sigmoid(gate)) * up  # Use the same gate math on CPU.
    # Export preserves this custom kernel. A compiled Python expression is traced as separate ops.
    (out,) = _swiglu_kernel()(  # Fuse the SiLU activation and the multiply in one Metal pass.
        inputs=[gate, up, gate.size], output_shapes=[gate.shape], output_dtypes=[gate.dtype],
        grid=(gate.size, 1, 1), threadgroup=(min(gate.size, 256), 1, 1),
    )
    return out


@cache
def _rotary_kernel():
    return mx.fast.metal_kernel(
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
    )


def rotary_half(x, cosines, sines):
    """Use the input angle tables and fuse only the rotation and blend."""
    if mx.default_device() == mx.cpu:
        first, second = mx.split(x, 2, axis=-1)
        return x * cosines + mx.concatenate((-second, first), axis=-1) * sines  # CPU expansion.
    _, heads, length, width = x.shape
    (out,) = _rotary_kernel()(  # Replace half slicing, negation, concatenation, and blending.
        inputs=[x, cosines, sines, heads, length, width, x.size],
        output_shapes=[x.shape], output_dtypes=[x.dtype],
        grid=(x.size, 1, 1), threadgroup=(min(x.size, 256), 1, 1),
    )
    return out


def _identity_cast(node):
    return (
        op(node, "to.dtype", 2) and node.args[1] == torch.float32
        and tensor_shape(node.args[0]) is not None
    )


def _rms_norm(node):
    """Match a last-axis RMS reduction with a per-feature learned scale."""
    if not op(node, "mul.Tensor", 2):
        return None
    for norm, weight in (node.args, node.args[::-1]):
        cast = (norm,) if _identity_cast(norm) else ()
        if cast:
            norm = norm.args[0]
        if not op(norm, "mul.Tensor", 2):
            continue
        x, reciprocal = norm.args
        if not op(reciprocal, "rsqrt.default", 1):
            continue
        offset = reciprocal.args[0]
        if not op(offset, "add.Tensor", 2):
            continue
        mean, eps = offset.args
        if type(eps) not in (int, float) or not isfinite(eps) or eps <= 0:
            continue
        if not op(mean, "mean.dim", 3):
            continue
        squared, axes, keepdim = mean.args
        if not op(squared, "pow.Tensor_Scalar", 2) or squared.args != (x, 2):
            continue
        shape = tensor_shape(x)
        if (
            shape and isinstance(axes, (list, tuple)) and tuple(axes) in ((-1,), (len(shape) - 1,))
            and keepdim is True and tensor_shape(weight) == (shape[-1],) and tensor_shape(node) == shape
        ):
            return (x, weight, float(eps)), (*cast, norm, reciprocal, offset, mean, squared)  # Fuse the RMS block.
    return None


def _swiglu(node):
    if not op(node, "mul.Tensor", 2):
        return None
    for activation, up in (node.args, node.args[::-1]):
        if op(activation, "silu.default", 1):
            gate = activation.args[0]
            shape = tensor_shape(gate)
            if shape and shape == tensor_shape(up) == tensor_shape(node):
                return (gate, up), (activation,)  # Replace SiLU followed by the gate product.
    return None


def _half_slice(node, x, start, end):
    return (
        op(node, "slice.Tensor", 4, 5) and node.args[0] is x
        and node.args[1] in (3, -1) and node.args[2] == start
        and type(node.args[3]) is int and end(node.args[3])
        and (len(node.args) == 4 or node.args[4] == 1)
    )


def _rotary_half(node):
    """Match the exact half-rotation convention and shared per-token angle shapes."""
    if not op(node, "add.Tensor", 2):
        return None
    direct, rotation = node.args
    if not op(direct, "mul.Tensor", 2) or not op(rotation, "mul.Tensor", 2):
        return None
    x, cosines = direct.args
    cat, sines = rotation.args
    shape = tensor_shape(x)
    if not shape or len(shape) != 4 or shape[-1] % 2 or tensor_shape(node) != shape:
        return None
    batch, _, length, width = shape
    half = width // 2
    if tensor_shape(cosines) != (batch, 1, length, width) or tensor_shape(sines) != tensor_shape(cosines):
        return None
    if not op(cat, "cat.default", 2):
        return None
    halves, axis = cat.args
    if axis not in (-1, 3) or not isinstance(halves, (list, tuple)) or len(halves) != 2:
        return None
    negated, first = halves
    if not op(negated, "neg.default", 1):
        return None
    second = negated.args[0]
    if not _half_slice(first, x, 0, lambda end: end == half):
        return None
    if not _half_slice(second, x, half, lambda end: end >= width):
        return None
    return (x, cosines, sines), (direct, rotation, cat, negated, first, second)  # Reuse the supplied angles.


TRANSFORMER_RULES = (
    (_rms_norm, rms_norm), (_rotary_half, rotary_half), (_swiglu, swiglu),
    (match_softcap_mask, softcap_mask),
)


def fuse_transformer_ops(graph):
    return rewrite_graph(graph, TRANSFORMER_RULES)
