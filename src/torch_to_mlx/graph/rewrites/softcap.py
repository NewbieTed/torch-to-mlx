"""Fuse a soft cap followed by an additive mask without changing attention math."""

from functools import cache
from math import isfinite, prod

import mlx.core as mx

from .patterns import op, tensor_shape


@cache
def _kernel(shape, mask_shape):
    # Inputs are made contiguous by Metal's wrapper. Address the small mask directly
    # instead of materializing its broadcast across every attention head.
    padded = (1,) * (len(shape) - len(mask_shape)) + mask_shape
    terms = [
        f"((i / {prod(shape[axis + 1:])}u) % {extent}u) * {prod(padded[axis + 1:])}u"
        for axis, extent in enumerate(padded) if extent != 1
    ]
    mask_index = " + ".join(terms) or "0u"
    mask_value = f"mask[{mask_index}]" if mask_shape else "mask"
    return mx.fast.metal_kernel(
        name="torch_mlx_softcap_mask",
        input_names=["scores", "mask", "cap", "size"], output_names=["out"],
        source=f"""
            uint i = thread_position_in_grid.x;
            if (i >= size) return;
            float capped = cap * metal::tanh(scores[i] / cap);
            out[i] = capped + {mask_value};
        """,
    )


def softcap_mask(scores, mask, cap):
    """Keep score division, tanh, rescaling, and mask addition in one Metal pass."""
    if mx.default_device() == mx.cpu:
        return mx.tanh(scores / cap) * cap + mask
    (out,) = _kernel(scores.shape, mask.shape)(  # Replace soft capping and additive masking with one kernel.
        inputs=[scores, mask, cap, scores.size],
        output_shapes=[scores.shape], output_dtypes=[scores.dtype],
        grid=(scores.size, 1, 1), threadgroup=(min(scores.size, 256), 1, 1),
    )
    return out


def match_softcap_mask(node):
    if not op(node, "add.Tensor", 2):
        return None
    for capped, mask in (node.args, node.args[::-1]):
        if not op(capped, "mul.Tensor", 2):
            continue
        for activation, cap in (capped.args, capped.args[::-1]):
            if type(cap) not in (float, int) or not isfinite(cap) or cap <= 0:
                continue
            if not op(activation, "tanh.default", 1):
                continue
            division = activation.args[0]
            if not (op(division, "div.Tensor", 2) or op(division, "div.Scalar", 2)):
                continue
            scores, divisor = division.args
            if type(divisor) not in (float, int) or divisor != cap:
                continue
            shape, mask_shape = tensor_shape(scores), tensor_shape(mask)
            if not shape or mask_shape is None or len(mask_shape) > len(shape):
                continue
            if tensor_shape(node) != shape or any(
                extent not in (1, target)
                for extent, target in zip(reversed(mask_shape), reversed(shape))
            ):
                continue
            return (scores, mask, float(cap)), (capped, activation, division)
    return None
