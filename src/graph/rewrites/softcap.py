"""Fuse a soft cap followed by an additive mask without changing attention math."""

from __future__ import annotations

from functools import cache
from math import isfinite, prod
from typing import cast

import mlx.core as mx
import torch
from torch.fx import Node

from ..types import MetalKernel, PatternMatcher, RewriteMatch, Shape
from ..metadata import tensor_dtype, tensor_shape


@cache
def _kernel(shape: Shape, mask_shape: Shape) -> MetalKernel:
    """Specialize mask addressing for a fixed score shape and broadcast layout.

    Inputs:
        shape: Concrete nonempty score shape used to specialize linear addressing.
        mask_shape: Broadcastable mask shape; () denotes a scalar mask.

    Output:
        MetalKernel: Callable applying cap * tanh(scores / cap) + mask with specialized mask
            addressing.
        Repeated shapes: functools.cache reuses the callable for the same shape pair.
    """
    # Inputs are made contiguous by Metal's wrapper. Address the small mask directly
    # instead of materializing its broadcast across every attention head.
    padded = (1,) * (len(shape) - len(mask_shape)) + mask_shape
    # A broadcast axis contributes zero to the mask address. Other axes use the
    # corresponding score coordinate and the contiguous mask's logical stride.
    terms = [
        f"((i / {prod(shape[axis + 1:])}u) % {extent}u) * {prod(padded[axis + 1:])}u"
        for axis, extent in enumerate(padded) if extent != 1
    ]
    mask_index = " + ".join(terms) or "0u"
    mask_value = f"mask[{mask_index}]" if mask_shape else "mask"
    return cast(MetalKernel, mx.fast.metal_kernel(
        name="torch_mlx_softcap_mask",
        input_names=["scores", "mask", "cap", "size"], output_names=["out"],
        source=f"""
            uint i = thread_position_in_grid.x;
            if (i >= size) return;
            float capped = cap * metal::tanh(scores[i] / cap);
            out[i] = capped + {mask_value};
        """,
    ))


def softcap_mask(scores: mx.array, mask: mx.array, cap: float) -> mx.array:
    """Keep division, tanh, rescaling, and additive masking in one Metal pass.  Masking follows the
        nonlinear cap so excluded scores retain their mask values. Matmul and softmax remain
        separate operations around this kernel.

    Inputs:
        scores: MLX score tensor with the validated concrete shape.
        mask: Broadcastable additive MLX mask, including a scalar tensor.
        cap: Positive finite scalar cap selected during conversion.

    Output:
        mx.array: Capped and masked scores with scores.shape.
        CPU device: Uses ordinary MLX expressions instead of the custom Metal kernel.
    """
    if mx.default_device() == mx.cpu:
        return mx.tanh(scores / cap) * cap + mask
    (out,) = _kernel(scores.shape, mask.shape)(  # Replace soft capping and additive masking with one kernel.
        inputs=[scores, mask, cap, scores.size],
        output_shapes=[scores.shape], output_dtypes=[scores.dtype],
        grid=(scores.size, 1, 1), threadgroup=(min(scores.size, 256), 1, 1),
    )
    return out


def select_softcap_mask(node: Node, *, pattern: PatternMatcher) -> RewriteMatch | None:
    """Check the cap and broadcast layout before selecting the Metal implementation.

    Inputs:
        node: Candidate original FX output anchor for soft capping followed by masking.
        pattern: Prepared softcap_mask mathematical template matcher.

    Output:
        RewriteMatch: Original score/mask references, scalar cap, and internal cleanup nodes
            excluding the anchor.
        None: Pattern, FP32 dtypes, positive finite scalar cap, or broadcast/output shape checks
            fail.
    """
    match = pattern.match(node)
    if match is None:
        return None
    values, matched = match
    scores, mask = values["scores"], values["mask"]
    if any(tensor_dtype(value) != torch.float32 for value in (scores, mask, *matched)):
        return None  # Keep the kernel's FP32 contract explicit at replacement selection.
    cap = cast(int | float, values["cap"])
    if type(cap) not in (float, int) or not isfinite(cap) or cap <= 0:
        return None
    shape, mask_shape = tensor_shape(scores), tensor_shape(mask)
    if not shape or mask_shape is None or len(mask_shape) > len(shape):
        return None
    if tensor_shape(node) != shape or any(
        extent not in (1, target)
        for extent, target in zip(reversed(mask_shape), reversed(shape))
    ):
        return None
    return (scores, mask, float(cap)), matched[1:]  # Select the fused cap-and-mask kernel.
