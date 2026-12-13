"""Operator mappings for PyTorch graphs lowered to MLX."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import partial
from math import prod
from operator import add, getitem, mul, neg, pow
from typing import Literal, Unpack, cast

import mlx.core as mx
import mlx.nn as nn
import torch
from torch.fx import Node

from .rewrites.attention import fused_attention
from .rewrites.transformer import TRANSFORMER_RULES
from .types import AllocationOptions, LoweredValue, LoweringFn, MlxOperand, NumericScalar


DTYPES: dict[torch.dtype, mx.Dtype] = {
    torch.float32: mx.float32,
    torch.int64: mx.int64,
    torch.int32: mx.int32,
    torch.bool: mx.bool_,
}


class UnsupportedGraphError(ValueError):
    """The graph uses behavior this executor cannot preserve."""


def _linear(x: mx.array, weight: mx.array, bias: mx.array | None = None) -> mx.array:
    """Apply PyTorch linear weights stored as [output_features, input_features].

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        weight: MLX weight matrix stored as [output_features, input_features].
        bias: Optional output-feature bias; None omits bias addition.

    Output:
        mx.array: Linear projection with trailing output-feature dimension.
    """
    w = mx.swapaxes(weight, -1, -2)  # PyTorch stores weights as [out, in].
    return mx.matmul(x, w) if bias is None else mx.addmm(bias, x, w)  # Fuse the bias into the matmul.


def _linear_unfused(x: mx.array, weight: mx.array, bias: mx.array | None = None) -> mx.array:
    """Keep the separate bias addition for benchmark comparisons.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        weight: MLX weight matrix stored as [output_features, input_features].
        bias: Optional output-feature bias; None omits bias addition.

    Output:
        mx.array: Projection followed by a separate bias addition when bias is present.
    """
    result = mx.matmul(x, mx.swapaxes(weight, -1, -2))
    return result if bias is None else result + bias


def _addmm(bias: mx.array, mat1: mx.array, mat2: mx.array, *, beta: float = 1, alpha: float = 1) -> mx.array:
    """Preserve scaled bias/product semantics, including ignored bias at beta=0.

    Inputs:
        bias: Broadcastable addend, ignored entirely when beta is zero.
        mat1: Left matrix operand.
        mat2: Right matrix operand.
        beta: Multiplier for the bias/addend.
        alpha: Multiplier for the matrix product.

    Output:
        mx.array: beta * bias + alpha * (mat1 @ mat2).
        beta=0: Returns only the scaled product, ignoring even NaN/Inf bias values.
    """
    if beta == 0:
        # PyTorch ignores the bias entirely at beta=0, including any NaNs or infinities.
        product = mx.matmul(mat1, mat2)
        return product if alpha == 1 else product * alpha
    return mx.addmm(bias, mat1, mat2, alpha=alpha, beta=beta)  # Fuse the scaled bias and product.


def _layer_norm(
    x: mx.array,
    normalized_shape: Sequence[int],
    weight: mx.array | None = None,
    bias: mx.array | None = None,
    eps: float = 1e-05,
    cudnn_enable: bool = True,
) -> mx.array:
    """Normalize trailing axes, flattening them for MLX's last-axis primitive.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        normalized_shape: Trailing input dimensions jointly normalized.
        weight: Optional learned scale with normalized_shape; None applies no learned scaling.
        bias: Optional learned offset with normalized_shape; None applies no learned offset.
        eps: Stabilizing constant added to the normalization variance.
        cudnn_enable: Captured compatibility flag; does not select a backend in MLX.

    Output:
        mx.array: Normalized output with the same shape as x; multiple normalized axes are
            flattened temporarily.

    Errors:
        UnsupportedGraphError: Normalized shape or affine tensor shapes do not match the
            trailing input axes.
    """
    shape = tuple(normalized_shape)
    if not shape or x.shape[-len(shape):] != shape:
        raise UnsupportedGraphError("LayerNorm shape must match the trailing input axes")
    if any(tensor is not None and tensor.shape != shape for tensor in (weight, bias)):
        raise UnsupportedGraphError("LayerNorm weight and bias must match the normalized shape")
    if len(shape) == 1:
        return mx.fast.layer_norm(x, weight, bias, eps)  # Normalize the last axis in one MLX operation.

    # MLX normalizes one axis, so combine the requested trailing axes for PyTorch's multi-axis case.
    width = prod(shape)
    flattened = x.reshape((*x.shape[:-len(shape)], width))
    flat_weight = None if weight is None else weight.reshape((width,))
    flat_bias = None if bias is None else bias.reshape((width,))
    return mx.fast.layer_norm(flattened, flat_weight, flat_bias, eps).reshape(x.shape)


def _gelu(x: mx.array, *, approximate: Literal['none', 'tanh'] = 'none') -> mx.array:
    """Choose the MLX GELU formula matching the captured approximation mode.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        approximate: Captured GELU mode: "none" for erf or "tanh" for the approximation.

    Output:
        mx.array: Elementwise GELU using the requested formula.

    Errors:
        UnsupportedGraphError: Approximation mode is neither "none" nor "tanh".
    """
    if approximate == "none":
        return nn.gelu(x)  # Use MLX's error-function GELU for the exact PyTorch variant.
    if approximate == "tanh":
        return nn.gelu_approx(x)  # Use MLX's tanh approximation to match the captured variant.
    raise UnsupportedGraphError(f"unsupported GELU approximation: {approximate}")


def _embedding(
    weight: mx.array,
    indices: mx.array,
    padding_idx: int = -1,
    scale_grad_by_freq: bool = False,
    sparse: bool = False,
) -> mx.array:
    """Look up token rows in the embedding table.

    Inputs:
        weight: Embedding table with vocabulary rows.
        indices: Integer MLX token indices selecting table rows.
        padding_idx: Captured padding row option; forward still selects the stored row.
        scale_grad_by_freq: Gradient-only option, unused in inference.
        sparse: Gradient-only option, unused in inference.

    Output:
        mx.array: Selected embedding rows, with the table feature dimensions appended to
            indices.shape.
    """
    # These options affect gradients only. Embedding forward is row selection.
    return mx.take(weight, indices, axis=0)  # Gather one embedding row per token.


def _slice(x: mx.array, dim: int = 0, start: int | None = None, end: int | None = None, step: int = 1) -> mx.array:
    """Normalize Python slice bounds before applying them to an MLX tensor.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        dim: Axis to slice.
        start: Inclusive start; None uses the Python slice default.
        end: Exclusive end; None/open-ended bounds are clamped to the axis length.
        step: Positive slice stride fitting a 32-bit integer.

    Output:
        mx.array: Selected interval; normalized bounds may produce an empty result.

    Errors:
        UnsupportedGraphError: Step is nonpositive or exceeds the supported integer width.
    """
    if step <= 0:
        raise UnsupportedGraphError("slice step must be positive")
    if step > 2**31 - 1:
        raise UnsupportedGraphError("slice step must fit in a 32-bit integer")
    # PyTorch uses INT64_MAX for an open end; MLX requires 32-bit indices.
    start, end, step = slice(start, end, step).indices(x.shape[dim])
    indices = [slice(None)] * x.ndim
    indices[dim] = slice(start, end, step)
    return x[tuple(indices)]  # Lower the normalized ATen bounds to MLX indexing.


def _expand(x: mx.array, size: Sequence[int], *, implicit: bool = False) -> mx.array:
    """Resolve retained -1 extents and broadcast to the requested shape.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        size: Requested output extents; -1 retains an existing aligned input extent.
        implicit: Captured ATen compatibility flag; does not alter MLX broadcast behavior.

    Output:
        mx.array: Broadcast input with retained extents resolved.

    Errors:
        UnsupportedGraphError: Requested dimension count is too small or a new leading axis uses -1;
            incompatible broadcasts also fail.
    """
    leading = len(size) - x.ndim
    if leading < 0 or -1 in size[:leading]:
        raise UnsupportedGraphError(f"invalid expand from {x.shape} to {size}")
    shape = [x.shape[axis - leading] if dim == -1 else dim for axis, dim in enumerate(size)]
    return mx.broadcast_to(x, tuple(shape))  # Resolve PyTorch's -1 extents before broadcasting.


def _split_at(x: mx.array, boundaries: Sequence[int], dim: int) -> tuple[mx.array, ...]:
    """Return tuple outputs, preserving repeated boundaries and empty pieces.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        boundaries: Ordered split offsets, including repeated offsets for empty pieces.
        dim: Axis split at the supplied offsets.

    Output:
        tuple[mx.array, ...]: Pieces in order, preserving empty pieces.
        Empty boundaries: Returns (x,) without splitting.
    """
    return tuple(mx.split(x, boundaries, axis=dim)) if boundaries else (x,)


def _split(x: mx.array, split_size: int, dim: int = 0) -> tuple[mx.array, ...]:
    """Split by width while allowing a shorter final piece.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        split_size: Width of each piece; zero is valid only for an empty split axis.
        dim: Axis divided into pieces.

    Output:
        tuple[mx.array, ...]: Pieces of split_size, with a shorter final piece when needed.
        Empty axis: Returns one empty piece.

    Errors:
        UnsupportedGraphError: Negative size or zero size on a nonempty axis.
    """
    length = x.shape[dim]
    if split_size < 0 or (split_size == 0 and length != 0):
        raise UnsupportedGraphError("invalid split size")
    boundaries = list(range(split_size, length, split_size)) if split_size else []
    return _split_at(x, boundaries, dim)  # A short final piece is valid in PyTorch.


def _split_sizes(x: mx.array, split_sizes: Sequence[int], dim: int = 0) -> tuple[mx.array, ...]:
    """Validate explicit lengths before translating them into split boundaries.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        split_sizes: Nonnegative piece lengths summing exactly to the selected axis length.
        dim: Axis divided according to split_sizes.

    Output:
        tuple[mx.array, ...]: Pieces matching each requested length, including zero-length
            pieces.
        Empty split_sizes: Returns () when the selected axis is empty.

    Errors:
        UnsupportedGraphError: Negative lengths or lengths do not sum to the axis length.
    """
    if any(size < 0 for size in split_sizes) or sum(split_sizes) != x.shape[dim]:
        raise UnsupportedGraphError("split sizes must be nonnegative and sum to the axis length")
    if not split_sizes:
        return ()
    boundaries = []
    offset = 0
    for size in split_sizes[:-1]:
        offset += size
        boundaries.append(offset)
    return _split_at(x, boundaries, dim)  # Repeated boundaries preserve zero-length pieces.


def _chunk(x: mx.array, chunks: int, dim: int = 0) -> tuple[mx.array, ...]:
    """Derive PyTorch's chunk width, which can yield fewer outputs than requested.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        chunks: Positive requested number of pieces.
        dim: Axis divided into chunks.

    Output:
        tuple[mx.array, ...]: Near-equal pieces; may contain fewer than chunks outputs.
        Empty axis: Returns chunks empty arrays.

    Errors:
        UnsupportedGraphError: chunks is nonpositive.
    """
    if chunks <= 0:
        raise UnsupportedGraphError("chunk count must be positive")
    length = x.shape[dim]
    if length == 0:
        return (x,) * chunks
    size = (length + chunks - 1) // chunks
    return _split(x, size, dim)  # PyTorch may return fewer than the requested number of chunks.


def _tuple_getitem(values: Sequence[LoweredValue], index: int) -> LoweredValue:
    """Unpack a multi-output graph value using a captured integer index.

    Inputs:
        values: Resolved tuple/list returned by a multi-output operator.
        index: Static Python integer index; negative indices follow Python indexing.

    Output:
        LoweredValue: Selected entry, which may itself be a container or scalar.

    Errors:
        UnsupportedGraphError: Not a tuple/list or index is not a static int. IndexError: Index
            is out of range.
    """
    if not isinstance(values, (tuple, list)) or type(index) is not int:
        raise UnsupportedGraphError("getitem requires a tuple or list and a static integer index")
    return values[index]  # Select a prior graph output without launching a GPU kernel.


def _source_options(layout: torch.layout | None, device: torch.device | None, pin_memory: bool | None) -> None:
    """Validate the source CPU layout/device options before MLX replay.

    Inputs:
        layout: Source layout option; only None or torch.strided is supported.
        device: Source device option; only None or CPU is supported, not an MLX placement
            request.
        pin_memory: Source host-pinning option; None/False is accepted and True is rejected.

    Output:
        None: Source allocation options are compatible with replay.

    Errors:
        UnsupportedGraphError: Non-strided layout, non-CPU source device, or pinned host memory.
    """
    if layout not in (None, torch.strided) or device not in (None, torch.device("cpu")):
        raise UnsupportedGraphError(f"unsupported source layout or device: {layout}, {device}")
    if pin_memory:
        raise UnsupportedGraphError("pinned host memory is unsupported")


def _arange(end: int | float, **options: Unpack[AllocationOptions]) -> mx.array:
    """Supply the default start for the one-bound range overload.

    Inputs:
        end: Exclusive range bound; start is implicitly zero.
        options: Captured dtype/layout/device/pin_memory keyword options passed to
            _arange_start.

    Output:
        mx.array: Unit-step range; integral bounds default to int64, floating bounds to float32.
    """
    return _arange_start(0, end, **options)


def _arange_start(
    start: int | float,
    end: int | float,
    *,
    dtype: torch.dtype | None = None,
    layout: torch.layout | None = None,
    device: torch.device | None = None,
    pin_memory: bool | None = None,
) -> mx.array:
    """Preserve integer versus floating default dtype inference for ranges.

    Inputs:
        start: Inclusive range bound.
        end: Exclusive range bound; a nonincreasing range may be empty.
        dtype: Optional source dtype; None infers int64 for integral bounds and float32
            otherwise.
        layout: Source layout option; only None or torch.strided is supported.
        device: Source device option; only None or CPU is supported, not an MLX placement
            request.
        pin_memory: Source host-pinning option; None/False is accepted and True is rejected.

    Output:
        mx.array: Unit-step range with the inferred or requested supported dtype.
    """
    _source_options(layout, device, pin_memory)
    if dtype is None:
        dtype = torch.int64 if isinstance(start, int) and isinstance(end, int) else torch.float32
    return mx.arange(start, end, dtype=DTYPES[dtype])  # Use the source dtype, including its inferred default.


def _full(
    size: Sequence[int],
    fill_value: NumericScalar,
    *,
    dtype: torch.dtype | None = None,
    layout: torch.layout | None = None,
    device: torch.device | None = None,
    pin_memory: bool | None = None,
) -> mx.array:
    """Allocate a filled tensor with the captured or inferred PyTorch dtype.

    Inputs:
        size: Concrete output dimensions; an empty sequence requests a scalar.
        fill_value: Boolean, integer, or floating value filling every element.
        dtype: Optional source dtype; None infers bool, int64, or float32 from the fill value.
        layout: Source layout option; only None or torch.strided is supported.
        device: Source device option; only None or CPU is supported, not an MLX placement
            request.
        pin_memory: Source host-pinning option; None/False is accepted and True is rejected.

    Output:
        mx.array: Filled tensor of the requested shape and mapped source dtype.
    """
    _source_options(layout, device, pin_memory)
    if dtype is None:
        dtype = {bool: torch.bool, int: torch.int64, float: torch.float32}.get(type(fill_value))
    mlx_dtype = DTYPES[cast(torch.dtype, dtype)]
    fill = mx.array(fill_value, dtype=mlx_dtype)  # Keep large integer fills at the requested width.
    return mx.full(tuple(size), fill, dtype=mlx_dtype)


def _new_ones(
    x: mx.array,
    size: Sequence[int],
    *,
    dtype: torch.dtype | None = None,
    layout: torch.layout | None = None,
    device: torch.device | None = None,
    pin_memory: bool | None = None,
) -> mx.array:
    """Allocate ones with the source tensor's dtype unless explicitly overridden.

    Inputs:
        x: MLX reference array supplying the default dtype.
        size: Concrete output dimensions; an empty sequence requests a scalar.
        dtype: Optional PyTorch dtype mapped through DTYPES; None retains the input dtype.
        layout: Source layout option; only None or torch.strided is supported.
        device: Source device option; only None or CPU is supported, not an MLX placement
            request.
        pin_memory: Source host-pinning option; None/False is accepted and True is rejected.

    Output:
        mx.array: Ones of the requested shape; inherits x.dtype unless dtype is supplied.
    """
    _source_options(layout, device, pin_memory)
    return mx.ones(tuple(size), dtype=x.dtype if dtype is None else DTYPES[dtype])  # Inherit the source dtype.


def _cast(
    x: mx.array,
    dtype: torch.dtype | None = None,
    non_blocking: bool = False,
    copy: bool = False,
    memory_format: torch.memory_format | None = None,
    *,
    layout: torch.layout | None = None,
    device: torch.device | None = None,
    pin_memory: bool | None = None,
) -> mx.array:
    """Apply a supported dtype conversion after checking source allocation options.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        dtype: Optional PyTorch dtype mapped through DTYPES; None retains the input dtype.
        non_blocking: Captured source transfer flag; no separate asynchronous-copy behavior is
            implemented.
        copy: Captured copy flag; storage identity/copy guarantees are outside stateless replay.
        memory_format: Captured source memory-format option; physical PyTorch layout is not
            reproduced.
        layout: Source layout option; only None or torch.strided is supported.
        device: Source device option; only None or CPU is supported, not an MLX placement
            request.
        pin_memory: Source host-pinning option; None/False is accepted and True is rejected.

    Output:
        mx.array: x converted to the mapped dtype.
        dtype=None: Returns x unchanged; allocation options are still validated.
    """
    _source_options(layout, device, pin_memory)
    return x if dtype is None else x.astype(DTYPES[dtype])  # Source device options were validated above.


def _to_device(
    x: mx.array,
    device: torch.device,
    dtype: torch.dtype,
    non_blocking: bool = False,
    copy: bool = False,
    memory_format: torch.memory_format | None = None,
) -> mx.array:
    """Translate a captured source-device cast into the MLX dtype conversion.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        device: Captured source CPU device validated by _cast; execution uses the active MLX
            device.
        dtype: PyTorch target dtype mapped to its MLX equivalent.
        non_blocking: Captured source transfer flag; no separate asynchronous-copy behavior is
            implemented.
        copy: Captured copy flag; storage identity/copy guarantees are outside stateless replay.
        memory_format: Captured source memory-format option; physical PyTorch layout is not
            reproduced.

    Output:
        mx.array: Dtype-converted value; does not move execution to the captured PyTorch device.
    """
    # The captured CPU device describes the source graph. Replay still uses the active MLX device.
    return _cast(x, dtype, non_blocking, copy, memory_format, device=device)


def _assert_metadata(
    x: mx.array,
    size: Sequence[int] | None = None,
    stride: Sequence[int] | None = None,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    layout: torch.layout | None = None,
) -> None:
    """Verify captured shape/dtype assumptions and reject explicit stride checks.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        size: Optional expected shape; None skips the shape assertion.
        stride: Captured stride assertion; any non-None value is unsupported.
        dtype: Optional expected source dtype; None skips the dtype assertion.
        device: Source device option; only None or CPU is supported, not an MLX placement
            request.
        layout: Source layout option; only None or torch.strided is supported.

    Output:
        None: All supplied shape, dtype, device, and layout checks pass.

    Errors:
        UnsupportedGraphError: Metadata differs or explicit strides/source options are
            unsupported.
    """
    _source_options(layout, device, None)
    if size is not None and tuple(size) != x.shape:
        raise UnsupportedGraphError(f"expected shape {size}, got {x.shape}")
    if dtype is not None and x.dtype != DTYPES[dtype]:
        raise UnsupportedGraphError(f"expected source dtype {dtype}, got {x.dtype}")
    if stride is not None:
        raise UnsupportedGraphError("explicit stride assertions are unsupported")


def _dropout(x: mx.array, p: float, train: bool) -> mx.array:
    """Preserve evaluation-mode values and reject stochastic training dropout.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        p: Captured dropout probability; unused for evaluation-mode identity.
        train: Must be False for deterministic inference replay.

    Output:
        mx.array: Original x unchanged in evaluation mode.

    Errors:
        UnsupportedGraphError: Training dropout was requested.
    """
    if train:
        raise UnsupportedGraphError("training dropout is unsupported")
    return x  # Evaluation-mode dropout is an identity.


def _add(x: mx.array, y: MlxOperand, *, alpha: float = 1) -> mx.array:
    """Apply PyTorch's optional alpha to the second operand before addition.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        y: Broadcastable MLX array or numeric literal.
        alpha: Multiplier applied to y before the arithmetic operation.

    Output:
        mx.array: Broadcast result of x + alpha * y.
    """
    return add(x, y if alpha == 1 else y * alpha)


def _sub(x: mx.array, y: MlxOperand, *, alpha: float = 1, dtype: mx.Dtype) -> mx.array:
    """Subtract in the export's result dtype to preserve scalar promotion.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        y: Broadcastable MLX array or numeric literal.
        alpha: Multiplier applied to y before the arithmetic operation.
        dtype: Captured MLX result dtype used to promote operands before subtraction.

    Output:
        mx.array: Broadcast result of x - alpha * y.
    """
    # Promote both operands before applying alpha so a narrower integer does not overflow early.
    x, y = mx.array(x, dtype=dtype), mx.array(y, dtype=dtype)
    return mx.subtract(x, y if alpha == 1 else y * alpha)


def _mean(
    x: mx.array,
    dim: Sequence[int] | None,
    keepdim: bool = False,
    *,
    dtype: torch.dtype | None = None,
) -> mx.array:
    """Apply the requested dtype before reducing the specified axes.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        dim: Axes to reduce; None or an empty sequence reduces all axes.
        keepdim: Retain reduced axes as length-one dimensions.
        dtype: Optional source dtype applied before reduction; None keeps the input dtype.

    Output:
        mx.array: Mean over the selected axes, with dimensions retained only when keepdim is
            True.
    """
    return mx.mean(_cast(x, dtype), axis=tuple(dim) if dim else None, keepdims=keepdim)  # Cast before reducing.


def _diff(
    x: mx.array,
    n: int = 1,
    dim: int = -1,
    prepend: mx.array | None = None,
    append: mx.array | None = None,
) -> mx.array:
    """Include optional endpoint tensors before taking adjacent differences.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        n: Order of repeated differences.
        dim: Axis along which differences are taken.
        prepend: Optional tensor concatenated before x on dim.
        append: Optional tensor concatenated after x on dim.

    Output:
        mx.array: Differences after adding any endpoints.
        n=0: Returns x unchanged and ignores prepend and append.
    """
    if n == 0:
        return x  # PyTorch ignores the optional endpoints for zero differences.
    if prepend is not None or append is not None:
        parts = (part for part in (prepend, x, append) if part is not None)
        x = mx.concatenate(list(parts), axis=dim)  # Include endpoints before taking differences.
    return mx.diff(x, n=n, axis=dim)


def _cumsum(x: mx.array, dim: int, *, dtype: torch.dtype | None = None) -> mx.array:
    """Preserve PyTorch's default int64 accumulation for integral inputs.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        dim: Axis along which cumulative sums are taken.
        dtype: Optional accumulation dtype; None promotes boolean/integer inputs to int64.

    Output:
        mx.array: Cumulative sums in the selected dtype.
        Scalar input: Returns the cast scalar without a cumulative-sum operation.
    """
    if dtype is None and x.dtype in (mx.bool_, mx.int32, mx.int64):
        dtype = torch.int64  # PyTorch accumulates integer and boolean inputs in int64 by default.
    x = _cast(x, dtype)
    return x if x.ndim == 0 else mx.cumsum(x, axis=dim)  # A scalar already equals its cumulative sum.


def _where(condition: mx.array, x: MlxOperand, y: MlxOperand, *, dtype: mx.Dtype) -> mx.array:
    """Cast both branches to the captured result dtype before selection.

    Inputs:
        condition: Broadcastable boolean MLX selection mask.
        x: Array or numeric literal selected where condition is true.
        y: Array or numeric literal selected where condition is false.
        dtype: Captured MLX result dtype applied to both branches before selection.

    Output:
        mx.array: Broadcast selection with the captured result dtype.
    """
    # A PyTorch scalar may promote differently than an MLX scalar, so use the captured result dtype.
    return mx.where(condition, mx.array(x, dtype=dtype), mx.array(y, dtype=dtype))


def _softmax(x: mx.array, dim: int, dtype: torch.dtype | None = None) -> mx.array:
    """Preserve the requested axis and dtype using precise MLX softmax.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        dim: Axis normalized into probabilities.
        dtype: Optional source dtype applied before softmax; None preserves input dtype.

    Output:
        mx.array: Probabilities with the same shape as x, using precise MLX softmax.
    """
    return mx.softmax(_cast(x, dtype), axis=dim, precise=True)  # Keep the requested softmax precision.


def _sdpa(
    query: mx.array,
    key: mx.array,
    value: mx.array,
    attn_mask: mx.array | None = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    *,
    scale: float | None = None,
    enable_gqa: bool = False,
) -> mx.array:
    """Lower direct PyTorch SDPA while preserving its inference semantics.  Compatible four-dimensional
        layouts use MLX fast attention. Other batch layouts and value widths use a
        matmul/softmax fallback. Rectangular causal masks follow PyTorch's upper-left alignment,
        and fully excluded rows return zeros.

    Inputs:
        query: MLX query tensor with trailing [query_tokens, feature_width] dimensions.
        key: MLX key tensor with trailing [key_tokens, feature_width] dimensions.
        value: MLX value tensor with trailing [key_tokens, value_width] dimensions.
        attn_mask: Optional broadcastable boolean allow-mask or floating additive score mask.
        dropout_p: Inference dropout probability; must be zero.
        is_causal: Apply upper-left causal masking; cannot accompany an explicit mask.
        scale: Score multiplier; None uses query feature width ** -0.5.
        enable_gqa: Allow compatible grouped-query heads, repeating KV heads in the fallback
            path.

    Output:
        mx.array: Attention output with query positions and value feature width.
        Fully excluded rows: Return zeros; rectangular causal masks use upper-left alignment.
        Layout variants: Compatible four-dimensional inputs use fast attention; others use
            matmul/softmax.

    Errors:
        UnsupportedGraphError: Dropout, conflicting mask options, or incompatible grouped head
            counts.
    """
    if dropout_p != 0:
        raise UnsupportedGraphError("SDPA with dropout is unsupported")
    if is_causal and attn_mask is not None:
        raise UnsupportedGraphError("SDPA with both an explicit mask and is_causal is unsupported")
    scale = query.shape[-1] ** -0.5 if scale is None else scale
    queries, keys = query.shape[-2], key.shape[-2]
    # These layout checks select a supported kernel without expanding grouped
    # KV heads. The general path below supplies ordinary batch broadcasting.
    fast = (
        query.ndim == key.ndim == value.ndim == 4
        and query.shape[0] == key.shape[0] == value.shape[0]
        and key.shape == value.shape
        and (attn_mask is None or attn_mask.ndim <= 4)
        and (query.shape[1] == key.shape[1] or key.shape[1] == 1 or enable_gqa)
    )
    if enable_gqa and (
        min(query.ndim, key.ndim, value.ndim) < 3
        or not key.shape[-3] or key.shape[-3] != value.shape[-3]
        or query.shape[-3] % key.shape[-3]
    ):
        raise UnsupportedGraphError("SDPA requires compatible grouped-query head counts")

    mask: mx.array | Literal["causal"] | None = attn_mask
    if is_causal:
        if fast and queries == keys:
            mask = "causal"  # MLX's lower-right and PyTorch's upper-left masks agree for square scores.
        else:
            mask = mx.arange(queries)[:, None] >= mx.arange(keys)[None, :]

    if fast:
        result = mx.fast.scaled_dot_product_attention(query, key, value, scale=scale, mask=mask)
        if isinstance(mask, mx.array):
            # Direct SDPA defines all-excluded rows as zero. The eager-attention
            # graph replacement has its own handling for its different semantics.
            excluded = ~mask if mask.dtype == mx.bool_ else mask == -mx.inf
            result = mx.where(mx.all(excluded, axis=-1, keepdims=True), 0, result)
        return result

    # Use ordinary broadcasting for other batch layouts and value widths.
    if enable_gqa:
        group = query.shape[-3] // key.shape[-3]
        key = mx.repeat(key, group, axis=-3)
        value = mx.repeat(value, group, axis=-3)
    scores = mx.matmul(query, mx.swapaxes(key, -1, -2)) * scale
    if mask is not None:
        mask = cast(mx.array, mask)  # String masks return through the fast path above.
        scores = mx.where(mask, scores, -mx.inf) if mask.dtype == mx.bool_ else scores + mask
    probs = mx.softmax(scores, axis=-1, precise=True)
    probs = mx.where(mx.all(scores == -mx.inf, axis=-1, keepdims=True), 0, probs)
    return mx.matmul(probs, value)


def _index_copy(x: mx.array, dim: int, index: mx.array, source: mx.array) -> mx.array:
    """Return a cache update as a new value, scattering along the token axis.

    Inputs:
        x: Existing MLX cache buffer, retained as a functional input.
        dim: Axis whose indexed positions are replaced.
        index: One-dimensional integer destination positions.
        source: New tensor values written at index positions.

    Output:
        mx.array: Updated cache value; callers must carry this returned value to subsequent
            steps.
    """
    # MLX's scatter expects one destination index per source element.
    shape = [1] * x.ndim
    shape[dim] = index.shape[0]
    indices = mx.broadcast_to(index.reshape(shape), source.shape)
    return mx.put_along_axis(x, indices, source, axis=dim)  # Return updated cache data as a graph value.


def _index(x: mx.array, indices: Sequence[mx.array | None]) -> mx.array:
    """Translate ATen's retained axes and integer-coordinate gathers.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        indices: Per-axis integer index arrays; None retains the axis with a full slice.

    Output:
        mx.array: Advanced-indexing result with MLX integer coordinate gathering.

    Errors:
        UnsupportedGraphError: An index uses boolean or noninteger tensor values.
    """
    if any(index is not None and index.dtype not in (mx.int32, mx.int64) for index in indices):
        raise UnsupportedGraphError("advanced indexing requires integer tensors; boolean masks have data-dependent shapes")
    # ATen uses None to keep an axis. MLX's None would add an axis, so use a full slice.
    return x[tuple(slice(None) if index is None else index for index in indices)]


def _prefix_select(x: mx.array, dim: int, index: mx.array) -> mx.array:
    """Use a slice for an input the caller guarantees is a contiguous prefix.

    Inputs:
        x: Resolved MLX input array; not an FX node reference.
        dim: Axis from which to read the populated prefix.
        index: Index vector guaranteed by the caller to equal arange(index.size).

    Output:
        mx.array: First index.size entries along dim; index contents are not checked here.
    """
    # The caller promises that this designated input is arange(index.size).
    return _slice(x, dim, 0, index.size)  # Read the contiguous prefix without a gather.


# FX uses callable targets for our fused nodes and overload names for ATen nodes.
# The table covers inference values. Autograd, storage aliases, and strides are out of scope.
LOWERINGS: dict[str | Callable[..., object], LoweringFn] = {
    fused_attention: fused_attention,  # Run the recognized attention block as one MLX primitive.
    **{implementation: implementation for _, implementation in TRANSFORMER_RULES},  # Run fused transformer blocks.
    getitem: _tuple_getitem,  # FX uses Python getitem to unpack multi-output operators.
    "aten.__and__.Tensor": mx.bitwise_and,  # Combine boolean masks or integer bit fields.
    "aten._assert_tensor_metadata.default": _assert_metadata,  # Check captured tensor assumptions.
    "aten.add.Tensor": _add,  # Apply PyTorch's optional alpha to the second operand.
    "aten.addmm.default": _addmm,  # Lower captured matrix multiplication with scaled bias.
    "aten.alias.default": lambda x: x,  # Reuse the same value in the stateless graph.
    "aten.arange.default": _arange,  # Supply the implicit start of zero.
    "aten.arange.start": _arange_start,  # Preserve PyTorch's range dtype inference.
    "aten.cat.default": lambda tensors, dim=0: mx.concatenate(tensors, axis=dim),  # Map dim to axis.
    "aten.chunk.default": _chunk,  # Derive PyTorch's chunk width before splitting.
    "aten.contiguous.default": lambda x, *, memory_format=None: x,  # Keep the logical values for MLX.
    "aten.cos.default": mx.cos,  # Compute the cosine component of rotary angles.
    "aten.cumsum.default": _cumsum,  # Accumulate sequence boundaries in the source dtype.
    "aten.detach_.default": lambda x: x,  # Detaching changes only autograd metadata during inference.
    "aten.diff.default": _diff,  # Take adjacent differences with optional endpoints.
    "aten.div.Scalar": mx.divide,  # Apply true division with a scalar denominator.
    "aten.div.Tensor": mx.divide,  # Apply broadcasted true division, including integral inputs.
    "aten.dropout.default": _dropout,  # Drop the operation only in evaluation mode.
    "aten.embedding.default": _embedding,  # Gather the requested weight rows.
    "aten.eq.Tensor": mx.equal,  # Compare broadcasted tensor values for equality.
    "aten.expand.default": _expand,  # Broadcast with PyTorch's retained extents.
    "aten.full.default": _full,  # Preserve the source fill value, shape, and dtype.
    "aten.gelu.default": _gelu,  # Preserve exact versus tanh GELU.
    "aten.gt.Tensor": mx.greater,  # Compare window bounds after broadcasting.
    "aten.index.Tensor": _index,  # Gather broadcasted integer coordinates while keeping unindexed axes.
    "aten.index_copy.default": _index_copy,  # Scatter updates into the fixed-capacity cache.
    "aten.index_select.default": lambda x, dim, index: mx.take(x, index, axis=dim),  # General indexed gather.
    "aten.layer_norm.default": _layer_norm,  # Use fast MLX normalization for the requested trailing axes.
    "aten.le.Tensor": mx.less_equal,  # Compare inclusive causal bounds after broadcasting.
    "aten.lift_fresh_copy.default": lambda x: x,  # Reuse the lifted value because storage identity is unobservable.
    "aten.linear.default": _linear,  # Fuse matmul and bias when bias is present.
    "aten.matmul.default": mx.matmul,  # Preserve batched matrix multiplication.
    "aten.mean.dim": _mean,  # Preserve reduction axes, dimensions, and dtype.
    "aten.mul.Tensor": mul,  # Use MLX broadcasting via array multiplication.
    "aten.ne.Scalar": mx.not_equal,  # Compare each element against a scalar.
    "aten.neg.default": neg,  # Negate the second half in decomposed rotary rotation.
    "aten.new_ones.default": _new_ones,  # Allocate ones with the source tensor's default dtype.
    "aten.pow.Tensor_Scalar": pow,  # Apply the scalar exponent to each element.
    "aten.reshape.default": mx.reshape,  # Reshape by logical dimensions.
    "aten.rsqrt.default": mx.rsqrt,  # Keep the reciprocal square root as one operation.
    "aten.scaled_dot_product_attention.default": _sdpa,  # Keep direct attention on the MLX fast path when possible.
    "aten.silu.default": lambda x: x * mx.sigmoid(x),  # SiLU fallback when SwiGLU fusion cannot match.
    "aten.sin.default": mx.sin,  # Compute the sine component of rotary angles.
    "aten.slice.Tensor": _slice,  # Clamp PyTorch's open-ended bounds to the tensor size.
    "aten.softmax.int": _softmax,  # Keep the requested axis and dtype.
    "aten.split.Tensor": _split,  # Split by a fixed width with a possible remainder.
    "aten.split.default": _split_sizes,  # Split by the requested output lengths.
    "aten.split.sizes": _split_sizes,  # Preserve the list-of-sizes overload.
    "aten.split_with_sizes.default": _split_sizes,  # Handle torch.export's explicit-size form.
    "aten.sub.Scalar": _sub,  # Subtract a scaled scalar in the captured result dtype.
    "aten.sub.Tensor": _sub,  # Subtract a scaled tensor with broadcasting.
    "aten.tanh.default": mx.tanh,  # Apply the exported elementwise tanh, including soft caps.
    "aten.to.device": _to_device,  # Validate the source device and apply the requested dtype.
    "aten.to.dtype": _cast,  # Map the source dtype to its MLX equivalent.
    "aten.to.dtype_layout": _cast,  # Validate layout and device before applying the dtype cast.
    "aten.transpose.int": mx.swapaxes,  # Swap exactly the two requested axes.
    "aten.type_as.default": lambda x, other: x.astype(other.dtype),  # Cast to the reference tensor's dtype.
    "aten.unsqueeze.default": mx.expand_dims,  # Insert a unit dimension at the same axis.
    "aten.view.default": mx.reshape,  # Preserve the logical shape without PyTorch storage semantics.
    "aten.where.Scalar": _where,  # Select between scalar values using the exported dtype.
    "aten.where.ScalarOther": _where,  # Select between a tensor and a scalar fill.
    "aten.where.ScalarSelf": _where,  # Select between a scalar fill and a tensor.
    "aten.where.self": _where,  # Select between broadcasted tensor values.
}


def _lowering(node: Node) -> LoweringFn | None:
    """Resolve an operator implementation and bind required export metadata.

    Inputs:
        node: FX operation node whose target identifies a registered implementation.

    Output:
        LoweringFn: MLX callable, optionally with captured result dtype bound for sub/where.
        None: No implementation is registered for the node target.

    Errors:
        UnsupportedGraphError: A dtype-sensitive operation has an unsupported result dtype.
    """
    # Fused nodes use callable identity; exported ATen nodes use overload names.
    implementation = LOWERINGS.get(node.target) or LOWERINGS.get(str(node.target))
    if implementation in (_sub, _where):
        # Use the export's dtype when PyTorch and MLX scalar promotion can differ.
        source_dtype = node.meta["val"].dtype
        dtype = DTYPES.get(source_dtype)
        if dtype is None:
            raise UnsupportedGraphError(f"unsupported result dtype for {node.name}: {source_dtype}")
        return partial(implementation, dtype=dtype)
    return implementation
