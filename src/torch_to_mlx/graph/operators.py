
"""Operator mappings for PyTorch graphs lowered to MLX."""

from operator import add, mul, neg, pow

import mlx.core as mx
import torch

from .rewrites.attention import fused_attention
from .rewrites.transformer import TRANSFORMER_RULES


DTYPES = {
    torch.float32: mx.float32,
    torch.int64: mx.int64,
    torch.int32: mx.int32,
    torch.bool: mx.bool_,
}


class UnsupportedGraphError(ValueError):
    """The graph uses behavior this executor cannot preserve."""


def _linear(x, weight, bias=None):
    w = mx.swapaxes(weight, -1, -2)
    return mx.matmul(x, w) if bias is None else mx.addmm(bias, x, w)


def _linear_unfused(x, weight, bias=None):
    result = mx.matmul(x, mx.swapaxes(weight, -1, -2))
    return result if bias is None else result + bias


def _embedding(weight, indices, padding_idx=-1, scale_grad_by_freq=False, sparse=False):
    # These options affect gradients only. Embedding forward is row selection.
    return mx.take(weight, indices, axis=0)


def _slice(x, dim=0, start=None, end=None, step=1):
    if step <= 0:
        raise UnsupportedGraphError("slice step must be positive")
    if step > 2**31 - 1:
        raise UnsupportedGraphError("slice step must fit in a 32-bit integer")
    # PyTorch uses INT64_MAX for an open end; MLX requires 32-bit indices.
    start, end, step = slice(start, end, step).indices(x.shape[dim])
    indices = [slice(None)] * x.ndim
    indices[dim] = slice(start, end, step)
    return x[tuple(indices)]


def _expand(x, size, *, implicit=False):
    leading = len(size) - x.ndim
    if leading < 0 or -1 in size[:leading]:
        raise UnsupportedGraphError(f"invalid expand from {x.shape} to {size}")
    shape = [x.shape[axis - leading] if dim == -1 else dim for axis, dim in enumerate(size)]
    return mx.broadcast_to(x, tuple(shape))


def _source_options(layout, device, pin_memory):
    if layout not in (None, torch.strided) or device not in (None, torch.device("cpu")):
        raise UnsupportedGraphError(f"unsupported source layout or device: {layout}, {device}")
    if pin_memory:
        raise UnsupportedGraphError("pinned host memory is unsupported")


def _arange(end, **options):
    return _arange_start(0, end, **options)


def _arange_start(start, end, *, dtype=None, layout=None, device=None, pin_memory=None):
    _source_options(layout, device, pin_memory)
    if dtype is None:
        dtype = torch.int64 if isinstance(start, int) and isinstance(end, int) else torch.float32
    return mx.arange(start, end, dtype=DTYPES[dtype])


def _cast(x, dtype=None, non_blocking=False, copy=False, memory_format=None, *,
          layout=None, device=None, pin_memory=None):
    _source_options(layout, device, pin_memory)
    return x if dtype is None else x.astype(DTYPES[dtype])


def _assert_metadata(x, size=None, stride=None, dtype=None, device=None, layout=None):
    _source_options(layout, device, None)
    if size is not None and tuple(size) != x.shape:
        raise UnsupportedGraphError(f"expected shape {size}, got {x.shape}")
    if dtype is not None and x.dtype != DTYPES[dtype]:
        raise UnsupportedGraphError(f"expected source dtype {dtype}, got {x.dtype}")
    if stride is not None:
        raise UnsupportedGraphError("explicit stride assertions are unsupported")


def _dropout(x, p, train):
    if train:
        raise UnsupportedGraphError("training dropout is unsupported")
    return x


def _add(x, y, *, alpha=1):
    return add(x, y if alpha == 1 else y * alpha)


def _mean(x, dim, keepdim=False, *, dtype=None):
    return mx.mean(_cast(x, dtype), axis=tuple(dim) if dim else None, keepdims=keepdim)


def _softmax(x, dim, dtype=None):
    return mx.softmax(_cast(x, dtype), axis=dim, precise=True)


def _index_copy(x, dim, index, source):
    shape = [1] * x.ndim
    shape[dim] = index.shape[0]
    indices = mx.broadcast_to(index.reshape(shape), source.shape)
    return mx.put_along_axis(x, indices, source, axis=dim)


def _prefix_select(x, dim, index):
    # The caller promises that this designated input is arange(index.size).
    return _slice(x, dim, 0, index.size)


LOWERINGS = {
    fused_attention: fused_attention,
    **{implementation: implementation for _, implementation in TRANSFORMER_RULES},
    "aten._assert_tensor_metadata.default": _assert_metadata,
    "aten.add.Tensor": _add,
    "aten.alias.default": lambda x: x,
    "aten.arange.default": _arange,
    "aten.arange.start": _arange_start,
    "aten.cat.default": lambda tensors, dim=0: mx.concatenate(tensors, axis=dim),
    "aten.contiguous.default": lambda x, *, memory_format=None: x,
    "aten.cos.default": mx.cos,
    "aten.dropout.default": _dropout,
    "aten.embedding.default": _embedding,
    "aten.expand.default": _expand,
    "aten.index_copy.default": _index_copy,
    "aten.index_select.default": lambda x, dim, index: mx.take(x, index, axis=dim),
    "aten.linear.default": _linear,
    "aten.matmul.default": mx.matmul,
    "aten.mean.dim": _mean,
    "aten.mul.Tensor": mul,
    "aten.neg.default": neg,
    "aten.pow.Tensor_Scalar": pow,
    "aten.reshape.default": mx.reshape,
    "aten.rsqrt.default": mx.rsqrt,
    "aten.silu.default": lambda x: x * mx.sigmoid(x),
    "aten.sin.default": mx.sin,
    "aten.slice.Tensor": _slice,
    "aten.softmax.int": _softmax,
    "aten.to.dtype": _cast,
    "aten.to.dtype_layout": _cast,
    "aten.transpose.int": mx.swapaxes,
    "aten.unsqueeze.default": mx.expand_dims,
    "aten.view.default": mx.reshape,
}


def _lowering(node):
    return LOWERINGS.get(node.target) or LOWERINGS.get(str(node.target))
