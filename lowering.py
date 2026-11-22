"""Execute a fixed-shape, stateless torch.export graph using MLX."""

from collections import defaultdict
from operator import add, mul, neg, pow

import mlx.core as mx
import torch
from torch.export.graph_signature import InputKind, OutputKind, TensorArgument
from torch.fx import Node, map_arg

from attention_fusion import fuse_attention, fused_attention


DTYPES = {
    torch.float32: mx.float32,
    torch.int64: mx.int64,
    torch.int32: mx.int32,
    torch.bool: mx.bool_,
}


class UnsupportedGraphError(ValueError):
    """The graph uses behavior this executor cannot preserve."""


def _linear(x, weight, bias=None):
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


def _slice_index_copy(x, dim, index, source):
    return mx.slice_update(x, source, index, axes=(dim % x.ndim,))


def _is_single_slot_copy(node, index_bounds):
    if len(node.args) != 4 or node.kwargs:
        return False
    dest_node, axis, index_node, source_node = node.args
    if type(axis) is not int or not all(
        isinstance(arg, Node) for arg in (dest_node, index_node, source_node)
    ):
        return False
    if index_node not in index_bounds:
        return False
    dest, index, source = (
        arg.meta.get("val") for arg in (dest_node, index_node, source_node)
    )
    if not all(isinstance(value, torch.Tensor) for value in (dest, index, source)):
        return False
    if not -dest.ndim <= axis < dest.ndim or index.shape != (1,) or index.dtype != torch.int64:
        return False
    axis %= dest.ndim
    lower, upper = index_bounds[index_node]
    # A dynamic slice can clamp its start, so only specialize an in-range index.
    expected_shape = (*dest.shape[:axis], 1, *dest.shape[axis + 1:])
    return (
        0 <= lower < upper <= dest.shape[axis]
        and source.shape == expected_shape and source.dtype == dest.dtype
    )


LOWERINGS = {
    fused_attention: fused_attention,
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


class MlxForward:
    """Bind exported state once and replay the graph with flat MLX tensor inputs."""

    def __init__(self, program, *, optimize_attention=True, index_input_bounds=None):
        signature = program.graph_signature
        if program.range_constraints:
            raise UnsupportedGraphError("only fixed input shapes are supported")
        if any(spec.kind != OutputKind.USER_OUTPUT for spec in signature.output_specs):
            raise UnsupportedGraphError("only stateless user outputs are supported")

        graph = program.graph
        self.fused_attention_count = 0
        if optimize_attention:
            graph, self.fused_attention_count = fuse_attention(graph)
        self.nodes = tuple(graph.nodes)
        unsupported = defaultdict(list)
        for node in self.nodes:
            if node.op == "call_function" and _lowering(node) is None:
                unsupported[str(node.target)].append(node.name)
            elif node.op not in {"placeholder", "call_function", "output"}:
                unsupported[node.op].append(node.name)
        if unsupported:
            details = ", ".join(f"{op}: {', '.join(names[:3])}" for op, names in unsupported.items())
            raise UnsupportedGraphError(f"missing lowerings ({details})")

        self.bound = {}
        self.inputs = []
        placeholders = [node for node in self.nodes if node.op == "placeholder"]
        converted = {}
        for node, spec in zip(placeholders, signature.input_specs, strict=True):
            if not isinstance(spec.arg, TensorArgument) or spec.arg.name != node.name:
                raise UnsupportedGraphError(f"expected a tensor at placeholder {node.name}")
            if spec.kind == InputKind.USER_INPUT:
                val = node.meta["val"]
                if val.dtype not in DTYPES or any(type(dim) is not int for dim in val.shape):
                    raise UnsupportedGraphError(f"unsupported input {node.name}: {val.shape}, {val.dtype}")
                self.inputs.append((node, tuple(val.shape), DTYPES[val.dtype]))
                continue
            if spec.kind == InputKind.PARAMETER or (spec.kind == InputKind.BUFFER and spec.persistent):
                tensor = program.state_dict[spec.target]
            elif spec.kind in {InputKind.BUFFER, InputKind.CONSTANT_TENSOR}:
                tensor = program.constants[spec.target]
            else:
                raise UnsupportedGraphError(f"unsupported input kind {spec.kind} at {node.name}")
            if tensor.device.type != "cpu" or tensor.layout != torch.strided or tensor.dtype not in DTYPES:
                raise UnsupportedGraphError(f"unsupported tensor for {spec.target}: {tensor.device}, {tensor.dtype}")
            # Tied parameters can appear under several names in the graph signature.
            if id(tensor) not in converted:
                converted[id(tensor)] = mx.array(tensor.detach().numpy())
            self.bound[node] = converted[id(tensor)]

        # Half-open bounds for input values already checked by the caller.
        bounds = {
            self.inputs[position][0]: interval
            for position, interval in (index_input_bounds or {}).items()
        }
        self.lowerings = {}
        self.slice_update_count = 0
        for node in self.nodes:
            if node.op != "call_function":
                continue
            implementation = _lowering(node)
            if implementation is _index_copy and _is_single_slot_copy(node, bounds):
                implementation = _slice_index_copy
                self.slice_update_count += 1
            self.lowerings[node] = implementation

    def __call__(self, *inputs):
        if len(inputs) != len(self.inputs):
            raise ValueError(f"expected {len(self.inputs)} inputs, got {len(inputs)}")
        values = dict(self.bound)
        for (node, shape, dtype), value in zip(self.inputs, inputs, strict=True):
            if value.shape != shape or value.dtype != dtype:
                raise ValueError(f"{node.name} must have shape {shape} and dtype {dtype}")
            values[node] = value

        for node in self.nodes:
            if node.op == "call_function":
                args = map_arg(node.args, values.__getitem__)
                kwargs = map_arg(node.kwargs, values.__getitem__)
                try:
                    values[node] = self.lowerings[node](*args, **kwargs)
                except (UnsupportedGraphError, TypeError, KeyError, ValueError) as error:
                    raise UnsupportedGraphError(f"{node.name} ({node.target}): {error}") from error
            elif node.op == "output":
                return map_arg(node.args[0], values.__getitem__)
        raise UnsupportedGraphError("graph has no output")
