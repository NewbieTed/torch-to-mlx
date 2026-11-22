"""Execute a fixed-shape, stateless torch.export graph using MLX."""

from collections import defaultdict
from operator import add, mul, neg, pow

import mlx.core as mx
import torch
from torch.export.graph_signature import InputKind, OutputKind, TensorArgument
from torch.fx import map_arg

from attention_fusion import fuse_attention, fused_attention
from transformer_fusion import TRANSFORMER_RULES, fuse_transformer_ops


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


class MlxForward:
    """Bind exported state once and replay the graph with flat MLX tensor inputs."""

    def __init__(
        self, program, *, optimize_attention=True, optimize_transformer=True, prefix_index_input=None,
        optimize_bias=True,
    ):
        signature = program.graph_signature
        if program.range_constraints:
            raise UnsupportedGraphError("only fixed input shapes are supported")
        if any(spec.kind != OutputKind.USER_OUTPUT for spec in signature.output_specs):
            raise UnsupportedGraphError("only stateless user outputs are supported")

        graph = program.graph
        self.fused_attention_count = 0
        if optimize_attention:
            buffers = {
                spec.arg.name: (
                    program.state_dict[spec.target] if spec.persistent else program.constants[spec.target]
                )
                for spec in signature.input_specs
                if spec.kind in (InputKind.BUFFER, InputKind.CONSTANT_TENSOR)
            }
            graph, self.fused_attention_count = fuse_attention(graph, buffers)
        self.causal_attention_count = sum(
            node.target is fused_attention and node.args[-1] == "causal" for node in graph.nodes
        )
        self.transformer_fusion_counts = {}
        if optimize_transformer:
            graph, self.transformer_fusion_counts = fuse_transformer_ops(graph)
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
        self.prefix_index_input = prefix_index_input
        self.optimize_bias = optimize_bias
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

        prefix = self.inputs[prefix_index_input][0] if prefix_index_input is not None else None
        self.prefix_selects = {
            node for node in self.nodes
            if prefix is not None and str(node.target) == "aten.index_select.default"
            and not node.kwargs and len(node.args) == 3 and node.args[2] is prefix
        }

    def __call__(self, *inputs):
        if len(inputs) != len(self.inputs):
            raise ValueError(f"expected {len(self.inputs)} inputs, got {len(inputs)}")
        values = dict(self.bound)
        for slot, ((node, shape, dtype), value) in enumerate(zip(self.inputs, inputs, strict=True)):
            shape_ok = (
                value.ndim == 1 and 0 < value.size
                if slot == self.prefix_index_input else value.shape == shape
            )
            if value.dtype != dtype or not shape_ok:
                raise ValueError(f"{node.name} must have shape {shape} and dtype {dtype}")
            values[node] = value

        for node in self.nodes:
            if node.op == "call_function":
                args = map_arg(node.args, values.__getitem__)
                kwargs = map_arg(node.kwargs, values.__getitem__)
                try:
                    implementation = _prefix_select if node in self.prefix_selects else _lowering(node)
                    if implementation is _linear and not self.optimize_bias:
                        implementation = _linear_unfused
                    values[node] = implementation(*args, **kwargs)
                except (UnsupportedGraphError, TypeError, KeyError, ValueError) as error:
                    raise UnsupportedGraphError(f"{node.name} ({node.target}): {error}") from error
            elif node.op == "output":
                return map_arg(node.args[0], values.__getitem__)
        raise UnsupportedGraphError("graph has no output")
