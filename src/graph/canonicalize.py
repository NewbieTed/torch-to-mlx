"""Normalize equivalent FP32 graph representations before optimization.

Keep evaluation order and precision-changing casts intact. This pass operates
on a copy so the original exported program remains a usable PyTorch reference.
"""

from copy import deepcopy

import torch

from .rewrites.utils import tensor_shape


_NORMALIZED_OPS = {
    "aten.add.Tensor", "aten.mul.Tensor", "aten.pow.Tensor_Scalar",
    "aten.square.default", "aten.mean.dim", "aten.rsqrt.default", "aten.to.dtype",
    "aten.div.Tensor", "aten.div.Scalar", "aten.softmax.int", "aten.dropout.default",
    "aten.view.default",
    "aten.slice.Tensor", "aten.expand.default",
}


def _arguments(node):
    """Bind supplied schema arguments uniformly and omit explicit default options."""
    positional = list(node.args)
    keywords = dict(node.kwargs)
    schema = node.target._schema.arguments
    for index, argument in enumerate(schema):
        if argument.kwarg_only:
            if argument.name in keywords and argument.has_default_value():
                value = keywords[argument.name]
                if type(value) is type(argument.default_value) and value == argument.default_value:
                    del keywords[argument.name]
            continue
        # Existing positional arguments are already in schema order.
        if index < len(positional):
            continue
        if argument.name in keywords:
            positional.append(keywords.pop(argument.name))
        elif any(arg.name in keywords for arg in schema[index + 1:] if not arg.kwarg_only):
            positional.append(argument.default_value)
    while positional:
        argument = schema[len(positional) - 1]
        value = positional[-1]
        if not argument.has_default_value() or type(value) is not type(argument.default_value):
            break
        if value != argument.default_value:
            break
        positional.pop()
    node.args, node.kwargs = tuple(positional), keywords


def canonicalize(graph):
    graph = deepcopy(graph)
    for node in tuple(graph.nodes):
        if node.op != "call_function" or str(node.target) not in _NORMALIZED_OPS:
            continue
        _arguments(node)
        target = str(node.target)
        if target == "aten.div.Scalar":
            node.target = torch.ops.aten.div.Tensor  # True scalar division uses the same broadcast semantics.
        if target == "aten.view.default":
            node.target = torch.ops.aten.reshape.default  # Stateless replay observes logical tensor values.
        if target == "aten.dropout.default" and len(node.args) == 3 and node.args[2] is False:
            node.replace_all_uses_with(node.args[0])  # Evaluation-mode dropout preserves every value.
            graph.erase_node(node)
            continue
        if target == "aten.softmax.int" and len(node.args) == 3:
            if node.args[2] == torch.float32 and tensor_shape(node.args[0]) is not None:
                node.args = node.args[:2]  # Explicit FP32 softmax matches the implicit FP32 input dtype.
        if target == "aten.to.dtype" and not node.kwargs and node.args[1:] == (torch.float32,):
            if tensor_shape(node.args[0]) is not None and tensor_shape(node) is not None:
                node.replace_all_uses_with(node.args[0])  # Eliminate a proven FP32 identity cast.
                graph.erase_node(node)
                continue
        if target == "aten.square.default" or (
            target == "aten.mul.Tensor" and node.args[0] is node.args[1]
        ):
            if tensor_shape(node.args[0]) is not None and not node.kwargs:
                node.target = torch.ops.aten.pow.Tensor_Scalar  # Give FP32 squaring one canonical operator.
                node.args = (node.args[0], 2)
        if target == "aten.mean.dim" and len(node.args) >= 2:
            shape = tensor_shape(node.args[0])
            if shape and node.kwargs.get("dtype") == torch.float32:
                node.kwargs = {key: value for key, value in node.kwargs.items() if key != "dtype"}
            axes = node.args[1]
            if shape and axes and all(-len(shape) <= axis < len(shape) for axis in axes):
                positive_axes = [axis % len(shape) for axis in axes]
                node.args = (node.args[0], positive_axes, *node.args[2:])  # Resolve axes using the captured rank.
    graph.lint()
    return graph
