"""Normalize equivalent graph representations with explicit precision checks.

Keep evaluation order and precision-changing casts intact. This pass operates
on a copy so the original exported program remains a usable PyTorch reference.
"""

from __future__ import annotations

from copy import deepcopy
from typing import cast

import torch
from torch.fx import Graph, Node

from .metadata import tensor_dtype, tensor_shape


# Restrict schema normalization to operators covered by the current rules.
# Other operators retain their captured arguments for their existing lowerings.
_NORMALIZED_OPS = {
    "aten.add.Tensor", "aten.mul.Tensor", "aten.pow.Tensor_Scalar",
    "aten.square.default", "aten.mean.dim", "aten.rsqrt.default", "aten.to.dtype",
    "aten.div.Tensor", "aten.div.Scalar", "aten.softmax.int", "aten.dropout.default",
    "aten.view.default",
    "aten.slice.Tensor", "aten.expand.default",
}

# These square representations are checked across the standard floating formats.
# Replacement kernels impose their own, separate precision requirements.
_SQUARE_DTYPES = {torch.float16, torch.bfloat16, torch.float32, torch.float64}


def _arguments(node: Node) -> None:
    """Put named positional arguments in schema order and omit default options.  Nondefault
        keyword-only options remain visible to the matcher, which can reject a computation whose
        options differ from its traced pattern.

    Inputs:
        node: Supported ATen call node whose arguments are normalized in place.

    Output:
        None: Updates node.args and node.kwargs; retains nondefault keyword-only options.
    """
    positional = list(node.args)
    keywords = dict(node.kwargs)
    schema = cast(torch._ops.OpOverload, node.target)._schema.arguments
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
    # Explicit trailing defaults and omitted defaults describe the same call.
    while positional:
        argument = schema[len(positional) - 1]
        value = positional[-1]
        if not argument.has_default_value() or type(value) is not type(argument.default_value):
            break
        if value != argument.default_value:
            break
        positional.pop()
    node.args, node.kwargs = tuple(positional), keywords


def canonicalize(graph: Graph) -> Graph:
    """Return a normalized copy while retaining value semantics and arithmetic order.  Shape
        metadata resolves axes, while dtype metadata proves precision-sensitive equivalences.
        The original export remains available for PyTorch checks.

    Inputs:
        graph: Captured FX graph with tensor metadata used to prove supported equivalences.

    Output:
        Graph: Normalized deep copy; original graph is unchanged and unsupported forms remain
            intact.
    """
    graph = deepcopy(graph)
    for node in tuple(graph.nodes):
        if node.op != "call_function" or str(node.target) not in _NORMALIZED_OPS:
            continue
        _arguments(node)
        target = str(node.target)
        source_dtype = tensor_dtype(node.args[0])
        result_dtype = tensor_dtype(node)
        if target == "aten.div.Scalar":
            node.target = torch.ops.aten.div.Tensor  # True scalar division uses the same broadcast semantics.
        if target == "aten.view.default":
            node.target = torch.ops.aten.reshape.default  # Stateless replay observes logical tensor values.
        if target == "aten.dropout.default" and len(node.args) == 3 and node.args[2] is False:
            node.replace_all_uses_with(node.args[0])  # Evaluation-mode dropout preserves every value.
            graph.erase_node(node)
            continue
        if target == "aten.softmax.int" and len(node.args) == 3:
            if source_dtype is not None and source_dtype.is_floating_point and node.args[2] == source_dtype == result_dtype:
                node.args = node.args[:2]  # The explicit result dtype already matches the input dtype.
        if target == "aten.to.dtype" and not node.kwargs and len(node.args) == 2:
            # A cast crossing a precision boundary must remain in the graph.
            if source_dtype is not None and node.args[1] == source_dtype == result_dtype:
                node.replace_all_uses_with(node.args[0])  # Eliminate a proven same-dtype identity cast.
                graph.erase_node(node)
                continue
        if target == "aten.square.default" or (
            target == "aten.mul.Tensor" and node.args[0] is node.args[1]
        ):
            if source_dtype in _SQUARE_DTYPES and source_dtype == result_dtype and not node.kwargs:
                node.target = torch.ops.aten.pow.Tensor_Scalar  # Give equivalent floating squares one operator.
                node.args = (node.args[0], 2)
        if target == "aten.mean.dim" and len(node.args) >= 2:
            shape = tensor_shape(node.args[0])
            if (
                source_dtype is not None and (source_dtype.is_floating_point or source_dtype.is_complex)
                and node.kwargs.get("dtype") == source_dtype == result_dtype
            ):
                # A reduction with matching input/result dtypes needs no cast.
                node.kwargs = {key: value for key, value in node.kwargs.items() if key != "dtype"}
            axes = node.args[1]
            if shape and axes and all(-len(shape) <= axis < len(shape) for axis in axes):
                positive_axes = [axis % len(shape) for axis in axes]
                node.args = (node.args[0], positive_axes, *node.args[2:])  # Resolve axes using the captured dimension count.
    graph.lint()
    return graph
