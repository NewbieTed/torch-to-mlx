"""Match prebuilt ATen graphs and evaluate their symbolic shape expressions.

Input boundaries capture model values. Internal nodes preserve operator identity,
literal arguments, shared dependencies, and evaluation order.
"""

import torch
from torch.fx import Node

from ..rewrites.utils import tensor_shape
from .storage import SHAPE_OPERATORS


def _same_value(left, right):
    if isinstance(left, Node) or isinstance(right, Node):
        return left is right
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right
    return type(left) is type(right) and left == right


class Pattern:
    def __init__(self, graph):
        self.nodes = {node["name"]: node for node in graph}
        self.operations = [node for node in graph if node["op"] == "call_function" and not node.get("expression")]
        outputs = graph[-1]["args"][0]
        if not isinstance(outputs, list) or len(outputs) != 1:
            raise ValueError("patterns must return one tensor")
        self.output = outputs[0]
        if self.nodes[self.output["node"]]["op"] != "call_function":
            raise ValueError("a pattern output must be an operator")

    def match(self, node, *, inputs=None):
        initial = {
            record["name"]: inputs[record["input"]] for record in self.nodes.values()
            if record["op"] == "placeholder" and inputs is not None and record["input"] in inputs
        }
        for bindings in self._value(self.output, node, initial):
            values = {
                record["input"]: bindings[name] for name, record in self.nodes.items()
                if record["op"] == "placeholder"
            }
            matched = tuple(bindings[record["name"]] for record in reversed(self.operations))
            return values, matched
        return None

    def _evaluate(self, value, bindings):
        if isinstance(value, list):
            return [self._evaluate(item, bindings) for item in value]
        if not isinstance(value, dict):
            return value
        name = value["node"]
        record = self.nodes[name]
        if not record.get("expression"):
            return bindings[name]
        args = [self._evaluate(item, bindings) for item in record["args"]]
        if record["target"] == "aten.sym_size.int":
            shape = tensor_shape(args[0])
            if not shape:
                raise ValueError("shape expressions require a static FP32 tensor")
            source = self.nodes[record["args"][0]["node"]]
            return shape[args[1] % source["rank"] - source["rank"]]
        return SHAPE_OPERATORS[record["target"]](*args)

    def _value(self, expected, actual, bindings):
        if isinstance(expected, dict):
            name = expected["node"]
            record = self.nodes[name]
            if record.get("expression"):
                try:
                    if _same_value(self._evaluate(expected, bindings), actual):
                        yield bindings
                except (KeyError, ValueError, IndexError, ZeroDivisionError):
                    pass
                return
            if name in bindings:
                if _same_value(bindings[name], actual):
                    yield bindings
                return
            if record["op"] == "placeholder":
                yield {**bindings, name: actual}
                return
            if not isinstance(actual, Node) or actual.op != "call_function" or str(actual.target) != record["target"]:
                return
            if actual.kwargs.keys() != record["kwargs"].keys() or len(actual.args) != len(record["args"]):
                return
            choices = [actual.args]
            if record["target"] in {"aten.add.Tensor", "aten.mul.Tensor"} and not actual.kwargs:
                choices.append(actual.args[::-1])
            for arguments in choices:
                # Bind tensor inputs before evaluating shape-dependent arguments.
                pairs = list(zip(record["args"], arguments, strict=True))
                pairs.extend((record["kwargs"][key], actual.kwargs[key]) for key in actual.kwargs)
                for result in self._arguments(record, actual, pairs, {**bindings, name: actual}):
                    yield result
            return
        if isinstance(expected, list):
            if isinstance(actual, (list, tuple)) and len(expected) == len(actual):
                yield from self._pairs(list(zip(expected, actual, strict=True)), bindings)
            return
        if _same_value(expected, actual):
            yield bindings

    def _pairs(self, pairs, bindings):
        if not pairs:
            yield bindings
            return
        expected, actual = pairs[0]
        for result in self._value(expected, actual, bindings):
            yield from self._pairs(pairs[1:], result)

    def _arguments(self, record, actual, pairs, bindings):
        for current in self._value(*pairs[0], bindings):
            remaining = list(pairs)
            remaining[0] = (None, None)
            if isinstance(actual.target, torch._ops.OpOverload):
                if not self._shape_arguments(record, actual, remaining, current):
                    continue
            yield from self._pairs(remaining, current)

    def _shape_arguments(self, record, actual, pairs, bindings):
        source = record["args"][0]
        if isinstance(source, list):
            source = source[0]
        rank = self.nodes[source["node"]].get("rank") if isinstance(source, dict) else None
        input_node = actual.args[0][0] if isinstance(actual.args[0], (tuple, list)) else actual.args[0]
        shape = tensor_shape(input_node)
        if record["target"] == "aten.transpose.int":
            if not shape or rank is None:
                return False
            expected = record["args"][1:]
            observed = actual.args[1:]
            if not all(type(axis) is int and -len(shape) <= axis < len(shape) for axis in observed):
                return False
            if {axis % rank - rank for axis in expected} != {axis % len(shape) - len(shape) for axis in observed}:
                return False
            pairs[1:3] = [(None, None), (None, None)]
            return True
        schema = actual.target._schema.arguments
        for index, argument in enumerate(schema[:len(record["args"])]):
            expected, observed = pairs[index]
            if argument.name in {"dim", "dim0", "dim1"} and rank is not None:
                if not shape:
                    return False
                # Inserting an axis permits one more position than indexing an axis.
                extra = int(record["target"] == "aten.unsqueeze.default")
                expected_axes = expected if isinstance(expected, list) else [expected]
                observed_axes = observed if isinstance(observed, (list, tuple)) else [observed]
                if not all(type(axis) is int and -(rank + extra) <= axis < rank + extra for axis in expected_axes):
                    return False
                if not all(type(axis) is int and -(len(shape) + extra) <= axis < len(shape) + extra for axis in observed_axes):
                    return False
                if [axis % (rank + extra) - rank - extra for axis in expected_axes] != [
                    axis % (len(shape) + extra) - len(shape) - extra for axis in observed_axes
                ]:
                    return False
                pairs[index] = (None, None)
            if argument.name in {"size", "shape"} and record["target"] in {"aten.expand.default", "aten.reshape.default"}:
                output_shape = tensor_shape(actual)
                if output_shape is None:
                    return False
                pairs[index] = (expected, list(output_shape))
        if record["target"] == "aten.slice.Tensor":
            try:
                expected = [self._evaluate(value, bindings) for value in record["args"]]
                extent = shape[actual.args[1]]
                left = slice(*expected[2:]).indices(extent)
                right = slice(*actual.args[2:]).indices(extent)
            except (KeyError, ValueError, IndexError, ZeroDivisionError):
                return False
            if left != right:
                return False
            for index in range(2, len(record["args"])):
                pairs[index] = (None, None)
        return True
