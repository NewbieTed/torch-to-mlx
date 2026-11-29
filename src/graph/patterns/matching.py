"""Match prebuilt ATen graphs against canonical model graphs.

Input boundaries capture model values. Internal nodes preserve operator identity,
literal arguments, shared dependencies, and evaluation order.
"""

import torch
from torch.fx import Node

from ..rewrites.utils import tensor_shape


class Pattern:
    def __init__(self, graph):
        self.nodes = {node["name"]: node for node in graph}
        self.operations = [node for node in graph if node["op"] == "call_function"]
        outputs = graph[-1]["args"][0]
        if not isinstance(outputs, list) or len(outputs) != 1:
            raise ValueError("patterns must return one tensor")
        self.output = outputs[0]
        if self.nodes[self.output["node"]]["op"] != "call_function":
            raise ValueError("a pattern output must be an operator")

    def match(self, node):
        for bindings in self._value(self.output, node, {}):
            values = {
                record["input"]: bindings[name] for name, record in self.nodes.items()
                if record["op"] == "placeholder"
            }
            matched = tuple(bindings[record["name"]] for record in reversed(self.operations))
            return values, matched
        return None

    def _value(self, expected, actual, bindings):
        if isinstance(expected, dict):
            name = expected["node"]
            record = self.nodes[name]
            if name in bindings:
                bound = bindings[name]
                if bound is actual or (not isinstance(bound, Node) and type(bound) is type(actual) and bound == actual):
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
                # Backtrack over complete child matches, including shared-node bindings.
                pairs = list(zip(record["args"], arguments, strict=True))
                pairs.extend((record["kwargs"][key], actual.kwargs[key]) for key in actual.kwargs)
                for result in self._arguments(record, actual, pairs, {**bindings, name: actual}):
                    yield result
            return
        if isinstance(expected, list):
            if isinstance(actual, (list, tuple)) and len(expected) == len(actual):
                yield from self._pairs(list(zip(expected, actual, strict=True)), bindings)
            return
        if type(expected) is type(actual) and expected == actual:
            yield bindings

    def _pairs(self, pairs, bindings):
        if not pairs:
            yield bindings
            return
        expected, actual = pairs[0]
        for result in self._value(expected, actual, bindings):
            yield from self._pairs(pairs[1:], result)

    def _arguments(self, record, actual, pairs, bindings):
        # Reduction axes are relative to the tensor rank, so traced example shapes
        # do not restrict a pattern to that rank or feature width.
        if isinstance(actual.target, torch._ops.OpOverload):
            schema = actual.target._schema.arguments
            for index, argument in enumerate(schema[:len(record["args"])]):
                if argument.name == "dim" and isinstance(record["args"][index], list):
                    pattern_input = self.nodes[record["args"][0]["node"]]
                    shape = tensor_shape(actual.args[0])
                    axes = actual.args[index]
                    if not shape or not isinstance(axes, (list, tuple)):
                        return
                    expected = [axis - pattern_input["rank"] for axis in record["args"][index]]
                    observed = [axis % len(shape) - len(shape) for axis in axes]
                    if expected != observed:
                        return
                    pairs[index] = (None, None)
        yield from self._pairs(pairs, bindings)
