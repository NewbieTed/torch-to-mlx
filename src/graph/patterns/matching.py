"""Match prebuilt ATen graphs and evaluate their symbolic shape expressions.

Input boundaries capture model values. Internal nodes preserve operator identity,
literal arguments, shared dependencies, and evaluation order.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import cast

import torch
from torch.fx import Node

from ..rewrites.utils import tensor_shape
from ..types import (
    ArgumentPairs,
    Bindings,
    FxValue,
    NodeReference,
    PatternArgument,
    PatternGraph,
    PatternMatch,
    PatternRecord,
)
from .storage import SHAPE_OPERATORS


def _same_value(left: FxValue, right: FxValue) -> bool:
    """Compare graph dependencies by identity and scalar constants by value."""
    if isinstance(left, Node) or isinstance(right, Node):
        return left is right
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right
    return type(left) is type(right) and left == right


class Pattern:
    """A cached operator graph used as a structural template.

    JSON node references use the form {"node": name}. Placeholder nodes are
    capture boundaries. Shape-expression nodes are evaluated during matching,
    and tensor-operation nodes identify the model computation being replaced.
    """

    def __init__(self, graph: PatternGraph) -> None:
        """Index a single-output template and separate tensor work from shape math."""
        self.nodes = {node["name"]: node for node in graph}
        self.operations = [node for node in graph if node["op"] == "call_function" and not node.get("expression")]
        outputs = graph[-1]["args"][0]
        if not isinstance(outputs, list) or len(outputs) != 1:
            raise ValueError("patterns must return one tensor")
        self.output = cast(NodeReference, outputs[0])
        if self.nodes[self.output["node"]]["op"] != "call_function":
            raise ValueError("a pattern output must be an operator")

    def match(self, node: FxValue, *, inputs: Mapping[str, FxValue] | None = None) -> PatternMatch | None:
        """Return captured inputs and consumer-first matched nodes, or None.

        Optional inputs prebind known values when composing subpatterns. For
        example, KV expansion uses the query captured by the attention pattern
        to evaluate its head-count expression.
        """
        initial = {
            record["name"]: inputs[record["input"]] for record in self.nodes.values()
            if record["op"] == "placeholder" and inputs is not None and record["input"] in inputs
        }
        for bindings in self._value(self.output, node, initial):
            values = {
                record["input"]: bindings[name] for name, record in self.nodes.items()
                if record["op"] == "placeholder"
            }
            # Reverse dependency order lets graph cleanup remove consumers before
            # their inputs. Shape arithmetic has no model nodes to remove.
            matched = tuple(cast(Node, bindings[record["name"]]) for record in reversed(self.operations))
            return values, matched
        return None

    def _evaluate(self, value: PatternArgument, bindings: Bindings) -> FxValue:
        """Resolve a literal, bound node, or whitelisted integer shape expression."""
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
            source = self.nodes[cast(NodeReference, record["args"][0])["node"]]
            # Interpret axes from the end so equivalent dimensions survive a
            # different model rank, just as last-axis reduction matching does.
            return shape[cast(int, args[1]) % source["rank"] - source["rank"]]
        return SHAPE_OPERATORS[record["target"]](*cast(list[int], args))

    def _value(self, expected: PatternArgument, actual: FxValue, bindings: Bindings) -> Iterator[Bindings]:
        """Yield consistent bindings while recursively matching one argument.

        Generators retain alternatives until all downstream requirements pass.
        Each candidate uses a new mapping, preserving earlier bindings on failure.
        """
        if isinstance(expected, dict):
            name = expected["node"]
            record = self.nodes[name]
            if record.get("expression"):
                try:
                    if _same_value(self._evaluate(expected, bindings), actual):
                        yield bindings
                except (KeyError, ValueError, IndexError, ZeroDivisionError):
                    # Missing bindings or invalid shape math reject this candidate.
                    pass
                return
            if name in bindings:
                # Repeated template references must resolve to the same model
                # dependency, including shared inputs such as RMSNorm's x.
                if _same_value(bindings[name], actual):
                    yield bindings
                return
            if record["op"] == "placeholder":
                # Capture the boundary without inspecting its producer. A later
                # replacement check validates the captured value's requirements.
                yield {**bindings, name: actual}
                return
            if not isinstance(actual, Node) or actual.op != "call_function" or str(actual.target) != record["target"]:
                return
            if actual.kwargs.keys() != record["kwargs"].keys() or len(actual.args) != len(record["args"]):
                return
            choices = [cast(tuple[FxValue, ...], actual.args)]
            if record["target"] in {"aten.add.Tensor", "aten.mul.Tensor"} and not actual.kwargs:
                choices.append(cast(tuple[FxValue, ...], actual.args[::-1]))
            for arguments in choices:
                # Bind tensor inputs before evaluating shape-dependent arguments.
                pairs = list(zip(record["args"], arguments, strict=True))
                pairs.extend((record["kwargs"][key], cast(FxValue, actual.kwargs[key])) for key in actual.kwargs)
                for result in self._arguments(record, actual, pairs, {**bindings, name: actual}):
                    yield result
            return
        if isinstance(expected, list):
            if isinstance(actual, (list, tuple)) and len(expected) == len(actual):
                yield from self._pairs(list(zip(expected, actual, strict=True)), bindings)
            return
        if _same_value(expected, actual):
            yield bindings

    def _pairs(self, pairs: ArgumentPairs, bindings: Bindings) -> Iterator[Bindings]:
        """Combine child matches while carrying their shared-input constraints."""
        if not pairs:
            yield bindings
            return
        expected, actual = pairs[0]
        for result in self._value(expected, actual, bindings):
            yield from self._pairs(pairs[1:], result)

    def _arguments(
        self,
        record: PatternRecord,
        actual: Node,
        pairs: ArgumentPairs,
        bindings: Bindings,
    ) -> Iterator[Bindings]:
        """Bind the first input before comparing dependent axes, sizes, or slices."""
        for current in self._value(*pairs[0], bindings):
            remaining = list(pairs)
            remaining[0] = (None, None)  # This pair has already matched and bound its dependencies.
            if isinstance(actual.target, torch._ops.OpOverload):
                if not self._shape_arguments(record, actual, remaining, current):
                    continue
            yield from self._pairs(remaining, current)

    def _shape_arguments(
        self,
        record: PatternRecord,
        actual: Node,
        pairs: ArgumentPairs,
        bindings: Bindings,
    ) -> bool:
        """Compare shape-sensitive arguments semantically and mark accepted pairs.

        Replacing a checked pair with (None, None) lets the remaining generic
        argument traversal proceed without comparing its original syntax again.
        """
        source = record["args"][0]
        if isinstance(source, list):
            source = source[0]
        rank = self.nodes[source["node"]].get("rank") if isinstance(source, dict) else None
        input_node = actual.args[0][0] if isinstance(actual.args[0], (tuple, list)) else actual.args[0]
        shape = tensor_shape(input_node)
        if record["target"] == "aten.transpose.int":
            # Swapping axes a and b is the same operation as swapping b and a.
            if not shape or rank is None:
                return False
            transpose_expected = cast(list[int], record["args"][1:])
            transpose_observed = cast(tuple[int, ...], actual.args[1:])
            if not all(type(axis) is int and -len(shape) <= axis < len(shape) for axis in transpose_observed):
                return False
            if {axis % rank - rank for axis in transpose_expected} != {axis % len(shape) - len(shape) for axis in transpose_observed}:
                return False
            pairs[1:3] = [(None, None), (None, None)]
            return True
        schema = cast(torch._ops.OpOverload, actual.target)._schema.arguments
        for index, argument in enumerate(schema[:len(record["args"])]):
            expected, observed = pairs[index]
            if argument.name in {"dim", "dim0", "dim1"} and rank is not None:
                if not shape:
                    return False
                # Inserting an axis permits one more position than indexing an axis.
                extra = int(record["target"] == "aten.unsqueeze.default")
                expected_axes = cast(list[int], expected if isinstance(expected, list) else [expected])
                observed_axes = cast(list[int] | tuple[int, ...], observed if isinstance(observed, (list, tuple)) else [observed])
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
                # Metadata resolves inferred -1 extents. Compare the actual
                # resulting shape against the template's evaluated expressions.
                output_shape = tensor_shape(actual)
                if output_shape is None:
                    return False
                pairs[index] = (expected, list(output_shape))
        if record["target"] == "aten.slice.Tensor":
            # Open ends, explicit ends, and negative bounds can select the same
            # interval. Normalize both against the model's actual axis length.
            try:
                bounds = [cast(int | None, self._evaluate(value, bindings)) for value in record["args"][2:]]
                extent = cast(tuple[int, ...], shape)[cast(int, actual.args[1])]
                left = slice(*bounds).indices(extent)
                right = slice(*actual.args[2:]).indices(extent)
            except (KeyError, ValueError, IndexError, ZeroDivisionError):
                return False
            if left != right:
                return False
            for index in range(2, len(record["args"])):
                pairs[index] = (None, None)
        return True
