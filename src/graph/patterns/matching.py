"""Match prebuilt ATen graphs and evaluate their symbolic shape expressions.

Input boundaries capture model values. Internal nodes preserve operator identity,
literal arguments, shared dependencies, and evaluation order.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import cast

import torch
from torch.fx import Node

from ..metadata import tensor_shape
from ..types import (
    ArgumentPairs,
    PatternNodeBindings,
    FxValue,
    NodeReference,
    OperationRecord,
    PatternArgument,
    PatternGraph,
    PatternMatch,
)
from .storage import SHAPE_OPERATORS


def _same_value(left: FxValue, right: FxValue) -> bool:
    """Compare graph dependencies by identity and scalar constants by value.

    Inputs:
        left: First FX node reference, literal, or nested argument value.
        right: Second value to compare against left.
    Output:
        bool: True for the same node object or equal compatible values; False otherwise.
        Numeric case: int and float compare by value; other non-node types must match.
    """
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
        """Index a single-output template and separate tensor work from shape math.

        Inputs:
            self: Pattern instance whose template lookup tables are initialized.
            graph: Serialized template records in dependency order, ending in output.
        Output:
            None: Initializes nodes, operations, and the single output anchor on self.
        Errors:
            ValueError: Output is not last, does not contain one return, or refers to a non-call.
            IndexError/KeyError/TypeError: Malformed records or references can fail during lookup.
        """
        # Template node name -> serialized record dictionary, not an FX Node.
        # Resolve edges such as {"node": "mul"} through this lookup table.
        self.nodes = {node["name"]: node for node in graph}
        # Tensor-operation records in producer-before-consumer order. The optional
        # expression flag marks shape arithmetic, which is evaluated separately
        # and contributes no model operation nodes to the returned match.
        self.operations = [node for node in graph if node["op"] == "call_function" and not node.get("expression")]
        output = graph[-1]
        if output["op"] != "output":
            raise ValueError("patterns must end with an output record")
        # Export wraps returned values in the output node's argument list.
        # Serialized example: args=[[{"node": "mul"}]]; outputs is the inner list.
        outputs = output["args"][0]
        if not isinstance(outputs, list) or len(outputs) != 1:
            raise ValueError("patterns must return one tensor")
        # Single returned operator reference: the anchor from which matching
        # walks backward. cast only supplies a type hint; it does not convert
        # a scalar or validate the reference dictionary at runtime.
        self.output = cast(NodeReference, outputs[0])
        if self.nodes[self.output["node"]]["op"] != "call_function":
            raise ValueError("a pattern output must be an operator")

    def match(self, node: FxValue, *, inputs: Mapping[str, FxValue] | None = None) -> PatternMatch | None:
        """Return captured inputs and consumer-first matched nodes, or None.

        Inputs:
            self: Prepared pattern containing serialized records and an output anchor.
            node: Candidate model FX value to compare with the template's output anchor.
            inputs: Optional parameter-name -> FX value bindings fixed before matching;
                None or an empty mapping starts without prebound inputs. Unknown names are ignored.
        Output:
            PatternMatch: First successful match as (input bindings, matched operation nodes).
                Input bindings use function parameter names and hold FX references or literals.
                Matched nodes are consumers first, include the output anchor, and omit shape math.
            None: No complete structural match satisfies the template and prebound inputs.

        Optional inputs prebind known values when composing subpatterns. For
        example, KV expansion uses the query captured by the attention pattern
        to evaluate its head-count expression.
        """
        # Prebound template node name -> candidate model graph reference/literal.
        # The caller keys inputs by function parameter name, so translate via
        # each placeholder's input field. Unspecified inputs are discovered later;
        # no supplied inputs means an empty dictionary. These are not activations.
        initial = {
            record["name"]: inputs[record["input"]] for record in self.nodes.values()
            if record["op"] == "placeholder" and inputs is not None and record["input"] in inputs
        }
        # Each yielded bindings dictionary describes a successful structural
        # match, including placeholder inputs and internal tensor operations.
        # Return the first complete match; no yielded bindings means failure.
        for bindings in self._iter_matching_bindings(self.output, node, initial):
            # Expose only placeholder bindings, keyed by readable function
            # parameter names instead of template graph node names. A template
            # input may bind to an intermediate model node or a scalar literal.
            values = {
                record["input"]: bindings[name] for name, record in self.nodes.items()
                if record["op"] == "placeholder"
            }
            # Reverse dependency order lets graph cleanup remove consumers before
            # their inputs. Shape arithmetic has no model nodes to remove.
            matched = tuple(cast(Node, bindings[record["name"]]) for record in reversed(self.operations))
            return values, matched
        return None

    def _evaluate(self, value: PatternArgument, bindings: PatternNodeBindings) -> FxValue:
        """Resolve a literal, bound node, or whitelisted integer shape expression.

        Inputs:
            self: Prepared template used to resolve serialized node references.
            value: Serialized literal, node reference, or nested list to evaluate.
            bindings: Template node names mapped to model FX references or literals already found.
        Output:
            FxValue: Literal unchanged, bound model value, recursively resolved list, or
                calculated integer dimension. A bound tensor remains an FX reference;
                this method does not execute tensor operations or produce activations.
        Errors:
            KeyError: A required binding, template record, or shape operator is missing.
            ValueError: A dimension lookup lacks a known nonempty input shape.
            IndexError/ZeroDivisionError: A shape expression uses an invalid index or divisor.
        """
        if isinstance(value, list):
            return [self._evaluate(item, bindings) for item in value]
        if not isinstance(value, dict):
            return value
        name = value["node"]
        record = self.nodes[name]
        if record["op"] != "call_function" or not record.get("expression"):
            return bindings[name]
        # Resolve this shape expression's operands recursively. For example,
        # sym_size needs a bound tensor's graph reference and an axis, while
        # integer division needs dimensions already evaluated to integers.
        args = [self._evaluate(item, bindings) for item in record["args"]]
        if record["target"] == "aten.sym_size.int":
            shape = tensor_shape(args[0])
            if not shape:
                raise ValueError("shape expressions require a static nonempty tensor")
            source = self.nodes[cast(NodeReference, record["args"][0])["node"]]
            # Interpret axes from the end so equivalent dimensions survive a
            # different model rank, just as last-axis reduction matching does.
            return shape[cast(int, args[1]) % source["rank"] - source["rank"]]
        return SHAPE_OPERATORS[record["target"]](*cast(list[int], args))

    def _iter_matching_bindings(self, expected: PatternArgument, actual: FxValue, bindings: PatternNodeBindings) -> Iterator[PatternNodeBindings]:
        """Yield consistent bindings while recursively matching one argument.

        Inputs:
            self: Prepared template used to interpret expected node references.
            expected: Serialized template argument: a literal, node reference, or nested list.
            actual: Candidate model FX reference, literal, or container at the same argument position.
            bindings: Existing template-node bindings constraining this matching branch.
        Output:
            Iterator[PatternNodeBindings]: Yields bindings for each successful alternative;
                additions use new dictionaries, while unchanged matches may yield bindings itself.
            Empty iterator: Argument mismatch, conflicting binding, or an unevaluable shape expression.
                This generator does not return None as a failure result.

        Generators retain alternatives until all downstream requirements pass.
        Each candidate uses a new mapping, preserving earlier bindings on failure.
        """
        if isinstance(expected, dict):
            # expected is a serialized edge; actual is the corresponding model
            # FX argument. Resolve the edge to learn whether to bind an input,
            # inspect an operator, or evaluate a shape expression.
            name = expected["node"]
            record = self.nodes[name]
            if record["op"] == "call_function" and record.get("expression"):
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
                # Copy existing bindings and add this input. Independent copies
                # let another operand-order choice be tried if this branch fails.
                yield {**bindings, name: actual}
                return
            if record["op"] != "call_function":
                return
            if not isinstance(actual, Node) or actual.op != "call_function" or str(actual.target) != record["target"]:
                return
            if actual.kwargs.keys() != record["kwargs"].keys() or len(actual.args) != len(record["args"]):
                return
            # Candidate positional argument orders. Try the original order and,
            # for supported commutative calls, the reversed order as an alternative.
            choices = [cast(tuple[FxValue, ...], actual.args)]
            if record["target"] in {"aten.add.Tensor", "aten.mul.Tensor"} and not actual.kwargs:
                choices.append(cast(tuple[FxValue, ...], actual.args[::-1]))
            for arguments in choices:
                # Work list of (expected template argument, actual FX argument).
                # Positional arguments align by index; keyword arguments align by
                # name. _arguments binds the first input before checking shape math.
                pairs = list(zip(record["args"], arguments, strict=True))
                pairs.extend((record["kwargs"][key], cast(FxValue, actual.kwargs[key])) for key in actual.kwargs)
                # Bind this internal template operator to the candidate FX node
                # in a fresh dictionary before recursively checking its arguments.
                for result in self._arguments(record, actual, pairs, {**bindings, name: actual}):
                    yield result
            return
        if isinstance(expected, list):
            if isinstance(actual, (list, tuple)) and len(expected) == len(actual):
                yield from self._pairs(list(zip(expected, actual, strict=True)), bindings)
            return
        if _same_value(expected, actual):
            yield bindings

    def _pairs(self, pairs: ArgumentPairs, bindings: PatternNodeBindings) -> Iterator[PatternNodeBindings]:
        """Combine child matches while carrying their shared-input constraints.

        Inputs:
            self: Prepared pattern providing recursive argument matching.
            pairs: Remaining (serialized template argument, candidate FX argument) comparisons.
            bindings: Existing template-node bindings shared across all comparisons.
        Output:
            Iterator[PatternNodeBindings]: Yields bindings satisfying every argument pair.
            Empty-pairs case: Yields the supplied bindings once without adding entries.
            Failure case: Yields nothing if no consistent combination matches all pairs.
        """
        if not pairs:
            yield bindings
            return
        # Match one pair, then test the rest with each resulting set of bindings.
        # A branch that yields nothing rejects that choice, allowing backtracking.
        expected, actual = pairs[0]
        for result in self._iter_matching_bindings(expected, actual, bindings):
            yield from self._pairs(pairs[1:], result)

    def _arguments(
        self,
        record: OperationRecord,
        actual: Node,
        pairs: ArgumentPairs,
        bindings: PatternNodeBindings,
    ) -> Iterator[PatternNodeBindings]:
        """Bind the first input before comparing dependent axes, sizes, or slices.

        Inputs:
            self: Prepared pattern providing recursive and shape-aware argument checks.
            record: Serialized template operator whose arguments are being matched.
            actual: Candidate model FX operator node with matching target and argument structure.
            pairs: Nonempty expected/actual comparisons, positional first and keywords afterward.
            bindings: Existing bindings, including this template operator's candidate model node.
        Output:
            Iterator[PatternNodeBindings]: Yields bindings satisfying input, shape, and argument checks.
            Failure case: Yields nothing when any required comparison rejects the candidate.
        Side effects:
            pairs: Remains unchanged; accepted comparisons are marked in a local list copy.
        """
        for current in self._iter_matching_bindings(*pairs[0], bindings):
            # Local work-list copy: shape checks replace accepted comparisons
            # with (None, None), an always-matching pair. Keep other branches intact.
            remaining = list(pairs)
            remaining[0] = (None, None)  # This pair has already matched and bound its dependencies.
            if isinstance(actual.target, torch._ops.OpOverload):
                if not self._shape_arguments(record, actual, remaining, current):
                    continue
            yield from self._pairs(remaining, current)

    def _shape_arguments(
        self,
        record: OperationRecord,
        actual: Node,
        pairs: ArgumentPairs,
        bindings: PatternNodeBindings,
    ) -> bool:
        """Compare shape-sensitive arguments semantically and mark accepted pairs.

        Inputs:
            self: Prepared template containing source ranks and shape expressions.
            record: Serialized template operator with expected axes, sizes, or slice bounds.
            actual: Candidate FX node targeting an ATen overload; supplies model tensor metadata.
            pairs: Mutable expected/actual comparisons updated to skip accepted shape checks
                or compare a requested shape against the model's actual output shape.
            bindings: Known template-node bindings used to evaluate shape expressions.
        Output:
            bool: True if the applicable shape checks pass; ordinary arguments still need matching.
            False: Required metadata is missing, axes/bounds are invalid or unequal, or slice
                expressions cannot be evaluated. Operators needing no special checks return True.
        Side effects:
            pairs: Accepted comparisons become (None, None); reshape/expand comparisons
                receive concrete output dimensions. Partial edits may remain when False is returned.

        Replacing a checked pair with (None, None) lets the remaining generic
        argument traversal proceed without comparing its original syntax again.
        """
        # Obtain input rank from the template and input shape from the model.
        # Sequence-taking operators use the first tensor in their first argument.
        # Metadata describes dimensions without computing tensor contents.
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
        # ATen's schema names positional parameters (dim, size, etc.), letting
        # these checks identify shape arguments without hardcoding their indices.
        schema = cast(torch._ops.OpOverload, actual.target)._schema.arguments
        for index, argument in enumerate(schema[:len(record["args"])]):
            expected, observed = pairs[index]
            if argument.name in {"dim", "dim0", "dim1"} and rank is not None:
                if not shape:
                    return False
                # Inserting an axis permits one more position than indexing an axis.
                extra = int(record["target"] == "aten.unsqueeze.default")
                # Normalize scalar/list axis arguments to lists, then compare
                # axes relative to the end of each input's rank (last axis is -1).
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
                # Evaluate template start/end/step, then normalize both slices
                # to concrete (start, stop, step) triples for the same axis length.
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
