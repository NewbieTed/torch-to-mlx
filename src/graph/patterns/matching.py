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
    PatternMatcher,
)
from .storage import SHAPE_OPERATORS


# Operator properties used by structural matching. This is the supported set of
# binary ATen overloads whose operands may be swapped, not an exhaustive list of
# mathematically commutative operations. Keyword options must still be checked:
# add(x, y, alpha=a) computes x + a*y and is not generally symmetric when a != 1.
# Commutativity permits swapping operands, not regrouping floating-point chains.
COMMUTATIVE_BINARY_TARGETS: frozenset[str] = frozenset({
    "aten.add.Tensor",
    "aten.mul.Tensor",
})


_AXIS_ARGUMENTS = {"dim", "dim0", "dim1"}
_OUTPUT_SHAPE_TARGETS = {"aten.expand.default", "aten.reshape.default"}


def _relative_axes(value: object, ndim: int) -> tuple[int, ...] | None:
    """Express valid axes from the right so the last dimension is always -1."""
    axes = value if isinstance(value, (tuple, list)) else (value,)
    result = []
    for axis in axes:
        if type(axis) is not int or not -ndim <= axis < ndim:
            return None
        result.append(axis if axis < 0 else axis - ndim)
    return tuple(result)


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


class Pattern(PatternMatcher):
    """A cached operator graph used as a structural template.

    JSON node references use the form {"node": template_name}. Placeholder nodes are
    capture boundaries. Shape-expression nodes are evaluated during matching,
    and tensor-operation nodes identify the model computation being replaced.

    match starts at the output anchor. _iter_matching_bindings dispatches one
    argument, _iter_operator_bindings tries operator operand orders, and
    _iter_argument_bindings carries consistent bindings across their inputs.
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
            template_node["name"]: inputs[template_node["input"]] for template_node in self.nodes.values()
            if template_node["op"] == "placeholder" and inputs is not None and template_node["input"] in inputs
        }
        # Each yielded bindings dictionary describes a successful structural
        # match, including placeholder inputs and internal tensor operations.
        # Return the first complete match; no yielded bindings means failure.
        for bindings in self._iter_matching_bindings(self.output, node, initial):
            # Expose only placeholder bindings, keyed by readable function
            # parameter names instead of template graph node names. A template
            # input may bind to an intermediate model node or a scalar literal.
            input_bindings = {
                template_node["input"]: bindings[template_name] for template_name, template_node in self.nodes.items()
                if template_node["op"] == "placeholder"
            }
            # Reverse dependency order lets graph cleanup remove consumers before
            # their inputs. Shape arithmetic has no model nodes to remove.
            matched = tuple(cast(Node, bindings[template_node["name"]]) for template_node in reversed(self.operations))
            return input_bindings, matched
        return None

    def _iter_matching_bindings(
        self,
        template_argument: PatternArgument,
        candidate_value: FxValue,
        bindings: PatternNodeBindings,
    ) -> Iterator[PatternNodeBindings]:
        """Dispatch one argument comparison and yield its consistent bindings.

        Inputs:
            self: Prepared template supplying node records and recursive matching.
            template_argument: Serialized node reference, nested argument list, or literal.
            candidate_value: Corresponding model FX reference, container, or literal.
            bindings: Existing template-node bindings constraining this search branch.
        Output:
            Iterator[PatternNodeBindings]: Bindings for each successful alternative; unchanged
                comparisons can yield the supplied dictionary, while new entries use copies.
            Empty iterator: Structure, constants, or shared bindings disagree, or a shape
                expression cannot be evaluated. Failure does not yield None.
        """
        if isinstance(template_argument, dict):
            template_name = template_argument["node"]
            template_node = self.nodes[template_name]
            if template_node["op"] == "call_function" and template_node.get("expression"):
                try:
                    evaluated = self._evaluate_shape_argument(template_argument, bindings)
                    if _same_value(evaluated, candidate_value):
                        yield bindings
                except (KeyError, ValueError, IndexError, ZeroDivisionError):
                    # Missing bindings or invalid shape math reject this candidate.
                    pass
                return
            if template_name in bindings:
                # Repeated references must identify the same model dependency.
                if _same_value(bindings[template_name], candidate_value):
                    yield bindings
                return
            if template_node["op"] == "placeholder":
                # Stop at the template input boundary; do not inspect its producer.
                yield {**bindings, template_name: candidate_value}
                return
            if template_node["op"] == "call_function":
                yield from self._iter_operator_bindings(template_node, candidate_value, bindings)
            return
        if isinstance(template_argument, list):
            if isinstance(candidate_value, (list, tuple)) and len(template_argument) == len(candidate_value):
                argument_pairs = list(zip(template_argument, candidate_value, strict=True))
                yield from self._iter_argument_bindings(argument_pairs, bindings)
            return
        if _same_value(template_argument, candidate_value):
            yield bindings

    def _iter_operator_bindings(
        self,
        template_node: OperationRecord,
        candidate_value: FxValue,
        bindings: PatternNodeBindings,
    ) -> Iterator[PatternNodeBindings]:
        """Check an operator and try its permitted operand orders.

        Inputs:
            self: Prepared template supplying operator records and argument matching.
            template_node: Serialized tensor-operation record to recognize.
            candidate_value: Model value that must be an FX function-call node to match.
            bindings: Existing bindings before this template operator is added.
        Output:
            Iterator[PatternNodeBindings]: Bindings including the operator and all its inputs,
                trying original operand order before any supported commuted alternative.
            Empty iterator: Candidate category, operator, argument structure, or inputs differ.
            Duplicate results: Equal operands can make both permitted orders yield the same bindings.
        """
        if (
            not isinstance(candidate_value, Node)
            or candidate_value.op != "call_function"
            or str(candidate_value.target) != template_node["target"]
        ):
            return
        if (
            candidate_value.kwargs.keys() != template_node["kwargs"].keys()
            or len(candidate_value.args) != len(template_node["args"])
        ):
            return
        candidate_argument_orders = [cast(tuple[FxValue, ...], candidate_value.args)]
        if template_node["target"] in COMMUTATIVE_BINARY_TARGETS and not candidate_value.kwargs:
            candidate_argument_orders.append(cast(tuple[FxValue, ...], candidate_value.args[::-1]))
        for candidate_arguments in candidate_argument_orders:
            # Positional arguments align by index; keyword arguments align by name.
            argument_pairs = list(zip(template_node["args"], candidate_arguments, strict=True))
            argument_pairs.extend(
                (template_node["kwargs"][key], cast(FxValue, candidate_value.kwargs[key]))
                for key in candidate_value.kwargs
            )
            # Each operand-order branch starts with its own tentative operator binding.
            candidate_bindings = {**bindings, template_node["name"]: candidate_value}
            yield from self._iter_argument_bindings(
                argument_pairs, candidate_bindings, operator=(template_node, candidate_value),
            )

    def _iter_argument_bindings(
        self,
        argument_pairs: ArgumentPairs,
        bindings: PatternNodeBindings,
        *,
        operator: tuple[OperationRecord, Node] | None = None,
    ) -> Iterator[PatternNodeBindings]:
        """Match argument pairs in order, normalizing operator shapes after the first input.

        Inputs:
            self: Prepared pattern providing recursive matching and shape comparisons.
            argument_pairs: Ordered (template argument, candidate FX argument) comparisons.
            bindings: Existing template-node bindings shared across the comparisons.
            operator: Optional (template operator record, candidate FX node) context for
                shape checks. None performs ordinary list/remaining-argument matching.
        Output:
            Iterator[PatternNodeBindings]: Bindings satisfying every argument comparison.
            Empty argument_pairs: Yields the supplied bindings once without adding entries.
            Failure case: Yields nothing for inconsistent bindings or rejected shape checks;
                another first-input alternative may still succeed through backtracking.
        Side effects:
            argument_pairs: Unchanged; shape normalization edits a branch-local copy.
        """
        if not argument_pairs:
            yield bindings
            return
        template_argument, candidate_value = argument_pairs[0]
        for candidate_bindings in self._iter_matching_bindings(
            template_argument, candidate_value, bindings,
        ):
            remaining_pairs = list(argument_pairs)
            if operator is not None:
                template_node, candidate_node = operator
                # The first input is bound before evaluating dependent dimensions.
                # Keep the original pair available for input shape inspection.
                if isinstance(candidate_node.target, torch._ops.OpOverload):
                    if not self._normalize_shape_pairs(
                        template_node, candidate_node, remaining_pairs, candidate_bindings,
                    ):
                        continue
            # Omitting operator context prevents repeated normalization of the tail.
            yield from self._iter_argument_bindings(remaining_pairs[1:], candidate_bindings)

    def _normalize_shape_pairs(
        self,
        template_node: OperationRecord,
        candidate_value: Node,
        argument_pairs: ArgumentPairs,
        bindings: PatternNodeBindings,
    ) -> bool:
        """Compare shape-sensitive arguments semantically and mark accepted comparisons.

        Inputs:
            self: Prepared template containing source dimension counts and shape expressions.
            template_node: Serialized template operator with template_argument axes, sizes, or slice bounds.
            candidate_value: Candidate FX node targeting an ATen overload; supplies model tensor metadata.
            argument_pairs: Mutable template/candidate comparisons updated to skip accepted shape checks
                or compare a requested shape against the model's actual output shape.
            bindings: Known template-node bindings used to evaluate shape expressions.
        Output:
            bool: True if the applicable shape checks pass; ordinary arguments still need matching.
            False: Required metadata is missing, axes/bounds are invalid or unequal, or slice
                expressions cannot be evaluated. Operators needing no special checks return True.
        Side effects:
            argument_pairs: Accepted comparisons become (None, None); reshape/expand comparisons
                receive concrete output dimensions. Partial edits may remain when False is returned.

        Replacing a checked pair with (None, None) lets the remaining generic
        argument traversal proceed without comparing its original syntax again.
        """
        # Obtain the input dimension count from the template and input shape from the model.
        # Sequence-taking operators use the first tensor in their first argument.
        # Metadata describes dimensions without computing tensor contents.
        source, input_node = argument_pairs[0]
        if isinstance(source, list):
            if not source or not isinstance(input_node, (tuple, list)) or not input_node:
                return False
            source = source[0]
            input_node = input_node[0]
        ndim = self.nodes[source["node"]].get("ndim") if isinstance(source, dict) else None
        shape = tensor_shape(input_node)
        if template_node["target"] == "aten.transpose.int":
            # Swapping axes a and b is the same operation as swapping b and a.
            if not shape or ndim is None:
                return False
            expected = _relative_axes(template_node["args"][1:], ndim)
            observed_axes = _relative_axes(candidate_value.args[1:], len(shape))
            if expected is None or observed_axes is None or set(expected) != set(observed_axes):
                return False
            argument_pairs[1:3] = [(None, None), (None, None)]
            return True
        # ATen's schema names positional parameters (dim, size, etc.), letting
        # these checks identify shape arguments without hardcoding their indices.
        schema = cast(torch._ops.OpOverload, candidate_value.target)._schema.arguments
        for index, argument in enumerate(schema[:len(template_node["args"])]):
            template_argument, observed = argument_pairs[index]
            if argument.name in _AXIS_ARGUMENTS and ndim is not None:
                if not shape:
                    return False
                # Inserting an axis permits one more position than indexing an axis.
                extra = int(template_node["target"] == "aten.unsqueeze.default")
                expected = _relative_axes(template_argument, ndim + extra)
                observed_axes = _relative_axes(observed, len(shape) + extra)
                if expected is None or expected != observed_axes:
                    return False
                argument_pairs[index] = (None, None)
            if argument.name in {"size", "shape"} and template_node["target"] in _OUTPUT_SHAPE_TARGETS:
                # Metadata resolves inferred -1 extents. Compare the actual
                # resulting shape against the template's evaluated expressions.
                output_shape = tensor_shape(candidate_value)
                if output_shape is None:
                    return False
                argument_pairs[index] = (template_argument, list(output_shape))
        if template_node["target"] == "aten.slice.Tensor":
            # Open ends, explicit ends, and negative bounds can select the same
            # interval. Normalize both against the model's actual axis length.
            try:
                # Evaluate template start/end/step, then normalize both slices
                # to concrete (start, stop, step) triples for the same axis length.
                bounds = [cast(int | None, self._evaluate_shape_argument(value, bindings)) for value in template_node["args"][2:]]
                extent = cast(tuple[int, ...], shape)[cast(int, candidate_value.args[1])]
                left = slice(*bounds).indices(extent)
                right = slice(*candidate_value.args[2:]).indices(extent)
            except (KeyError, ValueError, IndexError, ZeroDivisionError, TypeError):
                return False
            if left != right:
                return False
            for index in range(2, len(template_node["args"])):
                argument_pairs[index] = (None, None)
        return True

    def _evaluate_shape_argument(self, value: PatternArgument, bindings: PatternNodeBindings) -> FxValue:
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
            return [self._evaluate_shape_argument(item, bindings) for item in value]
        if not isinstance(value, dict):
            return value
        template_name = value["node"]
        template_node = self.nodes[template_name]
        if template_node["op"] != "call_function" or not template_node.get("expression"):
            return bindings[template_name]
        # Resolve this shape expression's operands recursively. For example,
        # sym_size needs a bound tensor's graph reference and an axis, while
        # integer division needs dimensions already evaluated to integers.
        args = [self._evaluate_shape_argument(item, bindings) for item in template_node["args"]]
        if template_node["target"] == "aten.sym_size.int":
            shape = tensor_shape(args[0])
            if not shape:
                raise ValueError("shape expressions require a static nonempty tensor")
            source = self.nodes[cast(NodeReference, template_node["args"][0])["node"]]
            # Interpret axes from the end so equivalent dimensions survive a
            # different number of model tensor dimensions, just as last-axis reduction matching does.
            return shape[cast(int, args[1]) % source["ndim"] - source["ndim"]]
        return SHAPE_OPERATORS[template_node["target"]](*cast(list[int], args))
