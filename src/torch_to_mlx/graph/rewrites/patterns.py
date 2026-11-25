"""Shared FX pattern matching and graph replacement helpers."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Callable

import torch
from torch.fx import Node


@dataclass(frozen=True)
class Capture:
    """Bind a value once, with an optional semantic constraint."""

    name: str
    predicate: Callable | None = None


@dataclass(frozen=True)
class Call:
    """Describe an exact canonical operator with optional commutative operands."""

    target: str
    arguments: tuple
    commutative: bool = False

    def match(self, node):
        return _match_pattern(self, node, {})


def _match_pattern(pattern, value, bindings):
    if isinstance(pattern, Capture):
        if pattern.name in bindings:
            return (bindings, ()) if bindings[pattern.name] is value else None
        if pattern.predicate is not None and not pattern.predicate(value):
            return None
        return ({**bindings, pattern.name: value}, ())
    if not isinstance(pattern, Call):
        return (bindings, ()) if type(value) is type(pattern) and value == pattern else None
    if not op(value, pattern.target, len(pattern.arguments)):
        return None
    choices = (value.args, value.args[::-1]) if pattern.commutative else (value.args,)
    for arguments in choices:
        # Each operand order gets independent captures so failed attempts cannot leak bindings.
        current, matched = dict(bindings), (value,)
        for child, argument in zip(pattern.arguments, arguments, strict=True):
            result = _match_pattern(child, argument, current)
            if result is None:
                break
            current, nodes = result
            matched += nodes
        else:
            return current, matched
    return None


def op(node, target, *arities):
    """Match an exact ATen overload and its supported positional signature."""
    return (
        isinstance(node, Node) and node.op == "call_function"
        and str(node.target) == "aten." + target
        and len(node.args) in arities and not node.kwargs
    )


def tensor_shape(node):
    """Return the static float32 shape required by the fusion rules."""
    value = node.meta.get("val") if isinstance(node, Node) else None
    if isinstance(value, torch.Tensor) and value.dtype == torch.float32:
        shape = tuple(value.shape)
        if all(type(dim) is int and dim > 0 for dim in shape):
            return shape
    return None


def rewrite_graph(graph, rules):
    """Apply the first matching rule at each node on a copy of the capture.

    Matchers return replacement inputs and the matched nodes in consumer-first
    order. Only nodes with no remaining users are removed.
    """
    graph = deepcopy(graph)  # Keep the original PyTorch export executable for comparisons.
    counts = {replacement.__name__: 0 for _, replacement in rules}
    for node in tuple(graph.nodes):
        if not node.users:
            continue
        for matcher, implementation in rules:
            match = matcher(node)
            if match is not None:
                break
        else:
            continue
        inputs, matched = match
        with graph.inserting_before(node):
            replacement = graph.call_function(implementation, inputs)  # Insert the fused MLX callable.
            replacement.meta = node.meta.copy()
        node.replace_all_uses_with(replacement)  # Preserve every consumer of the final result.
        graph.erase_node(node)
        for original in dict.fromkeys(matched):
            for user in tuple(original.users):
                # Export can emit this redundant assertion before an identity cast.
                if (
                    str(user.target) == "aten._assert_tensor_metadata.default"
                    and user.args == (original,) and not user.users
                    and user.kwargs == {
                        "dtype": torch.float32, "device": torch.device("cpu"), "layout": torch.strided
                    }
                    and tensor_shape(original) is not None
                ):
                    graph.erase_node(user)
            if not original.users:
                graph.erase_node(original)
        counts[implementation.__name__] += 1
    graph.lint()
    return graph, counts
