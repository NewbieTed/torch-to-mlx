"""Shared FX pattern matching and graph replacement helpers."""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy

import torch
from torch.fx import Graph, Node

from ..metadata import tensor_dtype, tensor_shape
from ..types import FusionCounts, RewriteRule


def rewrite_graph(graph: Graph, rules: Sequence[RewriteRule]) -> tuple[Graph, FusionCounts]:
    """Apply the first matching rule at each node on a copy of the capture.  Selectors return
        replacement inputs and internal nodes in consumer-first order. The final candidate node
        is replaced here. Internal nodes with other consumers remain available to those parts of
        the original computation.

    Inputs:
        graph: Captured FX graph copied before applying any changes.
        rules: Ordered (selector, replacement callable) pairs; the first eligible rule wins at
            each node.

    Output:
        graph: Rewritten deep copy with each replaced anchor rewired to its replacement.
        counts: Substituted-site counts by replacement callable name, including zero counts.
        Shared-node case: Internal nodes with remaining users survive cleanup.
    """
    graph = deepcopy(graph)  # Keep the original PyTorch export executable for comparisons.
    counts = {replacement.__name__: 0 for _, replacement in rules}
    for node in tuple(graph.nodes):
        # Iterate over the original candidates so inserted replacements are not
        # reconsidered by this pass. Registry order breaks ties between rules.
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
                        "dtype": tensor_dtype(original), "device": torch.device("cpu"), "layout": torch.strided
                    }
                    and tensor_shape(original) is not None
                ):
                    graph.erase_node(user)
            if not original.users:
                graph.erase_node(original)
        counts[implementation.__name__] += 1
    graph.lint()  # Check graph ownership and dependency order after substitution.
    return graph, counts
