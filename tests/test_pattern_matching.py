"""Check structural matching, backtracking, and shape-aware argument comparisons on CPU."""

from tempfile import TemporaryDirectory
import unittest

import torch

from torch_to_mlx.graph.canonicalize import canonicalize
from torch_to_mlx.graph.capture import capture
from torch_to_mlx.graph.patterns import build_patterns
from torch_to_mlx.graph.patterns.definitions import definitions
from torch_to_mlx.graph.patterns.matching import Pattern
from torch_to_mlx.graph.patterns.storage import encode_graph


class FunctionModule(torch.nn.Module):
    """Present a small test calculation to torch.export."""

    def __init__(self, function):
        """Store a calculation.

        Inputs:
            self: Export wrapper being initialized.
            function: PyTorch calculation to trace.
        Output:
            None: Stores the function after module initialization.
        """
        super().__init__()
        self.function = function

    def forward(self, *args):
        """Call the test calculation.

        Inputs:
            self: Wrapper containing the test function.
            args: Positional PyTorch tensors supplied for capture.
        Output:
            torch.Tensor: Calculation result used to construct the graph.
        """
        return self.function(*args)


def graph_for(function, examples):
    """Capture and normalize a CPU calculation.

    Inputs:
        function: PyTorch calculation returning a tensor.
        examples: Positional example tensors defining the input shapes.
    Output:
        Graph: Canonical FX graph whose output anchors the comparison.
    """
    return canonicalize(capture(FunctionModule(function), examples).graph)


def pattern_for(function, names, examples):
    """Prepare a template directly, without writing a pattern cache.

    Inputs:
        function: PyTorch calculation defining the template.
        names: Readable pattern parameter names in positional order.
        examples: Positional PyTorch tensors used to capture the template.
    Output:
        Pattern: Ready matcher containing serialized graph records.
    """
    return Pattern(encode_graph(graph_for(function, examples), iter(names)))


def output_node(graph):
    """Read a captured calculation's sole output anchor.

    Inputs:
        graph: FX graph ending in one returned tensor reference.
    Output:
        Node: Operation producing the returned tensor.
    """
    return next(node for node in graph.nodes if node.op == "output").args[0][0]


class PatternMatchingTests(unittest.TestCase):
    def test_backtracks_operand_order_to_satisfy_shared_input(self):
        template = pattern_for(lambda x, y: (x * y) + x, ("x", "y"), (torch.ones(3), torch.ones(3)))
        graph = graph_for(lambda a, b: (a * b) + b, (torch.ones(3), torch.ones(3)))
        a, b = [node for node in graph.nodes if node.op == "placeholder"]
        bindings, matched = template.match(output_node(graph))
        self.assertIs(bindings["x"], b)
        self.assertIs(bindings["y"], a)
        self.assertEqual([str(node.target) for node in matched], ["aten.add.Tensor", "aten.mul.Tensor"])

    def test_rejects_conflicting_shared_input(self):
        template = pattern_for(lambda x, y: (x * y) + x, ("x", "y"), (torch.ones(3), torch.ones(3)))
        graph = graph_for(lambda a, b, c: (a * b) + c, (torch.ones(3), torch.ones(3), torch.ones(3)))
        self.assertIsNone(template.match(output_node(graph)))

    def test_prebound_input_constrains_search_without_mutating_mapping(self):
        template = pattern_for(lambda x, y: x * y, ("x", "y"), (torch.ones(3), torch.ones(3)))
        graph = graph_for(lambda a, b: a * b, (torch.ones(3), torch.ones(3)))
        a, b = [node for node in graph.nodes if node.op == "placeholder"]
        prebound = {"x": b}
        bindings, _ = template.match(output_node(graph), inputs=prebound)
        self.assertIs(bindings["x"], b)
        self.assertIs(bindings["y"], a)
        self.assertEqual(prebound, {"x": b})

    def test_matches_nested_tensor_lists_and_rejects_different_length(self):
        template = pattern_for(lambda x, y: torch.cat([x, y]), ("x", "y"), (torch.ones(2), torch.ones(2)))
        graph = graph_for(lambda a, b: torch.cat([a, b]), (torch.ones(3), torch.ones(3)))
        a, b = [node for node in graph.nodes if node.op == "placeholder"]
        bindings, _ = template.match(output_node(graph))
        self.assertIs(bindings["x"], a)
        self.assertIs(bindings["y"], b)
        different = graph_for(lambda a, b, c: torch.cat([a, b, c]), (torch.ones(3), torch.ones(3), torch.ones(3)))
        self.assertIsNone(template.match(output_node(different)))

    def test_normalizes_last_axis_across_dimension_counts(self):
        template = pattern_for(lambda x: x.mean(-1, keepdim=True), ("x",), (torch.ones(2, 3),))
        graph = graph_for(lambda a: a.mean(2, keepdim=True), (torch.ones(2, 4, 6),))
        self.assertIsNotNone(template.match(output_node(graph)))
        different = graph_for(lambda a: a.mean(1, keepdim=True), (torch.ones(2, 4, 6),))
        self.assertIsNone(template.match(output_node(different)))

    def test_keyword_options_and_literals_are_compared(self):
        template = pattern_for(lambda x, y: torch.add(x, y, alpha=2), ("x", "y"), (torch.ones(3), torch.ones(3)))
        graph = graph_for(lambda a, b: torch.add(a, b, alpha=2), (torch.ones(3), torch.ones(3)))
        self.assertIsNotNone(template.match(output_node(graph)))
        different = graph_for(lambda a, b: torch.add(a, b, alpha=3), (torch.ones(3), torch.ones(3)))
        self.assertIsNone(template.match(output_node(different)))
        wrong_operator = graph_for(lambda a, b: a / b, (torch.ones(3), torch.ones(3)))
        self.assertIsNone(template.match(output_node(wrong_operator)))

    def test_scaled_add_cannot_swap_operands(self):
        examples = (torch.ones(3), torch.ones(3))
        template = pattern_for(lambda x, y: torch.add(x, y, alpha=2), ("x", "y"), examples)
        graph = graph_for(lambda a, b: torch.add(a, b, alpha=2), examples)
        a, b = [node for node in graph.nodes if node.op == "placeholder"]
        self.assertIsNone(template.match(output_node(graph), inputs={"x": b, "y": a}))

    def test_transpose_compares_both_axes_and_rejects_missing_metadata(self):
        template = pattern_for(lambda x: x.transpose(0, 1), ("x",), (torch.ones(2, 3),))
        examples = (torch.ones(2, 3, 4),)
        anchor = output_node(graph_for(lambda x: x.transpose(2, 1), examples))
        self.assertIsNotNone(template.match(anchor))
        different = graph_for(lambda x: x.transpose(0, 1), examples)
        self.assertIsNone(template.match(output_node(different)))
        anchor.args[0].meta.clear()
        self.assertIsNone(template.match(anchor))

    def test_slice_uses_the_actual_extent(self):
        template = pattern_for(lambda x: x[:, -2:], ("x",), (torch.ones(2, 4),))
        examples = (torch.ones(2, 7),)
        equivalent = graph_for(lambda x: x[:, 5:7], examples)
        self.assertIsNotNone(template.match(output_node(equivalent)))
        different = graph_for(lambda x: x[:, 4:7], examples)
        self.assertIsNone(template.match(output_node(different)))

    def test_all_cached_patterns_match_concrete_exports(self):
        """Exercise the symbolic templates against fixed-shape model graphs."""
        with TemporaryDirectory() as root:
            build_patterns(root)
            patterns = build_patterns(root)
            for definition in definitions():
                with self.subTest(pattern=definition.name):
                    graph = graph_for(definition.function, definition.examples)
                    inputs = [node for node in graph.nodes if node.op == "placeholder"]
                    output = output_node(graph)
                    # Static KV repetition leaves no query dependency in the graph.
                    # The attention matcher supplies it from the parent computation.
                    known = {"query": inputs[1]} if definition.name == "repeat_kv" else {}
                    match = patterns[definition.name].match(output, inputs=known)
                    self.assertIsNotNone(match)
                    bindings, operations = match
                    self.assertIs(operations[0], output)
                    self.assertEqual(set(bindings.values()), set(inputs))
