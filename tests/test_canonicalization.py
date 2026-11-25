"""Check shared graph normalization and semantic RMSNorm matching."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mlx.core as mx
import numpy as np
import torch

from torch_to_mlx.graph.canonicalize import canonicalize
from torch_to_mlx.graph.executor import MlxForward


class RMSExpression(torch.nn.Module):
    def __init__(self, square="pow", commuted=False, axis=-1, epsilon_inside=False, different_input=False):
        super().__init__()
        self.square = square
        self.commuted = commuted
        self.axis = axis
        self.epsilon_inside = epsilon_inside
        self.different_input = different_input

    def forward(self, x, weight):
        source = x + 1 if self.different_input else x
        if self.square == "mul":
            squared = source * source
        elif self.square == "square":
            squared = torch.square(source)
        else:
            squared = source.pow(2)
        if self.epsilon_inside:
            mean = (squared + 1e-5).mean(self.axis, keepdim=True)
            reciprocal = mean.rsqrt()
        else:
            mean = squared.mean(self.axis, keepdim=True, dtype=torch.float32)
            reciprocal = (1e-5 + mean if self.commuted else mean + 1e-5).rsqrt()
        normalized = reciprocal * x if self.commuted else x * reciprocal
        return weight * normalized if self.commuted else normalized * weight


class CanonicalizationTests(unittest.TestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(91)
        self.args = (torch.randn(2, 3, 8, generator=generator), torch.randn(8, generator=generator))

    def assert_matches(self, actual, expected):
        np.testing.assert_allclose(np.asarray(actual), expected.numpy(), atol=1e-6, rtol=1e-5)

    def test_equivalent_rms_expressions_share_one_fusion_and_reload(self):
        for square in ("pow", "mul", "square"):
            for commuted in (False, True):
                with self.subTest(square=square, commuted=commuted), TemporaryDirectory() as root:
                    model = RMSExpression(square=square, commuted=commuted, axis=2 if commuted else -1)
                    program = torch.export.export(model, self.args)
                    original = str(program.graph)
                    graph = MlxForward(program)
                    self.assertEqual(str(program.graph), original)
                    self.assertEqual(graph.transformer_fusion_counts["rms_norm"], 1)
                    arrays = tuple(mx.array(value.numpy()) for value in self.args)
                    (actual,) = graph(*arrays)
                    self.assert_matches(actual, model(*self.args))
                    unfused = MlxForward(program, optimize_transformer=False)
                    (actual,) = unfused(*arrays)
                    self.assert_matches(actual, model(*self.args))
                    path = str(Path(root) / "normalization.mlxfn")
                    mx.export_function(path, graph, *arrays)
                    new_args = tuple(value * 0.75 for value in self.args)
                    (actual,) = mx.import_function(path)(*(mx.array(value.numpy()) for value in new_args))
                    self.assert_matches(actual, model(*new_args))

    def test_schema_keywords_and_defaults_are_canonicalized_idempotently(self):
        program = torch.export.export(RMSExpression(), self.args)
        for node in program.graph.nodes:
            if str(node.target) == "aten.mean.dim":
                node.args = (node.args[0],)
                node.kwargs = {"dim": [-1], "keepdim": True, "dtype": torch.float32}
            elif str(node.target) == "aten.add.Tensor":
                node.kwargs = {"alpha": 1}
        original = str(program.graph)
        normalized = canonicalize(program.graph)
        self.assertEqual(str(normalized), str(canonicalize(normalized)))
        self.assertEqual(str(program.graph), original)
        # The normalized graph still executes as an ordinary PyTorch graph.
        module = torch.fx.GraphModule(program.graph_module, normalized)
        (actual,) = module(*self.args)
        torch.testing.assert_close(actual, RMSExpression()(*self.args))
        self.assertEqual(MlxForward(program).transformer_fusion_counts["rms_norm"], 1)

    def test_different_axis_input_and_epsilon_placement_keep_original_math(self):
        for options in ({"axis": -2}, {"different_input": True}, {"epsilon_inside": True}):
            with self.subTest(options=options):
                model = RMSExpression(**options)
                graph = MlxForward(torch.export.export(model, self.args))
                self.assertEqual(graph.transformer_fusion_counts["rms_norm"], 0)
                (actual,) = graph(*(mx.array(value.numpy()) for value in self.args))
                self.assert_matches(actual, model(*self.args))

    def test_precision_changing_casts_and_integer_squares_are_preserved(self):
        class Precision(torch.nn.Module):
            def forward(self, x, integers):
                rounded = x.to(torch.float64).to(torch.float32)
                return rounded, integers * integers

        inputs = (self.args[0], torch.tensor([2**30], dtype=torch.int64))
        program = torch.export.export(Precision(), inputs)
        graph = canonicalize(program.graph)
        targets = [str(node.target) for node in graph.nodes]
        self.assertEqual(targets.count("aten.to.dtype"), 2)
        self.assertIn("aten.mul.Tensor", targets)
        self.assertNotIn("aten.pow.Tensor_Scalar", targets)
