"""Check shared graph normalization and semantic RMSNorm matching."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mlx.core as mx
import numpy as np
import torch

from torch_to_mlx.graph.canonicalize import canonicalize
from torch_to_mlx.graph.executor import MlxForward
from torch_to_mlx.graph.metadata import tensor_dtype, tensor_shape
from torch_to_mlx.graph.patterns import build_patterns
from torch_to_mlx.graph.patterns.attention import match_attention
from torch_to_mlx.graph.rewrites.attention import fuse_attention
from torch_to_mlx.graph.rewrites.transformer import fuse_transformer_ops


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
    def test_shape_and_dtype_metadata_are_independent(self):
        graph = torch.fx.Graph()
        node = graph.placeholder("x")
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.int64):
            with self.subTest(dtype=dtype):
                node.meta["val"] = torch.empty(2, 3, dtype=dtype)
                self.assertEqual(tensor_shape(node), (2, 3))
                self.assertEqual(tensor_dtype(node), dtype)
        node.meta["val"] = torch.empty(0, 3, dtype=torch.float16)
        self.assertIsNone(tensor_shape(node))
        self.assertEqual(tensor_dtype(node), torch.float16)

    def test_floating_square_variants_preserve_edge_values(self):
        class Squares(torch.nn.Module):
            def forward(self, x):
                return x * x, x.square(), x.pow(2)

        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                limits = torch.finfo(dtype)
                source = torch.tensor([
                    -float("inf"), -limits.max, -1, -0.0, 0.0, limits.tiny,
                    limits.tiny / 2, 1, limits.max, float("inf"), float("nan"),
                ], dtype=dtype)
                program = torch.export.export(Squares(), (source,))
                graph = canonicalize(program.graph)
                squares = [node for node in graph.nodes if node.op == "call_function"]
                self.assertTrue(all(str(node.target) == "aten.pow.Tensor_Scalar" for node in squares))
                actual = torch.fx.GraphModule(program.graph_module, graph)(source)
                torch.testing.assert_close(actual, Squares()(source), rtol=0, atol=0, equal_nan=True)

    def test_same_dtype_casts_and_reduction_options_are_removed_across_precisions(self):
        class SameDtype(torch.nn.Module):
            def forward(self, x):
                same = x.to(x.dtype)
                return same, same.mean(-1, keepdim=True, dtype=x.dtype), same.softmax(-1, dtype=x.dtype)

        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                args = (self.args[0].to(dtype),)
                program = torch.export.export(SameDtype(), args)
                graph = canonicalize(program.graph)
                self.assertFalse(any(str(node.target) == "aten.to.dtype" for node in graph.nodes))
                mean = next(node for node in graph.nodes if str(node.target) == "aten.mean.dim")
                self.assertEqual(mean.args[1], [2])
                self.assertNotIn("dtype", mean.kwargs)
                softmax = next(node for node in graph.nodes if str(node.target) == "aten.softmax.int")
                self.assertEqual(len(softmax.args), 2)
                actual = torch.fx.GraphModule(program.graph_module, graph)(*args)
                torch.testing.assert_close(actual, SameDtype()(*args))

    def test_explicit_precision_changes_survive_dtype_general_canonicalization(self):
        class Promote(torch.nn.Module):
            def forward(self, x):
                return x.to(torch.float32), x.mean(-1, dtype=torch.float32), x.softmax(-1, dtype=torch.float32)

        for dtype in (torch.float16, torch.bfloat16, torch.float64):
            with self.subTest(dtype=dtype):
                args = (self.args[0].to(dtype),)
                program = torch.export.export(Promote(), args)
                graph = canonicalize(program.graph)
                cast = next(node for node in graph.nodes if str(node.target) == "aten.to.dtype")
                self.assertEqual(cast.args[1], torch.float32)
                mean = next(node for node in graph.nodes if str(node.target) == "aten.mean.dim")
                self.assertEqual(mean.kwargs["dtype"], torch.float32)
                softmax = next(node for node in graph.nodes if str(node.target) == "aten.softmax.int")
                self.assertEqual(softmax.args[2], torch.float32)
                actual = torch.fx.GraphModule(program.graph_module, graph)(*args)
                torch.testing.assert_close(actual, Promote()(*args))

    def test_non_fp32_patterns_match_without_selecting_fp32_kernels(self):
        class Computations(torch.nn.Module):
            def forward(self, x, up, cosine, sine, key, value, mask):
                half = x.shape[-1] // 2
                rotary = x * cosine + torch.cat((-x[..., half:], x[..., :half]), -1) * sine
                scores = x @ key.transpose(-1, -2)
                return (
                    torch.nn.functional.silu(x) * up,
                    rotary,
                    (scores / 5.0).tanh() * 5.0 + mask,
                    torch.softmax(scores * 0.125 + mask, -1) @ value,
                )

        patterns = build_patterns()
        for dtype in (torch.float16, torch.bfloat16, torch.float64):
            with self.subTest(dtype=dtype):
                shapes = ((1, 2, 3, 8), (1, 2, 3, 8), (1, 1, 3, 8), (1, 1, 3, 8),
                          (1, 2, 5, 8), (1, 2, 5, 8), (1, 1, 3, 5))
                args = tuple(torch.ones(shape, dtype=dtype) for shape in shapes)
                program = torch.export.export(Computations(), args)
                graph = canonicalize(program.graph)
                outputs = list(graph.nodes)[-1].args[0]
                for name, node in zip(("swiglu", "rotary_half", "softcap_mask"), outputs[:3], strict=True):
                    self.assertIsNotNone(patterns[name].match(node))
                self.assertIsNotNone(match_attention(outputs[3], patterns, {}))
                graph, attention_sites = fuse_attention(graph, patterns)
                self.assertEqual(attention_sites, 0)
                graph, counts = fuse_transformer_ops(graph, patterns)
                self.assertTrue(all(count == 0 for count in counts.values()))
                actual = torch.fx.GraphModule(program.graph_module, graph)(*args)
                torch.testing.assert_close(actual, Computations()(*args))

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
