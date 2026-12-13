"""Parity checks for dense operators captured through torch.export."""

import unittest

import mlx.core as mx
import numpy as np
import torch

from torch_to_mlx.graph.executor import MlxForward


class DenseOperatorTests(unittest.TestCase):
    def assert_graph_matches(self, model, inputs):
        with torch.no_grad():
            program = torch.export.export(model, inputs, strict=True)
            executor = MlxForward(program)
            (actual,) = executor(*(mx.array(value.numpy()) for value in inputs))
            actual = np.asarray(actual)
            expected = model(*inputs).numpy()
            self.assertEqual(actual.dtype, expected.dtype)
            if expected.dtype.kind == "f":
                np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)
            else:
                np.testing.assert_array_equal(actual, expected)

    def test_full_preserves_inferred_and_explicit_dtypes(self):
        class Fill(torch.nn.Module):
            def __init__(self, fill, dtype):
                super().__init__()
                self.fill = fill
                self.dtype = dtype

            def forward(self):
                return torch.full((2, 3), self.fill, dtype=self.dtype)

        for fill, dtype in ((True, None), (2**45 + 1, None), (-float("inf"), None), (1, torch.float32)):
            with self.subTest(fill=fill, dtype=dtype):
                self.assert_graph_matches(Fill(fill, dtype), ())

    def test_division_broadcasts_and_promotes_integral_inputs(self):
        class Divide(torch.nn.Module):
            def forward(self, x, y):
                return (x / y) / 2

        x = torch.tensor([[-5], [0], [7]], dtype=torch.int64)
        y = torch.tensor([2, -3, 0], dtype=torch.int32)
        self.assert_graph_matches(Divide(), (x, y))
        self.assert_graph_matches(Divide(), (x.float(), y))

    def test_tanh_keeps_the_exported_soft_cap(self):
        class SoftCap(torch.nn.Module):
            def forward(self, x):
                return (x / 3.0).tanh() * 3.0

        x = torch.tensor([-100.0, -3.0, 0.0, 3.0, 100.0])
        self.assert_graph_matches(SoftCap(), (x,))

    def test_type_as_uses_the_reference_dtype(self):
        class CastLike(torch.nn.Module):
            def forward(self, x, other):
                return x.type_as(other)

        integers = torch.tensor([-3, 0, 7], dtype=torch.int64)
        fractions = torch.tensor([-3.5, 0.0, 7.5])
        self.assert_graph_matches(CastLike(), (integers, fractions))
        self.assert_graph_matches(CastLike(), (fractions, integers))

    def test_lift_fresh_copy_preserves_values(self):
        class Lift(torch.nn.Module):
            def forward(self, x):
                return torch.ops.aten.lift_fresh_copy.default(x) + x

        self.assert_graph_matches(Lift(), (torch.arange(5, dtype=torch.float32),))

    def test_exported_tensor_literal_keeps_its_detached_value(self):
        class AddLiteral(torch.nn.Module):
            def forward(self, x):
                return x + torch.tensor([1.25, -2.0, 3.5])

        self.assert_graph_matches(AddLiteral(), (torch.tensor([0.5, 2.0, -0.25]),))

    def test_layer_norm_supports_last_axis_and_multiple_axes(self):
        class Normalize(torch.nn.Module):
            def __init__(self, norm):
                super().__init__()
                self.norm = norm

            def forward(self, x):
                return self.norm(x)

        generator = torch.Generator().manual_seed(17)
        source = torch.randn(2, 3, 8, generator=generator)
        for shape, affine, bias in (((8,), True, True), ((3, 8), True, False), ((3, 8), False, False)):
            with self.subTest(shape=shape, affine=affine, bias=bias):
                norm = torch.nn.LayerNorm(shape, eps=1e-4, elementwise_affine=affine, bias=bias)
                if affine:
                    with torch.no_grad():
                        norm.weight.copy_(torch.randn(shape, generator=generator))
                        if bias:
                            norm.bias.copy_(torch.randn(shape, generator=generator))
                self.assert_graph_matches(Normalize(norm), (source,))

    def test_gelu_preserves_approximation(self):
        class Activate(torch.nn.Module):
            def __init__(self, approximation):
                super().__init__()
                self.approximation = approximation

            def forward(self, x):
                return torch.nn.functional.gelu(x, approximate=self.approximation)

        x = torch.linspace(-6, 6, 97)
        for approximation in ("none", "tanh"):
            with self.subTest(approximation=approximation):
                self.assert_graph_matches(Activate(approximation), (x,))

    def test_addmm_fuses_broadcast_bias_and_preserves_scaling(self):
        class Project(torch.nn.Module):
            def __init__(self, beta):
                super().__init__()
                self.beta = beta

            def forward(self, bias, x, weight):
                return torch.addmm(bias, x, weight, alpha=-0.75, beta=self.beta)

        generator = torch.Generator().manual_seed(34)
        x = torch.randn(3, 5, generator=generator)
        weight = torch.randn(5, 4, generator=generator)
        bias = torch.randn(4, generator=generator)
        self.assert_graph_matches(Project(0.5), (bias, x, weight))
        nonfinite_bias = torch.tensor([float("nan"), float("inf"), -float("inf"), 5.0])
        self.assert_graph_matches(Project(0), (nonfinite_bias, x, weight))
