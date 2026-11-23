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
            np.testing.assert_allclose(np.asarray(actual), model(*inputs).numpy(), atol=1e-6, rtol=1e-5)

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
