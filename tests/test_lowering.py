"""Regression checks for PyTorch slicing conventions on the MLX backend."""

import unittest

import mlx.core as mx
import numpy as np
import torch

from torch_to_mlx.graph.executor import MlxForward
from torch_to_mlx.graph.operators import UnsupportedGraphError, _slice


class SliceTests(unittest.TestCase):
    def test_matches_pytorch_bounds(self):
        source = torch.arange(24).reshape(2, 3, 4)
        actual_source = mx.array(source.numpy())
        cases = [
            (0, 0, 2**63 - 1, 1),
            (-1, -(2**63), 2**63 - 1, 1),
            (1, -2, -1, 1),
            (2, 1, 2**63 - 1, 2),
            (1, 9, 2**63 - 1, 1),
            (2, 0, 4, 7),
        ]
        for dim, start, end, step in cases:
            with self.subTest(dim=dim, start=start, end=end, step=step):
                expected = torch.ops.aten.slice.Tensor(source, dim, start, end, step)
                actual = _slice(actual_source, dim, start, end, step)
                np.testing.assert_array_equal(np.asarray(actual), expected.numpy())

    def test_empty_dimension(self):
        actual = _slice(mx.zeros((0, 3)), 0, 0, 2**63 - 1)
        self.assertEqual(actual.shape, (0, 3))

    def test_rejects_unsupported_step(self):
        for step in (0, -1, 2**63 - 1):
            with self.subTest(step=step), self.assertRaises(UnsupportedGraphError):
                _slice(mx.arange(4), step=step)


class SplitTests(unittest.TestCase):
    def test_tensor_splits_and_tuple_indexing_survive_export(self):
        class Split(torch.nn.Module):
            def forward(self, x):
                a = x.split(4, dim=-1)
                b = x.split([0, 2, 0, 8, 0], dim=-1)
                c = x.chunk(6, dim=-1)
                return a[-1], b[2], b[3], b[-1], c[-1]

        source = torch.arange(20, dtype=torch.float32).reshape(2, 10)
        model = Split()
        graph = MlxForward(torch.export.export(model, (source,)))
        for actual, expected in zip(graph(mx.array(source.numpy())), model(source), strict=True):
            np.testing.assert_array_equal(np.asarray(actual), expected.numpy())

    def test_chunk_and_split_preserve_empty_axes(self):
        class Split(torch.nn.Module):
            def forward(self, x):
                return (*x.chunk(3, dim=0), *x.split(0, dim=0))

        source = torch.empty((0, 2))
        model = Split()
        graph = MlxForward(torch.export.export(model, (source,)))
        actual = graph(mx.array(source.numpy()))
        self.assertEqual([value.shape for value in actual], [tuple(t.shape) for t in model(source)])


if __name__ == "__main__":
    unittest.main()
