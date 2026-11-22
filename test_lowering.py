"""Regression checks for PyTorch slicing conventions on the MLX backend."""

import unittest

import mlx.core as mx
import numpy as np
import torch

from lowering import MlxForward, _slice, UnsupportedGraphError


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


class CacheUpdateTests(unittest.TestCase):
    class IndexCopy(torch.nn.Module):
        def forward(self, cache, index, update):
            return cache.index_copy(-2, index, update)

    def test_bounded_single_slot_updates_match_pytorch(self):
        cache = torch.arange(48, dtype=torch.float32).reshape(1, 2, 6, 4)
        update = torch.full((1, 2, 1, 4), -1.0)
        model = self.IndexCopy()
        program = torch.export.export(model, (cache, torch.tensor([0]), update))
        executor = MlxForward(program, index_input_bounds={1: (0, 6)})
        self.assertEqual(executor.slice_update_count, 1)
        for position in (0, 3, 5):
            with self.subTest(position=position):
                inputs = cache, torch.tensor([position]), update
                (actual,) = executor(*(mx.array(tensor.numpy()) for tensor in inputs))
                np.testing.assert_array_equal(np.asarray(actual), model(*inputs).numpy())
        self.assertEqual(MlxForward(program).slice_update_count, 0)
        self.assertEqual(MlxForward(program, index_input_bounds={1: (0, 7)}).slice_update_count, 0)

    def test_nonadjacent_writes_keep_scatter(self):
        inputs = torch.zeros(1, 2, 6, 4), torch.tensor([0, 5]), torch.ones(1, 2, 2, 4)
        model = self.IndexCopy()
        program = torch.export.export(model, inputs)
        executor = MlxForward(program, index_input_bounds={1: (0, 6)})
        self.assertEqual(executor.slice_update_count, 0)
        (actual,) = executor(*(mx.array(tensor.numpy()) for tensor in inputs))
        np.testing.assert_array_equal(np.asarray(actual), model(*inputs).numpy())


if __name__ == "__main__":
    unittest.main()
