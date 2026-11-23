"""Parity checks for operators used to construct attention masks."""

import unittest

import mlx.core as mx
import numpy as np
import torch

from torch_to_mlx.graph.executor import MlxForward


class MaskOperatorTests(unittest.TestCase):
    def assert_graph_matches(self, model, *inputs):
        with torch.no_grad():
            program = torch.export.export(model, inputs, strict=True)
            executor = MlxForward(program)
            actual = executor(*(mx.array(value.numpy()) for value in inputs))
            for mlx_value, torch_value in zip(actual, model(*inputs), strict=True):
                array = np.asarray(mlx_value)
                expected = torch_value.numpy()
                self.assertEqual(array.dtype, expected.dtype)
                np.testing.assert_array_equal(array, expected)

    def test_subtraction_comparisons_and_boolean_masks(self):
        class Mask(torch.nn.Module):
            def forward(self, query, key, groups):
                window = torch.sub(query, 2)
                scaled = torch.sub(query, key, alpha=3)
                valid = ((key <= query) & (key > window)) & (groups == groups.transpose(0, 1))
                return scaled, valid, scaled != 0, query & key

        query = torch.tensor([[0], [3], [2**40]], dtype=torch.int64)
        key = torch.tensor([0, 2**30, 2], dtype=torch.int32)
        groups = torch.tensor([[0], [1], [1]])
        self.assert_graph_matches(Mask(), query, key, groups)

    def test_diff_and_cumsum_track_packed_sequence_boundaries(self):
        class Boundaries(torch.nn.Module):
            def forward(self, positions, first, last):
                gaps = torch.diff(positions, dim=-1, prepend=first)
                labels = torch.cumsum(gaps != 1, dim=-1)
                deltas = torch.diff(positions, n=2, dim=-1, prepend=first, append=last)
                return labels, deltas, torch.cumsum(positions, dim=0, dtype=torch.float32)

        positions = torch.tensor([[0, 1, 2, 0, 1], [0, 1, 0, 1, 2]], dtype=torch.int32)
        first = torch.full((2, 1), -1, dtype=torch.int32)
        last = torch.full((2, 1), 3, dtype=torch.int32)
        self.assert_graph_matches(Boundaries(), positions, first, last)

    def test_cumsum_accepts_scalar_input(self):
        class ScalarSum(torch.nn.Module):
            def forward(self, x):
                return (torch.cumsum(x, dim=-1),)

        self.assert_graph_matches(ScalarSum(), torch.tensor(True))

    def test_mask_allocation_inherits_dtype_and_accepts_overrides(self):
        class Allocate(torch.nn.Module):
            def forward(self, x):
                mask = torch.ops.aten.to.device(x, torch.device("cpu"), torch.bool)
                return x.new_ones((2, 3)), x.new_ones((), dtype=torch.bool), mask

        self.assert_graph_matches(Allocate(), torch.tensor([0, 3, -2], dtype=torch.int64))

    def test_advanced_indices_broadcast_and_keep_axis_order(self):
        class Gather(torch.nn.Module):
            def forward(self, x, rows, columns, scalar):
                index = torch.ops.aten.index.Tensor
                return (
                    index(x, [None, rows, columns]),
                    index(x, [rows, None, columns]),
                    index(x, [scalar, None, columns]),
                    index(x, [None, rows]),
                )

        x = torch.arange(4 * 5 * 6 * 7).reshape(4, 5, 6, 7)
        rows = torch.tensor([[-1], [1]], dtype=torch.int64)
        columns = torch.tensor([[0, 2, -2]], dtype=torch.int32)
        self.assert_graph_matches(Gather(), x, rows, columns, torch.tensor(-1))

    def test_where_broadcasts_and_preserves_the_promoted_dtype(self):
        class Select(torch.nn.Module):
            def forward(self, condition, values, flags):
                return (
                    torch.where(condition, values, torch.finfo(torch.float32).min),
                    torch.where(condition, -2, flags),
                    torch.where(condition, 2**40, -1),
                    torch.where(condition, values, flags),
                )

        condition = torch.tensor([[True], [False]])
        values = torch.tensor([0.5, 2.0, 4.25])
        flags = torch.tensor([True, True, False])
        self.assert_graph_matches(Select(), condition, values, flags)
