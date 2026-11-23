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
