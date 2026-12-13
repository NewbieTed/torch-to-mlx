"""Check soft-cap fusion, mask broadcasting, and preservation in saved graphs."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mlx.core as mx
import numpy as np
import torch

from torch_to_mlx.graph.executor import MlxForward


class SoftCap(torch.nn.Module):
    def __init__(self, divisor=5.0, multiplier=5.0):
        super().__init__()
        self.divisor = divisor
        self.multiplier = multiplier

    def forward(self, scores, mask):
        return (scores / self.divisor).tanh() * self.multiplier + mask


class SoftCapFusionTests(unittest.TestCase):
    def assert_matches(self, actual, expected):
        np.testing.assert_allclose(np.asarray(actual), expected.numpy(), atol=2e-6, rtol=2e-5)

    def test_broadcast_masks_and_reload_with_new_values(self):
        shape = (2, 3, 4, 5)
        scores = torch.linspace(-100, 100, np.prod(shape)).reshape(shape)
        model = SoftCap()
        for mask_shape in ((), (5,), (4, 5), (2, 1, 4, 5), shape):
            with self.subTest(mask_shape=mask_shape), TemporaryDirectory() as root:
                mask = torch.zeros(mask_shape)
                if mask_shape:
                    mask[..., -1] = -torch.inf
                    mask[..., 0] = -3.0
                program = torch.export.export(model, (scores, mask))
                graph = MlxForward(program)
                self.assertEqual(graph.transformer_fusion_counts["softcap_mask"], 1)
                arrays = (mx.array(scores.numpy()), mx.array(mask.numpy()))
                actual, = graph(*arrays)
                self.assert_matches(actual, model(scores, mask))
                path = str(Path(root) / "softcap.mlxfn")
                mx.export_function(path, graph, *arrays)
                loaded = mx.import_function(path)
                new_scores = -scores * 0.5
                new_mask = torch.full(mask_shape, -1.0)
                actual, = loaded(mx.array(new_scores.numpy()), mx.array(new_mask.numpy()))
                self.assert_matches(actual, model(new_scores, new_mask))

    def test_different_rescale_and_mask_inside_tanh_are_preserved(self):
        class MaskBeforeCap(torch.nn.Module):
            def forward(self, scores, mask):
                return ((scores + mask) / 5.0).tanh() * 5.0

        scores = torch.tensor([[-float("inf"), -10, 0, 10, float("inf")]])
        mask = torch.tensor([[0.0, -2.0, -float("inf"), -2.0, 0.0]])
        for model in (SoftCap(multiplier=3.0), MaskBeforeCap()):
            with self.subTest(model=type(model).__name__):
                graph = MlxForward(torch.export.export(model, (scores, mask)))
                self.assertEqual(graph.transformer_fusion_counts["softcap_mask"], 0)
                actual, = graph(mx.array(scores.numpy()), mx.array(mask.numpy()))
                self.assert_matches(actual, model(scores, mask))
