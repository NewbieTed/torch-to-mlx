"""Validate automatic fusions independently of the Qwen model and after reload."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mlx.core as mx
import numpy as np
import torch

from torch_to_mlx.graph.executor import MlxForward


class TransformerPatterns(torch.nn.Module):
    def __init__(self, axis=-1, rotation_sign=-1):
        super().__init__()
        self.axis = axis
        self.rotation_sign = rotation_sign

    def forward(self, x, weight, cosines, sines, gate, up):
        width = x.shape[-1]
        normalized = x * torch.rsqrt(x.pow(2).mean(self.axis, keepdim=True) + 1e-5)
        first, second = x[..., :width // 2], x[..., width // 2:]
        rotation = torch.cat((-second if self.rotation_sign == -1 else second, first), dim=-1)
        return weight * normalized, x * cosines + rotation * sines, torch.nn.functional.silu(gate) * up


def example():
    generator = torch.Generator().manual_seed(17)
    return tuple(
        torch.randn(shape, generator=generator)
        for shape in ((2, 3, 5, 8), (8,), (2, 1, 5, 8), (2, 1, 5, 8), (3, 5), (3, 5))
    )


class TransformerFusionTests(unittest.TestCase):
    def assert_matches(self, actual, expected):
        for a, b in zip(actual, expected, strict=True):
            np.testing.assert_allclose(np.asarray(a), b.numpy(), atol=1e-6, rtol=1e-5)

    def test_fuses_operator_patterns_and_preserves_them_on_disk(self):
        model = TransformerPatterns()
        args = example()
        program = torch.export.export(model, args)
        executor = MlxForward(program)
        self.assertEqual(executor.transformer_fusion_counts, {
            "rms_norm": 1, "rotary_half": 1, "swiglu": 1, "softcap_mask": 0,
        })
        arrays = tuple(mx.array(value.numpy()) for value in args)
        with TemporaryDirectory() as directory, mx.stream(mx.gpu):
            path = str(Path(directory) / "patterns.mlxfn")
            mx.export_function(path, executor, *arrays)
            # Trace with one input set, then verify that reload accepts different values.
            new_args = tuple(value * 0.75 for value in args)
            loaded = mx.import_function(path)
            self.assert_matches(loaded(*(mx.array(value.numpy()) for value in new_args)), model(*new_args))

    def test_leaves_different_normalization_axis_and_rotation_unchanged(self):
        model = TransformerPatterns(axis=-2, rotation_sign=1)
        args = example()
        executor = MlxForward(torch.export.export(model, args))
        self.assertEqual(executor.transformer_fusion_counts, {
            "rms_norm": 0, "rotary_half": 0, "swiglu": 1, "softcap_mask": 0,
        })
        self.assert_matches(executor(*(mx.array(value.numpy()) for value in args)), model(*args))

    def test_rotary_shape_expressions_follow_model_width_and_slice_bounds(self):
        class Rotation(torch.nn.Module):
            def forward(self, x, cosines, sines):
                width = x.shape[-1]
                # Explicit ends and steps must match the equivalent open-ended template slices.
                first = torch.ops.aten.slice.Tensor(x, -1, 0, width // 2, 1)
                second = torch.ops.aten.slice.Tensor(x, -1, width // 2, width, 1)
                rotated = torch.cat((-second, first), 3)
                return rotated * sines + cosines * x

        generator = torch.Generator().manual_seed(73)
        for width in (12, 64):
            with self.subTest(width=width):
                args = tuple(torch.randn(shape, generator=generator) for shape in (
                    (1, 5, 7, width), (1, 1, 7, width), (1, 1, 7, width),
                ))
                model = Rotation()
                graph = MlxForward(torch.export.export(model, args))
                self.assertEqual(graph.transformer_fusion_counts["rotary_half"], 1)
                self.assert_matches(graph(*(mx.array(value.numpy()) for value in args)), (model(*args),))
