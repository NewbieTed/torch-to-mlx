"""Check that attention fusion follows graph semantics across head layouts."""

import unittest

import mlx.core as mx
import numpy as np
import torch

from torch_to_mlx.graph.executor import MlxForward


class Attention(torch.nn.Module):
    def __init__(self, softmax_axis):
        super().__init__()
        self.softmax_axis = softmax_axis

    def forward(self, q, k, v, mask):
        batch, heads, length, width = k.shape
        groups = q.shape[1] // heads
        if groups > 1:
            k = k.unsqueeze(2).expand(batch, heads, groups, length, width)
            v = v.unsqueeze(2).expand(batch, heads, groups, length, width)
            k = k.reshape(batch, heads * groups, length, width)
            v = v.reshape(batch, heads * groups, length, width)
        scores = (q @ k.transpose(-1, -2)) * 0.125
        return torch.softmax(scores + mask, self.softmax_axis) @ v


class AttentionFusionTests(unittest.TestCase):
    def compare(self, kv_heads, softmax_axis, expected_sites):
        generator = torch.Generator().manual_seed(17)
        q = torch.randn(1, 6, 3, 64, generator=generator)
        k = torch.randn(1, kv_heads, 5, 64, generator=generator)
        v = torch.randn(k.shape, generator=generator)
        mask = torch.zeros(1, 1, 3, 5)
        mask[..., 0, -2:] = -torch.inf
        mask[..., 1, :] = -torch.inf
        args = (q, k, v, mask)
        model = Attention(softmax_axis)
        program = torch.export.export(model, args, strict=True)
        executor = MlxForward(program)
        self.assertEqual(executor.fused_attention_count, expected_sites)
        (actual,) = executor(*(mx.array(tensor.numpy()) for tensor in args))
        np.testing.assert_allclose(
            np.asarray(actual), model(*args).numpy(), atol=1e-5, rtol=1e-4, equal_nan=True,
        )

    def test_fuses_grouped_and_standard_attention(self):
        for kv_heads in (1, 2, 6):
            with self.subTest(kv_heads=kv_heads):
                self.compare(kv_heads, -1, 1)

    def test_leaves_other_softmax_axes_unchanged(self):
        self.compare(6, -2, 0)

    def test_only_proven_causal_masks_use_implicit_attention(self):
        class BufferedAttention(torch.nn.Module):
            def __init__(self, mask):
                super().__init__()
                self.register_buffer("mask", mask, persistent=False)
                self.attend = Attention(-1)

            def forward(self, q, k, v):
                return self.attend(q, k, v, self.mask)

        generator = torch.Generator().manual_seed(17)
        args = tuple(torch.randn(1, 2, 5, 64, generator=generator) for _ in range(3))
        arrays = tuple(mx.array(tensor.numpy()) for tensor in args)
        causal = torch.full((1, 1, 5, 5), -torch.inf).triu(1)
        custom = causal.clone()
        custom[..., 4, 0] = -torch.inf
        for mask, count in ((causal, 1), (custom, 0)):
            with self.subTest(causal_sites=count):
                model = BufferedAttention(mask)
                executor = MlxForward(torch.export.export(model, args))
                self.assertEqual(executor.causal_attention_count, count)
                (actual,) = executor(*arrays)
                np.testing.assert_allclose(np.asarray(actual), model(*args).numpy(), atol=1e-5, rtol=1e-4)
        runtime = MlxForward(torch.export.export(Attention(-1), (*args, causal)))
        self.assertEqual(runtime.causal_attention_count, 0)
