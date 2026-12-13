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
    def test_constant_buffer_scale_preserves_the_exported_input_signature(self):
        class BufferedScale(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.register_buffer("divisor", torch.tensor(8.0))

            def forward(self, q, k, v, mask):
                scores = (q @ k.transpose(2, 3)) / self.divisor
                return torch.softmax(scores + mask, -1, dtype=torch.float32) @ v

        generator = torch.Generator().manual_seed(67)
        args = (
            torch.randn(1, 2, 3, 64, generator=generator),
            torch.randn(1, 2, 5, 64, generator=generator),
            torch.randn(1, 2, 5, 64, generator=generator), torch.zeros(1, 1, 3, 5),
        )
        model = BufferedScale()
        executor = MlxForward(torch.export.export(model, args))
        self.assertEqual(executor.fused_attention_count, 1)
        (actual,) = executor(*(mx.array(value.numpy()) for value in args))
        np.testing.assert_allclose(np.asarray(actual), model(*args).numpy(), atol=1e-5, rtol=1e-4)

    def test_constant_score_scaling_variants_and_unsafe_boundaries(self):
        class ScaledAttention(torch.nn.Module):
            def __init__(self, variant):
                super().__init__()
                self.variant = variant

            def forward(self, q, k, v, mask, divisor):
                scores = q @ k.transpose(-1, -2)
                if self.variant == "tensor_division":
                    scores = scores / torch.full([], 8.0)
                elif self.variant == "division_chain":
                    scores = scores / torch.full([], 8.0) / 2.0
                elif self.variant == "commuted_multiply":
                    scores = 0.125 * scores
                elif self.variant == "runtime_division":
                    scores = scores / divisor
                elif self.variant == "soft_cap":
                    scores = (scores / 8.0).tanh() * 8.0
                return torch.softmax(scores + mask, dim=-1) @ v

        generator = torch.Generator().manual_seed(53)
        q = torch.randn(1, 2, 3, 64, generator=generator)
        k = torch.randn(1, 2, 5, 64, generator=generator)
        v = torch.randn(k.shape, generator=generator)
        mask = torch.zeros(1, 1, 3, 5)
        mask[..., -1] = -torch.inf
        for variant, count in (("tensor_division", 1), ("division_chain", 1),
                               ("commuted_multiply", 1), ("runtime_division", 0), ("soft_cap", 0)):
            with self.subTest(variant=variant):
                model = ScaledAttention(variant)
                executor = MlxForward(torch.export.export(model, (q, k, v, mask, torch.tensor(8.0))))
                self.assertEqual(executor.fused_attention_count, count)
                # Change runtime values after capture to catch accidental constant folding.
                for divisor in (8.0, 4.0):
                    inputs = (q, k, v, mask, torch.tensor(divisor))
                    (actual,) = executor(*(mx.array(value.numpy()) for value in inputs))
                    np.testing.assert_allclose(
                        np.asarray(actual), model(*inputs).numpy(), atol=1e-5, rtol=1e-4,
                    )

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


class DirectAttentionTests(unittest.TestCase):
    def test_sdpa_matches_pytorch_across_masks_and_head_layouts(self):
        class DirectAttention(torch.nn.Module):
            def __init__(self, causal, grouped):
                super().__init__()
                self.causal = causal
                self.grouped = grouped

            def forward(self, q, k, v, mask=None):
                return torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, mask, is_causal=self.causal, scale=0.2, enable_gqa=self.grouped,
                )

        generator = torch.Generator().manual_seed(43)
        bool_mask = torch.ones((3, 5), dtype=torch.bool)
        bool_mask[1] = False
        additive = torch.zeros(3, 5).masked_fill(~bool_mask, -torch.inf)
        cases = [
            ((1, 4, 3, 64), (1, 4, 3, 64), 64, None, True, False),
            ((1, 4, 3, 64), (1, 2, 5, 64), 64, None, True, True),
            ((1, 4, 3, 64), (1, 4, 5, 64), 64, bool_mask, False, False),
            ((1, 4, 3, 64), (1, 4, 5, 64), 64, additive, False, False),
            ((4, 3, 64), (4, 5, 64), 16, additive, False, False),
        ]
        for q_shape, k_shape, v_width, mask, causal, grouped in cases:
            with self.subTest(q=q_shape, k=k_shape, v_width=v_width, causal=causal, grouped=grouped):
                q = torch.randn(q_shape, generator=generator)
                k = torch.randn(k_shape, generator=generator)
                v = torch.randn((*k_shape[:-1], v_width), generator=generator)
                args = (q, k, v) if mask is None else (q, k, v, mask)
                model = DirectAttention(causal, grouped)
                executor = MlxForward(torch.export.export(model, args, strict=True))
                (actual,) = executor(*(mx.array(value.numpy()) for value in args))
                np.testing.assert_allclose(np.asarray(actual), model(*args).numpy(), atol=1e-5, rtol=1e-4)
