"""Check the exported PyTorch graphs independently of MLX lowering."""

import os
import unittest

import torch

from model_fixtures import tiny_models
from torch_to_mlx.conversion.validation import ATOL, RTOL
from torch_to_mlx.graph.capture import capture
from torch_to_mlx.models import adapter_for
from torch_to_mlx.models.qwen2 import TOKEN_IDS, load_model


class CaptureTests(unittest.TestCase):
    @torch.no_grad()
    def check_cached_export(self, model, *, atol=2e-5, rtol=2e-4):
        """Replay one decode graph across Gemma's window boundary and the last slot."""
        adapter = adapter_for(model)
        tokens = torch.tensor([TOKEN_IDS])
        capacity = tokens.size(1)
        prompt_length = 3
        prompt = tokens[:, :prompt_length]
        prefill = adapter.cached_forward(causal_length=prompt_length)
        inputs = (prompt, torch.arange(prompt_length))
        exported = capture(prefill, inputs).module()
        logits, *cache = exported(*inputs)
        self.assertEqual(len(cache), 2 * adapter.num_layers)
        torch.testing.assert_close((logits, *cache), prefill(*inputs), atol=0, rtol=0)
        self.assert_logits(model, prompt, logits, atol, rtol)

        # The prompt returns tight caches. Decode always uses full-capacity buffers.
        padding = (0, 0, 0, capacity - prompt_length)
        cache = [torch.nn.functional.pad(tensor, padding) for tensor in cache]
        wrapper = adapter.cached_forward()
        decode = None
        for position in range(prompt_length, capacity):
            mask = torch.full((1, 1, 1, capacity), -torch.inf)
            mask[..., :position + 1] = 0
            inputs = (tokens[:, position:position + 1], torch.tensor([position]), mask, *cache)
            if decode is None:
                decode = capture(wrapper, inputs).module()
            logits, *updated = decode(*inputs)
            torch.testing.assert_close((logits, *updated), wrapper(*inputs), atol=0, rtol=0)
            self.assert_logits(model, tokens[:, :position + 1], logits, atol, rtol)
            for old, new in zip(cache, updated, strict=True):
                torch.testing.assert_close(new[:, :, :position], old[:, :, :position])
                torch.testing.assert_close(new[:, :, position + 1:], old[:, :, position + 1:])
            cache = updated

    def assert_logits(self, model, tokens, actual, atol, rtol):
        """Recompute the entire sequence without our adapter, masks or cache."""
        expected = model(input_ids=tokens, use_cache=False).logits[:, -1:]
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        self.assertEqual(actual.argmax().item(), expected.argmax().item())

    def test_qwen2(self):
        self.check_cached_export(load_model(tiny_random=True, local_files_only=True))

    def test_shared_adapter(self):
        for model in tiny_models():
            with self.subTest(architecture=model.config.model_type):
                self.check_cached_export(model)

    @unittest.skipUnless(os.getenv("TORCH_TO_MLX_TEST_CHECKPOINT") == "1", "requires cached Qwen weights")
    def test_official_qwen2(self):
        """Use the project's full-model tolerances for different reduction orders."""
        model = load_model(tiny_random=False, local_files_only=True)
        self.check_cached_export(model, atol=ATOL, rtol=RTOL)
