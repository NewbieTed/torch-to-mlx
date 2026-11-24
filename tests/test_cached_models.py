"""Check repeated cached decoding against independent Hugging Face calls."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mlx.core as mx
import numpy as np
import torch
from transformers import AutoModelForCausalLM, DynamicCache, Gemma2Config, GPT2Config

from torch_to_mlx.conversion.artifacts import build_artifact
from torch_to_mlx.conversion.decoder import CachedDecoder
from torch_to_mlx.runtime.decoder import load_decoder


def tiny_models():
    configs = (
        GPT2Config(vocab_size=256, n_positions=32, n_embd=64, n_layer=2, n_head=4, n_inner=128),
        Gemma2Config(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=32, sliding_window=4,
        ),
    )
    for config in configs:
        torch.manual_seed(29)
        yield AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval()


class CachedModelTests(unittest.TestCase):
    def assert_close(self, actual, expected):
        np.testing.assert_allclose(np.asarray(actual), expected.detach().numpy(), atol=2e-5, rtol=2e-4)

    def check_generation(self, model, decoder, prompt):
        tokens = list(prompt)
        reference_cache = DynamicCache(config=model.config)
        reference = model(input_ids=torch.tensor([tokens]), past_key_values=reference_cache, use_cache=True)
        logits = decoder.prefill(tokens)
        for position in range(len(tokens), decoder.capacity):
            self.assert_close(logits, reference.logits[0, -1])
            # Full recomputation independently checks both cache implementations and window boundaries.
            full = model(input_ids=torch.tensor([tokens]), use_cache=False).logits[0, -1]
            self.assert_close(logits, full)
            for layer_idx, layer in enumerate(reference_cache.layers):
                for offset, expected in enumerate((layer.keys, layer.values)):
                    actual = decoder.cache[2 * layer_idx + offset]
                    self.assertEqual(actual.shape[2], decoder.capacity)
                    start = len(tokens) - expected.shape[2]
                    self.assert_close(actual[:, :, start:len(tokens)], expected)
                    # Slots beyond the populated prefix must retain their initial zero values.
                    np.testing.assert_array_equal(np.asarray(actual[:, :, len(tokens):]), 0)
            token = mx.argmax(logits).item()
            self.assertEqual(token, reference.logits[0, -1].argmax().item())
            self.assertEqual(token, full.argmax().item())
            tokens.append(token)
            logits = decoder.step(token, position)
            reference = model(
                input_ids=torch.tensor([[token]]), past_key_values=reference_cache, use_cache=True,
            )
        self.assert_close(logits, reference.logits[0, -1])

    def test_cached_logits_and_kv_state_across_window_boundaries(self):
        with torch.no_grad(), mx.stream(mx.gpu):
            for model in tiny_models():
                with self.subTest(model=model.config.model_type):
                    decoder = CachedDecoder(model, capacity=12)
                    self.check_generation(model, decoder, [17, 42, 7, 239, 4])
                    expected_sites = 2 if model.config.model_type == "gpt2" else 0
                    self.assertEqual(decoder.decode_graph.fused_attention_count, expected_sites)
                    expected_softcaps = 2 if model.config.model_type == "gemma2" else 0
                    self.assertEqual(
                        decoder.decode_graph.transformer_fusion_counts["softcap_mask"], expected_softcaps,
                    )

    def test_shared_archive_reloads_and_generates_with_new_prompt_values(self):
        with TemporaryDirectory() as root, torch.no_grad(), mx.stream(mx.gpu):
            for model in tiny_models():
                for implicit_causal in (False, True):
                    with self.subTest(model=model.config.model_type, implicit_causal=implicit_causal):
                        path = Path(root) / f"{model.config.model_type}-{implicit_causal}"
                        build_artifact(
                            model, path, prompt_length=1, capacity=7,
                            model_id=f"tiny-{model.config.model_type}",
                            implicit_causal_prefill=implicit_causal,
                        )
                        decoder, metadata = load_decoder(path)
                        self.assertIs(decoder.prefill_graph, decoder.decode_graph)
                        self.assertEqual(len(list(path.glob("*.mlxfn"))), 1)
                        self.assertEqual(metadata["implicit_causal_prefill"], implicit_causal)
                        expected_sites = 2 if model.config.model_type == "gpt2" else 0
                        self.assertEqual(metadata["prefill_fused_attention_sites"], expected_sites)
                        self.assertEqual(metadata["decode_fused_attention_sites"], expected_sites)
                        expected_softcaps = 2 if model.config.model_type == "gemma2" else 0
                        for stage in ("prefill", "decode"):
                            self.assertEqual(
                                metadata[f"{stage}_transformer_fusions"]["softcap_mask"], expected_softcaps,
                            )
                        softcap_sites = 2 if model.config.model_type == "gemma2" else 0
                        self.assertEqual(metadata["prefill_transformer_fusions"]["softcap_mask"], softcap_sites)
                        self.assertEqual(metadata["decode_transformer_fusions"]["softcap_mask"], softcap_sites)
                        self.check_generation(model, decoder, [42])
