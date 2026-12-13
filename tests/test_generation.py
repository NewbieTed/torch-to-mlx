"""Generation checks using a deterministic tiny Qwen2 model and real Metal."""

import unittest
from unittest.mock import patch

import torch

from torch_to_mlx.models.qwen2 import TOKEN_IDS, load_model
from torch_to_mlx.conversion.generation import generate_greedy
from torch_to_mlx.graph.patterns import build_patterns


class GenerationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_patterns()  # Prepare pattern exports before counting model captures in these tests.
        cls.model = load_model(tiny_random=True, local_files_only=True)

    def reference(self, prompt, count):
        output = self.model.generate(
            torch.tensor([prompt], dtype=torch.long),
            attention_mask=torch.ones((1, len(prompt)), dtype=torch.long),
            max_new_tokens=count, do_sample=False, use_cache=False,
            eos_token_id=None, pad_token_id=0,
        )
        return output[0, len(prompt):].tolist()

    def test_matches_hugging_face_greedy_generation(self):
        for prompt in ([17], list(TOKEN_IDS)):
            with self.subTest(prompt_length=len(prompt)):
                result = generate_greedy(self.model, prompt, max_new_tokens=4, compare=True)
                self.assertEqual(result.token_ids, self.reference(prompt, 4))
                self.assertEqual(result.stop_reason, "length")
                self.assertLess(result.max_logit_error, 1e-3)

    def test_extra_right_padding_preserves_tokens(self):
        prompt = [17, 42, 7]
        with patch("torch.export.export", wraps=torch.export.export) as export:
            result = generate_greedy(
                self.model, prompt, max_new_tokens=3, context_length=12, compare=True,
                use_cache=False,
            )
            self.assertEqual(export.call_count, 1)
        self.assertEqual(result.token_ids, self.reference(prompt, 3))

    def test_cached_decode_reuses_single_token_graph(self):
        prompt = [17, 42, 7]
        with patch("torch.export.export", wraps=torch.export.export) as export:
            result = generate_greedy(
                self.model, prompt, max_new_tokens=5, context_length=12, compare=True,
            )
        self.assertEqual(result.token_ids, self.reference(prompt, 5))
        inputs = [call.args[1] for call in export.call_args_list]
        self.assertEqual([tuple(args[0].shape) for args in inputs], [(1, 3), (1, 1)])
        self.assertTrue(inputs[1][3:])
        self.assertTrue(all(tensor.shape[2] == 12 for tensor in inputs[1][3:]))

    def test_stops_after_eos_and_emits_callback(self):
        prompt = list(TOKEN_IDS)
        first = self.reference(prompt, 1)[0]
        emitted = []
        result = generate_greedy(
            self.model, prompt, max_new_tokens=4, eos_token_ids=[first, (first + 1) % 256],
            on_token=emitted.append,
        )
        self.assertEqual(result.token_ids, [first])
        self.assertEqual(emitted, [first])
        self.assertEqual(result.stop_reason, "eos")
        self.assertIsNone(result.max_logit_error)

    def test_zero_tokens_skips_export_and_gpu(self):
        with patch("torch_to_mlx.conversion.generation.check_metal_gpu") as probe, patch("torch.export.export") as export:
            result = generate_greedy(self.model, [17], max_new_tokens=0)
        self.assertEqual(result.token_ids, [])
        probe.assert_not_called()
        export.assert_not_called()

    def test_rejects_invalid_requests_before_export(self):
        cases = [
            ([], {}),
            ([-1], {}),
            ([256], {}),
            ([17], {"max_new_tokens": -1}),
            ([17], {"max_new_tokens": 3, "context_length": 3}),
            ([17], {"context_length": self.model.config.max_position_embeddings + 1}),
            ([17], {"eos_token_ids": [256]}),
        ]
        with patch("torch.export.export") as export:
            for prompt, options in cases:
                with self.subTest(prompt=prompt, options=options), self.assertRaises(ValueError):
                    generate_greedy(self.model, prompt, **options)
            export.assert_not_called()


if __name__ == "__main__":
    unittest.main()
