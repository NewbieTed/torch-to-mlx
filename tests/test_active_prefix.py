"""Check the saved active-prefix decoder across several trace lengths."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import mlx.core as mx
import numpy as np

from torch_to_mlx.conversion.validation import ATOL, RTOL
from torch_to_mlx.models.qwen2 import TOKEN_IDS, load_model
from torch_to_mlx.conversion.decoder import CachedDecoder
from torch_to_mlx.runtime.decoder import load_decoder


class ActivePrefixTests(unittest.TestCase):
    def test_saved_prefix_traces_match_masked_decoding(self):
        prompt = list(TOKEN_IDS)
        with TemporaryDirectory() as temp, mx.stream(mx.gpu):
            artifact = Path(temp) / "prefix"
            subprocess.run(
                [
                    sys.executable, "-m", "torch_to_mlx", "export", str(artifact),
                    "--tiny-random", "--active-prefix", "--prompt-length", "8",
                    "--capacity", "24", "--prefix-decode-steps", "3",
                ],
                check=True, capture_output=True, text=True,
            )
            model = load_model(tiny_random=True, local_files_only=True)
            masked = CachedDecoder(model, 24, implicit_causal_prefill=False, optimize_bias=False)
            active, _ = load_decoder(artifact)
            expected, actual = masked.prefill(prompt), active.prefill(prompt)
            np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=ATOL, rtol=RTOL)
            for position in range(8, 11):
                token = mx.argmax(expected).item()
                self.assertEqual(mx.argmax(actual).item(), token)
                expected, actual = masked.step(token, position), active.step(token, position)
                np.testing.assert_allclose(np.asarray(actual), np.asarray(expected), atol=ATOL, rtol=RTOL)
            for expected_kv, actual_kv in zip(masked.cache, active.cache, strict=True):
                self.assertEqual(actual_kv.shape[2], 24)
                np.testing.assert_allclose(
                    np.asarray(actual_kv), np.asarray(expected_kv), atol=ATOL, rtol=RTOL,
                )
            with self.assertRaisesRegex(ValueError, "prefix traces cover"):
                active.step(0, 11)
