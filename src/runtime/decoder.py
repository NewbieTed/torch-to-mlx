"""Run fixed-shape prefill and decode functions using only MLX and NumPy."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np


def prefill_inputs(prompt, *, implicit_causal=False):
    """Pack a batch-one prompt and its positions for the saved prefill trace."""
    length = len(prompt)
    tokens = np.array([prompt], dtype=np.int64), np.arange(length, dtype=np.int64)
    if implicit_causal:
        return tokens  # The saved attention operation supplies causal masking.
    mask = np.zeros((1, 1, length, length), dtype=np.float32)
    rows, columns = np.triu_indices(length, 1)
    mask[..., rows, columns] = -np.inf
    return (*tokens, mask)


def decode_inputs(token, position, capacity, *, active_prefix=False):
    """Pack the single-token inputs expected by the chosen decode variant."""
    if active_prefix:
        attention_input = np.arange(position + 1, dtype=np.int64)  # Select a trace by visible prefix length.
    else:
        attention_input = np.full((1, 1, 1, capacity), -np.inf, dtype=np.float32)
        attention_input[..., :position + 1] = 0.0  # Unmask valid slots, including the token being written.
    return np.array([[token]], dtype=np.int64), np.array([position], dtype=np.int64), attention_input


class MlxDecoder:
    """Run a prompt once, then pass its KV state between single-token calls."""

    def __init__(
        self, capacity, prefill_graph=None, decode_graph=None, *, sync_decode=False,
        prefix_position_range=None, implicit_causal_prefill=False,
    ):
        self.capacity = capacity
        self.prefill_graph = prefill_graph
        self.decode_graph = decode_graph
        self.sync_decode = sync_decode
        self.prefix_position_range = prefix_position_range
        self.implicit_causal_prefill = implicit_causal_prefill

    def prefill(self, prompt):
        inputs = prefill_inputs(prompt, implicit_causal=self.implicit_causal_prefill)
        logits, *cache = self.prefill_graph(*map(mx.array, inputs))
        # The prompt produces a tight cache. Reserve room for future tokens on axis two.
        self.cache = [
            mx.pad(tensor, [(0, 0), (0, 0), (0, self.capacity - len(prompt)), (0, 0)])
            for tensor in cache
        ]
        mx.eval(logits, *self.cache)  # Materialize the initial buffers before handing them to decode.
        return logits[0, 0]

    def step(self, token, position):
        if not 0 <= position < self.capacity:
            raise ValueError("decode position exceeds the cache capacity")
        if self.prefix_position_range is not None:
            first, end = self.prefix_position_range
            if not first <= position < end:
                raise ValueError(f"saved prefix traces cover positions {first} through {end - 1}")
        inputs = decode_inputs(
            token, position, self.capacity, active_prefix=self.prefix_position_range is not None,
        )
        logits, *self.cache = self.decode_graph(*map(mx.array, inputs), *self.cache)  # Carry the new KV state forward.
        if self.sync_decode:
            mx.eval(logits, *self.cache)  # Optional extra wait for timing comparisons.
        # Normally the caller's token read evaluates the logits and their cache dependencies.
        return logits[0, 0]


def load_decoder(directory, *, sync_decode=False):
    """Load one shared archive or the legacy pair of graph files."""
    directory = Path(directory)
    metadata = json.loads((directory / "manifest.json").read_text())
    if "graph_archive" in metadata:
        prefill = decode = mx.import_function(  # Keep one imported weight table for both traces.
            str(directory / metadata["graph_archive"])
        )
    else:
        prefill = mx.import_function(str(directory / "prefill.mlxfn"))
        decode = mx.import_function(str(directory / "decode.mlxfn"))
    decoder = MlxDecoder(
        metadata["capacity"],
        prefill, decode,
        sync_decode=sync_decode,
        prefix_position_range=metadata.get("prefix_position_range"),
        implicit_causal_prefill=metadata.get("implicit_causal_prefill", False),
    )
    return decoder, metadata
