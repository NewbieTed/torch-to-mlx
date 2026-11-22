"""Run fixed-shape prefill and decode functions using only MLX and NumPy."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np


def prefill_inputs(prompt):
    length = len(prompt)
    mask = np.zeros((1, 1, length, length), dtype=np.float32)
    rows, columns = np.triu_indices(length, 1)
    mask[..., rows, columns] = -np.inf
    return np.array([prompt], dtype=np.int64), np.arange(length, dtype=np.int64), mask


def decode_inputs(token, position, capacity):
    mask = np.full((1, 1, 1, capacity), -np.inf, dtype=np.float32)
    mask[..., :position + 1] = 0.0
    return np.array([[token]], dtype=np.int64), np.array([position], dtype=np.int64), mask


class MlxDecoder:
    """Manage the KV tensors around two MLX functions."""

    def __init__(self, capacity, prefill_graph=None, decode_graph=None, *, sync_decode=False):
        self.capacity = capacity
        self.prefill_graph = prefill_graph
        self.decode_graph = decode_graph
        self.sync_decode = sync_decode

    def prefill(self, prompt):
        inputs = prefill_inputs(prompt)
        logits, *cache = self.prefill_graph(*map(mx.array, inputs))
        self.cache = [
            mx.pad(tensor, [(0, 0), (0, 0), (0, self.capacity - len(prompt)), (0, 0)])
            for tensor in cache
        ]
        mx.eval(logits, *self.cache)
        return logits[0, 0]

    def step(self, token, position):
        if not 0 <= position < self.capacity:
            raise ValueError("decode position exceeds the cache capacity")
        inputs = decode_inputs(token, position, self.capacity)
        logits, *self.cache = self.decode_graph(*map(mx.array, inputs), *self.cache)
        if self.sync_decode:
            mx.eval(logits, *self.cache)
        return logits[0, 0]


def load_decoder(directory, *, sync_decode=False):
    directory = Path(directory)
    metadata = json.loads((directory / "manifest.json").read_text())
    decoder = MlxDecoder(
        metadata["capacity"],
        mx.import_function(str(directory / "prefill.mlxfn")),
        mx.import_function(str(directory / "decode.mlxfn")),
        sync_decode=sync_decode,
    )
    return decoder, metadata
