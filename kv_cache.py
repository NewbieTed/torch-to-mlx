"""Export Qwen2 prompt prefill and single-token decoding with explicit KV tensors."""

import mlx.core as mx
import numpy as np
import torch

from lowering import MlxForward


class ExportCache:
    """Adapt Qwen2's cache interface to tensor inputs and outputs for export."""

    def __init__(self, previous):
        self.previous = previous
        self.updated = []

    def update(self, keys, values, layer_idx, cache_kwargs):
        if self.previous:
            position = cache_kwargs["cache_position"]
            keys = self.previous[2 * layer_idx].index_copy(2, position, keys)
            values = self.previous[2 * layer_idx + 1].index_copy(2, position, values)
        self.updated.extend((keys, values))
        return keys, values


class CachedForward(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, position, mask, *previous):
        cache = ExportCache(previous)
        logits = self.model(
            input_ids=input_ids,
            position_ids=position.unsqueeze(0),
            cache_position=position,
            attention_mask={"full_attention": mask},
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        ).logits
        return logits, *cache.updated


class CachedDecoder:
    """Prefill at the prompt length and reuse a fixed-capacity decode graph."""

    def __init__(self, model, capacity):
        if model.config.model_type != "qwen2" or any(
            kind != "full_attention" for kind in model.config.layer_types
        ):
            raise ValueError("cached decoding requires Qwen2 with full attention")
        self.model = CachedForward(model)
        self.capacity = capacity
        self.decode = None

    def prefill(self, prompt):
        length = len(prompt)
        tokens = torch.tensor([prompt], dtype=torch.long)
        positions = torch.arange(length)
        mask = torch.full((1, 1, length, length), -torch.inf, dtype=torch.float32).triu(1)
        inputs = (tokens, positions, mask)
        program = torch.export.export(self.model, inputs, strict=True)
        logits, *cache = MlxForward(program)(*(mx.array(t.numpy()) for t in inputs))
        # Match the decode graph's fixed shapes. The decode mask hides unused slots.
        self.cache = [
            mx.pad(tensor, [(0, 0), (0, 0), (0, self.capacity - length), (0, 0)])
            for tensor in cache
        ]
        mx.eval(logits, *self.cache)
        return logits[0, 0]

    def step(self, token, position):
        tokens = np.array([[token]], dtype=np.int64)
        positions = np.array([position], dtype=np.int64)
        mask = np.full((1, 1, 1, self.capacity), -np.inf, dtype=np.float32)
        mask[..., :position + 1] = 0.0
        inputs = (tokens, positions, mask)
        if self.decode is None:
            examples = [torch.zeros(tensor.shape, dtype=torch.float32) for tensor in self.cache]
            program = torch.export.export(
                self.model, (*map(torch.from_numpy, inputs), *examples), strict=True
            )
            self.decode = MlxForward(program)
        logits, *self.cache = self.decode(*map(mx.array, inputs), *self.cache)
        mx.eval(logits, *self.cache)
        return logits[0, 0]
