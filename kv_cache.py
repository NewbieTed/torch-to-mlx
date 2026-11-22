"""Export Qwen2 prompt prefill and single-token decoding with explicit KV tensors."""

import mlx.core as mx
import torch

from lowering import MlxForward
from mlx_decode import MlxDecoder, decode_inputs, prefill_inputs


class ExportCache:
    """Adapt Qwen2's cache interface to tensor inputs and outputs for export."""

    def __init__(self, previous, visible_positions=None):
        self.previous = previous
        self.visible_positions = visible_positions
        self.updated = []

    def update(self, keys, values, layer_idx, cache_kwargs):
        if self.previous:
            position = cache_kwargs["cache_position"]
            keys = self.previous[2 * layer_idx].index_copy(2, position, keys)
            values = self.previous[2 * layer_idx + 1].index_copy(2, position, values)
        self.updated.extend((keys, values))
        if self.visible_positions is not None:
            return (
                keys.index_select(2, self.visible_positions),
                values.index_select(2, self.visible_positions),
            )
        return keys, values


class CachedForward(torch.nn.Module):
    def __init__(self, model, *, active_prefix=False):
        super().__init__()
        self.model = model
        self.active_prefix = active_prefix

    def forward(self, input_ids, position, attention_input, *previous):
        mask = None if self.active_prefix else attention_input
        cache = ExportCache(previous, attention_input if self.active_prefix else None)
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


class CachedDecoder(MlxDecoder):
    """Prefill at the prompt length and reuse a fixed-capacity decode graph."""

    def __init__(self, model, capacity, *, optimize_attention=True, optimize_transformer=True):
        super().__init__(capacity)
        if model.config.model_type != "qwen2" or any(
            kind != "full_attention" for kind in model.config.layer_types
        ):
            raise ValueError("cached decoding requires Qwen2 with full attention")
        self.model = CachedForward(model)
        self.optimize_attention = optimize_attention
        self.optimize_transformer = optimize_transformer

    def export_prefill(self, inputs):
        return self._export(inputs)

    def export_decode(self, inputs, *, active_prefix=False):
        examples = [torch.zeros(tensor.shape, dtype=torch.float32) for tensor in self.cache]
        wrapper = CachedForward(self.model.model, active_prefix=True) if active_prefix else self.model
        return self._export(
            inputs, examples, wrapper=wrapper,
            prefix_index_input=2 if active_prefix else None,
        )

    def _export(self, inputs, cache=(), *, wrapper=None, prefix_index_input=None):
        with torch.no_grad():
            program = torch.export.export(
                self.model if wrapper is None else wrapper, (*map(torch.from_numpy, inputs), *cache),
                strict=True,
            )
        return MlxForward(
            program, optimize_attention=self.optimize_attention,
            optimize_transformer=self.optimize_transformer,
            prefix_index_input=prefix_index_input,
        )

    def prefill(self, prompt):
        self.prefill_graph = self.export_prefill(prefill_inputs(prompt))
        logits = super().prefill(prompt)
        self.prefill_graph = None
        return logits

    def step(self, token, position):
        if self.decode_graph is None:
            self.decode_graph = self.export_decode(decode_inputs(token, position, self.capacity))
        return super().step(token, position)
