"""Capture and lower prompt and decode graphs through a model adapter."""

import torch

from ..graph.capture import capture
from ..graph.executor import MlxForward
from ..graph.patterns import build_patterns
from ..models import adapter_for
from ..runtime.decoder import MlxDecoder, decode_inputs, prefill_inputs


class CachedDecoder(MlxDecoder):
    """Capture model calls on demand, then delegate execution to the MLX runtime.

    Prefill specializes to the prompt length. Decode specializes to a single
    token and the cache capacity. Both captures bind the same model parameters.
    """

    def __init__(
        self, model, capacity, *, optimize_attention=True, optimize_transformer=True,
        implicit_causal_prefill=True, optimize_bias=True,
    ):
        super().__init__(
            capacity, implicit_causal_prefill=implicit_causal_prefill and optimize_attention,
        )
        self.adapter = adapter_for(model)
        self.wrapper = self.adapter.cached_forward()
        self.optimize_attention = optimize_attention
        self.optimize_transformer = optimize_transformer
        self.optimize_bias = optimize_bias
        self.patterns = build_patterns() if optimize_transformer or optimize_attention else {}
        self.shared_parameters = {}  # Keep one MLX array per source parameter across captures.

    def export_prefill(self, inputs):
        wrapper = None
        if self.implicit_causal_prefill:
            wrapper = self.adapter.cached_forward(  # Make the causal mask provable at export time.
                causal_length=inputs[0].shape[1],
            )
        return self._export(inputs, wrapper=wrapper)

    def export_decode(self, inputs, *, active_prefix=False):
        # PyTorch only needs the cache shape and dtype to capture a decode step.
        examples = [torch.zeros(tensor.shape, dtype=torch.float32) for tensor in self.cache]
        wrapper = self.adapter.cached_forward(active_prefix=True) if active_prefix else self.wrapper
        return self._export(
            inputs, examples, wrapper=wrapper,
            prefix_index_input=2 if active_prefix else None,  # The third input then describes the KV slice.
        )

    def _export(self, inputs, cache=(), *, wrapper=None, prefix_index_input=None):
        program = capture(
            self.wrapper if wrapper is None else wrapper, (*map(torch.from_numpy, inputs), *cache),
        )
        return MlxForward(
            program, optimize_attention=self.optimize_attention,
            optimize_transformer=self.optimize_transformer,
            prefix_index_input=prefix_index_input,
            optimize_bias=self.optimize_bias,
            shared_parameters=self.shared_parameters,
            patterns=self.patterns,
        )

    def prefill(self, prompt):
        self.prefill_graph = self.export_prefill(
            prefill_inputs(prompt, implicit_causal=self.implicit_causal_prefill),
        )
        logits = super().prefill(prompt)
        self.prefill_graph = None  # Release this prompt's trace while retaining the shared weights.
        return logits

    def step(self, token, position):
        if self.decode_graph is None:
            self.decode_graph = self.export_decode(decode_inputs(token, position, self.capacity))
        return super().step(token, position)
