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
        """Prepare on-demand capture and MLX execution of a causal language model.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            model: PyTorch causal language model whose forward computation is retained for
                capture.
            capacity: Maximum number of token positions reserved in each key/value cache.
            optimize_attention: Enable recognition and fusion of supported attention
                computations.
            optimize_transformer: Enable RMSNorm, rotary, SwiGLU, and soft-cap graph rewrites.
            implicit_causal_prefill: Request implicit causal prefill masking; requires attention
                fusion to take effect.
            optimize_bias: Use addmm for linear bias; False keeps a separate addition for
                comparison.

        Output:
            None: Selects an adapter and prepares reusable patterns and shared parameter
                storage.
        """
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
        """Capture the prompt graph with the configured prefill mask mode.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            inputs: NumPy prompt tensors in prefill_inputs order for the selected mask mode.

        Output:
            MlxForward: Fixed-prompt executor returning final-position logits and tight prompt
                cache tensors.
        """
        wrapper = None
        if self.implicit_causal_prefill:
            wrapper = self.adapter.cached_forward(  # Make the causal mask provable at export time.
                causal_length=inputs[0].shape[1],
            )
        return self._export(inputs, wrapper=wrapper)

    def export_decode(self, inputs, *, active_prefix=False):
        # PyTorch only needs the cache shape and dtype to capture a decode step.
        """Capture a decode graph using current cache shapes as examples.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            inputs: NumPy single-token inputs in decode_inputs order.
            active_prefix: Use visible-prefix position indices instead of a full-capacity
                additive mask.

        Output:
            MlxForward: Decode executor returning logits and full updated cache buffers.
            active_prefix=True: Marks input slot 2 as contiguous prefix indices for slice
                lowering.
        """
        examples = [torch.zeros(tensor.shape, dtype=torch.float32) for tensor in self.cache]
        wrapper = self.adapter.cached_forward(active_prefix=True) if active_prefix else self.wrapper
        return self._export(
            inputs, examples, wrapper=wrapper,
            prefix_index_input=2 if active_prefix else None,  # The third input then describes the KV slice.
        )

    def _export(self, inputs, cache=(), *, wrapper=None, prefix_index_input=None):
        """Export adapter inputs and bind the resulting graph to MLX.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            inputs: NumPy user-input arrays converted to PyTorch example tensors.
            cache: Prior-cache PyTorch examples; empty for prompt capture.
            wrapper: Optional adapter wrapper override; None uses self.wrapper.
            prefix_index_input: Optional slot whose indices are guaranteed to represent a
                contiguous visible prefix.

        Output:
            MlxForward: Captured and lowered executor sharing this session's patterns and
                parameter arrays.
        """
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
        """Capture and execute a prompt, then release its temporary graph.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            prompt: Flat prompt token-ID sequence fitting the configured capacity.

        Output:
            mx.array: Vocabulary logits for the prompt's final position.

        Side effects:
            self.cache: Initialized by runtime prefill; self.prefill_graph is cleared after
                execution.
        """
        self.prefill_graph = self.export_prefill(
            prefill_inputs(prompt, implicit_causal=self.implicit_causal_prefill),
        )
        logits = super().prefill(prompt)
        self.prefill_graph = None  # Release this prompt's trace while retaining the shared weights.
        return logits

    def step(self, token, position):
        """Capture decode on first use and advance the retained key/value cache.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            token: Previously generated token ID to consume.
            position: Absolute cache write position for the supplied token.

        Output:
            mx.array: Vocabulary logits predicting the next token.
            First call: Captures decode once; subsequent calls reuse the prepared executor.
        """
        if self.decode_graph is None:
            self.decode_graph = self.export_decode(decode_inputs(token, position, self.capacity))
        return super().step(token, position)
