"""Model-specific hooks the converter uses to capture autoregressive graphs."""

from typing import Protocol

from torch import nn


class DecoderAdapter(Protocol):
    """Pack model calls as logits and explicit cache tensors for export.

    The current runtime expects batch-one logits in (batch, tokens, vocabulary)
    order and per-layer key/value tensors with sequence length on axis two.
    Cached wrappers take token IDs and positions, followed by an optional
    attention input and the previous cache tensors. They return logits followed
    by the updated key/value pairs in the same order.
    """

    @property
    def num_layers(self) -> int:
        """Describe the layer count required for cache handling.

        Inputs:
            self: Instance providing the state and behavior described by this method.

        Output:
            int: Number of model layers, hence the number of cache key/value pairs.
        """
        ...

    def logits_forward(self, length: int) -> nn.Module:
        """Provide a model wrapper for uncached logits capture.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            length: Fixed token length of the uncached graph to capture.

        Output:
            nn.Module: Wrapper returning [batch, tokens, vocabulary] logits without cache state.
        """
        ...

    def cached_forward(
        self, *, active_prefix: bool = False, causal_length: int | None = None,
    ) -> nn.Module:
        """Provide a model wrapper for explicit-cache capture.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            active_prefix: Use visible-prefix position indices instead of a full-capacity
                additive mask.
            causal_length: Fixed prompt length for a stored causal mask; None leaves masking to
                call inputs.

        Output:
            nn.Module: Wrapper returning final-position logits followed by flat updated
                key/value cache tensors.
        """
        ...
