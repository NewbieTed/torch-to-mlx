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
    def num_layers(self) -> int: ...

    def logits_forward(self, length: int) -> nn.Module: ...

    def cached_forward(
        self, *, active_prefix: bool = False, causal_length: int | None = None,
    ) -> nn.Module: ...
