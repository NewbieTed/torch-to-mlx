"""Capture causal LM calls using explicit positions and flat cache tensors.

The model retains its attention, positional encoding, and projection operations.
These wrappers adapt the forward-call and mask conventions to the runtime contract.
"""

import torch

from .cache import ExportCache


class LogitsForward(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        return self.model(input_ids=input_ids, use_cache=False).logits


class CachedForward(torch.nn.Module):
    def __init__(self, model, *, active_prefix=False, causal_length=None):
        super().__init__()
        self.model = model
        self.active_prefix = active_prefix
        mask = None
        if causal_length is not None:
            mask = torch.full((1, 1, causal_length, causal_length), -torch.inf).triu(1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, input_ids, position, attention_input=None, *previous):
        mask = self.causal_mask if attention_input is None else attention_input
        cache = ExportCache(previous, attention_input if self.active_prefix else None)
        if self.active_prefix:
            # Visible prefix slots already satisfy the single-token causal condition.
            mask = torch.zeros((1, 1, 1, attention_input.shape[0]), dtype=torch.float32)
        if self.model.config.model_type == "gemma2":
            # Apply the configured window to absolute positions while preserving full attention layers.
            keys = torch.arange(mask.shape[-1])
            outside = keys[None, :] <= position[:, None] - self.model.config.sliding_window
            sliding = torch.where(outside[None, None], -torch.inf, mask)
            mask = {"full_attention": mask, "sliding_attention": sliding}
        logits = self.model(
            input_ids=input_ids, position_ids=position.unsqueeze(0), cache_position=position,
            attention_mask=mask, past_key_values=cache, use_cache=True, logits_to_keep=1,
        ).logits
        return logits, *cache.updated


class CausalAdapter:
    """Adapt GPT-2 and Gemma 2 calls without replacing their model computations."""

    def __init__(self, model):
        self.model = model

    @property
    def num_layers(self):
        return self.model.config.num_hidden_layers

    def logits_forward(self, length):
        return LogitsForward(self.model)

    def cached_forward(self, *, active_prefix=False, causal_length=None):
        return CachedForward(self.model, active_prefix=active_prefix, causal_length=causal_length)
