"""Capture causal LM calls using explicit positions and flat cache tensors.

The model retains its attention, positional encoding, and projection operations.
These wrappers adapt the forward-call and mask conventions to the runtime contract.
"""

import torch

from .cache import ExportCache


class LogitsForward(torch.nn.Module):
    def __init__(self, model):
        """Configure a module exposing the model logits for export.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            model: PyTorch causal language model whose forward computation is retained for
                capture.

        Output:
            None: Stores the model for uncached logits capture.
        """
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        """Run the wrapped model and return only logits.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            input_ids: PyTorch token-ID tensor [batch, tokens].

        Output:
            torch.Tensor: Logits [batch, tokens, vocabulary], with caching disabled.
        """
        return self.model(input_ids=input_ids, use_cache=False).logits


class CachedForward(torch.nn.Module):
    def __init__(self, model, *, active_prefix=False, causal_length=None):
        """Configure a module exposing logits and explicit cache tensor outputs.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            model: PyTorch causal language model whose forward computation is retained for
                capture.
            active_prefix: Use visible-prefix position indices instead of a full-capacity
                additive mask.
            causal_length: Fixed prompt length for a stored causal mask; None leaves masking to
                call inputs.

        Output:
            None: Stores the model and mode, registering a fixed mask only when causal_length is
                supplied.
        """
        super().__init__()
        self.model = model
        self.active_prefix = active_prefix
        mask = None
        if causal_length is not None:
            mask = torch.full((1, 1, causal_length, causal_length), -torch.inf).triu(1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, input_ids, position, attention_input=None, *previous):
        """Capture cached model computation with explicit graph inputs and outputs.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            input_ids: PyTorch token IDs for the prompt or single decode token.
            position: Absolute positions used for positional encoding and cache writes.
            attention_input: Optional additive mask, or visible position indices in active-
                prefix mode; None uses the stored mask.
            previous: Flat prior per-layer key/value tensors; an empty sequence starts prompt
                prefill.

        Output:
            logits: Model logits for the final token position, with shape [batch, 1,
                vocabulary].
            cache outputs: Updated full key/value tensors, flattened in per-layer key/value
                order.
            active-prefix case: Attention reads only selected populated positions; outputs
                retain full cache buffers.
        """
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
        """Associate the model with its capture adapter.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            model: PyTorch causal language model whose forward computation is retained for
                capture.

        Output:
            None: Stores the model used to construct forward wrappers.
        """
        self.model = model

    @property
    def num_layers(self):
        """Read the number of per-layer key/value cache pairs.

        Inputs:
            self: Instance providing the state and behavior described by this method.

        Output:
            int: Number of hidden layers from the model configuration.
        """
        return self.model.config.num_hidden_layers

    def logits_forward(self, length):
        """Construct the uncached logits capture wrapper.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            length: Requested trace length; this adapter delegates masking to the model and does
                not use it.

        Output:
            nn.Module: Uncached forward wrapper returning logits for each input position.
        """
        return LogitsForward(self.model)

    def cached_forward(self, *, active_prefix=False, causal_length=None):
        """Construct the wrapper exposing cached inference as a stateless tensor call.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            active_prefix: Use visible-prefix position indices instead of a full-capacity
                additive mask.
            causal_length: Fixed prompt length for a stored causal mask; None leaves masking to
                call inputs.

        Output:
            nn.Module: Cached wrapper accepting tokens, positions, attention input, and flat
                previous cache.
            Defaults: Uses explicit attention inputs without a precomputed prompt mask.
        """
        return CachedForward(self.model, active_prefix=active_prefix, causal_length=causal_length)
