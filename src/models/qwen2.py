"""Capture and load the supported Qwen2 architecture."""

import torch
from transformers import AutoModelForCausalLM, Qwen2Config

from .cache import ExportCache


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
TOKEN_IDS = (17, 42, 7, 239, 4, 13, 106, 72)


class LogitsForward(torch.nn.Module):
    def __init__(self, model, length):
        """Configure a module exposing the model logits for export.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            model: PyTorch causal language model whose forward computation is retained for
                capture.
            length: Fixed token count used to construct the additive causal mask.

        Output:
            None: Stores the model and registers a fixed nonpersistent causal mask.
        """
        super().__init__()
        self.model = model
        mask = torch.full((1, 1, length, length), float("-inf"), dtype=torch.float32)
        self.register_buffer("causal_mask", mask.triu(diagonal=1), persistent=False)

    def forward(self, input_ids):
        # A fixed additive mask removes dynamic mask construction from the captured graph.
        """Run the wrapped model and return only logits.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            input_ids: PyTorch token-ID tensor [batch, tokens].

        Output:
            torch.Tensor: Logits [batch, tokens, vocabulary], with caching disabled.
        """
        return self.model(
            input_ids=input_ids, attention_mask=self.causal_mask, use_cache=False
        ).logits


def load_model(*, tiny_random, local_files_only):
    """Load the pinned Qwen checkpoint or a tiny reproducible model.

    Inputs:
        tiny_random: Build a deterministic small random Qwen2 model for offline checks when
            True.
        local_files_only: Restrict official checkpoint loading to locally cached files; unused
            for tiny_random.

    Output:
        nn.Module: Evaluation-mode Qwen2 causal LM with eager attention.
        tiny_random=True: Seeded two-layer model; otherwise loads the pinned official FP32
            checkpoint.
    """
    if tiny_random:
        torch.manual_seed(0)
        config = Qwen2Config(
            vocab_size=256,
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            tie_word_embeddings=True,
        )
        return AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval()

    return AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REVISION,
        dtype=torch.float32,
        attn_implementation="eager",
        use_safetensors=True,
        trust_remote_code=False,
        local_files_only=local_files_only,
    ).eval()


class CachedForward(torch.nn.Module):
    """Expose Qwen2 logits and cache state as flat outputs for the exporter."""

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
            mask = torch.full(
                (1, 1, causal_length, causal_length), -torch.inf, dtype=torch.float32,
            ).triu(1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, input_ids, position, attention_input=None, *previous):
        # Prefix decode sees only populated keys. Other paths pass an additive mask.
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
        mask = None if self.active_prefix else (
            self.causal_mask if attention_input is None else attention_input
        )
        cache = ExportCache(previous, attention_input if self.active_prefix else None)
        logits = self.model(
            input_ids=input_ids,
            position_ids=position.unsqueeze(0),
            cache_position=position,
            attention_mask={"full_attention": mask},
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,  # Project only the position used to select the next token.
        ).logits
        return logits, *cache.updated


class Qwen2Adapter:
    """Expose Qwen2 forward and cache capture through the converter contract."""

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
            length: Fixed prompt length for the wrapper causal mask.

        Output:
            nn.Module: Uncached forward wrapper returning logits for each input position.
        """
        return LogitsForward(self.model, length)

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

        Errors:
            ValueError: Qwen2 layer_types contains attention other than full_attention.
        """
        if any(kind != "full_attention" for kind in self.model.config.layer_types):
            raise ValueError("cached decoding requires Qwen2 with full attention")
        return CachedForward(self.model, active_prefix=active_prefix, causal_length=causal_length)
