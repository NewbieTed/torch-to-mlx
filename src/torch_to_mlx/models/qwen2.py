"""Capture and load the supported Qwen2 architecture."""

import torch
from transformers import AutoModelForCausalLM, Qwen2Config


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
TOKEN_IDS = (17, 42, 7, 239, 4, 13, 106, 72)


class LogitsForward(torch.nn.Module):
    def __init__(self, model, length):
        super().__init__()
        self.model = model
        mask = torch.full((1, 1, length, length), float("-inf"), dtype=torch.float32)
        self.register_buffer("causal_mask", mask.triu(diagonal=1), persistent=False)

    def forward(self, input_ids):
        # A fixed additive mask removes dynamic mask construction from the captured graph.
        return self.model(
            input_ids=input_ids, attention_mask=self.causal_mask, use_cache=False
        ).logits


def load_model(*, tiny_random, local_files_only):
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


class ExportCache:
    """Adapt Qwen2's cache interface to tensor inputs and outputs for export."""

    def __init__(self, previous, visible_positions=None):
        self.previous = previous
        self.visible_positions = visible_positions
        self.updated = []

    def update(self, keys, values, layer_idx, cache_kwargs):
        if self.previous:
            # Capture a tensor update so the resulting cache can be returned from the graph.
            position = cache_kwargs["cache_position"]
            keys = self.previous[2 * layer_idx].index_copy(2, position, keys)  # Update the token axis.
            values = self.previous[2 * layer_idx + 1].index_copy(2, position, values)  # Keep matching KV positions.
        # Return full buffers to the runtime, even if attention only reads the prefix.
        self.updated.extend((keys, values))
        if self.visible_positions is not None:
            return (
                keys.index_select(2, self.visible_positions),  # The executor lowers this prefix read to a slice.
                values.index_select(2, self.visible_positions),  # Read the same token range for values.
            )
        return keys, values


class CachedForward(torch.nn.Module):
    """Expose Qwen2 logits and cache state as flat outputs for the exporter."""

    def __init__(self, model, *, active_prefix=False, causal_length=None):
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
        self.model = model

    @property
    def num_layers(self):
        return self.model.config.num_hidden_layers

    def logits_forward(self, length):
        return LogitsForward(self.model, length)

    def cached_forward(self, *, active_prefix=False, causal_length=None):
        if any(kind != "full_attention" for kind in self.model.config.layer_types):
            raise ValueError("cached decoding requires Qwen2 with full attention")
        return CachedForward(self.model, active_prefix=active_prefix, causal_length=causal_length)
