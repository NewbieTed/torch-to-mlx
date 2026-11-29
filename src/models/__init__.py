"""Select a capture adapter for a supported model architecture."""

from .base import DecoderAdapter


def adapter_for(model) -> DecoderAdapter:
    architecture = model.config.model_type
    if architecture == "qwen2":
        from .qwen2 import Qwen2Adapter

        return Qwen2Adapter(model)
    if architecture in {"gpt2", "gemma2"}:
        from .causal import CausalAdapter

        return CausalAdapter(model)
    raise ValueError(f"no autoregressive capture adapter for model type {architecture!r}")
