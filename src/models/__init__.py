"""Select a capture adapter for a supported model architecture."""

from .base import DecoderAdapter


def adapter_for(model) -> DecoderAdapter:
    """Select the export wrapper adapter for the model architecture.

    Inputs:
        model: PyTorch causal language model whose forward computation is retained for capture.

    Output:
        DecoderAdapter: Qwen2 adapter, or the shared GPT-2/Gemma 2 adapter.

    Errors:
        ValueError: model.config.model_type has no registered adapter.
    """
    architecture = model.config.model_type
    if architecture == "qwen2":
        from .qwen2 import Qwen2Adapter

        return Qwen2Adapter(model)
    if architecture in {"gpt2", "gemma2"}:
        from .causal import CausalAdapter

        return CausalAdapter(model)
    raise ValueError(f"no autoregressive capture adapter for model type {architecture!r}")
