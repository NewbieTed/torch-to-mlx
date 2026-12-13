"""Small, deterministic Hugging Face models shared by CPU and Metal tests."""

import torch
from transformers import AutoModelForCausalLM, Gemma2Config, GPT2Config


def tiny_models():
    configs = (
        GPT2Config(vocab_size=256, n_positions=32, n_embd=64, n_layer=2, n_head=4, n_inner=128),
        Gemma2Config(
            vocab_size=256, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, head_dim=16,
            max_position_embeddings=32, sliding_window=4,
        ),
    )
    for config in configs:
        torch.manual_seed(29)
        yield AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval()
