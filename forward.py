"""Export a Qwen forward pass and compare MLX GPU logits with PyTorch CPU logits."""

import argparse
from collections import Counter

import numpy as np
import torch
from transformers import AutoModelForCausalLM, Qwen2Config


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MODEL_REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
TOKEN_IDS = (17, 42, 7, 239, 4, 13, 106, 72)
ATOL = 1e-3
RTOL = 1e-3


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


def check_metal_gpu():
    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("MLX cannot access a Metal GPU in this process")
    with mx.stream(mx.gpu):
        sample = mx.ones((2, 2), dtype=mx.float32)
        probe = sample @ sample
        mx.eval(probe)
        if not np.array_equal(np.asarray(probe), np.full((2, 2), 2, dtype=np.float32)):
            raise RuntimeError("MLX GPU probe returned an unexpected result")
    print("MLX Metal GPU probe passed", flush=True)


def gpu_logits(program, token_ids):
    import mlx.core as mx

    from lowering import MlxForward

    check_metal_gpu()
    with mx.stream(mx.gpu):
        (logits,) = MlxForward(program)(mx.array(token_ids.numpy()))
        mx.eval(logits)
        return np.asarray(logits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-files-only", action="store_true", help="Use the cached official model")
    parser.add_argument("--export-only", action="store_true", help="Check the graph in PyTorch without MLX")
    parser.add_argument("--tiny-random", action="store_true", help="Use a tiny random model for offline checks")
    args = parser.parse_args()

    label = "tiny randomly initialized Qwen2" if args.tiny_random else f"{MODEL_ID}@{MODEL_REVISION}"
    print(f"Model: {label}", flush=True)
    model = load_model(tiny_random=args.tiny_random, local_files_only=args.local_files_only)
    token_ids = torch.tensor([TOKEN_IDS], dtype=torch.long)
    print(f"Input shape: {tuple(token_ids.shape)}", flush=True)
    with torch.no_grad():
        reference = model(input_ids=token_ids, use_cache=False).logits
        wrapper = LogitsForward(model, len(TOKEN_IDS))
        program = torch.export.export(wrapper, (token_ids,), strict=True)
        exported = program.module()(token_ids)
        torch.testing.assert_close(exported, reference, atol=ATOL, rtol=RTOL)

    operators = Counter(str(node.target) for node in program.graph.nodes if node.op == "call_function")
    print(f"PyTorch export matched eager logits {tuple(reference.shape)}")
    print(f"Exported graph: {sum(operators.values())} calls, {len(operators)} unique operators", flush=True)
    if args.export_only:
        print("Export only: MLX GPU comparison skipped.")
        return

    actual = gpu_logits(program, token_ids)
    expected = reference.detach().numpy()
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise RuntimeError(f"invalid logits: MLX shape {actual.shape}, PyTorch shape {expected.shape}")
    print(f"Max absolute logits error: {np.max(np.abs(actual - expected)):.6g}")
    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=RTOL)
    print(f"MLX GPU logits matched PyTorch CPU logits (atol={ATOL:g}, rtol={RTOL:g})")


if __name__ == "__main__":
    main()
