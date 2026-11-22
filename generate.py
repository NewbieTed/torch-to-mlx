"""Greedy text generation through exported MLX graphs."""

import argparse
from dataclasses import dataclass
from typing import Callable

import mlx.core as mx
import numpy as np
import torch
from transformers import AutoTokenizer

from forward import (
    ATOL, RTOL, MODEL_ID, MODEL_REVISION, TOKEN_IDS,
    LogitsForward, check_metal_gpu, load_model,
)
from lowering import MlxForward
from kv_cache import CachedDecoder


@dataclass
class GenerationResult:
    token_ids: list[int]
    stop_reason: str
    max_logit_error: float | None


def generate_greedy(
    model,
    prompt_ids,
    *,
    max_new_tokens=16,
    context_length=None,
    eos_token_ids=(),
    compare=False,
    on_token: Callable[[int], None] | None = None,
    use_cache=True,
):
    """Generate one sequence; optionally verify each step against unpadded PyTorch.

    Cached generation exports the prompt pass and the one-token decode pass
    separately. The uncached path replays a right-padded full-context graph.
    """
    prompt = list(prompt_ids)
    if not prompt:
        raise ValueError("prompt must contain at least one token")
    if any(type(token) is not int or not 0 <= token < model.config.vocab_size for token in prompt):
        raise ValueError("prompt token IDs must be integers within the model vocabulary")
    if type(max_new_tokens) is not int or max_new_tokens < 0:
        raise ValueError("max_new_tokens must be a nonnegative integer")
    capacity = len(prompt) + max_new_tokens if context_length is None else context_length
    if type(capacity) is not int or capacity < len(prompt) + max_new_tokens:
        raise ValueError("context_length must fit the prompt and all requested new tokens")
    if capacity > model.config.max_position_embeddings:
        raise ValueError("context_length exceeds the model's maximum position count")
    eos = {eos_token_ids} if isinstance(eos_token_ids, int) else set(eos_token_ids)
    if any(type(token) is not int or not 0 <= token < model.config.vocab_size for token in eos):
        raise ValueError("EOS token IDs must be integers within the model vocabulary")
    if max_new_tokens == 0:
        return GenerationResult([], "length", 0.0 if compare else None)
    model.eval()
    check_metal_gpu()
    generated = []
    max_error = 0.0 if compare else None
    stop_reason = "length"
    with mx.stream(mx.gpu), torch.no_grad():
        if use_cache:
            decoder = CachedDecoder(model, capacity)
        else:
            padded = np.zeros((1, capacity), dtype=np.int64)
            padded[0, :len(prompt)] = prompt
            program = torch.export.export(
                LogitsForward(model, capacity), (torch.from_numpy(padded.copy()),), strict=True
            )
            executor = MlxForward(program)
        for step in range(max_new_tokens):
            active_length = len(prompt) + len(generated)
            if use_cache:
                last_logits = (
                    decoder.prefill(prompt) if step == 0
                    else decoder.step(generated[-1], active_length - 1)
                )
            else:
                (logits,) = executor(mx.array(padded))
                last_logits = logits[0, active_length - 1, :]
            mx.eval(last_logits)
            actual = np.asarray(last_logits)
            if not np.isfinite(actual).all():
                raise RuntimeError(f"nonfinite MLX logits at generation step {step + 1}")
            token = int(np.argmax(actual))
            if compare:
                prefix = torch.tensor([prompt + generated], dtype=torch.long)
                expected = model(input_ids=prefix, use_cache=False).logits[0, -1].numpy()
                error = float(np.max(np.abs(actual - expected)))
                max_error = max(max_error, error)
                np.testing.assert_allclose(
                    actual, expected, atol=ATOL, rtol=RTOL,
                    err_msg=f"logits differ at generation step {step + 1}",
                )
                expected_token = int(np.argmax(expected))
                if token != expected_token:
                    raise AssertionError(
                        f"token mismatch at step {step + 1}: MLX={token}, PyTorch={expected_token}"
                    )
            generated.append(token)
            if on_token is not None:
                on_token(token)
            if token in eos:
                stop_reason = "eos"
                break
            if not use_cache:
                padded[0, active_length] = token
    return GenerationResult(generated, stop_reason, max_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", help="User message, or literal text with --raw-prompt")
    parser.add_argument("--raw-prompt", action="store_true", help="Omit the instruct chat template")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--context-length", type=int, help="Fixed capacity, including prompt and output")
    parser.add_argument("--compare", action="store_true", help="Check every step against PyTorch CPU")
    parser.add_argument("--no-cache", action="store_true", help="Recompute the full context each step")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--tiny-random", action="store_true", help="Use fixed token IDs and a tiny model")
    args = parser.parse_args()
    if args.max_new_tokens < 0:
        parser.error("--max-new-tokens must be nonnegative")
    if args.tiny_random and (args.prompt is not None or args.raw_prompt):
        parser.error("--tiny-random uses fixed token IDs; omit --prompt and --raw-prompt")
    model = load_model(tiny_random=args.tiny_random, local_files_only=args.local_files_only)
    tokenizer = None
    if args.tiny_random:
        prompt_ids = list(TOKEN_IDS)
        eos = ()
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            MODEL_ID, revision=MODEL_REVISION, trust_remote_code=False,
            local_files_only=args.local_files_only,
        )
        prompt = args.prompt if args.prompt is not None else "What is the capital of France?"
        prompt_ids = (
            tokenizer.encode(prompt, add_special_tokens=False)
            if args.raw_prompt else tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True,
                return_dict=False,
            )
        )
        eos = model.generation_config.eos_token_id
        if eos is None:
            eos = () if tokenizer.eos_token_id is None else tokenizer.eos_token_id
    print(f"Prompt tokens: {len(prompt_ids)}; new token limit: {args.max_new_tokens}", flush=True)
    try:
        result = generate_greedy(
            model, prompt_ids, max_new_tokens=args.max_new_tokens,
            context_length=args.context_length, eos_token_ids=eos, compare=args.compare,
            use_cache=not args.no_cache,
        )
    except ValueError as error:
        parser.error(str(error))
    print(f"Generated token IDs: {result.token_ids}")
    if tokenizer is not None:
        print(f"Response: {tokenizer.decode(result.token_ids, skip_special_tokens=True)}")
    print(f"Stop reason: {result.stop_reason}")
    if args.compare:
        print(f"All {len(result.token_ids)} generated tokens matched PyTorch CPU")
        print(f"Max absolute next-token logits error: {result.max_logit_error:.6g}")


if __name__ == "__main__":
    main()
