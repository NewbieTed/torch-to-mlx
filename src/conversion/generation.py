"""Greedy generation while capturing a model's PyTorch graphs on demand."""

from dataclasses import dataclass
from typing import Callable

import mlx.core as mx
import numpy as np
import torch

from ..graph.capture import capture
from ..graph.executor import MlxForward
from ..models import adapter_for
from ..runtime.device import check_metal_gpu
from .decoder import CachedDecoder
from .validation import ATOL, RTOL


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
    """Generate one sequence; optionally verify each step against unpadded PyTorch.  Cached
        generation exports the prompt pass and the one-token decode pass separately. The
        uncached path replays a right-padded full-context graph.

    Inputs:
        model: PyTorch causal language model whose forward computation is retained for capture.
        prompt_ids: Nonempty prompt token IDs within the model vocabulary.
        max_new_tokens: Nonnegative limit on generated tokens, excluding the prompt.
        context_length: Total token capacity; None uses prompt length plus max_new_tokens.
        eos_token_ids: Single EOS ID or iterable of EOS IDs; empty disables EOS stopping.
        compare: Check every generated step against unpadded PyTorch logits and token choices.
        on_token: Optional callback invoked with each generated token ID, including EOS.
        use_cache: Use prefill/decode KV cache; False replays a padded full-context graph.

    Output:
        GenerationResult.token_ids: Generated IDs only, including EOS if it was selected.
        GenerationResult.stop_reason: "eos" for an EOS stop, otherwise "length".
        GenerationResult.max_logit_error: Maximum checked absolute error, or None when
            compare=False.
        max_new_tokens=0: Returns no tokens without GPU execution; comparison error is 0.0 if
            enabled.

    Errors:
        ValueError: Invalid tokens, limits, or capacity. RuntimeError: Nonfinite logits/GPU
            failure. AssertionError: Reference comparison differs.

    Side effects:
        model: Switched to evaluation mode for nonzero generation; on_token runs after each
            selected token.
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
            # Pad once to keep an identical input shape while the uncached context grows.
            padded = np.zeros((1, capacity), dtype=np.int64)
            padded[0, :len(prompt)] = prompt
            program = capture(
                adapter_for(model).logits_forward(capacity), (torch.from_numpy(padded.copy()),),
            )
            executor = MlxForward(program)
        for step in range(max_new_tokens):
            active_length = len(prompt) + len(generated)
            if use_cache:
                # Prefill predicts the first token. Each decode then consumes the previous prediction.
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
