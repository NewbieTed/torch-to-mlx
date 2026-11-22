# torch-to-mlx

A generation prototype that captures a PyTorch model with `torch.export` and
executes its exported graph using MLX on an Apple Silicon GPU. The executor maps
graph operators to MLX rather than using a handwritten MLX Qwen model.

## Setup

Use Python 3.12 on an Apple Silicon Mac with a macOS version supported by the
pinned MLX release.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

## Run

```sh
# Offline smoke check with a tiny, deterministic random Qwen2 model.
.venv/bin/python forward.py --tiny-random

# Download the pinned official checkpoint and compare CPU/GPU logits.
.venv/bin/python forward.py

# Repeat the official comparison using only cached model files.
.venv/bin/python forward.py --local-files-only

# Check PyTorch export without importing or running MLX.
.venv/bin/python forward.py --tiny-random --export-only

# Regression checks for slice translation.
.venv/bin/python -m unittest -v test_lowering
```

The official model is `Qwen/Qwen2.5-0.5B-Instruct`, pinned to revision
`7ae557604adf67be50417f59c2c2f167def9a775`. Its first run downloads weights to the
Hugging Face cache. Parameters and computations use float32.

The comparison uses eight fixed token IDs with input shape `(1, 8)`. It first
checks the exported PyTorch graph against the original model, verifies GPU
execution with a Metal matrix multiplication, then compares all MLX logits with
the PyTorch CPU reference. Success requires finite values, equal shapes, and
`atol=1e-3`, `rtol=1e-3`.

## Verified results

Validated on November 21, 2026, using Python 3.12.1 on arm64 macOS 26.6.2 and
the versions pinned in `requirements.txt`. Both runs passed the PyTorch export
comparison, Metal GPU probe, and full logits comparison.

| Model | Logits shape | Graph calls | Unique operators | Maximum absolute error |
| --- | --- | --- | --- | --- |
| Tiny random Qwen2 | `(1, 8, 256)` | 182 | 27 | `2.08616e-7` |
| Official Qwen2.5-0.5B-Instruct | `(1, 8, 151936)` | 1744 | 27 | `0.000185609` |

All three slice regression tests passed, and `pip check` reported no broken
requirements. These results establish parity for the fixed inputs above; other
model architectures remain unvalidated.

## Greedy text generation

```sh
# Apply the checkpoint's chat template, generate, and verify each step.
.venv/bin/python generate.py --compare --max-new-tokens 24 \
  --prompt 'What is the capital of France?'

# Complete a raw prompt without the chat template, using cached files.
.venv/bin/python generate.py --local-files-only --raw-prompt --compare \
  --prompt 'The capital of Japan is' --max-new-tokens 8

# Run MLX generation without the PyTorch reference comparison.
.venv/bin/python generate.py --local-files-only --prompt 'What is 2 + 2?'

# Offline smoke check and regression tests (Metal GPU required).
.venv/bin/python generate.py --tiny-random --compare --max-new-tokens 4
.venv/bin/python -m unittest -v test_generation test_lowering
```

Generation supports one prompt at a time, selects the highest-logit token, and
stops at an EOS token or the requested new-token limit. The CLI loads EOS IDs
from the model's generation configuration. Output includes generated token IDs,
decoded response text, and the stop reason. There is no sampling or repetition
penalty.

Each call exports one graph with capacity equal to prompt length plus the new
token budget. `--context-length` can reserve a larger capacity. Inputs are right
padded with token ID zero; the causal mask prevents future padding from affecting
the active prefix. The last active position supplies the next-token logits.
Every step recomputes the full context, without a KV cache. This prioritizes
correctness and graph reuse; it is not an optimized inference engine.

With `--compare`, every step compares its next-token logits with an ordinary,
unpadded PyTorch CPU forward pass using the same tolerances as `forward.py`.
Any token mismatch fails even if the logits pass tolerance. Tests also compare
tiny-model sequences against Hugging Face's `model.generate`, check extra
padding, enforce a single export across decoding steps, and cover EOS stopping,
callbacks, zero-token requests, and invalid inputs.

The official checkpoint's chat response to “What is the capital of France?” was
“The capital of France is Paris.” All eight generated tokens, including EOS,
matched PyTorch; maximum absolute next-token logits error was `8.86917e-5`.
The raw-prompt check above also matched all eight tokens, reached the requested
length limit, and had a maximum error of `0.0001297`. All eight regression tests
passed, and the original tiny-model forward-pass command still passed.

## Scope

The executor supports fixed input shapes, stateless tensor outputs, and the
operators needed by this Qwen forward pass. Unsupported operators and input
types raise errors. This is an inference correctness prototype; it does not yet
provide KV caching, dynamic shapes, batched generation, quantization, training, or
performance benchmarks.
