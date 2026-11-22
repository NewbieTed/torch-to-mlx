# torch-to-mlx

A forward-pass prototype that captures a PyTorch model with `torch.export` and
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
input lengths and model architectures remain unvalidated.

## Scope

The executor supports fixed input shapes, stateless tensor outputs, and the
operators needed by this Qwen forward pass. Unsupported operators and input
types raise errors. This is an inference correctness prototype; it does not yet
provide text generation, KV caching, dynamic shapes, quantization, training, or
performance benchmarks.
