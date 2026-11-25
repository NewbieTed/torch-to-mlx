# torch-to-mlx

Convert and optimize PyTorch autoregressive inference graphs to run with MLX
on Apple silicon. MLX uses the Metal GPU backend. PyTorch supplies the graph
during conversion, while saved graphs run with MLX and NumPy.

The current implementation supports Qwen2 with full attention, including
Qwen2.5-0.5B-Instruct. It captures prefill and decode, supports greedy generation
with a KV cache, and saves reloadable MLX artifacts. The graph optimizer detects
attention, RMSNorm, rotary application, and SwiGLU patterns and lowers biased
projections with `addmm`. The saved graphs have been checked against PyTorch.
Soft capping followed by an additive mask is fused into a custom Metal kernel
when the graph has matching positive constant cap values and FP32 tensor shapes.
Active-prefix decoding is available as an export option.

Before fusion, a shared canonicalization pass normalizes FP32 square expressions,
operator arguments, reduction axes, and identity casts. RMSNorm uses a declarative
pattern with shared operand-order matching and repeated-input checks, then selects
the existing MLX fast implementation when its shape and dtype requirements hold.

New artifacts save prefill and decode traces in one MLX archive with shared
model weights. The runtime also accepts older two-file artifacts.

The Python conversion API also accepts GPT-2 and Gemma 2 models through the
same operator pipeline. Fixed-shape FP32, batch-one cached generation and
archive reload are verified on tiny random models. Gemma 2 applies its
configured sliding-window and full-attention masks while retaining a
fixed-capacity cache. The CLI model loader continues to select Qwen2.

## Quick start

Use Python 3.12 on an Apple silicon Mac with a macOS version supported by MLX.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[conversion]'

.venv/bin/torch-to-mlx verify --tiny-random
.venv/bin/torch-to-mlx generate --prompt 'What is the capital of France?' --compare
.venv/bin/torch-to-mlx export .venv/qwen-mlx --prompt-length 128 --capacity 256
.venv/bin/torch-to-mlx benchmark --saved .venv/qwen-mlx --prompt-length 128
```

The command also runs as `python -m torch_to_mlx`. Each subcommand has
`--help`. For native MLX-LM comparisons, use a separate environment with
`pip install -e '.[benchmark]'`, since MLX-LM and the converter use different
Transformers versions. Pass the cached checkpoint directory to
`benchmark --native-snapshot`.

## Project layout

The Python package lives under `src/torch_to_mlx/`. Tests live at the root in
`tests/`.

| Package | Responsibility |
| --- | --- |
| `torch_to_mlx.graph` | Capture PyTorch graphs, apply architecture-independent rewrites, and lower operators to MLX |
| `torch_to_mlx.models` | Adapt model-specific forward calls, masks, and cache state for capture |
| `torch_to_mlx.conversion` | Coordinate prefill and decode capture, reference checks, and artifact export |
| `torch_to_mlx.runtime` | Load and run saved MLX graphs without importing PyTorch |
| `torch_to_mlx.cli` | Provide verification, generation, export, and benchmark commands |
| `tests/` | Cover graph rewrites, generation parity, and artifact reload |

The goal is to support more autoregressive architectures through the same
graph pipeline. To add one, implement the
[decoder adapter](src/torch_to_mlx/models/base.py) and register it in
[adapter selection](src/torch_to_mlx/models/__init__.py). Extend the operator
mappings only where the captured graph needs them. Model-specific behavior
belongs in the adapter. Graph optimizations match operators and shapes so they
can be reused across models. Support for other architectures is still
unverified. Saved artifacts currently specialize to fixed input shapes.

Run the tests on Metal with
`.venv/bin/python -m unittest discover -s tests`.
