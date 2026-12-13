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

Before fusion, a shared canonicalization pass normalizes square expressions,
operator arguments, reduction axes, and same-dtype casts across standard floating
precisions. Shape and dtype inspection are independent, and replacement selectors
retain explicit FP32 eligibility checks for the currently validated kernels.
RMSNorm is defined as an
executable PyTorch function. Its prebuilt ATen graph is matched with shared
operand-order handling and repeated-input checks, then lowered to MLX fast RMSNorm
when its numerical, shape, and dtype requirements hold.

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

## Pattern builds

Conversion runs an incremental pattern-build preflight before graph optimization.
Cached prefill and decode captures share the prepared pattern snapshot. Each
registered pattern is traced and canonicalized only when its function, referenced
local helpers or configuration, example inputs, PyTorch version, or shared build
dependencies change. Unchanged graph files retain their timestamps. Matching
consumes the prepared graphs, and saved-model execution uses the MLX artifact.

Run the same preflight independently with

```sh
.venv/bin/torch-to-mlx build-patterns
```

On macOS, the default cache is `~/Library/Caches/torch-to-mlx/patterns`.
`XDG_CACHE_HOME` overrides the cache base, and `TORCH_TO_MLX_PATTERN_CACHE`
selects the complete cache directory. The standalone command also accepts
`--cache-dir`. Cached graphs and the manifest are readable JSON. Content-addressed
graph files are written atomically, and the manifest is published after every
required graph is ready. A build failure stops conversion before optimization.

RMSNorm, rotary application, SwiGLU, soft capping with masking, and decomposed
attention use function-defined patterns. Attention composes cached graphs for
masked or unmasked softmax, query-key multiplication, constant score scaling,
and grouped KV-head expansion. Symbolic shape expressions keep rotary slices
and KV reshapes independent of the example widths, lengths, and head counts.
The build preflight prepares ten pattern graphs.

## Project layout

The source groups live directly under `src/`. Packaging maps this directory to
the public `torch_to_mlx` import name. Tests live at the root in
`tests/`.

| Package | Responsibility |
| --- | --- |
| `torch_to_mlx.graph` | Capture PyTorch graphs, apply architecture-independent rewrites, and lower operators to MLX |
| `torch_to_mlx.graph.patterns` | Define executable patterns, incrementally build JSON graphs, and match prepared graphs |
| `torch_to_mlx.graph.rewrites` | Select optimized implementations and replace matched subgraphs |
| `torch_to_mlx.models` | Adapt model-specific forward calls, masks, and cache state for capture |
| `torch_to_mlx.conversion` | Coordinate prefill and decode capture, reference checks, and artifact export |
| `torch_to_mlx.runtime` | Load and run saved MLX graphs without importing PyTorch |
| `torch_to_mlx.cli` | Provide verification, generation, export, and benchmark commands |
| `tests/` | Cover graph rewrites, generation parity, and artifact reload |

The pattern package separates `definitions.py` for mathematical functions,
`build.py` for dependency fingerprints and preflight, `storage.py` for atomic JSON
cache files, and `matching.py` for graph matching and shape-expression evaluation.
`patterns/attention.py` composes the attention subpatterns. Replacement constraints
and MLX implementations live in `graph/rewrites/`. Shared FX utilities live in
`graph/rewrites/utils.py`; `graph/canonicalize.py` normalizes both traced patterns
and model graphs. `graph/metadata.py` inspects tensor shapes and dtypes separately.

The goal is to support more autoregressive architectures through the same
graph pipeline. To add one, implement the
[decoder adapter](src/models/base.py) and register it in
[adapter selection](src/models/__init__.py). Extend the operator
mappings only where the captured graph needs them. Model-specific behavior
belongs in the adapter. Graph optimizations match operators and shapes so they
can be reused across models. Support for other architectures is still
unverified. Saved artifacts currently specialize to fixed input shapes.

Run the tests on Metal with
`.venv/bin/python -m unittest discover -s tests`.

## Validation and release criteria

The CPU checks cover PyTorch capture, cache updates and pattern matching.
They run offline after installation and require no Metal device.

```sh
python -m unittest discover -s tests -p 'test_pattern*.py'
python -m unittest discover -s tests -p 'test_capture.py'
```

With the pinned Qwen2.5 checkpoint cached locally, set
`TORCH_TO_MLX_TEST_CHECKPOINT=1` to include it in the capture tests.
Each exported call must reproduce the eager wrapper exactly for identical
inputs. Full-sequence recomputation can change floating-point reduction order.
Check its logits against the configured tolerances and require identical
greedy choices. The official checkpoint test never downloads weights.

Before merging a change that can affect generated graphs or inference, run
the full suite on Apple silicon and compare fresh exports of the base and
candidate revisions. Run the following in each checkout with its own
environment and a separate, unused artifact directory.

```sh
TORCH_TO_MLX_TEST_CHECKPOINT=1 python -m unittest discover -s tests
torch-to-mlx generate --local-files-only --prompt 'What is the capital of France?' --compare
torch-to-mlx export .venv/review --local-files-only --prompt-length 128 --capacity 256
torch-to-mlx benchmark --saved .venv/review --prompt-length 128 --new-tokens 32 --trials 7
```

Keep the device, checkpoint, precision, prompt IDs, cache configuration and
synchronization mode identical. Alternate base and candidate runs to limit
thermal bias. Record both revisions, generated IDs, median time to first token
in milliseconds and median decode tokens per second. Require matching tokens,
no increase in TTFT and no decrease in decode throughput. If results fluctuate,
repeat the paired runs and leave the change pending until resolved. Compare
active-prefix exports separately when their behavior is affected.

Keep architecture-specific calls in model adapters, mathematical patterns in
the pattern catalog and kernel eligibility checks in rewrite selectors. For a
new rewrite, test both a successful match and a near miss, then compare fused
and unfused outputs on Metal. Keep PyTorch imports out of the saved runtime.
