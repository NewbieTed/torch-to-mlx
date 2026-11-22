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

# Run cached MLX generation without the PyTorch reference comparison.
.venv/bin/python generate.py --local-files-only --prompt 'What is 2 + 2?'

# Use the original full-context generation path.
.venv/bin/python generate.py --local-files-only --no-cache --compare

# Offline smoke check and regression tests (Metal GPU required).
.venv/bin/python generate.py --tiny-random --compare --max-new-tokens 4
.venv/bin/python -m unittest -v test_generation test_lowering
```

Generation supports one prompt at a time, selects the highest-logit token, and
stops at an EOS token or the requested new-token limit. The CLI loads EOS IDs
from the model's generation configuration. Output includes generated token IDs,
decoded response text, and the stop reason. There is no sampling or repetition
penalty.

By default, a prefill graph processes the prompt once and produces the first
next-token logits and the keys and values for each layer. If another token is
needed, a second graph processes one token at a time, writes its keys and values
at the current position, and returns the updated cache for the next step. Both
graphs reuse the PyTorch Qwen2 model and run in MLX. Decode attention uses a
fixed-size cache and masks positions beyond the current token.

The default cache capacity is the prompt length plus the new-token budget.
`--context-length` can reserve a larger capacity. This increases the memory
allocated for the cache and the amount of attention work per step.
`--no-cache` selects the original path, which uses one right-padded graph and
recomputes the full context at every step.

With `--compare`, every step compares its next-token logits with an ordinary,
unpadded PyTorch CPU forward pass using the same tolerances as `forward.py`.
Any token mismatch fails even if the logits pass tolerance. Tests also compare
tiny-model sequences against Hugging Face's `model.generate`, check extra
padding, verify the single-token decode graph is exported once, and cover EOS stopping,
callbacks, zero-token requests, and invalid inputs.

The official checkpoint's chat response to “What is the capital of France?” was
“The capital of France is Paris.” All eight generated tokens, including EOS,
matched PyTorch; maximum absolute next-token logits error was `8.86917e-5`.
The raw-prompt check above also matched all eight tokens, reached the requested
length limit, and had a maximum error of `0.0001297`. All eight regression tests
passed, and the original tiny-model forward-pass command still passed.

With KV caching enabled, the official checkpoint produced the same eight
tokens on both prompts, including EOS for the chat prompt. Maximum absolute
next-token logits errors versus PyTorch were `8.4877e-5` for chat and
`0.000136852` for the raw prompt. All nine regression tests passed. These are
correctness checks, not throughput measurements.

## Scope

The executor supports fixed input shapes, explicit tensor outputs, and the
operators needed by this Qwen forward pass. Unsupported operators and input
types raise errors. This is an inference correctness prototype; it does not yet
provide dynamic shapes, batched generation, quantization, or training.

## Saved MLX graphs and inference benchmark

Build artifacts for the desired prompt length and cache capacity. The export
writes a manifest and two MLX functions with embedded weights. The runtime can
load both functions and decode on Metal using MLX and NumPy alone.

```sh
.venv/bin/python export_mlx.py .venv/saved-qwen-128 --local-files-only \
  --prompt-length 128 --capacity 160
.venv/bin/python benchmark.py --saved .venv/saved-qwen-128 --prompt-length 128
```

Use a separate environment for native MLX-LM because its Transformers
requirement differs from the exporter's. Point the native backend at the
original checkpoint's cached snapshot.

```sh
python3 -m venv .venv/mlx-lm-bench
.venv/mlx-lm-bench/bin/python -m pip install mlx-lm==0.32.2 mlx==0.32.4 numpy==2.4.2
snapshot=~/.cache/huggingface/hub/models--Qwen--Qwen2.5-0.5B-Instruct/snapshots/7ae557604adf67be50417f59c2c2f167def9a775
.venv/mlx-lm-bench/bin/python benchmark.py --native-snapshot "$snapshot" --prompt-length 128
```

Both commands accept `--prompt-ids` with a JSON file of token IDs. By default
they use the same repeated token IDs as a synthetic prompt. The harness loads
each backend, warms it up once, and measures five trials with a fresh cache each
time. First-token latency includes prefill and token selection. Decode tokens/s
counts the remaining tokens. The fixed token budget keeps the work comparable
even if a token is EOS. Neither inference metric includes export or load time.

The native benchmark uses MLX-LM's Qwen2 model and cache in the same synchronous
greedy loop as the saved graphs. Both backends project only the final hidden
state to logits and use unquantized float32 weights from the same checkpoint.
This measures the model and cache paths without the MLX-LM CLI's asynchronous
generation pipeline.

| Metal run, 128 prompt tokens and 32 generated tokens | Median first token | Median decode |
| --- | ---: | ---: |
| Saved MLX graphs, cache capacity 160 | 26.3 ms | 82.3 tokens/s |
| Native MLX-LM 0.32.2 | 21.3 ms | 110.0 tokens/s |

All 32 token IDs matched between backends and against PyTorch CPU. The loaded
graphs' maximum absolute logit error versus PyTorch was `0.000138283`.
The one-time graph build and
serialization took 13.3 seconds, and the two files occupied 3.7 GiB together.
Each file embeds its own copy of the weights. The current artifacts specialize
prefill to one prompt length and decoding to one cache capacity.

### Automatic attention fusion

The graph runner recognizes scaled query–key matmul, optional additive masking,
softmax over the key axis, and the final value matmul. It also recognizes the
reshape and broadcast sequence that repeats grouped key/value heads. For
supported float32 shapes, it substitutes `mx.fast.scaled_dot_product_attention`
and passes the original key/value heads. Detection uses operators and tensor
metadata, independent of model name, layer name, and head count. Operations
that do not match stay on the original lowering path.

New builds enable this pass by default. Export with `--no-attention-fusion`
to rebuild the original baseline. The artifact manifest reports the detection
counts for the prefill and decode graphs.

| Same Metal workload, nine trials per build | Median first token | Median decode |
| --- | ---: | ---: |
| Original attention | 26.2 ms | 83.9 tokens/s |
| Automatic attention fusion | 25.3 ms | 89.8 tokens/s |

The pass replaced all 24 attention sites in each official Qwen graph. Both
saved builds produced the same 32 tokens. After reloading, the optimized
graphs also matched all PyTorch tokens, with maximum absolute logit error
`0.000125885`. Both builds used the same cache update and capacity.

### Decode synchronization

Decode leaves the logits and updated cache in MLX's pending computation.
Greedy token selection waits when Python reads the token ID. That read
evaluates the model and the cache updates that attention depends on. Prefill
still evaluates the initial cache explicitly.

Use `benchmark.py --saved … --prompt-length 128 --sync-decode` to reproduce the
extra wait before token selection. Both modes run the same saved graph with
fused attention and the original scatter cache writes.

With 128 prompt tokens, 32 generated tokens, and 12 pairs of runs alternating
run order, median decode throughput was 80.1 tokens/s with the extra wait and
83.2 tokens/s without it. The median speedup across pairs was 2.0%.
Both modes matched PyTorch on all 32 token IDs and produced identical final
key and value tensors across all 24 layers.

### Automatic RMSNorm, rotary, and SwiGLU fusion

The graph matcher recognizes RMSNorm from its last-axis reduction and learned
scale, rotary application from its half rotation and sine/cosine inputs, and
SwiGLU from a SiLU gate multiplied by another tensor. Detection uses graph
operators and tensor shapes. Unmatched expressions keep their original
lowerings.

RMSNorm uses the built-in MLX fast primitive. Rotary application and SwiGLU
use reusable Metal kernels that survive saving and reloading. The rotary
kernel consumes the sine and cosine values produced by the original graph,
so the position and frequency calculations stay intact. For SwiGLU, exporting
an MLX-compiled Python function expands it back to separate operations, so the
saved graph uses the fused Metal kernel instead.

New exports enable these patterns by default. Use `--no-transformer-fusion`
to compare against the original operations while keeping attention fusion.
The official Qwen prefill and decode graphs each matched 49 RMSNorm, 48
rotary, and 24 SwiGLU expressions.

| 128 prompt tokens, 32 generated tokens | Median first token | Median decode |
| --- | ---: | ---: |
| Original normalization, rotary, and activation | 25.66–25.67 ms | 91.6–91.7 tokens/s |
| All three fusions enabled | 21.99–22.95 ms | 109.9–111.2 tokens/s |
| Native MLX-LM 0.32.2, separate run | 22.94 ms | 101.4 tokens/s |

The first two rows show two sessions per build in reversed run order, with
seven trials per session. They used the same checkpoint, scatter cache updates,
and decode synchronization. Export and load time were excluded. All three
backends generated the same 32 tokens on this prompt.
The reloaded optimized graph also matched PyTorch on all 32 tokens, with
maximum absolute logit error `0.000127316`.

### Active-prefix attention experiment

Use `--active-prefix` when exporting to pass only the populated KV slots to
single-token attention. The cache still reserves the requested capacity and
uses the same scatter writes. The decode graph slices the updated KV tensors
before attention, so the remaining slots need no mask.

```sh
.venv/bin/python export_mlx.py .venv/prefix-qwen-2048 --local-files-only \
  --prompt-length 128 --capacity 2048 --active-prefix --prefix-decode-steps 31
.venv/bin/python benchmark.py --saved .venv/prefix-qwen-2048 --prompt-length 128
```

This is opt-in. The exporter saves an exact trace per requested decode
position, with captured weights shared across those traces. MLX's
shape-flexible reload could not infer output shapes for the current Metal
kernels. `--prefix-decode-steps` limits how many decode positions are saved,
starting just after the prompt and stopping at cache capacity. The benchmark
rejects requests that exceed those saved positions. A request for 32 generated
tokens needs 31 decode steps because the prefill produces the first token.

| Reserved slots | Masked decode | Active-prefix decode | Paired change |
| --- | ---: | ---: | ---: |
| 160 | 110.1 tokens/s | 108.5 tokens/s | −1.5% |
| 2,048 | 105.0 tokens/s | 111.5 tokens/s | +6.2% |

Each capacity used a 128-token prompt and generated 32 tokens. Both modes ran
seven warmed trials per session and switched run order for the second session.
The prefix traces attended to 129–159 slots in both cases. All runs produced
the same 32 token IDs, and the saved files were each about 3.7 GiB per build.
Export and loading time were excluded.

### Implicit causal prefill and biased projections

New Qwen exports supply the fixed prefill mask as a graph constant. The
attention matcher verifies that it is exactly zero on and below the diagonal
and negative infinity above it, with matching query and key lengths. It
then uses MLX's built-in causal attention mode. Runtime-provided masks and
other constant masks keep their original behavior.

Biased linear operators use `mx.addmm` to combine the projection and
bias. Unbiased linear operators use regular matrix multiplication.
For comparisons, `--explicit-prefill-mask` passes the dense mask again and
`--no-bias-fusion` restores the separate matrix multiply and bias addition.
These flags can be used independently.

| 128 prompt tokens, 32 generated tokens | Median first token | Median decode |
| --- | ---: | ---: |
| Original mask and bias lowering | 23.84 ms | 107.3 tokens/s |
| Implicit causal prefill only | 23.79 ms | 107.5 tokens/s |
| Fused biased projections only | 24.03 ms | 108.7 tokens/s |
| Both changes | 23.35 ms | 111.0 tokens/s |

Each build used active-prefix decode and the same 256-slot cache. Values
summarize two sessions in reversed order with nine timed trials per session.
All builds generated identical tokens. The combined saved build matched
PyTorch on all 32 tokens with a maximum absolute logit error of `0.000127316`.

At 1,024 prompt tokens, with bias fusion enabled on both sides, a repeat
measurement with ten alternating pairs put median first-token latency at
145.0 ms for the explicit mask and 130.2 ms for implicit causal attention.
The median paired latency change was −7.6%. Some runs showed large latency
spikes, and a separate session-based run was inconclusive.
