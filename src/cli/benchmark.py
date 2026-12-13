"""Measure loaded MLX graph inference or native MLX-LM with the same greedy loop."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import mlx.core as mx

from ..runtime.decoder import load_decoder


def native_decoder(snapshot):
    """Load a native MLX-LM baseline matching the saved-graph benchmark interface.

    Inputs:
        snapshot: Local unquantized Qwen2 checkpoint directory for MLX-LM.

    Output:
        NativeDecoder: FP32 cached decoder exposing prefill and step; prefill must initialize
            its cache first.

    Errors:
        ValueError: Checkpoint is quantized or is not Qwen2; model loading errors propagate.
    """
    from mlx_lm.models.cache import make_prompt_cache
    from mlx_lm.utils import load_model

    model, config = load_model(snapshot)
    if config["model_type"] != "qwen2" or config.get("quantization"):
        raise ValueError("benchmark expects a Qwen2 checkpoint with unquantized weights")
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    head = model.model.embed_tokens.as_linear if model.args.tie_word_embeddings else model.lm_head

    class NativeDecoder:
        def prefill(self, prompt):
            """Reset the native prompt cache and run prefill.

            Inputs:
                self: Instance providing the state and behavior described by this method.
                prompt: Flat prompt token-ID sequence.

            Output:
                mx.array: Vocabulary logits at the final prompt position.

            Side effects:
                self.cache: Replaced with fresh per-layer MLX-LM cache objects.
            """
            self.cache = make_prompt_cache(model)
            return self.logits(prompt)

        def step(self, token, position):
            """Advance the native decoder by one token.

            Inputs:
                self: Instance providing the state and behavior described by this method.
                token: Previously selected token ID to consume.
                position: Absolute decode position; unused because native cache objects track
                    their own positions.

            Output:
                mx.array: Vocabulary logits predicting the next token.
            """
            return self.logits([token])

        def logits(self, tokens):
            """Compute final-token logits while advancing native cache state.

            Inputs:
                self: Instance providing the state and behavior described by this method.
                tokens: Flat token-ID sequence appended to the current native cache.

            Output:
                mx.array: Final-position vocabulary logits; earlier positions are not projected.
            """
            hidden = model.model(mx.array([tokens]), cache=self.cache)
            # Like the exported graphs, project only the final hidden state.
            return head(hidden[:, -1:, :])[0, 0]

    return NativeDecoder()


def measure(decoder, prompt, count):
    """Time first-token latency and subsequent cached greedy decoding.

    Inputs:
        decoder: Native or saved decoder exposing prefill(prompt) and step(token, position).
        prompt: Nonempty flat token-ID prompt sequence.
        count: Number of greedy tokens to measure; caller must supply at least two.

    Output:
        generated: List of exactly count selected token IDs; EOS does not stop this benchmark.
        first_token_seconds: Elapsed prefill and first-token selection time.
        decode_tokens_per_second: Rate for the remaining count - 1 token steps.

    Side effects:
        decoder: Prefill resets cache, then decode advances it; token host reads synchronize
            execution.
    """
    start = perf_counter()
    token = mx.argmax(decoder.prefill(prompt)).item()
    first = perf_counter()
    generated = [token]
    for position in range(len(prompt), len(prompt) + count - 1):
        token = mx.argmax(decoder.step(token, position)).item()
        generated.append(token)
    return generated, first - start, (count - 1) / (perf_counter() - first)


def main(argv=None):
    """Benchmark greedy prefill/decode latency and throughput for the selected backend.

    Inputs:
        argv: Command-line argument strings excluding the executable name; None reads process
            arguments.

    Output:
        None: Prints JSON measurements and generated IDs; does not return benchmark data.
        Help/invalid arguments: argparse exits via SystemExit; failed execution propagates its
            error.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--saved", type=Path)
    backend.add_argument("--native-snapshot", type=Path)
    parser.add_argument("--prompt-length", type=int, required=True)
    parser.add_argument("--prompt-ids", type=Path, help="Optional JSON array of prompt token IDs")
    parser.add_argument("--new-tokens", type=int, default=32)
    parser.add_argument("--trials", type=int, default=5)
    parser.add_argument(
        "--sync-decode", action="store_true",
        help="Wait for saved-graph logits and cache before selecting each decode token",
    )
    args = parser.parse_args(argv)
    if args.prompt_length < 1 or args.new_tokens < 2 or args.trials < 1:
        parser.error("need a positive prompt length and trial count, and at least two new tokens")
    if args.sync_decode and not args.saved:
        parser.error("--sync-decode requires --saved")
    if args.prompt_ids:
        prompt = json.loads(args.prompt_ids.read_text())
        if not isinstance(prompt, list) or len(prompt) != args.prompt_length or any(
            type(token) is not int or token < 0 for token in prompt
        ):
            parser.error("prompt IDs must be a JSON array of nonnegative integers of the requested length")
    else:
        pattern = (17, 42, 7, 239, 4, 13, 106, 72)
        prompt = [pattern[i % len(pattern)] for i in range(args.prompt_length)]
    if not mx.metal.is_available():
        raise RuntimeError("benchmark requires a Metal GPU")
    with mx.stream(mx.gpu):
        if args.saved:
            decoder, metadata = load_decoder(args.saved, sync_decode=args.sync_decode)
            if len(prompt) != metadata["prompt_length"]:
                parser.error("prompt length must match the saved prefill graph")
            if len(prompt) + args.new_tokens - 1 > metadata["capacity"]:
                parser.error("requested decoding exceeds the saved cache capacity")
            if decoder.prefix_position_range and len(prompt) + args.new_tokens - 1 > decoder.prefix_position_range[1]:
                parser.error("requested decoding exceeds the saved prefix traces")
            label = "saved-mlx"
        else:
            decoder = native_decoder(args.native_snapshot)
            label = f"mlx-lm-{version('mlx-lm')}"
        # Warm up each path and its GPU kernels. Every trial starts with an empty cache.
        expected, _, _ = measure(decoder, prompt, args.new_tokens)
        trials = []
        for _ in range(args.trials):
            tokens, first, rate = measure(decoder, prompt, args.new_tokens)
            if tokens != expected:
                raise RuntimeError("greedy output changed between benchmark trials")
            trials.append((first * 1000, rate))
    result = {
        "backend": label, "prompt_tokens": len(prompt), "new_tokens": args.new_tokens,
        "trials": args.trials, "median_first_token_ms": median(row[0] for row in trials),
        "median_decode_tokens_per_second": median(row[1] for row in trials),
        "generated_token_ids": expected,
    }
    if args.saved:
        result["offline_build_seconds"] = metadata["build_seconds"]
        result["cache_capacity"] = metadata["capacity"]
        result["prefix_position_range"] = metadata.get("prefix_position_range")
        result["sync_decode"] = args.sync_decode
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
