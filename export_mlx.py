"""Build saved MLX prefill and decode graphs for a fixed prompt length and capacity."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import mlx.core as mx

from forward import MODEL_ID, MODEL_REVISION, check_metal_gpu, load_model
from kv_cache import CachedDecoder
from mlx_decode import MlxDecoder, decode_inputs, prefill_inputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prompt-length", type=int, required=True)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--tiny-random", action="store_true")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--no-attention-fusion", action="store_true")
    parser.add_argument("--no-transformer-fusion", action="store_true")
    parser.add_argument("--explicit-prefill-mask", action="store_true", help="Pass a dense prefill mask")
    parser.add_argument("--no-bias-fusion", action="store_true", help="Apply linear bias after matmul")
    parser.add_argument("--active-prefix", action="store_true", help="Try unmasked attention over populated cache slots")
    parser.add_argument("--prefix-decode-steps", type=int, default=31, help="Number of prefix lengths to save")
    args = parser.parse_args()
    if not 0 < args.prompt_length < args.capacity:
        parser.error("capacity must exceed the positive prompt length")
    if args.output.exists():
        parser.error("output directory already exists")
    if args.active_prefix and args.no_attention_fusion:
        parser.error("--active-prefix requires attention fusion")
    if args.prefix_decode_steps < 1:
        parser.error("--prefix-decode-steps must be positive")
    check_metal_gpu()
    model = load_model(tiny_random=args.tiny_random, local_files_only=args.local_files_only)
    if args.capacity > model.config.max_position_embeddings:
        parser.error("capacity exceeds the model's maximum position count")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": "tiny-random" if args.tiny_random else MODEL_ID,
        "revision": None if args.tiny_random else MODEL_REVISION,
        "prompt_length": args.prompt_length, "capacity": args.capacity, "dtype": "float32",
    }
    prompt = [0] * args.prompt_length
    with TemporaryDirectory(dir=args.output.parent) as tmp, mx.stream(mx.gpu):
        directory = Path(tmp) / "artifact"
        directory.mkdir()
        start = perf_counter()
        decoder = CachedDecoder(
            model, args.capacity, optimize_attention=not args.no_attention_fusion,
            optimize_transformer=not args.no_transformer_fusion,
            implicit_causal_prefill=not args.explicit_prefill_mask,
            optimize_bias=not args.no_bias_fusion,
        )
        manifest["implicit_causal_prefill"] = decoder.implicit_causal_prefill
        manifest["bias_fusion"] = decoder.optimize_bias
        inputs = prefill_inputs(prompt, implicit_causal=decoder.implicit_causal_prefill)
        prefill = decoder.export_prefill(inputs)
        manifest["prefill_fused_attention_sites"] = prefill.fused_attention_count
        manifest["prefill_causal_attention_sites"] = prefill.causal_attention_count
        manifest["prefill_transformer_fusions"] = prefill.transformer_fusion_counts
        mx.export_function(
            str(directory / "prefill.mlxfn"), prefill, *map(mx.array, inputs)
        )
        # Get the cache shapes via the actual prefill graph.
        runtime = MlxDecoder(
            args.capacity, prefill_graph=prefill, implicit_causal_prefill=decoder.implicit_causal_prefill,
        )
        runtime.prefill(prompt)
        decoder.cache = runtime.cache
        del runtime, prefill
        inputs = decode_inputs(0, args.prompt_length, args.capacity, active_prefix=args.active_prefix)
        decode = decoder.export_decode(inputs, active_prefix=args.active_prefix)
        if args.active_prefix and (
            decode.fused_attention_count != model.config.num_hidden_layers
            or len(decode.prefix_selects) != 2 * model.config.num_hidden_layers
        ):
            raise RuntimeError("active-prefix export requires fused attention and KV slices in every layer")
        manifest["decode_fused_attention_sites"] = decode.fused_attention_count
        manifest["decode_transformer_fusions"] = decode.transformer_fusion_counts
        path = str(directory / "decode.mlxfn")
        if args.active_prefix:
            first = args.prompt_length
            end = min(args.capacity, first + args.prefix_decode_steps)
            manifest["prefix_position_range"] = [first, end]
            # Fixed traces retain fused Metal kernels. One exporter shares the
            # captured weights across all prefix lengths.
            with mx.exporter(path, decode) as exporter:
                for position in range(first, end):
                    inputs = decode_inputs(0, position, args.capacity, active_prefix=True)
                    exporter(*map(mx.array, inputs), *decoder.cache)
        else:
            mx.export_function(path, decode, *map(mx.array, inputs), *decoder.cache)
        manifest["build_seconds"] = perf_counter() - start
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        directory.rename(args.output)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
