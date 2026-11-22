"""Build self-contained MLX files from an autoregressive decoder adapter."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import mlx.core as mx

from ..runtime.decoder import MlxDecoder, decode_inputs, prefill_inputs
from .decoder import CachedDecoder


def build_artifact(
    model, output, *, prompt_length, capacity, model_id, revision=None,
    optimize_attention=True, optimize_transformer=True, implicit_causal_prefill=True,
    optimize_bias=True, active_prefix=False, prefix_decode_steps=31,
):
    """Export prefill and decode together and publish them only after both succeed."""
    output = Path(output)
    if output.exists():
        raise ValueError("output directory already exists")
    if not 0 < prompt_length < capacity <= model.config.max_position_embeddings:
        raise ValueError("prompt length and capacity must fit the model's context")
    if active_prefix and (not optimize_attention or prefix_decode_steps < 1):
        raise ValueError("active-prefix export requires attention fusion and positive decode steps")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": model_id,
        "revision": revision,
        "prompt_length": prompt_length, "capacity": capacity, "dtype": "float32",
    }
    prompt = [0] * prompt_length
    with TemporaryDirectory(dir=output.parent) as tmp, mx.stream(mx.gpu):
        directory = Path(tmp) / "artifact"
        directory.mkdir()
        start = perf_counter()
        decoder = CachedDecoder(
            model, capacity, optimize_attention=optimize_attention,
            optimize_transformer=optimize_transformer,
            implicit_causal_prefill=implicit_causal_prefill,
            optimize_bias=optimize_bias,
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
            capacity, prefill_graph=prefill, implicit_causal_prefill=decoder.implicit_causal_prefill,
        )
        runtime.prefill(prompt)
        decoder.cache = runtime.cache
        del runtime, prefill
        inputs = decode_inputs(0, prompt_length, capacity, active_prefix=active_prefix)
        decode = decoder.export_decode(inputs, active_prefix=active_prefix)
        if active_prefix and (
            decode.fused_attention_count != decoder.adapter.num_layers
            or len(decode.prefix_selects) != 2 * decoder.adapter.num_layers
        ):
            raise RuntimeError("active-prefix export requires fused attention and KV slices in every layer")
        manifest["decode_fused_attention_sites"] = decode.fused_attention_count
        manifest["decode_transformer_fusions"] = decode.transformer_fusion_counts
        path = str(directory / "decode.mlxfn")
        if active_prefix:
            first = prompt_length
            end = min(capacity, first + prefix_decode_steps)
            manifest["prefix_position_range"] = [first, end]
            # Fixed traces retain fused Metal kernels. One exporter shares the
            # captured weights across all prefix lengths.
            with mx.exporter(path, decode) as exporter:
                for position in range(first, end):
                    inputs = decode_inputs(0, position, capacity, active_prefix=True)
                    exporter(*map(mx.array, inputs), *decoder.cache)
        else:
            mx.export_function(path, decode, *map(mx.array, inputs), *decoder.cache)
        manifest["build_seconds"] = perf_counter() - start
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        directory.rename(output)
    return manifest
