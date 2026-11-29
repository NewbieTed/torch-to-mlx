"""Build a self-contained MLX archive from an autoregressive decoder adapter."""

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
    """Write one archive for the fixed prompt shape and its supported decode shapes.

    The manifest records how to prepare inputs for the traces. Stage the
    archive and manifest together so a failed capture leaves no partial artifact.
    """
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
        "graph_archive": "model.mlxfn",
    }
    prompt = [0] * prompt_length  # Example token IDs supply the input shape for tracing.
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
        prompt_inputs = prefill_inputs(prompt, implicit_causal=decoder.implicit_causal_prefill)
        prefill = decoder.export_prefill(prompt_inputs)
        manifest["prefill_fused_attention_sites"] = prefill.fused_attention_count
        manifest["prefill_causal_attention_sites"] = prefill.causal_attention_count
        manifest["prefill_transformer_fusions"] = prefill.transformer_fusion_counts
        # Get the cache shapes via the actual prefill graph.
        runtime = MlxDecoder(
            capacity, prefill_graph=prefill, implicit_causal_prefill=decoder.implicit_causal_prefill,
        )
        runtime.prefill(prompt)
        decoder.cache = runtime.cache
        del runtime
        inputs = decode_inputs(0, prompt_length, capacity, active_prefix=active_prefix)
        decode = decoder.export_decode(inputs, active_prefix=active_prefix)
        if active_prefix and (
            decode.fused_attention_count != decoder.adapter.num_layers
            or len(decode.prefix_selects) != 2 * decoder.adapter.num_layers
        ):
            raise RuntimeError("active-prefix export requires fused attention and KV slices in every layer")
        manifest["decode_fused_attention_sites"] = decode.fused_attention_count
        manifest["decode_transformer_fusions"] = decode.transformer_fusion_counts

        def graph(*inputs):
            # Decode also receives the previous KV tensors, so its signature
            # is distinct from prefill even when the prompt is one token.
            if len(inputs) == len(prompt_inputs):  # Dispatch by argument count while tracing the archive.
                return prefill(*inputs)
            return decode(*inputs)

        if active_prefix:
            first = prompt_length
            end = min(capacity, first + prefix_decode_steps)
            manifest["prefix_position_range"] = [first, end]
        # One export session preserves the shared parameter arrays across all traces.
        with mx.exporter(str(directory / manifest["graph_archive"]), graph) as exporter:
            exporter(*map(mx.array, prompt_inputs))
            if active_prefix:
                # Trace each visible length while sharing the same capacity and weight arrays.
                for position in range(first, end):
                    inputs = decode_inputs(0, position, capacity, active_prefix=True)
                    exporter(*map(mx.array, inputs), *decoder.cache)
            else:
                exporter(*map(mx.array, inputs), *decoder.cache)
        manifest["build_seconds"] = perf_counter() - start
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        directory.rename(output)  # Publish after the archive and manifest are both complete.
    return manifest
