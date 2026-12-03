"""Build MLX prefill and decode artifacts."""

import argparse
import json
from pathlib import Path

from ..conversion.artifacts import build_artifact
from ..models.qwen2 import MODEL_ID, MODEL_REVISION, load_model
from ..runtime.device import check_metal_gpu


def main(argv=None):
    """Build a saved MLX decoder artifact from command-line options.

    Inputs:
        argv: Command-line argument strings excluding the executable name; None reads process
            arguments.

    Output:
        None: Writes the artifact and prints its JSON manifest.
        Help/invalid arguments: argparse exits via SystemExit; failed execution propagates its
            error.
    """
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
    args = parser.parse_args(argv)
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

    manifest = build_artifact(
        model, args.output, prompt_length=args.prompt_length, capacity=args.capacity,
        model_id="tiny-random" if args.tiny_random else MODEL_ID,
        revision=None if args.tiny_random else MODEL_REVISION,
        optimize_attention=not args.no_attention_fusion,
        optimize_transformer=not args.no_transformer_fusion,
        implicit_causal_prefill=not args.explicit_prefill_mask,
        optimize_bias=not args.no_bias_fusion,
        active_prefix=args.active_prefix, prefix_decode_steps=args.prefix_decode_steps,
    )
    print(json.dumps(manifest, indent=2))
