"""Export a Qwen forward pass and compare MLX GPU logits with PyTorch CPU logits."""

import argparse
from collections import Counter

import numpy as np
import torch

from ..conversion.validation import ATOL, RTOL
from ..graph.capture import capture
from ..models import adapter_for
from ..models.qwen2 import MODEL_ID, MODEL_REVISION, TOKEN_IDS, load_model
from ..runtime.device import check_metal_gpu


def gpu_logits(program, token_ids):
    """Run an exported logits graph on Metal and return host results.

    Inputs:
        program: Exported PyTorch logits graph lowered through MlxForward.
        token_ids: CPU PyTorch token-ID tensor matching the graph input signature.

    Output:
        np.ndarray: Materialized MLX GPU logits for host-side comparison.

    Errors:
        RuntimeError: Metal probe fails; unsupported graph and MLX errors propagate.
    """
    import mlx.core as mx

    from ..graph.executor import MlxForward

    check_metal_gpu()
    with mx.stream(mx.gpu):
        (logits,) = MlxForward(program)(mx.array(token_ids.numpy()))
        mx.eval(logits)
        return np.asarray(logits)


def main(argv=None):
    """Verify exported Qwen logits against PyTorch and optionally MLX.

    Inputs:
        argv: Command-line argument strings excluding the executable name; None reads process
            arguments.

    Output:
        None: Prints graph and comparison results; --export-only returns before GPU comparison.
        Help/invalid arguments: argparse exits via SystemExit; failed execution propagates its
            error.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-files-only", action="store_true", help="Use the cached official model")
    parser.add_argument("--export-only", action="store_true", help="Check the graph in PyTorch without MLX")
    parser.add_argument("--tiny-random", action="store_true", help="Use a tiny random model for offline checks")
    args = parser.parse_args(argv)

    label = "tiny randomly initialized Qwen2" if args.tiny_random else f"{MODEL_ID}@{MODEL_REVISION}"
    print(f"Model: {label}", flush=True)
    model = load_model(tiny_random=args.tiny_random, local_files_only=args.local_files_only)
    token_ids = torch.tensor([TOKEN_IDS], dtype=torch.long)
    print(f"Input shape: {tuple(token_ids.shape)}", flush=True)
    with torch.no_grad():
        reference = model(input_ids=token_ids, use_cache=False).logits
        wrapper = adapter_for(model).logits_forward(len(TOKEN_IDS))
        program = capture(wrapper, (token_ids,))
        exported = program.module()(token_ids)
        torch.testing.assert_close(exported, reference, atol=ATOL, rtol=RTOL)

    operators = Counter(str(node.target) for node in program.graph.nodes if node.op == "call_function")
    print(f"PyTorch export matched eager logits {tuple(reference.shape)}")
    print(f"Exported graph: {sum(operators.values())} calls, {len(operators)} unique operators", flush=True)
    if args.export_only:
        print("Export only: MLX GPU comparison skipped.")
        return

    actual = gpu_logits(program, token_ids)
    expected = reference.detach().numpy()
    if actual.shape != expected.shape or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise RuntimeError(f"invalid logits: MLX shape {actual.shape}, PyTorch shape {expected.shape}")
    print(f"Max absolute logits error: {np.max(np.abs(actual - expected)):.6g}")
    np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=RTOL)
    print(f"MLX GPU logits matched PyTorch CPU logits (atol={ATOL:g}, rtol={RTOL:g})")


if __name__ == "__main__":
    main()
