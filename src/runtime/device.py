"""Check access to the Apple GPU used by the runtime."""

import numpy as np


def check_metal_gpu():
    """Verify GPU access with an evaluated MLX matrix-product probe.

    Inputs:
        None: Takes no explicit arguments.

    Output:
        None: Metal is available and a small GPU matrix product matches its expected value.

    Errors:
        RuntimeError: Metal is unavailable or the probe result is incorrect; MLX initialization
            errors may also propagate.

    Side effects:
        stdout: Prints a success message after the probe passes.
    """
    import mlx.core as mx

    if not mx.metal.is_available():
        raise RuntimeError("MLX cannot access a Metal GPU in this process")
    with mx.stream(mx.gpu):
        sample = mx.ones((2, 2), dtype=mx.float32)
        probe = sample @ sample
        mx.eval(probe)
        if not np.array_equal(np.asarray(probe), np.full((2, 2), 2, dtype=np.float32)):
            raise RuntimeError("MLX GPU probe returned an unexpected result")
    print("MLX Metal GPU probe passed", flush=True)
