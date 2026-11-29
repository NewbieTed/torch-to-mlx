"""Capture an inference graph with the PyTorch export API."""

from __future__ import annotations

import torch

from .types import DynamicShapes


def capture(
    module: torch.nn.Module,
    inputs: tuple[torch.Tensor, ...],
    *,
    dynamic_shapes: DynamicShapes = None,
) -> torch.export.ExportedProgram:
    """Export inference with one set of capture settings for models and patterns.

    Model callers supply fixed examples. Pattern builders can declare symbolic
    dimensions so the pattern retains shape expressions such as width // 2.
    """
    with torch.no_grad():
        return torch.export.export(module, inputs, strict=True, dynamic_shapes=dynamic_shapes)
