"""Capture an inference graph with the PyTorch export API."""

import torch


def capture(module, inputs, *, dynamic_shapes=None):
    """Export inference with one set of capture settings for models and patterns.

    Model callers supply fixed examples. Pattern builders can declare symbolic
    dimensions so the pattern retains shape expressions such as width // 2.
    """
    with torch.no_grad():
        return torch.export.export(module, inputs, strict=True, dynamic_shapes=dynamic_shapes)
