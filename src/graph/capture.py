"""Capture an inference graph with the PyTorch export API."""

import torch


def capture(module, inputs, *, dynamic_shapes=None):
    """Capture fixed-shape inference using the same settings for every model."""
    with torch.no_grad():
        return torch.export.export(module, inputs, strict=True, dynamic_shapes=dynamic_shapes)
