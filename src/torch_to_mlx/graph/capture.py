"""Capture an inference graph with the PyTorch export API."""

import torch


def capture(module, inputs):
    """Capture fixed-shape inference using the same settings for every model."""
    with torch.no_grad():
        return torch.export.export(module, inputs, strict=True)
