"""Inspect tensor shape and dtype independently of replacement eligibility."""

from __future__ import annotations

import torch
from torch.fx import Node

from .types import Shape


def tensor_shape(node: object) -> Shape | None:
    """Return a static shape with positive extents, regardless of tensor dtype.  Scalar tensors
        return (). Symbolic or zero extents remain ineligible for shape-dependent matching that
        expects concrete, nonempty tensor dimensions.

    Inputs:
        node: Candidate FX node whose meta["val"] may describe a tensor.

    Output:
        Shape: Concrete positive axis extents; () represents a scalar tensor.
        None: Not a tensor node, missing metadata, symbolic dimensions, or zero/nonpositive
            extents.
    """
    value = node.meta.get("val") if isinstance(node, Node) else None
    if isinstance(value, torch.Tensor):
        shape = tuple(value.shape)
        if all(type(dim) is int and dim > 0 for dim in shape):
            return shape
    return None


def tensor_dtype(node: object) -> torch.dtype | None:
    """Read a tensor's dtype even when its shape is symbolic or empty.

    Inputs:
        node: Candidate FX node whose meta["val"] may describe a tensor.

    Output:
        torch.dtype: Tensor dtype, including tensors with symbolic or empty shapes.
        None: Candidate is not an FX node with tensor-valued metadata.
    """
    value = node.meta.get("val") if isinstance(node, Node) else None
    return value.dtype if isinstance(value, torch.Tensor) else None
