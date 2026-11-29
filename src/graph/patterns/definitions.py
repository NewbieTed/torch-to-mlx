"""Executable mathematical patterns and their tracing inputs.

Scalar inputs are traced as scalar tensors so export keeps them as placeholders.
During matching they can bind to a model's literal constants as well as nodes.
"""

from dataclasses import dataclass
from typing import Callable

import torch


@dataclass(frozen=True)
class Definition:
    name: str
    function: Callable
    examples: tuple[torch.Tensor, ...]


def rms_norm(x, weight, epsilon):
    squared = x.square()
    mean_square = squared.mean(dim=-1, keepdim=True)
    inverse_rms = torch.rsqrt(mean_square + epsilon)
    normalized = x * inverse_rms
    return normalized * weight


def definitions():
    return (
        Definition("rms_norm", rms_norm, (
            torch.zeros(2, 3, 8), torch.ones(8), torch.tensor(1e-5),
        )),
    )
