"""Executable mathematical patterns and their tracing inputs.

Scalar inputs are traced as scalar tensors so export keeps them as placeholders.
During matching they can bind to a model's literal constants as well as nodes.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..types import PatternFn, ShapeSpec


@dataclass(frozen=True)
class Definition:
    """Register a mathematical function with concrete and optional symbolic inputs.

    Examples supply export's tensor ranks and dtypes. Symbolic dimensions retain
    shape arithmetic, whose values are resolved from the model during matching.
    """
    name: str
    function: PatternFn
    examples: tuple[torch.Tensor, ...]
    dynamic_shapes: tuple[ShapeSpec, ...] | None = None


def rms_norm(x: torch.Tensor, weight: torch.Tensor, epsilon: torch.Tensor) -> torch.Tensor:
    """Normalize each last-axis feature vector, then apply its learned scale.

    Inputs:
        x: PyTorch feature tensor normalized along its final axis.
        weight: Learned per-feature scale tensor.
        epsilon: Scalar tensor keeping epsilon as a placeholder during export.

    Output:
        torch.Tensor: Weighted RMS-normalized features with x.shape.
        Tracing: Returns a PyTorch tensor; this function defines the source template, not an MLX
            replacement.
    """
    squared = x.square()
    mean_square = squared.mean(dim=-1, keepdim=True)
    inverse_rms = torch.rsqrt(mean_square + epsilon)
    normalized = x * inverse_rms
    return normalized * weight


def swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Apply SiLU to the gate and multiply the corresponding up-projection values.

    Inputs:
        gate: PyTorch gating tensor.
        up: PyTorch up-projection values multiplied by the activated gate.

    Output:
        torch.Tensor: Elementwise SiLU(gate) * up with broadcast result shape.
        Tracing: Returns a PyTorch tensor; this function defines the source template, not an MLX
            replacement.
    """
    return torch.nn.functional.silu(gate) * up


def rotary_half(x: torch.Tensor, cosines: torch.Tensor, sines: torch.Tensor) -> torch.Tensor:
    """Describe half-vector RoPE rotation with externally computed angle tables.

    Inputs:
        x: PyTorch tensor whose final feature axis is divided into two halves.
        cosines: Broadcastable precomputed cosine table.
        sines: Broadcastable precomputed sine table.

    Output:
        torch.Tensor: x * cosines + rotated_half(x) * sines.
        Tracing: Returns a PyTorch tensor; this function defines the source template, not an MLX
            replacement.
    """
    half = x.shape[-1] // 2
    rotated = torch.cat((-x[..., half:], x[..., :half]), dim=-1)
    return x * cosines + rotated * sines


def softcap_mask(scores: torch.Tensor, mask: torch.Tensor, cap: torch.Tensor) -> torch.Tensor:
    """Bound scores smoothly before adding the attention mask.

    Inputs:
        scores: PyTorch attention scores.
        mask: Broadcastable additive attention mask.
        cap: Scalar tensor controlling the smooth cap and captured as a pattern input.

    Output:
        torch.Tensor: tanh(scores / cap) * cap + mask.
        Tracing: Returns a PyTorch tensor; this function defines the source template, not an MLX
            replacement.
    """
    return torch.tanh(scores / cap) * cap + mask


def masked_attention(scores: torch.Tensor, mask: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Describe the attention tail with an additive mask and last-axis softmax.

    Inputs:
        scores: PyTorch attention scores before additive masking.
        mask: Broadcastable additive score mask.
        value: PyTorch values multiplied by the softmax probabilities.

    Output:
        torch.Tensor: softmax(scores + mask, dim=-1) @ value.
        Tracing: Returns a PyTorch tensor; this function defines the source template, not an MLX
            replacement.
    """
    return torch.softmax(scores + mask, dim=-1) @ value


def unmasked_attention(scores: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Describe the attention tail when its visible keys need no explicit mask.

    Inputs:
        scores: PyTorch scores normalized along their last axis.
        value: PyTorch values multiplied by the probabilities.

    Output:
        torch.Tensor: softmax(scores, dim=-1) @ value.
        Tracing: Returns a PyTorch tensor; this function defines the source template, not an MLX
            replacement.
    """
    return torch.softmax(scores, dim=-1) @ value


def query_key(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    """Form attention scores by contracting query and key feature dimensions.

    Inputs:
        query: PyTorch query tensor.
        key: PyTorch key tensor whose last two axes are transposed.

    Output:
        torch.Tensor: Query/key scores from query @ key.transpose(-1, -2).
        Tracing: Returns a PyTorch tensor; this function defines the source template, not an MLX
            replacement.
    """
    return query @ key.transpose(-1, -2)


def score_multiply(scores: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Capture one multiplicative factor in a potentially longer scaling chain.

    Inputs:
        scores: PyTorch score tensor or inner scaling-chain result.
        scale: Scalar tensor multiplier/divisor retained as a template input.

    Output:
        torch.Tensor: scores * scale; constant validity is checked during attention selection.
        Tracing: Returns a PyTorch tensor; this function defines the source template, not an MLX
            replacement.
    """
    return scores * scale


def score_divide(scores: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Capture one divisor while keeping its value available for validation.

    Inputs:
        scores: PyTorch score tensor or inner scaling-chain result.
        scale: Scalar tensor multiplier/divisor retained as a template input.

    Output:
        torch.Tensor: scores / scale; constant validity is checked during attention selection.
        Tracing: Returns a PyTorch tensor; this function defines the source template, not an MLX
            replacement.
    """
    return scores / scale


def repeat_kv(source: torch.Tensor, query: torch.Tensor) -> torch.Tensor:
    """Describe contiguous KV-head repetition using the query's head ratio.

    Inputs:
        source: PyTorch KV tensor [batch, kv_heads, tokens, width].
        query: PyTorch query tensor whose head count determines the repetition factor.

    Output:
        torch.Tensor: KV tensor with each head repeated contiguously to the query head count.
        Tracing: Returns a PyTorch tensor; this function defines the source template, not an MLX
            replacement.
    """
    batch, heads, length, width = source.shape
    groups = query.shape[1] // heads
    expanded = source.unsqueeze(2).expand(batch, heads, groups, length, width)
    return expanded.reshape(batch, heads * groups, length, width)


def definitions() -> tuple[Definition, ...]:
    """Create the complete catalog used by each incremental build preflight.

    Inputs:
        None: Takes no explicit arguments.

    Output:
        tuple[Definition, ...]: Complete catalog of ten patterns with tracing examples and
            optional symbolic dimensions.
    """
    # Dimension bounds make tracing well-defined. Replacement checks and evaluated
    # shape expressions determine which concrete model shapes can use each kernel.
    batch = torch.export.Dim("batch", min=1, max=16)
    length = torch.export.Dim("length", min=1, max=4096)
    width = torch.export.Dim("width", min=2, max=512)
    half = torch.export.Dim("half", min=1, max=256)
    heads = torch.export.Dim("heads", min=1, max=32)
    kv_heads = torch.export.Dim("kv_heads", min=1, max=4)
    query_heads = torch.export.Dim("query_heads", min=8, max=64)
    q = torch.zeros(2, 8, 3, 8)
    k = torch.zeros(2, 2, 5, 8)
    scores = torch.zeros(2, 8, 3, 5)
    mask = torch.zeros(2, 1, 3, 5)
    value = torch.zeros(2, 8, 5, 8)
    return (
        Definition("rms_norm", rms_norm, (
            torch.zeros(2, 3, 8), torch.ones(8), torch.tensor(1e-5),
        )),
        Definition("swiglu", swiglu, (torch.zeros(2, 3), torch.ones(2, 3))),
        Definition("rotary_half", rotary_half, (
            torch.zeros(2, 3, 5, 8), torch.ones(2, 1, 5, 8), torch.ones(2, 1, 5, 8),
        ), (
            {0: batch, 1: heads, 2: length, 3: 2 * half},
            {0: batch, 2: length, 3: 2 * half}, {0: batch, 2: length, 3: 2 * half},
        )),
        Definition("softcap_mask", softcap_mask, (scores, mask, torch.tensor(50.0))),
        Definition("masked_attention", masked_attention, (scores, mask, value)),
        Definition("unmasked_attention", unmasked_attention, (scores, value)),
        Definition("query_key", query_key, (q, torch.zeros(2, 8, 5, 8))),
        Definition("score_multiply", score_multiply, (scores, torch.tensor(0.125))),
        Definition("score_divide", score_divide, (scores, torch.tensor(8.0))),
        Definition("repeat_kv", repeat_kv, (k, q), (
            {0: batch, 1: kv_heads, 2: length, 3: width},
            {0: batch, 1: query_heads, 3: width},
        )),
    )
