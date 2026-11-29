"""Shared graph values, serialized record schemas, and rewrite contracts."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, TypedDict

import torch
from torch.fx import Node

if TYPE_CHECKING:
    import mlx.core as mx


type Shape = tuple[int, ...]
type Scalar = bool | int | float | str | None
type NumericScalar = bool | int | float
type MlxOperand = mx.array | NumericScalar
type LoweredValue = (
    mx.array | Scalar | torch.dtype | torch.device | torch.layout | torch.memory_format
    | tuple[LoweredValue, ...] | list[LoweredValue] | dict[str, LoweredValue]
)
type Lowering = Callable[..., LoweredValue]
type FxValue = (
    Node | Scalar | torch.dtype | torch.device | torch.layout | torch.memory_format
    | list[FxValue] | tuple[FxValue, ...] | dict[str, FxValue]
)
type JsonValue = Scalar | list[JsonValue] | tuple[JsonValue, ...] | dict[str, JsonValue]


class NodeReference(TypedDict):
    """An edge to another node in a serialized pattern graph."""

    node: str


type PatternArgument = Scalar | NodeReference | list[PatternArgument]


class PatternRecord(TypedDict):
    """Common node fields and the fields supplied by each node kind.

    Placeholders supply input. Calls supply target, args, and kwargs. Outputs
    supply args. Tensor-valued nodes have rank, and shape calls set expression.
    """

    name: str
    op: Literal["placeholder", "call_function", "output"]
    input: NotRequired[str]
    target: NotRequired[str]
    args: NotRequired[list[PatternArgument]]
    kwargs: NotRequired[dict[str, PatternArgument]]
    rank: NotRequired[int]
    expression: NotRequired[bool]


type PatternGraph = list[PatternRecord]


class PatternCache(TypedDict):
    format: int
    fingerprint: str
    checksum: str
    graph: PatternGraph


class ManifestEntry(TypedDict):
    fingerprint: str
    file: str


class PatternManifest(TypedDict):
    format: int
    patterns: dict[str, ManifestEntry]


# Binding keys are serialized node names. Capture keys are the parameters of the
# mathematical pattern function, such as x/weight/epsilon for RMSNorm.
type Bindings = dict[str, FxValue]
type Captures = dict[str, FxValue]
type PatternMatch = tuple[Captures, tuple[Node, ...]]
type ConstantBuffers = Mapping[str, torch.Tensor]
type FusionCounts = dict[str, int]  # Replacement callable name -> number of substituted sites.
type RewriteMatch = tuple[tuple[FxValue, ...], Sequence[Node]]
type RewriteRule = tuple[Callable[[Node], RewriteMatch | None], Callable[..., mx.array]]
type PatternRewriteRule = tuple[Callable[..., RewriteMatch | None], Callable[..., mx.array]]
type AttentionArguments = tuple[Node, Node, Node, float, Node | None]
type AttentionRewriteMatch = tuple[AttentionArguments, Sequence[Node]]
type ArgumentPairs = list[tuple[PatternArgument, FxValue]]


class AttentionCaptures(TypedDict):
    query: Node
    key: Node
    value: Node
    scale: float
    mask: Node | None
    repeated_key: Node
    repeated_value: Node


class PatternMatcher(Protocol):
    def match(self, node: FxValue, *, inputs: Mapping[str, FxValue] | None = None) -> PatternMatch | None: ...


type PatternSet = Mapping[str, PatternMatcher]  # Registered pattern name -> prepared graph matcher.
type PatternFunction = Callable[..., torch.Tensor]
type DimensionMap = Mapping[int, torch.export.Dim | int | None]
type ShapeSpec = DimensionMap | tuple[ShapeSpec, ...] | list[ShapeSpec] | Mapping[str, ShapeSpec] | None
type DynamicShapes = dict[str, ShapeSpec] | tuple[ShapeSpec, ...] | list[ShapeSpec] | None


class AllocationOptions(TypedDict, total=False):
    """Keyword arguments accepted by the one-bound arange lowering."""

    dtype: torch.dtype | None
    layout: torch.layout | None
    device: torch.device | None
    pin_memory: bool | None


class MetalKernel(Protocol):
    def __call__(
        self, *, inputs: Sequence[mx.array | int | float], output_shapes: Sequence[Shape],
        output_dtypes: Sequence[mx.Dtype], grid: tuple[int, int, int], threadgroup: tuple[int, int, int],
    ) -> list[mx.array]: ...
