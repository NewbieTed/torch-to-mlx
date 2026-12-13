"""Shared graph values, serialized record schemas, and rewrite contracts."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Literal, NotRequired, Protocol, TypedDict

import torch
from torch.fx import Node

if TYPE_CHECKING:
    import mlx.core as mx


# Graph values, operator lowering, and pattern matching.

# Basic dimensions and literals shared by graph arguments and MLX lowerings.
# Shape lists concrete dimensions in axis order, with () representing a scalar.
# Scalar includes textual options and None. NumericScalar covers arithmetic values.
type Shape = tuple[
    int,  # One concrete dimension per axis; an empty tuple represents a scalar.
    ...,
]
type Scalar = bool | int | float | str | None
type NumericScalar = bool | int | float

# Arithmetic lowerings accept a whole MLX array or a numeric literal. MLX handles
# broadcasting when an operator combines these operands.
type MlxOperand = mx.array | NumericScalar

# LoweredValue describes concrete values after FX dependencies have been resolved.
# Nested containers preserve multi-output results and argument structures. Torch
# dtype/device/layout values carry captured options to the MLX implementation.
type LoweredValue = (
    mx.array | Scalar | torch.dtype | torch.device | torch.layout | torch.memory_format
    | tuple[
        LoweredValue,  # Resolved runtime values in positional order, including multiple outputs.
        ...,
    ]
    | list[LoweredValue]
    | dict[
        str,  # Name of an entry in a nested runtime argument or result.
        LoweredValue,  # Resolved runtime value, such as an MLX array or literal.
    ]
)
# One operator implementation. The ellipsis accommodates the different argument
# signatures of operations such as matmul, slicing, and tuple selection.
type LoweringFn = Callable[..., LoweredValue]

# FxValue describes arguments while they still belong to the FX graph. Node
# objects identify dependencies, and literals or nested containers supply options
# and collections of inputs. The executor resolves these to LoweredValue trees.
type FxValue = (
    Node | Scalar | torch.dtype | torch.device | torch.layout | torch.memory_format
    | list[FxValue]
    | tuple[
        FxValue,  # FX graph references or literals in positional order; not resolved MLX arrays.
        ...,
    ]
    | dict[
        str,  # Name of an entry in a nested graph argument.
        FxValue,  # FX graph reference, literal, or nested container awaiting resolution.
    ]
)
class NodeReference(TypedDict):
    """An edge to another node in a serialized pattern graph.

    The node field refers to a record's name, allowing shared dependencies to
    retain their identity when the graph is stored as JSON.
    """

    node: str  # Name of the serialized node referenced by this edge.


# Stored pattern arguments represent edges with NodeReference dictionaries and
# preserve nested argument sequences as lists. This is the cache's argument form.
type PatternArgument = Scalar | NodeReference | list[PatternArgument]


# Matching uses two views of the values it discovers. PatternNodeBindings maps serialized
# node names to model values throughout recursive matching, including internal
# operations. PatternInputBindings exposes the function parameters, such as x/weight/epsilon,
# to replacement selection. Both dictionaries contain values from the model graph.
type PatternNodeBindings = dict[
    str,  # Serialized template node name, including inputs and internal operations.
    FxValue,  # Corresponding model graph reference or literal discovered during matching.
]
type PatternInputBindings = dict[
    str,  # Mathematical pattern parameter name, such as x, weight, or epsilon.
    FxValue,  # Captured model graph reference or literal supplied to replacement selection.
]
# A successful match includes captures and the matched tensor-operation nodes.
# Nodes are ordered consumers first, including the pattern's output anchor.
type PatternMatch = tuple[
    PatternInputBindings,  # Pattern parameters mapped to model graph references or literals.
    tuple[
        Node,  # Matched original tensor-operation nodes, consumers first; includes the output anchor.
        ...,
    ],
]

# Source tensor contents available during conversion, indexed by exported
# placeholder name. The attention pass populates this map from exported buffers
# and tensor constants, such as stored scales or masks; model parameters are
# handled separately. It uses the contents to validate constant scales and exact
# causal masks before selecting a fused implementation. This is not a table of
# runtime activations or shape/dtype metadata: input-dependent tensor contents
# are unavailable here, even when their shapes and dtypes are known.
type SourceTensorMap = Mapping[
    str,  # Model graph placeholder name, not a pattern function parameter name.
    torch.Tensor,  # Concrete source tensor inspected during conversion, before MLX execution.
]
# Count the graph sites substituted by each replacement callable.
type FusionCounts = dict[
    str,  # Replacement callable name.
    int,  # Number of graph sites substituted with that callable.
]

# Replacement inputs and internal nodes eligible for cleanup. The rewriting engine
# replaces the output anchor itself, then removes unused internal nodes in order.
# These inputs still describe graph wiring: the engine inserts a replacement
# call referencing FX nodes and literals. Execution later resolves those inputs
# to LoweredValue objects, such as MLX arrays, before invoking the callable.
type RewriteMatch = tuple[
    tuple[
        FxValue,  # Positional graph references or literals wired into the replacement call.
        ...,
    ],
    Sequence[Node],  # Original internal nodes, consumers first; excludes the output anchor.
]
# Cleanup removes an internal node only when no remaining graph users need it.
# Registry entries pair a selector with its executable MLX implementation.
# RewriteRule selectors are ready to receive a candidate node. PatternRewriteRule
# selectors still need a prepared pattern bound to their additional arguments.
type RewriteRule = tuple[
    Callable[[Node], RewriteMatch | None],  # Inspect a candidate FX node and select wiring/cleanup nodes.
    Callable[..., mx.array],  # MLX implementation called with resolved values during execution.
]
type PatternRewriteRule = tuple[
    Callable[..., RewriteMatch | None],  # Selector requiring a prepared pattern before use as a rule.
    Callable[..., mx.array],  # MLX implementation called with resolved values during execution.
]

# Attention selection returns positional inputs in query/key/value/scale/mask
# order. Its specialized match pairs those inputs with internal nodes for cleanup.
type AttentionArguments = tuple[
    Node,  # Query tensor's FX graph reference.
    Node,  # Key tensor's FX graph reference.
    Node,  # Value tensor's FX graph reference.
    float,  # Constant score scale extracted during conversion.
    Node | None,  # Additive mask's FX graph reference, or no explicit mask.
]
type AttentionRewriteMatch = tuple[
    AttentionArguments,  # Graph references and scale wired into the fused attention call.
    Sequence[Node],  # Original internal nodes eligible for cleanup; excludes the output anchor.
]
# Temporary work list used during pattern matching, not a cache record or MLX
# execution argument list. Each pair aligns an expected serialized template
# argument with the corresponding candidate FX argument. Recursive comparison
# checks literals, follows node references, and carries shared input bindings.
type ArgumentPairs = list[
    tuple[
        PatternArgument,  # Expected argument from the serialized pattern template.
        FxValue,  # Candidate model graph reference, literal, or container to compare.
    ]
]


class AttentionInputBindings(TypedDict):
    """Values recognized by composing attention subpatterns.

    query/key/value are candidates for the fused operation. repeated_key and
    repeated_value retain the original score/value inputs so selection can check
    the grouped-head layout. scale combines constant factors, and mask holds an
    additive-mask node when present. These are graph nodes used during conversion.
    """

    query: Node  # Query graph reference selected for fused attention.
    key: Node  # Key graph reference before any matched KV-head repetition.
    value: Node  # Value graph reference before any matched KV-head repetition.
    scale: float  # Combined constant score scale extracted during conversion.
    mask: Node | None  # Additive mask graph reference, when present.
    repeated_key: Node  # Original score computation's key input, used to validate head layout.
    repeated_value: Node  # Original attention tail's value input, used to validate head layout.


class PatternMatcher(Protocol):
    """Structural interface consumed by rewrite selectors.

    Implementations recognize a computation and return captured values plus
    matched nodes. A prepared pattern set supplies these matchers to conversion.
    """

    def match(self, node: FxValue, *, inputs: Mapping[str, FxValue] | None = None) -> PatternMatch | None:
        """Try an anchor with optional prebound inputs for composing subpatterns.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            node: Candidate model FX value at the proposed template output.
            inputs: Optional pattern parameter names mapped to prebound FX references or
                literals.

        Output:
            PatternMatch: Input bindings and consumer-first matched tensor nodes, including the
                anchor.
            None: No complete match satisfies the template and prebound inputs.
        """
        ...


# The build preflight produces a named collection of ready-to-use matchers.
type PatternSet = Mapping[
    str,  # Registered mathematical pattern name.
    PatternMatcher,  # Prepared matcher used to recognize that pattern in the model graph.
]
class AllocationOptions(TypedDict, total=False):
    """Optional source-allocation keywords forwarded by the arange lowering.

    dtype controls result values. Layout, device, and pinning describe the
    captured source call and are checked before its MLX implementation runs.
    """

    dtype: torch.dtype | None  # Requested source dtype, forwarded to the MLX lowering.
    layout: torch.layout | None  # Captured source layout option checked by the lowering.
    device: torch.device | None  # Captured source device option checked by the lowering.
    pin_memory: bool | None  # Captured source pinning option checked by the lowering.


class MetalKernel(Protocol):
    """Callable interface used by our generated Metal kernels.

    Output shapes/dtypes describe returned arrays. grid and threadgroup describe
    the launch geometry. The actual callable is created by MLX's metal_kernel.
    """

    def __call__(
        self, *, inputs: Sequence[mx.array | int | float], output_shapes: Sequence[Shape],
        output_dtypes: Sequence[mx.Dtype],
        grid: tuple[
            int,  # Total grid extent along x.
            int,  # Total grid extent along y.
            int,  # Total grid extent along z.
        ],
        threadgroup: tuple[
            int,  # Threads per group along x.
            int,  # Threads per group along y.
            int,  # Threads per group along z.
        ],
    ) -> list[mx.array]:
        """Launch a kernel with tensor/scalar inputs and explicit output specifications.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            inputs: Resolved MLX arrays and scalar values in kernel input order.
            output_shapes: Concrete shape for each requested output buffer.
            output_dtypes: MLX dtype for each requested output buffer.
            grid: Total launch extents along x, y, and z.
            threadgroup: Threads per group along x, y, and z.

        Output:
            list[mx.array]: Output buffers in the declared kernel output order.
        """
        ...


# Pattern compilation, serialization, and cache schemas.

# Readable PyTorch calculation traced to build a mathematical pattern.
type PatternFn = Callable[..., torch.Tensor]

# Export shape declarations describe the tracing inputs. DimensionMap assigns
# individual axes symbolic Dim values, fixed integer extents, or None for static
# handling. ShapeSpec mirrors one input's nested structure. DynamicShapes wraps
# the complete declaration by input name or position, with None for fixed examples.
type DimensionMap = Mapping[
    int,  # Axis index within one tracing input tensor.
    torch.export.Dim | int | None,  # Symbolic dimension, fixed extent, or static handling.
]
type ShapeSpec = (
    DimensionMap
    | tuple[
        ShapeSpec,  # Shape declaration for each element of a tuple input.
        ...,
    ]
    | list[ShapeSpec]
    | Mapping[
        str,  # Key within a dictionary input.
        ShapeSpec,  # Shape declaration for the corresponding nested input.
    ]
    | None
)
type DynamicShapes = (
    dict[
        str,  # Traced function input name.
        ShapeSpec,  # Shape declaration for that input.
    ]
    | tuple[
        ShapeSpec,  # Shape declaration for each function input in positional order.
        ...,
    ]
    | list[ShapeSpec]
    | None
)

# Values accepted by cache fingerprinting's JSON serialization. Tuples and lists
# become JSON arrays, and dictionary keys are strings.
type JsonValue = (
    Scalar | list[JsonValue]
    | tuple[
        JsonValue,  # Ordered entries serialized as a JSON array.
        ...,
    ]
    | dict[
        str,  # JSON object key.
        JsonValue,  # Corresponding serializable value.
    ]
)


class BaseRecord(TypedDict):
    """Shared fields inherited by every serialized node kind.

    name identifies the node within its graph. ndim is available when export
    supplies tensor metadata and lets matching interpret axes relative to ndim.
    """

    name: str  # Graph-local identifier of this serialized node.
    ndim: NotRequired[int]  # Number of tensor dimensions, when export metadata supplies it.


class InputRecord(BaseRecord):
    """A capture boundary corresponding to a mathematical function parameter.

    input preserves a readable parameter name such as weight or epsilon, while
    the inherited name is export's graph-local identifier. The placeholder tag
    distinguishes this variant when narrowing a PatternRecord union.
    """

    op: Literal["placeholder"]  # Tag identifying a pattern input boundary.
    input: str  # Readable mathematical function parameter name.


class OperationRecord(BaseRecord):
    """A call with a required target and complete positional/keyword arguments.

    target names an ATen overload or a whitelisted integer shape operator.
    Arguments contain literals and NodeReference edges. With expression=True,
    matching evaluates shape arithmetic using the captured model dimensions.
    Otherwise the call describes a tensor operation to recognize in the model.
    """

    op: Literal["call_function"]  # Tag identifying an operator call.
    target: str  # ATen overload name or whitelisted integer shape operator.
    args: list[PatternArgument]  # Serialized positional arguments in call order.
    kwargs: dict[
        str,  # Operator keyword argument name.
        PatternArgument,  # Serialized literal, node reference, or nested argument list.
    ]
    expression: NotRequired[bool]  # True for shape math evaluated during matching.


class OutputRecord(BaseRecord):
    """The function's returned node references, stored in FX argument form.

    args retains FX's nesting around the returned values. Pattern initialization
    checks this record and selects the single returned operator as its anchor.
    """

    op: Literal["output"]  # Tag identifying the pattern function return.
    args: list[PatternArgument]  # Returned references with FX output nesting preserved.


# Checking op narrows this union and makes that variant's required fields available.
type PatternRecord = InputRecord | OperationRecord | OutputRecord
# Records stay in FX dependency order, with inputs first and the output last.
type PatternGraph = list[PatternRecord]


class PatternCache(TypedDict):
    """Envelope written around one content-addressed pattern graph.

    format identifies the serialization schema. fingerprint identifies the build
    inputs, and checksum detects damage to graph content before matching uses it.
    """

    format: int  # Cache serialization schema version.
    fingerprint: str  # Identity of the inputs used to build this pattern.
    checksum: str  # Digest used to detect damage to the serialized graph.
    graph: PatternGraph  # Serialized pattern nodes in dependency order.


class ManifestEntry(TypedDict):
    """Locate one registered pattern's built graph inside the cache directory.

    file is relative to that directory. fingerprint is the identity expected
    when validating the referenced cache envelope.
    """

    fingerprint: str  # Expected build identity of the referenced cache entry.
    file: str  # Graph cache filename relative to the cache directory.


class PatternManifest(TypedDict):
    """The complete build snapshot published after all required graphs are ready.

    patterns maps registered mathematical pattern names to their cache entries.
    Atomic publication lets readers observe a complete manifest.
    """

    format: int  # Manifest serialization schema version.
    patterns: dict[
        str,  # Registered mathematical pattern name.
        ManifestEntry,  # Cache filename and expected fingerprint for that pattern.
    ]
