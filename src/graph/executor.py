"""Bind an exported PyTorch graph and replay it on the MLX backend."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, MutableMapping
from typing import cast

import mlx.core as mx
import torch
from torch.export.graph_signature import InputKind, OutputKind, TensorArgument
from torch.fx import Node, map_arg

from .canonicalize import canonicalize
from .operators import DTYPES, UnsupportedGraphError, _linear, _linear_unfused, _lowering, _prefix_select
from .patterns import build_patterns
from .rewrites.attention import fuse_attention, fused_attention
from .rewrites.transformer import fuse_transformer_ops
from .types import FusionCounts, LoweredValue, LoweringFn, PatternSet, Shape


class MlxForward:
    """Bind model state once and replay the graph with flat MLX tensor inputs.

    Rewrite supported patterns before checking operator coverage. At replay
    time, graph placeholders bind either an input from the caller or an array
    converted from the captured model state.
    """

    def __init__(
        self,
        program: torch.export.ExportedProgram,
        *,
        optimize_attention: bool = True,
        optimize_transformer: bool = True,
        prefix_index_input: int | None = None,
        optimize_bias: bool = True,
        shared_parameters: MutableMapping[torch.Tensor, mx.array] | None = None,
        patterns: PatternSet | None = None,
    ) -> None:
        """Prepare the graph once and bind its constant tensors to MLX arrays.  A conversion
            session can supply shared_parameters and a prepared pattern snapshot so its prefill
            and decode graphs reuse weights and build results.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            program: Fixed-shape exported program containing its graph, signature, and CPU
                source tensors.
            optimize_attention: Enable recognition and fusion of supported attention
                computations.
            optimize_transformer: Enable RMSNorm, rotary, SwiGLU, and soft-cap graph rewrites.
            prefix_index_input: Optional user-input slot guaranteed to contain
                arange(prefix_length), enabling prefix slices.
            optimize_bias: Use addmm for linear bias; False keeps a separate addition for
                comparison.
            shared_parameters: Optional source-parameter -> MLX array table reused and populated
                across captures.
            patterns: Prepared matchers; None builds patterns if either graph rewrite pass is
                enabled.

        Output:
            None: Prepares rewritten nodes, bound MLX tensors, input contracts, and fusion
                counters.

        Errors:
            UnsupportedGraphError: Dynamic shapes, state mutation, unsupported nodes/dtypes, or
                source tensors. Other export-contract errors propagate.
        """
        signature = program.graph_signature
        if program.range_constraints:
            raise UnsupportedGraphError("only fixed input shapes are supported")
        if any(spec.kind != OutputKind.USER_OUTPUT for spec in signature.output_specs):
            raise UnsupportedGraphError("only stateless user outputs are supported")

        # Standalone callers run the same incremental preflight as a conversion session.
        if (optimize_transformer or optimize_attention) and patterns is None:
            patterns = build_patterns()
        # Attention runs first while its score and softmax operations are still
        # exposed. Transformer rewrites then handle the remaining computations.
        graph = canonicalize(program.graph)  # Normalize equivalent representations before matching any fusion.
        self.fused_attention_count = 0
        if optimize_attention:
            buffers = {
                spec.arg.name: (
                    program.state_dict[spec.target] if spec.persistent else program.constants[spec.target]
                )
                for spec in signature.input_specs
                if spec.kind in (InputKind.BUFFER, InputKind.CONSTANT_TENSOR)
            }
            graph, self.fused_attention_count = fuse_attention(graph, cast(PatternSet, patterns), buffers)  # Fuse proven attention patterns.
        self.causal_attention_count = sum(
            node.target is fused_attention and node.args[-1] == "causal" for node in graph.nodes
        )
        self.transformer_fusion_counts: FusionCounts = {}
        if optimize_transformer:
            graph, self.transformer_fusion_counts = fuse_transformer_ops(graph, cast(PatternSet, patterns))  # Match prepared patterns.
        self.nodes: tuple[Node, ...] = tuple(graph.nodes)
        # Check coverage after fusion: a supported replacement can consume source
        # operators that would otherwise need individual MLX implementations.
        unsupported = defaultdict(list)
        for node in self.nodes:
            if node.op == "call_function" and _lowering(node) is None:
                unsupported[str(node.target)].append(node.name)
            elif node.op not in {"placeholder", "call_function", "output"}:
                unsupported[node.op].append(node.name)
        if unsupported:
            details = ", ".join(f"{op}: {', '.join(names[:3])}" for op, names in unsupported.items())
            raise UnsupportedGraphError(f"missing lowerings ({details})")

        self.bound: dict[Node, mx.array] = {}
        self.inputs: list[tuple[Node, Shape, mx.Dtype]] = []
        self.prefix_index_input = prefix_index_input
        self.optimize_bias = optimize_bias
        placeholders = [node for node in self.nodes if node.op == "placeholder"]
        converted: dict[torch.Tensor, mx.array] = {}
        # Export lifts parameters and buffers into placeholders alongside user
        # inputs. The signature identifies which placeholders are bound once.
        for node, spec in zip(placeholders, signature.input_specs, strict=True):
            if not isinstance(spec.arg, TensorArgument) or spec.arg.name != node.name:
                raise UnsupportedGraphError(f"expected a tensor at placeholder {node.name}")
            if spec.kind == InputKind.USER_INPUT:
                val = node.meta["val"]
                if val.dtype not in DTYPES or any(type(dim) is not int for dim in val.shape):
                    raise UnsupportedGraphError(f"unsupported input {node.name}: {val.shape}, {val.dtype}")
                self.inputs.append((node, tuple(val.shape), DTYPES[val.dtype]))
                continue
            if spec.kind == InputKind.PARAMETER or (spec.kind == InputKind.BUFFER and spec.persistent):
                tensor = program.state_dict[spec.target]
            elif spec.kind in {InputKind.BUFFER, InputKind.CONSTANT_TENSOR}:
                tensor = program.constants[spec.target]
            else:
                raise UnsupportedGraphError(f"unsupported input kind {spec.kind} at {node.name}")
            if tensor.device.type != "cpu" or tensor.layout != torch.strided or tensor.dtype not in DTYPES:
                raise UnsupportedGraphError(f"unsupported tensor for {spec.target}: {tensor.device}, {tensor.dtype}")
            # Tied parameters can appear under several names and in multiple
            # captures of the same model. Buffers stay local to each graph.
            arrays = (
                shared_parameters
                if spec.kind == InputKind.PARAMETER and shared_parameters is not None
                else converted
            )
            # Reuse the actual MLX array object so archive export can share its storage.
            if tensor not in arrays:
                arrays[tensor] = mx.array(tensor.detach().numpy())
            self.bound[node] = arrays[tensor]

        # Only the designated arange input can turn an indexed read into a prefix slice.
        prefix = self.inputs[prefix_index_input][0] if prefix_index_input is not None else None
        self.prefix_selects = {
            node for node in self.nodes
            if prefix is not None and str(node.target) == "aten.index_select.default"
            and not node.kwargs and len(node.args) == 3 and node.args[2] is prefix
        }

    def __call__(self, *inputs: mx.array) -> tuple[LoweredValue, ...]:
        """Replay the prepared nodes with concrete MLX inputs and return flat outputs.  Each call
            gets a fresh value table. Cache tensors enter and leave as explicit values, while
            the bound model parameters are reused.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            inputs: Positional MLX user-input arrays in exported signature order; excludes bound
                model state.

        Output:
            tuple[LoweredValue, ...]: Resolved flat graph outputs, including explicit cache
                outputs when present.
            Evaluation: MLX results remain lazy; callers materialize them with mx.eval or a host
                read.

        Errors:
            ValueError: Wrong input count, shape, or dtype. UnsupportedGraphError: Operator
                replay fails or no output exists.
        """
        if len(inputs) != len(self.inputs):
            raise ValueError(f"expected {len(self.inputs)} inputs, got {len(inputs)}")
        values: dict[Node, LoweredValue] = dict(self.bound)
        # FX's public annotations describe PyTorch arguments. This traversal
        # substitutes MLX values while retaining the same nested containers.
        resolve = cast(Callable[..., LoweredValue], map_arg)
        for slot, ((node, shape, dtype), value) in enumerate(zip(self.inputs, inputs, strict=True)):
            # Prefix length may change while tracing each fixed decode entry.
            shape_ok = (
                value.ndim == 1 and 0 < value.size
                if slot == self.prefix_index_input else value.shape == shape
            )
            if value.dtype != dtype or not shape_ok:
                raise ValueError(f"{node.name} must have shape {shape} and dtype {dtype}")
            values[node] = value

        # FX nodes are in dependency order, so every referenced value is ready
        # in this table before its consumer is visited. MLX evaluation stays lazy.
        for node in self.nodes:
            if node.op == "call_function":
                args = cast(tuple[LoweredValue, ...], resolve(node.args, values.__getitem__))
                kwargs = cast(dict[str, LoweredValue], resolve(node.kwargs, values.__getitem__))
                try:
                    implementation = cast(LoweringFn, (  # Swap only proven prefix gathers for slices.
                        _prefix_select if node in self.prefix_selects else _lowering(node)
                    ))
                    if implementation is _linear and not self.optimize_bias:
                        implementation = _linear_unfused  # Restore a separate bias add for comparisons.
                    values[node] = implementation(*args, **kwargs)
                except (UnsupportedGraphError, TypeError, KeyError, ValueError) as error:
                    raise UnsupportedGraphError(f"{node.name} ({node.target}): {error}") from error
            elif node.op == "output":
                return cast(tuple[LoweredValue, ...], resolve(node.args[0], values.__getitem__))
        raise UnsupportedGraphError("graph has no output")
