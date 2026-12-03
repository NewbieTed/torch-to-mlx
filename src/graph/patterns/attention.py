"""Compose cached attention, score-scaling, and KV-layout pattern graphs."""

from __future__ import annotations

from math import isfinite
from typing import cast

import torch
from torch.fx import Node

from ..metadata import tensor_dtype, tensor_shape
from ..types import AttentionInputBindings, SourceTensorMap, FxValue, PatternSet


def _constant_scale(value: FxValue, buffers: SourceTensorMap) -> float | None:
    """Read a literal or captured constant while retaining scalar-tensor rounding.

    Inputs:
        value: Captured scalar literal or candidate scalar tensor FX reference.
        buffers: Exported placeholder names mapped to known source buffers and tensor constants.

    Output:
        float: Literal numeric value or scalar FP32 tensor value rounded according to the source
            tensor dtype.
        None: Unsupported value, missing known contents, or a tensor that is not scalar FP32.
    """
    if type(value) in (float, int):
        return float(cast(int | float, value))
    # Folding a tensor into fast attention's Python scale has an explicit FP32
    # rounding contract. Shape inspection itself imposes no precision limit.
    if tensor_shape(value) != () or tensor_dtype(value) != torch.float32:
        return None
    value = cast(Node, value)  # The metadata check above accepts only scalar FP32 graph nodes.
    if value.name in buffers:
        return float(buffers[value.name].item())
    if (
        str(value.target) == "aten.full.default" and len(value.args) == 2
        and value.args[0] == [] and type(value.args[1]) in (float, int)
    ):
        return float(torch.tensor(value.args[1], dtype=torch.float32).item())
    return None


def _score_scale(
    node: FxValue,
    patterns: PatternSet,
    buffers: SourceTensorMap,
) -> tuple[FxValue, float, list[Node]] | None:
    """Walk a constant scaling chain and return its input, scale, and matched nodes.  The final
        product becomes fast attention's scale argument. Dynamic or invalid factors reject the
        fusion so their original graph calculations are retained.

    Inputs:
        node: FX score argument at the outer end of a multiplication/division chain.
        patterns: Prepared named matchers from one complete pattern-build snapshot.
        buffers: Exported placeholder names mapped to known source buffers and tensor constants.

    Output:
        source: FX score value before recognized scaling operations.
        scale: Combined positive finite Python float multiplier.
        removed: Recognized scaling nodes and eligible computed factor nodes for cleanup.
        No scaling: Returns the original node, 1.0, and an empty list.
        None: A recognized factor is dynamic, nonpositive, nonfinite, or combines into an
            invalid scale.
    """
    scale = 1.0
    removed: list[Node] = []
    while True:
        multiply = patterns["score_multiply"].match(node)
        match = multiply or patterns["score_divide"].match(node)
        if match is None:
            break
        values, matched = match
        factor = values["scale"]
        constant = _constant_scale(factor, buffers)
        # Commutative matching can bind the constant as the first input.
        if constant is None and multiply is not None:
            factor = values["scores"]
            constant = _constant_scale(factor, buffers)
            source = values["scale"]
        else:
            source = values["scores"]
        if constant is None or not isfinite(constant) or constant <= 0:
            return None
        scale *= constant if multiply is not None else 1.0 / constant
        removed.extend(matched)
        # Bound buffer placeholders belong to the exported signature and must survive.
        if isinstance(factor, Node) and factor.op == "call_function":
            removed.append(factor)
        node = source
    if not isfinite(scale) or scale <= 0:
        return None
    return node, scale, removed


def match_attention(
    node: Node,
    patterns: PatternSet,
    buffers: SourceTensorMap,
) -> tuple[AttentionInputBindings, tuple[Node, ...]] | None:
    """Compose attention subpatterns into captures for replacement validation.  Start at
        softmax(scores [+ mask]) @ value, trace the score scaling back to query @ key.T, and
        recover original KV heads when their repetition matches. Kernel-specific shape checks
        belong to the attention rewrite.

    Inputs:
        node: Candidate FX output anchor for softmax(scores [+ mask]) @ value.
        patterns: Prepared named matchers from one complete pattern-build snapshot.
        buffers: Exported placeholder names mapped to known source buffers and tensor constants.

    Output:
        bindings: AttentionInputBindings combining Q/K/V, scale, mask, and original repeated KV
            inputs.
        cleanup nodes: Consumer-first internal nodes excluding the output anchor.
        None: Attention tail, query/key product, or constant score scaling cannot be recognized.
        No KV repetition: Uses original key/value references directly; kernel eligibility is
            checked by the rewrite.
    """
    core = patterns["masked_attention"].match(node) or patterns["unmasked_attention"].match(node)
    if core is None:
        return None
    values, matched = core
    scaled = _score_scale(values["scores"], patterns, buffers)
    if scaled is None:
        return None
    scores, scale, scale_chain = scaled
    product = patterns["query_key"].match(scores)
    if product is None:
        return None
    query_key, score_chain = product
    query, repeated_key = cast(Node, query_key["query"]), cast(Node, query_key["key"])
    repeated_value = cast(Node, values["value"])
    # Prebinding the query makes the repeat count depend on this attention site's
    # head ratio instead of the head counts used when tracing the pattern.
    keys = patterns["repeat_kv"].match(repeated_key, inputs={"query": query})
    values_match = patterns["repeat_kv"].match(repeated_value, inputs={"query": query})
    key, key_chain = (repeated_key, ()) if keys is None else (cast(Node, keys[0]["source"]), keys[1])
    value, value_chain = (repeated_value, ()) if values_match is None else (cast(Node, values_match[0]["source"]), values_match[1])
    captures: AttentionInputBindings = {
        "query": query, "key": key, "value": value, "scale": scale, "mask": cast(Node | None, values.get("mask")),
        "repeated_key": repeated_key, "repeated_value": repeated_value,
    }
    # The rewrite removes the final output itself. Supply its internal consumers
    # before their dependencies so shared or externally used nodes can survive.
    removed = (*matched[1:], *scale_chain, *score_chain, *key_chain, *value_chain)
    return captures, removed
