"""Recognize decomposed inference attention in exported FX graphs."""

from copy import deepcopy
from math import isfinite

import mlx.core as mx
import torch
from torch.fx import Node


def fused_attention(query, key, value, scale, mask):
    result = mx.fast.scaled_dot_product_attention(query, key, value, scale=scale, mask=mask)
    if isinstance(mask, mx.array):
        # Eager softmax produces NaNs for rows made entirely of negative infinity.
        fully_masked = mx.all(mask == -float("inf"), axis=-1, keepdims=True)
        result = mx.where(fully_masked, float("nan"), result)
    return result


def _op(node, target, *arities):
    return (
        isinstance(node, Node) and node.op == "call_function"
        and str(node.target) == "aten." + target
        and len(node.args) in arities and not node.kwargs
    )


def _shape(node):
    value = node.meta.get("val") if isinstance(node, Node) else None
    if isinstance(value, torch.Tensor) and value.dtype == torch.float32:
        shape = tuple(value.shape)
        if all(type(dim) is int and dim > 0 for dim in shape):
            return shape
    return None


def _kv_source(node):
    """Undo only a proven contiguous repeat of each head along axis 1."""
    if not (_op(node, "reshape.default", 2) or _op(node, "view.default", 2)):
        return node, ()
    expand = node.args[0]
    if not _op(expand, "expand.default", 2):
        return node, ()
    unsqueeze = expand.args[0]
    if not _op(unsqueeze, "unsqueeze.default", 2) or unsqueeze.args[1] not in (2, -3):
        return node, ()
    source = unsqueeze.args[0]
    shape, expanded = _shape(source), _shape(expand)
    if shape is None or len(shape) != 4 or expanded is None or len(expanded) != 5:
        return node, ()
    batch, heads, length, width = shape
    group = expanded[2]
    if (
        expanded != (batch, heads, group, length, width)
        or _shape(node) != (batch, heads * group, length, width)
    ):
        return node, ()
    return source, (node, expand, unsqueeze)


def _match(node):
    if not _op(node, "matmul.default", 2):
        return None
    probs, repeated_value = node.args
    matched = []
    if _op(probs, "dropout.default", 3) and probs.args[2] is False:
        matched.append(probs)
        probs = probs.args[0]
    if _op(probs, "to.dtype", 2) and probs.args[1] == torch.float32:
        matched.append(probs)
        probs = probs.args[0]
    if (
        not _op(probs, "softmax.int", 2, 3) or probs.args[1] not in (-1, 3)
        or (len(probs.args) == 3 and probs.args[2] not in (None, torch.float32))
    ):
        return None
    matched.append(probs)
    scaled = probs.args[0]
    mask = None
    if _op(scaled, "add.Tensor", 2):
        matched.append(scaled)
        scaled, mask = scaled.args
    if not _op(scaled, "mul.Tensor", 2):
        return None
    scores, scale = scaled.args
    if type(scale) not in (float, int) or not isfinite(scale) or scale <= 0:
        return None
    if not _op(scores, "matmul.default", 2):
        return None
    query, transposed = scores.args
    if not _op(transposed, "transpose.int", 3) or {
        dim % 4 for dim in transposed.args[1:] if type(dim) is int and -4 <= dim < 4
    } != {2, 3}:
        return None
    repeated_key = transposed.args[0]
    key, key_chain = _kv_source(repeated_key)
    value, value_chain = _kv_source(repeated_value)
    q, k, v = map(_shape, (query, key, value))
    if any(shape is None or len(shape) != 4 for shape in (q, k, v)):
        return None
    batch, heads, queries, width = q
    _, kv_heads, keys, _ = k
    if (
        k != v or k != (batch, kv_heads, keys, width) or heads % kv_heads
        or _shape(repeated_key) != (batch, heads, keys, width)
        or _shape(repeated_value) != (batch, heads, keys, width)
        or _shape(node) != q
    ):
        return None
    if mask is not None:
        mask_shape = _shape(mask)
        score_shape = (batch, heads, queries, keys)
        if not mask_shape or len(mask_shape) > 4 or any(
            part not in (1, dest) for part, dest in zip(reversed(mask_shape), reversed(score_shape))
        ):
            return None
    matched.extend((scaled, scores, transposed, *key_chain, *value_chain))
    return (query, key, value, float(scale), mask), matched


def fuse_attention(graph, constant_buffers=None):
    """Return a rewritten graph and the number of substituted attention sites."""
    buffers = {} if constant_buffers is None else constant_buffers
    causal = {}

    def match_causal(node):
        matched = _match(node)
        if matched is None:
            return None
        (query, key, value, scale, mask), removed = matched
        if mask is not None and mask.name in buffers and _shape(query)[-2] == _shape(key)[-2]:
            if mask.name not in causal:
                tensor = buffers[mask.name]
                shape = tuple(tensor.shape)
                causal[mask.name] = (
                    tensor.dtype == torch.float32 and 2 <= tensor.ndim <= 4
                    and all(dim == 1 for dim in shape[:-2]) and shape[-2] == shape[-1]
                    and torch.equal(tensor, torch.full_like(tensor, -torch.inf).triu(1))
                )
            if causal[mask.name] and _shape(mask)[-2:] == (
                _shape(query)[-2], _shape(key)[-2]
            ):
                return (query, key, value, scale, "causal"), removed
        return matched

    graph, counts = rewrite_graph(graph, ((match_causal, fused_attention),))
    return graph, counts[fused_attention.__name__]


def rewrite_graph(graph, rules):
    """Replace recognized expressions and keep intermediate nodes with other users."""
    graph = deepcopy(graph)
    counts = {replacement.__name__: 0 for _, replacement in rules}
    for node in tuple(graph.nodes):
        if not node.users:
            continue
        for matcher, implementation in rules:
            match = matcher(node)
            if match is not None:
                break
        else:
            continue
        inputs, matched = match
        with graph.inserting_before(node):
            replacement = graph.call_function(implementation, inputs)
            replacement.meta = node.meta.copy()
        node.replace_all_uses_with(replacement)
        graph.erase_node(node)
        for original in dict.fromkeys(matched):
            for user in tuple(original.users):
                # Export can emit this redundant assertion before an identity cast.
                if (
                    str(user.target) == "aten._assert_tensor_metadata.default"
                    and user.args == (original,) and not user.users
                    and user.kwargs == {
                        "dtype": torch.float32, "device": torch.device("cpu"), "layout": torch.strided
                    }
                    and _shape(original) is not None
                ):
                    graph.erase_node(user)
            if not original.users:
                graph.erase_node(original)
        counts[implementation.__name__] += 1
    graph.lint()
    return graph, counts
