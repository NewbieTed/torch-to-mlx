"""Serialize inspectable ATen pattern graphs as JSON, with atomic publication."""

from __future__ import annotations

import hashlib
import json
import operator
import os
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import cast

import torch
from torch.fx import Graph, Node

from ..types import (
    FxValue,
    JsonValue,
    PatternArgument,
    PatternCache,
    PatternGraph,
    PatternManifest,
    PatternRecord,
    Scalar,
)


FORMAT_VERSION: int = 2
# Shape expressions are data interpreted through this explicit operator table.
# Cached JSON never supplies executable Python or arbitrary callable names.
SHAPE_OPERATORS: dict[str, Callable[[int, int], int]] = {
    "operator.floordiv": operator.floordiv, "operator.mul": operator.mul,
    "operator.add": operator.add, "operator.sub": operator.sub,
}


def digest(value: JsonValue | PatternGraph) -> str:
    """Hash a stable JSON representation for fingerprints and integrity checks."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _argument(value: FxValue) -> PatternArgument:
    """Encode node references, nested argument sequences, and scalar literals."""
    if isinstance(value, Node):
        return {"node": value.name}
    if isinstance(value, (tuple, list)):
        return [_argument(item) for item in value]
    if value is None or type(value) in (bool, int, float, str):
        return cast(Scalar, value)
    raise ValueError(f"unsupported pattern argument {value!r}")


def encode_graph(graph: Graph, names: Iterator[str]) -> PatternGraph:
    """Serialize graph order and input names while retaining rank metadata.

    Tensor operations form the structural pattern. Integer shape operations are
    marked for evaluation against captured model inputs during matching.
    """
    nodes = []
    for node in graph.nodes:
        record: PatternRecord = {"name": node.name, "op": node.op}
        if node.op == "placeholder":
            if not node.users:
                raise ValueError("pattern inputs must be used by the returned computation")
            record["input"] = next(names)
        elif node.op == "call_function" and isinstance(node.target, torch._ops.OpOverload):
            record.update({
                "target": str(node.target), "args": [_argument(value) for value in node.args],
                "kwargs": _argument_dict(node.kwargs),
            })
            if node.target is torch.ops.aten.sym_size.int:
                record["expression"] = True
        elif node.op == "call_function" and node.target in SHAPE_OPERATORS.values():
            target = next(name for name, function in SHAPE_OPERATORS.items() if function is node.target)
            record.update({
                "target": target, "args": [_argument(value) for value in node.args],
                "kwargs": {}, "expression": True,
            })
        elif node.op == "output":
            record["args"] = [_argument(value) for value in node.args]
        else:
            raise ValueError(f"unsupported pattern node {node.format_node()}")
        value = node.meta.get("val")
        if isinstance(value, torch.Tensor):
            record["rank"] = value.ndim
        nodes.append(record)
    return nodes


def _argument_dict(values: Mapping[str, FxValue]) -> dict[str, PatternArgument]:
    """Apply the argument encoding to a node's keyword arguments."""
    return {name: _argument(value) for name, value in values.items()}


def write_json(path: str | Path, value: PatternCache | PatternManifest) -> None:
    """Publish complete JSON using a temporary file on the destination filesystem."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
        os.replace(temporary, path)  # Readers see either the old complete file or the new complete file.
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_graph(path: str | Path, fingerprint: str) -> PatternGraph:
    """Validate a cached entry before exposing its graph to the matcher.

    Build preflight handles validation failures by rebuilding the affected entry.
    """
    payload: PatternCache = json.loads(Path(path).read_text())
    if (
        payload["format"] != FORMAT_VERSION or payload["fingerprint"] != fingerprint
        or payload["checksum"] != digest(payload["graph"])
    ):
        raise ValueError("pattern cache fingerprint or checksum mismatch")
    return payload["graph"]
