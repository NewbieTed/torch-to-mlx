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
    InputRecord,
    JsonValue,
    OperationRecord,
    OutputRecord,
    PatternArgument,
    PatternCache,
    PatternGraph,
    PatternManifest,
    PatternRecord,
    Scalar,
)


FORMAT_VERSION: int = 3
# Shape expressions are data interpreted through this explicit operator table.
# Cached JSON never supplies executable Python or arbitrary callable names.
SHAPE_OPERATORS: dict[str, Callable[[int, int], int]] = {
    "operator.floordiv": operator.floordiv, "operator.mul": operator.mul,
    "operator.add": operator.add, "operator.sub": operator.sub,
}


def digest(value: JsonValue | PatternGraph) -> str:
    """Hash a stable JSON representation for fingerprints and integrity checks.

    Inputs:
        value: JSON-compatible fingerprint payload or serialized pattern graph.

    Output:
        str: SHA-256 hex digest of canonical JSON with sorted dictionary keys.
    """
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _argument(value: FxValue) -> PatternArgument:
    """Encode node references, nested argument sequences, and scalar literals.

    Inputs:
        value: FX node reference, supported scalar literal, or nested tuple/list argument.

    Output:
        PatternArgument: NodeReference dictionary for an FX node, unchanged scalar, or
            recursively encoded list.
        Container case: Both tuples and lists become lists for JSON storage.

    Errors:
        ValueError: Argument has a type unsupported by pattern serialization.
    """
    if isinstance(value, Node):
        return {"node": value.name}
    if isinstance(value, (tuple, list)):
        return [_argument(item) for item in value]
    if value is None or type(value) in (bool, int, float, str):
        return cast(Scalar, value)
    raise ValueError(f"unsupported pattern argument {value!r}")


def encode_graph(graph: Graph, names: Iterator[str]) -> PatternGraph:
    """Serialize graph order and input names while retaining ndim metadata.  Tensor operations form
        the structural pattern. Integer shape operations are marked for evaluation against
        captured model inputs during matching.

    Inputs:
        graph: Canonical FX template graph containing supported input/operator/output nodes.
        names: Iterator of readable function parameter names aligned with graph placeholders.

    Output:
        PatternGraph: JSON-compatible node records in dependency order, with tensor ranks and
            shape-expression flags.

    Errors:
        ValueError: Unused input, unsupported node, or unsupported argument. StopIteration: Too
            few parameter names.
    """
    nodes = []
    for node in graph.nodes:
        record: PatternRecord
        if node.op == "placeholder":
            if not node.users:
                raise ValueError("pattern inputs must be used by the returned computation")
            record = InputRecord(name=node.name, op="placeholder", input=next(names))
        elif node.op == "call_function" and isinstance(node.target, torch._ops.OpOverload):
            record = OperationRecord(
                name=node.name, op="call_function", target=str(node.target),
                args=[_argument(value) for value in node.args], kwargs=_argument_dict(node.kwargs),
            )
            if node.target is torch.ops.aten.sym_size.int:
                record["expression"] = True
        elif node.op == "call_function" and node.target in SHAPE_OPERATORS.values():
            target = next(name for name, function in SHAPE_OPERATORS.items() if function is node.target)
            record = OperationRecord(
                name=node.name, op="call_function", target=target,
                args=[_argument(value) for value in node.args], kwargs={}, expression=True,
            )
        elif node.op == "output":
            record = OutputRecord(name=node.name, op="output", args=[_argument(value) for value in node.args])
        else:
            raise ValueError(f"unsupported pattern node {node.format_node()}")
        value = node.meta.get("val")
        if isinstance(value, torch.Tensor):
            record["ndim"] = value.ndim
        nodes.append(record)
    return nodes


def _argument_dict(values: Mapping[str, FxValue]) -> dict[str, PatternArgument]:
    """Apply the argument encoding to a node's keyword arguments.

    Inputs:
        values: Operator keyword names mapped to FX arguments.

    Output:
        dict[str, PatternArgument]: Same keyword names mapped to recursively serialized
            arguments; {} for no keywords.
    """
    return {name: _argument(value) for name, value in values.items()}


def write_json(path: str | Path, value: PatternCache | PatternManifest) -> None:
    """Publish complete JSON using a temporary file on the destination filesystem.

    Inputs:
        path: Destination cache or manifest filename; missing parent directories are created.
        value: Complete pattern cache envelope or manifest payload.

    Output:
        None: Atomically replaces the destination after writing complete JSON.

    Side effects:
        Filesystem: Stages a sibling temporary file and removes it on success or failure; I/O
            errors propagate.
    """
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
    """Validate a cached entry before exposing its graph to the matcher.  Build preflight handles
        validation failures by rebuilding the affected entry.

    Inputs:
        path: Cache file containing a serialized pattern envelope.
        fingerprint: Expected build identity for the requested pattern.

    Output:
        PatternGraph: Cached graph after format, fingerprint, and checksum validation.
        Invalid cache: Raises rather than returning None; build_patterns can rebuild the entry.

    Errors:
        ValueError: Validation mismatch or malformed JSON. OSError/KeyError/TypeError:
            Unreadable or malformed cache data.
    """
    payload: PatternCache = json.loads(Path(path).read_text())
    if (
        payload["format"] != FORMAT_VERSION or payload["fingerprint"] != fingerprint
        or payload["checksum"] != digest(payload["graph"])
    ):
        raise ValueError("pattern cache fingerprint or checksum mismatch")
    return payload["graph"]
