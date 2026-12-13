"""Incrementally build pattern graphs before model optimization starts."""

from __future__ import annotations

import inspect
import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import cast

import torch

from . import definitions as catalog, storage
from .. import canonicalize as canonicalization
from .. import metadata
from ..capture import capture
from ..types import DynamicShapes, JsonValue, PatternFn, PatternManifest
from .matching import Pattern


class _Module(torch.nn.Module):
    """Present a plain pattern function through torch.export's module interface."""

    def __init__(self, function: PatternFn) -> None:
        """Keep the original callable available to the exporter.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            function: Readable PyTorch pattern function presented through a module interface.

        Output:
            None: Registers the callable on this export wrapper.
        """
        super().__init__()
        self.function = function

    def forward(self, *args: torch.Tensor) -> torch.Tensor:
        """Execute the mathematical definition on the tracing inputs.

        Inputs:
            self: Instance providing the state and behavior described by this method.
            args: Example PyTorch positional tensors passed to the stored pattern function.

        Output:
            torch.Tensor: Pattern computation result used to build its exported template.
        """
        return self.function(*args)


def _sources(function: PatternFn, seen: set[PatternFn] | None = None) -> list[tuple[str, ...]]:
    """Fingerprint local helper source and referenced serializable configuration.  The visited set
        prevents cycles between helpers. PyTorch implementation changes are tracked separately
        through its version in the build fingerprint.

    Inputs:
        function: Pattern function or referenced local helper whose build dependencies are
            inspected.
        seen: Optional visited-callable set; None starts a new traversal, and supplied sets are
            updated.

    Output:
        list[tuple[str, ...]]: Source/default/configuration descriptions used in the build
            fingerprint.
        Previously visited function: Returns [] to stop dependency cycles.
    """
    seen = set() if seen is None else seen
    if function in seen:
        return []
    seen.add(function)
    result: list[tuple[str, ...]] = [(function.__module__, function.__qualname__, inspect.getsource(function),
               repr(function.__defaults__), repr(function.__kwdefaults__))]
    closure = inspect.getclosurevars(function)
    for name, value in sorted({**closure.globals, **closure.nonlocals}.items()):
        if inspect.isfunction(value) and (
            value.__module__ == function.__module__ or value.__module__.startswith("torch_to_mlx")
        ):
            result.extend(_sources(value, seen))
        elif inspect.ismodule(value) and value.__name__.startswith("torch_to_mlx"):
            for attribute in function.__code__.co_names:
                helper = getattr(value, attribute, None)
                if inspect.isfunction(helper):
                    result.extend(_sources(helper, seen))
        elif value is None or type(value) in (bool, int, float, str, tuple, list, dict):
            result.append((name, storage.digest(value)))
    return result


def _fingerprint(definition: catalog.Definition) -> str:
    """Hash the pattern and shared tracing dependencies into its cache identity.

    Inputs:
        definition: Registered pattern function, examples, name, and dynamic shape declarations.

    Output:
        str: SHA-256 identity of the definition, referenced sources, PyTorch version, and shared
            build files.
    """
    dependencies = (Path(__file__), Path(canonicalization.__file__), Path(storage.__file__),
                    Path(metadata.__file__),
                    Path(__file__).parent.parent / "rewrites" / "utils.py",
                    Path(__file__).parent.parent / "capture.py")
    return storage.digest({
        "format": storage.FORMAT_VERSION, "torch": torch.__version__, "name": definition.name,
        "function": cast(JsonValue, _sources(definition.function)),
        "examples": [(tuple(value.shape), str(value.dtype), str(value.device), value.tolist())
                     for value in definition.examples],
        "dynamic_shapes": repr(definition.dynamic_shapes),
        "dependencies": [path.read_text() for path in dependencies],
    })


def cache_directory() -> Path:
    """Resolve the explicit override or the platform's user cache directory.

    Inputs:
        None: Takes no explicit arguments.

    Output:
        Path: Expanded TORCH_TO_MLX_PATTERN_CACHE override when supplied.
        Default: patterns under XDG_CACHE_HOME/torch-to-mlx or the platform user cache
            directory.
    """
    override = os.environ.get("TORCH_TO_MLX_PATTERN_CACHE")
    if override:
        return Path(override).expanduser()
    base = Path(os.environ["XDG_CACHE_HOME"]) if "XDG_CACHE_HOME" in os.environ else (
        Path.home() / "Library" / "Caches" if sys.platform == "darwin" else Path.home() / ".cache"
    )
    return base / "torch-to-mlx" / "patterns"


def build_patterns(
    directory: str | Path | None = None,
    definitions: Iterable[catalog.Definition] | None = None,
) -> dict[str, Pattern]:
    """Prepare every registered pattern and return a ready-to-use snapshot.  Valid content-
        addressed files are loaded without being rewritten. Missing or damaged entries are
        rebuilt here, before the optimizer receives the snapshot. The manifest advances only
        after all requested patterns are ready.

    Inputs:
        directory: Optional cache directory; None resolves environment/platform defaults.
        definitions: Optional registered definitions; None prepares the complete catalog, an
            empty iterable prepares none.

    Output:
        dict[str, Pattern]: Named ready-to-use matcher snapshot, possibly empty.
        Cache hit: Loads the graph without tracing; missing or invalid entries are rebuilt
            before publication.

    Errors:
        ValueError: Duplicate pattern names. Export or storage errors propagate and stop
            conversion.

    Side effects:
        Cache directory: Writes changed content-addressed graph files and atomically publishes
            the completed manifest.
    """
    directory = cache_directory() if directory is None else Path(directory)
    definitions = catalog.definitions() if definitions is None else tuple(definitions)
    if len({definition.name for definition in definitions}) != len(definitions):
        raise ValueError("pattern names must be unique")
    manifest: PatternManifest = {"format": storage.FORMAT_VERSION, "patterns": {}}
    patterns = {}
    for definition in definitions:
        fingerprint = _fingerprint(definition)
        filename = f"{fingerprint}.json"
        path = directory / filename
        try:
            # A valid cache hit skips torch.export and canonicalization entirely.
            graph = storage.load_graph(path, fingerprint)
            pattern = Pattern(graph)
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            # Export keeps declared symbolic dimensions as evaluable expressions
            # in the pattern graph. Model captures can remain fixed-shape.
            shapes: DynamicShapes = None if definition.dynamic_shapes is None else {"args": definition.dynamic_shapes}
            program = capture(_Module(definition.function), definition.examples, dynamic_shapes=shapes)
            names = iter(inspect.signature(definition.function).parameters)
            graph = storage.encode_graph(canonicalization.canonicalize(program.graph), names)
            pattern = Pattern(graph)
            storage.write_json(path, {
                "format": storage.FORMAT_VERSION, "fingerprint": fingerprint,
                "checksum": storage.digest(graph), "graph": graph,
            })
        patterns[definition.name] = pattern
        manifest["patterns"][definition.name] = {"fingerprint": fingerprint, "file": filename}
    manifest_path = directory / "manifest.json"
    content = json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    # Preserve the manifest's timestamp on an unchanged incremental build.
    if not manifest_path.exists() or manifest_path.read_text() != content:
        storage.write_json(manifest_path, manifest)  # Publish only after every required pattern is ready.
    return patterns
