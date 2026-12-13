"""Verify incremental pattern builds and immutable optimizer snapshots."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from torch_to_mlx.graph.patterns import build as builder
from torch_to_mlx.graph.patterns.definitions import Definition, definitions
from torch_to_mlx.graph.patterns.storage import load_graph


def helper(x):
    return x * x


def changed_helper(x):
    return x * x * x


def uses_helper(x):
    return helper(x)


class PatternBuildTests(unittest.TestCase):
    def manifest(self, root):
        return json.loads((Path(root) / "manifest.json").read_text())

    def test_unchanged_patterns_load_without_tracing_or_rewriting_files(self):
        with TemporaryDirectory() as root:
            builder.build_patterns(root)
            before = {path.name: path.stat().st_mtime_ns for path in Path(root).iterdir()}
            with patch.object(builder, "capture", side_effect=AssertionError("unexpected trace")):
                patterns = builder.build_patterns(root)
            self.assertIn("rms_norm", patterns)
            self.assertEqual(set(patterns), {definition.name for definition in definitions()})
            self.assertEqual(before, {path.name: path.stat().st_mtime_ns for path in Path(root).iterdir()})

    def test_updates_rebuild_only_the_changed_pattern_and_its_dependents(self):
        dependent = Definition("dependent", uses_helper, (torch.ones(2, 3),))
        registered = (*definitions(), dependent)
        with TemporaryDirectory() as root:
            builder.build_patterns(root, registered)
            before = self.manifest(root)
            with patch(f"{__name__}.helper", changed_helper), patch.object(builder, "capture", wraps=builder.capture) as trace:
                builder.build_patterns(root, registered)
                self.assertEqual(trace.call_count, 1)
            after = self.manifest(root)
            self.assertEqual(before["patterns"]["rms_norm"], after["patterns"]["rms_norm"])
            self.assertNotEqual(before["patterns"]["dependent"], after["patterns"]["dependent"])

    def test_trace_configuration_and_global_dependencies_invalidate_patterns(self):
        definition = definitions()[0]
        with TemporaryDirectory() as root:
            builder.build_patterns(root, (definition,))
            before = self.manifest(root)
            different_shape = replace(definition, examples=(torch.zeros(2, 4, 16), torch.ones(16), torch.tensor(1e-5)))
            builder.build_patterns(root, (different_shape,))
            self.assertNotEqual(before, self.manifest(root))
            with patch.object(builder.torch, "__version__", "test-version"), patch.object(builder, "capture", wraps=builder.capture) as trace:
                builder.build_patterns(root, (different_shape,))
                self.assertEqual(trace.call_count, 1)

    def test_shared_canonicalization_changes_invalidate_all_registered_graphs(self):
        registered = (*definitions(), Definition("helper", uses_helper, (torch.ones(2, 3),)))
        read_text = Path.read_text

        def updated_source(path, *args, **kwargs):
            source = read_text(path, *args, **kwargs)
            return source + "\n# Updated canonicalization\n" if path.name == "canonicalize.py" else source

        with TemporaryDirectory() as root:
            builder.build_patterns(root, registered)
            with patch.object(Path, "read_text", updated_source), patch.object(builder, "capture", wraps=builder.capture) as trace:
                builder.build_patterns(root, registered)
                self.assertEqual(trace.call_count, len(registered))

    def test_corrupt_cache_is_rebuilt_during_preflight(self):
        with TemporaryDirectory() as root:
            builder.build_patterns(root)
            entry = self.manifest(root)["patterns"]["rms_norm"]
            path = Path(root) / entry["file"]
            payload = json.loads(path.read_text())
            payload["graph"][0]["input"] = "damaged"
            path.write_text(json.dumps(payload))
            with patch.object(builder, "capture", wraps=builder.capture) as trace:
                builder.build_patterns(root)
                self.assertEqual(trace.call_count, 1)
            load_graph(path, entry["fingerprint"])

    def test_build_failure_retains_previous_manifest_and_graphs(self):
        with TemporaryDirectory() as root:
            snapshot = builder.build_patterns(root)
            before = (Path(root) / "manifest.json").read_bytes()
            changed = replace(definitions()[0], function=uses_helper, examples=(torch.ones(2, 3),))
            with patch.object(builder, "capture", side_effect=RuntimeError("trace failed")):
                with self.assertRaisesRegex(RuntimeError, "trace failed"):
                    builder.build_patterns(root, (changed,))
            self.assertEqual(before, (Path(root) / "manifest.json").read_bytes())
            self.assertIn("rms_norm", snapshot)

    def test_patterns_match_multiple_ranks_and_capture_model_epsilon(self):
        class Normalize(torch.nn.Module):
            def forward(self, x, weight):
                return (weight * x) * torch.rsqrt((x * x).mean(-1, keepdim=True) + 0.003)

        # Preserve the grouping in the registered pattern while varying the number of dimensions.
        class GroupedNormalize(torch.nn.Module):
            def forward(self, x, weight):
                return weight * (x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 0.003))

        from torch_to_mlx.graph.canonicalize import canonicalize

        with TemporaryDirectory() as root:
            patterns = builder.build_patterns(root)
            with patch.object(builder, "capture", side_effect=AssertionError("matching must not build")):
                for shape in ((3, 8), (2, 3, 4, 16)):
                    args = (torch.ones(shape), torch.ones(shape[-1]))
                    for model, expected in ((GroupedNormalize(), True), (Normalize(), False)):
                        program = torch.export.export(model, args)
                        graph = canonicalize(program.graph)
                        output, = list(graph.nodes)[-1].args[0]
                        result = patterns["rms_norm"].match(output)
                        self.assertEqual(result is not None, expected)
                        if result is not None:
                            self.assertEqual(result[0]["epsilon"], 0.003)

    def test_format_upgrade_builds_a_new_snapshot(self):
        registered = definitions()[:1]
        current = builder.storage.FORMAT_VERSION
        with TemporaryDirectory() as root:
            with patch.object(builder.storage, "FORMAT_VERSION", current - 1):
                builder.build_patterns(root, registered)
                previous = self.manifest(root)["patterns"]
            builder.build_patterns(root, registered)
            manifest = self.manifest(root)
            self.assertEqual(manifest["format"], current)
            self.assertNotEqual(manifest["patterns"], previous)
            entry = manifest["patterns"][registered[0].name]
            graph = load_graph(Path(root) / entry["file"], entry["fingerprint"])
            self.assertEqual(graph[0]["ndim"], registered[0].examples[0].ndim)
