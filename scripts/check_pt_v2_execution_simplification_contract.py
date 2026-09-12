#!/usr/bin/env python3
"""Execution-only regressions. --require-runtime imports real Torch modules.

Without Torch, load the unchanged orchestration function ASTs and mock scientific
dependencies: this tests call counts/control flow, NOT molecular correctness.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
from collections.abc import Mapping
import json
from pathlib import Path
import platform
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from scripts import run_pt_v2_full_parallel as launch

MODULE = None
WORK_DIR = REPO / ".codex_tmp"
REQUIRE_RUNTIME = False


def plumbing_module():
    module = ModuleType("scientific_audit_plumbing_only")
    tree = ast.parse((REPO / "multiflowdock/data_v2/scientific_audit.py").read_text(encoding="utf-8"))
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef)
             and n.name in {"_audit_batch", "audit_pt_v2_scientific_contract"}]
    module.__dict__.update(Path=Path, json=json, Mapping=Mapping, ThreadPoolExecutor=ThreadPoolExecutor,
                           as_completed=as_completed, sys=sys, platform=platform,
                           torch=SimpleNamespace(__version__="fixture"),
                           SCIENTIFIC_AUDIT_CONTRACT="fixture", PT_V2_CONTRACT="fixture")
    exec(compile(ast.Module(body=nodes, type_ignores=[]), "scientific_audit.py", "exec"), module.__dict__)
    return module


def packed(samples):
    n = len(samples)
    return SimpleNamespace(targets={}, inputs={
        "lig_ptr": [0, n], "res_ptr": [0, n], "prot_atom_ptr": [0, n],
        "lig_atom_feat": SimpleNamespace(shape=(n, 1)),
        "prot_res_pos": SimpleNamespace(shape=(n, 3)),
        "prot_atom_pos_apo": SimpleNamespace(shape=(n, 3)),
    })


class CombinedAuditTests(unittest.TestCase):
    def test_one_training_load_and_one_isolated_input_load(self):
        samples = [object(), object()]
        calls = []
        training = SimpleNamespace(load_index=lambda i: (calls.append(("train", i)) or samples[i]),
                                   _manifest=lambda i: (Path(str(i)), {"id": i}))
        inputs = SimpleNamespace(load_index=lambda i: (calls.append(("input", i)) or
                                                       SimpleNamespace(opened_artifacts=["input/graph.pt"])))
        seen = []
        def audit(folder, manifest, sample, **kw):
            seen.append(sample)
            return {"id": manifest["id"]}
        with patch.object(MODULE, "collate_strict_pt_v2", packed, create=True), \
             patch.object(MODULE, "_audit_loaded", audit, create=True):
            rows = MODULE._audit_batch(training, inputs, [0, 1], peptide_fracture_cutoff=2.)
        self.assertEqual(rows, {0: {"id": 0}, 1: {"id": 1}})
        self.assertEqual(seen, samples)
        self.assertCountEqual(calls, [(kind, i) for kind in ("train", "input") for i in (0, 1)])

    def test_leakage_and_all_collate_failures_still_rejected(self):
        training = SimpleNamespace(load_index=lambda i: object(), _manifest=lambda i: (Path("x"), {}))
        inputs = SimpleNamespace(load_index=lambda i: SimpleNamespace(opened_artifacts=["target/endpoint.pt"]))
        with patch.object(MODULE, "collate_strict_pt_v2", packed, create=True):
            with self.assertRaisesRegex(RuntimeError, "INPUT_ONLY_LOADER_OPENED_TARGET"):
                MODULE._audit_batch(training, inputs, [0], peptide_fracture_cutoff=2.)
        for key in ("lig_ptr", "res_ptr", "prot_atom_ptr", "targets"):
            value = packed([object()])
            if key == "targets":
                value.targets = None
            else:
                value.inputs[key] = [0, 999]
            with self.subTest(key=key), patch.object(MODULE, "collate_strict_pt_v2", lambda _: value, create=True):
                with self.assertRaisesRegex(RuntimeError, "SCIENTIFIC_AUDIT_STRICT_COLLATE"):
                    MODULE._audit_batch(training, inputs, [0], peptide_fracture_cutoff=2.)

    def test_full_orchestration_counts_order_tail_batch_and_evidence(self):
        from enum import Enum
        class Profile(str, Enum):
            INPUT_ONLY = "input_only"
            TRAIN = "train"
        counts = {}
        class Loader:
            def __init__(self, root, profile): self.profile = profile
            def __len__(self): return 5
            def _manifest(self, i): return Path(str(i)), {"raw_sample_id": str(i)}
            def load_index(self, i):
                key = (self.profile, i)
                counts[key] = counts.get(key, 0) + 1
                return SimpleNamespace(index=i, opened_artifacts=["input/graph.pt"])
        def audit(folder, manifest, sample, **kw):
            return dict(raw_sample_id=str(sample.index), contract_ok=True, contract_failures=[])
        def write_json(path, data): path.write_text(json.dumps(data), encoding="utf-8")
        with tempfile.TemporaryDirectory(dir=WORK_DIR) as temp:
            root = Path(temp)
            (root / "root_manifest.json").write_text('{"profile":"train"}', encoding="utf-8")
            dependencies = dict(BuildProfile=Profile, StrictPTV2Loader=Loader, _audit_loaded=audit,
                                collate_strict_pt_v2=packed, sha256_file=launch.sha,
                                load_fixed_sample_manifest=lambda _: ([], ""),
                                _write_json=write_json, _atomic_write=lambda p, b: p.write_bytes(b),
                                _summary=lambda rows: dict(status="PASS", sample_n=len(rows)))
            with patch.dict(MODULE.__dict__, dependencies):
                result = MODULE.audit_pt_v2_scientific_contract(pt_root=root, output_dir=root / "audit", workers=2)
            self.assertEqual(result["strict_verification"]["strict_collate_batch_n"], 2)
            self.assertEqual(len(counts), 10)
            self.assertEqual(set(counts.values()), {1})
            rows = [json.loads(line) for line in (root / "audit/sample_audit.jsonl").read_text().splitlines()]
            self.assertEqual([r["raw_sample_id"] for r in rows], list(map(str, range(5))))
            hashes = launch.read_json(root / "audit/evidence_hashes.json")["outputs"]
            for name, digest in hashes.items():
                self.assertEqual(launch.sha(root / "audit" / name), digest)


class EquivalenceReuseTests(unittest.TestCase):
    @staticmethod
    def payload():
        return dict(target_xyz=[1.0, 2.0, 3.0], valid=[1],
                    torsion_v2_reachability=dict(symmetry={
                        b: dict(elapsed_ms=1.0, rmsd=0.2, match_count_evaluated=4)
                        for b in launch.TARGET_TIMING_BRANCHES}))

    def test_only_three_exact_timing_values_are_ignored(self):
        original = self.payload()
        changed = copy.deepcopy(original)
        for b in launch.TARGET_TIMING_BRANCHES:
            changed["torsion_v2_reachability"]["symmetry"][b]["elapsed_ms"] = 99.0
        self.assertEqual(launch.target_graph_comparison_payload(original),
                         launch.target_graph_comparison_payload(changed))
        self.assertEqual(original, self.payload())  # no in-place mutation
        for change in (lambda p: p["target_xyz"].__setitem__(0, 1.000001),
                       lambda p: p["valid"].__setitem__(0, 0),
                       lambda p: p.__setitem__("elapsed_ms", 3),
                       lambda p: p["torsion_v2_reachability"]["symmetry"]["rigid"].__setitem__("rmsd", .3)):
            value = self.payload()
            change(value)
            self.assertNotEqual(launch.target_graph_comparison_payload(original),
                                launch.target_graph_comparison_payload(value))
        for bad in (float("nan"), float("inf"), -1, "1", True):
            value = self.payload()
            value["torsion_v2_reachability"]["symmetry"]["rigid"]["elapsed_ms"] = bad
            with self.assertRaises(ValueError):
                launch.target_graph_comparison_payload(value)
        value = self.payload()
        del value["torsion_v2_reachability"]["symmetry"]["optimized"]["elapsed_ms"]
        with self.assertRaises(KeyError):
            launch.target_graph_comparison_payload(value)

    def test_manifest_comparison_integrity_and_scientific_changes(self):
        with tempfile.TemporaryDirectory(dir=WORK_DIR) as temp:
            root = Path(temp)
            folder = root / "samples/example"
            folder.mkdir(parents=True)
            def manifest(payload, extra=b"fixed"):
                target = folder / "target/target_graph.pt"
                target.parent.mkdir(exist_ok=True)
                target.write_text(json.dumps(payload), encoding="utf-8")
                (folder / "other.pt").write_bytes(extra)
                sample = dict(artifacts=[dict(relative_path="target/target_graph.pt",
                    artifact_type="target_graph", visibility="TARGET", content_sha256=launch.sha(target),
                    artifact_uid="raw:" + launch.sha(target)), dict(relative_path="other.pt",
                    content_sha256=launch.sha(folder / "other.pt"), artifact_uid="fixed")])
                (folder / "artifact_manifest.json").write_text(json.dumps(sample), encoding="utf-8")
                return dict(samples=[dict(sample_directory="example",
                    sample_manifest_sha256=launch.sha(folder / "artifact_manifest.json"))],
                    root_build_uid="raw:" + launch.sha(target), sample_manifest_sha256=launch.sha(target), n_failed=0)
            def target_sha(path):
                return launch.object_sha(launch.target_graph_comparison_payload(launch.read_json(path)))
            with patch.object(launch, "target_graph_comparison_sha", target_sha):
                original = launch.equivalence_manifest(root, manifest(self.payload()))
                value = self.payload()
                value["torsion_v2_reachability"]["symmetry"]["rigid"]["elapsed_ms"] = 2.
                self.assertEqual(original, launch.equivalence_manifest(root, manifest(value)))
                value["target_xyz"][0] += .000001
                self.assertNotEqual(original, launch.equivalence_manifest(root, manifest(value)))
                self.assertNotEqual(original, launch.equivalence_manifest(root, manifest(self.payload(), b"changed")))
                current = manifest(self.payload())
                (folder / "other.pt").write_bytes(b"corrupt")
                with self.assertRaisesRegex(ValueError, "ARTIFACT_HASH_MISMATCH"):
                    launch.equivalence_manifest(root, current)

    def test_real_torch_target_serialization(self):
        if not REQUIRE_RUNTIME:
            self.skipTest("Torch serialization is mandatory with --require-runtime on server")
        import torch
        with tempfile.TemporaryDirectory(dir=WORK_DIR) as temp:
            path = Path(temp) / "target.pt"
            value = self.payload()
            value["target_xyz"] = torch.tensor([[1., 2., 3.]])
            torch.save(value, path)
            baseline = launch.target_graph_comparison_sha(path)
            value["torsion_v2_reachability"]["symmetry"]["rigid"]["elapsed_ms"] = 7.
            torch.save(value, path)
            self.assertEqual(baseline, launch.target_graph_comparison_sha(path))
            value["target_xyz"][0, 0] += .00001
            torch.save(value, path)
            self.assertNotEqual(baseline, launch.target_graph_comparison_sha(path))
            value["target_xyz"] = torch.tensor([[1., 2., 3.]], dtype=torch.float64)
            torch.save(value, path)
            self.assertNotEqual(baseline, launch.target_graph_comparison_sha(path))
            value["target_xyz"] = torch.tensor([1., 2., 3.])
            torch.save(value, path)
            self.assertNotEqual(baseline, launch.target_graph_comparison_sha(path))

    def test_exact_binding_only_and_tamper_rejection(self):
        binding = dict(gate_samples=4, data="root-a", runtime="env-a", code="code-a", workers=2)
        manifest = dict(samples=[{}] * 4, n_failed=0)
        evidence = dict(contract=launch.EQUIVALENCE_CONTRACT, status="PASS", binding=binding,
                        gate_root_manifest=manifest, serial_root_sha256=launch.object_sha(manifest),
                        parallel_root_sha256=launch.object_sha(manifest))
        for mode in ("serial", "parallel"):
            evidence[f"{mode}_raw_root_manifest"] = manifest
            evidence[f"{mode}_raw_root_sha256"] = launch.object_sha(manifest)
        evidence["evidence_sha256"] = launch.object_sha(evidence)
        with tempfile.TemporaryDirectory(dir=WORK_DIR) as temp:
            root = Path(temp)
            path = root / "parallel_test/parallel_equivalence.json"
            launch.write_json(path, evidence)
            self.assertIsNotNone(launch.reusable_equivalence(root, binding))
            for key in binding:
                changed = dict(binding, **{key: "changed"})
                self.assertIsNone(launch.reusable_equivalence(root, changed))
            corrupt = copy.deepcopy(evidence)
            corrupt["gate_root_manifest"]["n_failed"] = 1
            path.write_text(json.dumps(corrupt), encoding="utf-8")
            self.assertIsNone(launch.reusable_equivalence(root, binding))
            corrupt.pop("evidence_sha256")
            corrupt["evidence_sha256"] = launch.object_sha(corrupt)
            path.write_text(json.dumps(corrupt), encoding="utf-8")
            self.assertIsNone(launch.reusable_equivalence(root, binding))


def main():
    global MODULE, WORK_DIR, REQUIRE_RUNTIME
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-runtime", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=WORK_DIR)
    args = parser.parse_args()
    REQUIRE_RUNTIME = args.require_runtime
    WORK_DIR = args.work_dir
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    if args.require_runtime:
        from multiflowdock.data_v2 import scientific_audit
        MODULE = scientific_audit
    else:
        MODULE = plumbing_module()
        print("[PLUMBING_ONLY] AST execution with mocked scientific dependencies; NOT a Torch/scientific test")
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromTestCase(c)
                               for c in (CombinedAuditTests, EquivalenceReuseTests))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
