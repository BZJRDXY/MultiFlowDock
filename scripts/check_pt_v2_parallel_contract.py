#!/usr/bin/env python3
"""Executable parallel-build contracts; no pytest dependency."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from multiflowdock.data_v2.bounded_executor import run_bounded_tasks


def initialize(resource):
    return {"resource": resource, "count": 0, "pid": os.getpid()}


def initialize_failure(resource):
    raise ValueError("intentional initializer failure")


def task(payload, *, worker_state=None, stage_callback=None):
    stage_callback("TEST")
    if payload == "crash":
        os._exit(19)
    if payload == "slow":
        time.sleep(2)
    if payload == "error":
        raise ValueError("intentional task failure")
    worker_state["count"] += 1
    return dict(worker_state)


class SupervisorContract(unittest.TestCase):
    def run_tasks(self, values, **overrides):
        options = dict(worker_callable=task, workers=1, sample_timeout_sec=15,
                       supervisor_poll_sec=0.05, terminate_grace_sec=0.3,
                       max_tasks_per_worker=0, progress_every=10,
                       worker_initializer=initialize, worker_resources=["slot0"],
                       start_method="spawn")
        options.update(overrides)
        return run_bounded_tasks([(str(i), v) for i, v in enumerate(values)], **options)

    def test_persistent_resource_and_recycle(self):
        rows, _ = self.run_tasks([1, 2])
        self.assertEqual(rows["0"]["value"]["pid"], rows["1"]["value"]["pid"])
        self.assertEqual(rows["1"]["value"]["count"], 2)
        rows, summary = self.run_tasks([1, 2], max_tasks_per_worker=1)
        self.assertEqual(summary["worker_recycle_n"], 2)
        self.assertEqual([r["value"]["resource"] for r in rows.values()], ["slot0"] * 2)

    def test_error_crash_timeout_and_init_failure(self):
        rows, _ = self.run_tasks(["error", "crash", 1])
        self.assertEqual([rows[str(i)]["status"] for i in range(3)],
                         ["ERROR", "WORKER_CRASH", "OK"])
        rows, summary = self.run_tasks(["slow"], sample_timeout_sec=1)
        self.assertEqual(rows["0"]["status"], "TIMEOUT")
        self.assertEqual(summary["timeout_n"], 1)
        with self.assertRaisesRegex(RuntimeError, "INITIALIZATION_FAILED"):
            self.run_tasks([1, 2], worker_initializer=initialize_failure)


def check_builder_contract(temp_parent: Path):
    from types import SimpleNamespace
    from multiflowdock.data_v2 import pt_builder as b
    from multiflowdock.data_v2_candidate.identity import sha256_file, canonical_json_bytes
    with tempfile.TemporaryDirectory(prefix="parallel-contract-", dir=temp_parent) as tmp:
        base = Path(tmp)
        source = base / "source"
        index = []
        for raw in ("a", "b"):
            folder = source / "samples" / raw
            folder.mkdir(parents=True)
            manifest = dict(sample_uid=f"uid-{raw}", source_snapshot_uid="snapshot",
                            build_uid=f"build-{raw}", raw_sample_id=raw, sample_directory=raw)
            (folder / "artifact_manifest.json").write_bytes(canonical_json_bytes(manifest))
            index.append(manifest | {"sample_manifest_sha256": sha256_file(folder / "artifact_manifest.json")})
        (source / "root_manifest.json").write_bytes(canonical_json_bytes(dict(
            contract_version=b.AIDOCKING_V2_CONTRACT, root_build_uid="source-root", samples=index)))
        model = base / "fake-model.pt"
        model.write_bytes(b"fixture-not-a-real-ESM-model")

        def sample(**kw):
            raw = Path(kw["aidocking_sample_dir"]).name
            return dict(sample_uid=f"uid-{raw}", build_uid=f"pt-{raw}", raw_sample_id=raw,
                        sample_directory=raw, sample_manifest_sha256=raw * 64)

        def parallel(tasks, **kw):
            assert kw["start_method"] == "spawn"
            assert kw["worker_initializer"] is b._initialize_pt_v2_worker
            return {key: {"status": "OK", "value": {"row": sample(
                aidocking_sample_dir=payload["sample_dir"]), "elapsed_sec": 0.1}}
                    for key, payload in reversed(tasks)}, {"worker_n": 2}

        args = dict(aidocking_root=source, esm_model_path=model)
        with patch.object(b, "verify_aidocking_v2_root"), patch.object(b, "build_pt_v2_sample", side_effect=sample), \
             patch.object(b, "_load_script_module", return_value=SimpleNamespace(ESM2Embedder=lambda **kw: object())):
            serial = b.build_pt_v2_root(output_root=base / "serial", **args)
            with patch("multiflowdock.data_v2.bounded_executor.run_bounded_tasks", side_effect=parallel):
                concurrent = b.build_pt_v2_root(output_root=base / "parallel", pt_worker_devices=("cpu",),
                                               pt_workers_per_device=2, **args)
            assert serial["samples"] == concurrent["samples"]
            assert serial["root_build_uid"] == concurrent["root_build_uid"]
            assert (base / "serial/root_manifest.json").read_bytes() == (base / "parallel/root_manifest.json").read_bytes()
            with patch("multiflowdock.data_v2.bounded_executor.run_bounded_tasks", return_value=({}, {})):
                try:
                    b.build_pt_v2_root(output_root=base / "failed", pt_worker_devices=("cpu",), **args)
                except RuntimeError as exc:
                    assert "PT_V2_BUILD_FAILED" in str(exc)
                else:
                    raise AssertionError("failure was published")
            assert not (base / "failed/root_manifest.json").exists()
            digest = sha256_file(base / "failed/build_report.json")
            recovered = b.build_pt_v2_root(output_root=base / "failed", recover_incomplete=True, **args)
            history = recovered["execution"]["recovery_history"]
            assert sha256_file(base / "failed" / history["build_report.json"]) == digest
            try:
                b.build_pt_v2_root(output_root=base / "failed", recover_incomplete=True, **args)
            except FileExistsError:
                pass
            else:
                raise AssertionError("immutable root was overwritten")
        @b._exclusive_pt_root
        def nested(*, output_root):
            return b.build_pt_v2_root(output_root=output_root, **args)
        try:
            nested(output_root=base / "lock-test")
        except RuntimeError as exc:
            assert "ROOT_BUILD_ALREADY_RUNNING" in str(exc)
        else:
            raise AssertionError("concurrent coordinator was allowed")
    print("[PASS] PT parent-only ordered publication, failure, recovery, immutable root and lock")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--require-builder", action="store_true")
    parser.add_argument("--work-dir", type=Path, default=REPO / ".codex_tmp")
    args = parser.parse_args()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(SupervisorContract))
    if not result.wasSuccessful():
        return 1
    print("[PASS] Spawn supervisor persistence, recycle, errors, crash, timeout and init failure")
    if args.require_builder:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        check_builder_contract(args.work_dir)
    else:
        print("[BUILDER_RUNTIME_NOT_RUN] use --require-builder in the docking environment")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
