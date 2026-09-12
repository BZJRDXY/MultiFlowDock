#!/usr/bin/env python3
"""Guarded two-root PT production launcher; existing builders remain authoritative."""
from __future__ import annotations

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time

BASE = Path("/home/dataset-local/data_local/wuzheyu")
REPO = BASE / "projects/MultiFlowDock"
ESM = BASE / "software/esm/esm2_t33_650M_UR50D.pt"
DATASETS = (
    ("APObind", "APObind_v3_AIDocking_V2_full_20260805_191841",
     "CoFlowDock_APObind_v3_PT_V2_manifest5_fullflex_20260902", "0,1", 10358,
     "038650964c0f2b63a52d2ff66801cbabe59fb2873d7a5a235d417404f62c8e64"),
    ("Apo2Mol", "Apo2Mol_AIDocking_V2_roundtrip11_20260805_203105",
     "CoFlowDock_Apo2Mol_PT_V2_manifest5_fullflex_20260902", "2,3", 24523,
     "42890b7ceaa167a9cc0ce0bedd84d8d1de5560c6240300fa6b072e85372c41ea"),
)
ACTIVE = set()
MUTEX = threading.Lock()
STOP = threading.Event()
EQUIVALENCE_CONTRACT = "pt-parallel-equivalence-reusable-v2-target-timing"
TARGET_TIMING_BRANCHES = ("rigid", "target_theta_replay", "optimized")


def target_graph_comparison_payload(payload):
    """Comparison view only: never modify a published PT or ignore other fields."""
    value = copy.deepcopy(payload)
    for branch in TARGET_TIMING_BRANCHES:
        record = value["torsion_v2_reachability"]["symmetry"][branch]
        elapsed = record["elapsed_ms"]
        if type(elapsed) not in (float, int) or not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError(f"INVALID_REACHABILITY_TIMING:{branch}")
        # Retain the key, but canonicalize only this exact diagnostic value.
        record["elapsed_ms"] = 0.0
    return value


def target_graph_comparison_sha(path):
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=True)
    stream = io.BytesIO()
    torch.save(target_graph_comparison_payload(payload), stream)
    return hashlib.sha256(stream.getvalue()).hexdigest()


def equivalence_manifest(root, manifest):
    """Strict artifact hashes except target_graph's three wall-clock values.

    Call only after the normal strict root verification. Raw hashes are still
    independently checked here; the returned view is evidence, never a PT root.
    """
    root = Path(root).resolve()
    value = copy.deepcopy(manifest)
    for row in value["samples"]:
        folder = (root / "samples" / row["sample_directory"]).resolve()
        if not folder.is_relative_to(root / "samples"):
            raise ValueError("EQUIVALENCE_SAMPLE_PATH_ESCAPE")
        sample_file = folder / "artifact_manifest.json"
        if sha(sample_file) != row["sample_manifest_sha256"]:
            raise ValueError(f"EQUIVALENCE_SAMPLE_HASH_MISMATCH:{folder}")
        sample = read_json(sample_file)
        target_count = 0
        for entry in sample["artifacts"]:
            path = (folder / entry["relative_path"]).resolve()
            if not path.is_relative_to(folder):
                raise ValueError("EQUIVALENCE_ARTIFACT_PATH_ESCAPE")
            if sha(path) != entry["content_sha256"]:
                raise ValueError(f"EQUIVALENCE_ARTIFACT_HASH_MISMATCH:{path}")
            if entry["relative_path"] == "target/target_graph.pt":
                if entry["artifact_type"] != "target_graph" or entry["visibility"] != "TARGET":
                    raise ValueError("EQUIVALENCE_TARGET_GRAPH_CONTRACT")
                target_count += 1
                entry["content_sha256"] = target_graph_comparison_sha(path)
                # This UID derives from raw content hash, already verified by
                # the strict loader. All other artifact metadata stays exact.
                entry["artifact_uid"] = "comparison-only:target-graph-without-walltime"
        if target_count != 1:
            raise ValueError("EQUIVALENCE_REQUIRES_ONE_TARGET_GRAPH")
        row["sample_manifest_sha256"] = object_sha(sample)
    # Both root fields derive from the raw sample manifest hashes. These
    # comparison-only values must never be published as real build identities.
    value["sample_manifest_sha256"] = object_sha(value["samples"])
    value["root_build_uid"] = "comparison-only:root-without-target-walltime"
    return value


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, ensure_ascii=False)
        f.write("\n")


def object_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False).encode("utf-8")).hexdigest()


def reusable_equivalence(execution_dir, binding):
    """Reuse only sealed evidence with identical code/runtime/data/settings."""
    for path in sorted(execution_dir.glob("parallel_*/parallel_equivalence.json"), reverse=True):
        try:
            evidence = read_json(path)
            if not isinstance(evidence, dict):
                continue
            digest = evidence.pop("evidence_sha256", None)
            if (digest != object_sha(evidence)
                    or evidence.get("contract") != EQUIVALENCE_CONTRACT
                    or evidence.get("binding") != binding or evidence.get("status") != "PASS"):
                continue
            manifest = evidence["gate_root_manifest"]
            if (evidence["serial_root_sha256"] != evidence["parallel_root_sha256"]
                    or evidence["serial_root_sha256"] != object_sha(manifest)
                    or len(manifest["samples"]) != binding["gate_samples"]
                    or manifest["n_failed"] != 0):
                continue
            if any(evidence[f"{mode}_raw_root_sha256"] != object_sha(evidence[f"{mode}_raw_root_manifest"])
                   for mode in ("serial", "parallel")):
                continue
            evidence["evidence_sha256"] = digest
            return path, evidence
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None


def stop_children():
    STOP.set()
    with MUTEX:
        children = list(ACTIVE)
    for p in children:
        if p.poll() is None:
            try:
                os.killpg(p.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 20
    for p in children:
        try:
            p.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()


def run(command, log, *, gpus=None):
    if STOP.is_set():
        raise RuntimeError("LAUNCH_CANCELLED")
    env = os.environ.copy()
    env.update(PYTHONPATH=str(REPO) + os.pathsep + env.get("PYTHONPATH", ""), PYTHONUNBUFFERED="1")
    for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[key] = "1"
    if gpus is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpus
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"[START] log={log} GPUs={gpus} command={command}", flush=True)
    start = time.monotonic()
    with log.open("xb") as stream:
        with MUTEX:
            if STOP.is_set():
                raise RuntimeError("LAUNCH_CANCELLED")
            p = subprocess.Popen(command, cwd=REPO, env=env, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
            ACTIVE.add(p)
        try:
            while p.poll() is None:
                try:
                    p.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    with log.open("rb") as f:
                        f.seek(max(0, log.stat().st_size - 2048))
                        tail = f.read().decode("utf-8", errors="replace").splitlines()[-2:]
                    print(f"[RUNNING] {log.name} elapsed={time.monotonic()-start:.0f}s "
                          + " | ".join(tail), flush=True)
            if p.returncode != 0:
                raise RuntimeError(f"COMMAND_FAILED:rc={p.returncode}:log={log}")
        finally:
            # Keep a live child registered so outer interruption cleanup owns it.
            if p.poll() is not None:
                with MUTEX:
                    ACTIVE.discard(p)
    print(f"[COMMAND_PASS] {log} seconds={time.monotonic()-start:.1f}", flush=True)
    return time.monotonic() - start


def common_build(source, output, manifest, *, scope):
    return [sys.executable, "scripts/build_coflowdock_data_v2.py", "build-pt",
            "--publication-scope", scope, "--output-root", str(output),
            "--aidocking-root", str(source), "--pt-root", str(output / "pt_v2"),
            "--fixed-sample-manifest", str(manifest), "--profile", "generator_training",
            "--esm-model-path", str(ESM), "--esm-device", "cuda:0", "--limit", "0",
            "--progress-every", "10", "--pt-verify-workers", "12"]


def dataset_job(spec, args, stamp, gate_base):
    name, source_name, root_name, gpus, count, expected_sha = spec
    source = BASE / "datasets/aigen_doocking" / source_name / "aidocking_v2"
    root = BASE / "datasets/cache" / root_name
    manifest = root / "production_manifest.jsonl"
    attempt = root / "execution" / f"parallel_{stamp}"
    attempt.mkdir(parents=True, exist_ok=False)
    code_paths = ["multiflowdock/data_v2/pt_builder.py", "multiflowdock/data_v2/bounded_executor.py",
                  "multiflowdock/data_v2/pt_schema_v2.py", "scripts/build_coflowdock_data_v2.py",
                  "scripts/run_pt_v2_full_parallel.py", "scripts/check_pt_v2_parallel_contract.py",
                  "scripts/build_protein_esmembedding_sidecar_v2.py"]
    write_json(attempt / "launch.json", dict(dataset=name, gpus=gpus,
        workers_per_device=args.workers_per_device, total_sample_workers=2*args.workers_per_device,
        manifest_sha256=expected_sha, n_selected=count, argv=sys.argv,
        source_hashes={p: sha(REPO / p) for p in code_paths}))
    binding = dict(execution=args.execution_fingerprint, physical_gpus=gpus,
                   source_root_sha256=sha(source / "root_manifest.json"),
                   production_manifest_sha256=expected_sha, gate_samples=args.gate_samples,
                   workers_per_device=args.workers_per_device)
    unpublished = not (root / "pt_v2/root_manifest.json").exists()
    reused = reusable_equivalence(root / "execution", binding) if unpublished else None
    if reused is not None:
        evidence_path, evidence = reused
        write_json(attempt / "parallel_equivalence.json", evidence)
        write_json(attempt / "equivalence_reuse.json", dict(source=str(evidence_path), sha256=sha(evidence_path)))
        print(f"[PARALLEL_EQUIVALENCE_REUSED] {name} source={evidence_path}", flush=True)
    if unpublished and reused is None:
        gate = gate_base / name
        gate.mkdir(parents=True)
        rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
        # Equivalence, not a scientific selection experiment: fixed spread over
        # the production manifest and no alteration of the full selection.
        selected = [rows[(i * (len(rows)-1)) // (args.gate_samples-1)] for i in range(args.gate_samples)]
        gate_manifest = gate / "manifest.jsonl"
        with gate_manifest.open("x", encoding="utf-8") as f:
            for row in selected:
                f.write(json.dumps(row, sort_keys=True) + "\n")
        times = {}
        for mode in ("serial", "parallel"):
            command = common_build(source, gate / mode, gate_manifest, scope="audit")
            if mode == "parallel":
                command += ["--pt-worker-device", "cuda:0", "--pt-worker-device", "cuda:1",
                            "--pt-workers-per-device", str(args.workers_per_device)]
            times[mode] = run(command, gate / f"{mode}.log", gpus=gpus)
        serial_raw = read_json(gate / "serial/pt_v2/root_manifest.json")
        parallel_raw = read_json(gate / "parallel/pt_v2/root_manifest.json")
        serial = equivalence_manifest(gate / "serial/pt_v2", serial_raw)
        parallel = equivalence_manifest(gate / "parallel/pt_v2", parallel_raw)
        comparison = dict(contract=EQUIVALENCE_CONTRACT,
                          serial_semantic_sha256=object_sha(serial), parallel_semantic_sha256=object_sha(parallel),
                          ignored_value_paths=[f"torsion_v2_reachability.symmetry.{b}.elapsed_ms"
                                               for b in TARGET_TIMING_BRANCHES],
                          serial_raw_root_sha256=object_sha(serial_raw),
                          parallel_raw_root_sha256=object_sha(parallel_raw))
        write_json(gate / "comparison.json", comparison)
        if serial != parallel or len(serial["samples"]) != args.gate_samples or serial["n_failed"] != 0:
            raise RuntimeError(f"PARALLEL_EQUIVALENCE_FAILED:{name}:preserve={gate}")
        evidence = dict(status="PASS", sample_count=args.gate_samples,
                        selection=selected, selection_sha256=sha(gate_manifest),
                        sample_index=serial_raw["samples"], root_build_uid=serial_raw["root_build_uid"],
                        times_sec=times, gate_root_manifest=serial,
                        serial_raw_root_manifest=serial_raw, parallel_raw_root_manifest=parallel_raw,
                        serial_raw_root_sha256=object_sha(serial_raw), parallel_raw_root_sha256=object_sha(parallel_raw),
                        comparison=comparison)
        evidence.update(contract=EQUIVALENCE_CONTRACT, binding=binding,
                        serial_root_sha256=object_sha(serial), parallel_root_sha256=object_sha(parallel))
        evidence["evidence_sha256"] = object_sha(evidence)
        # Durable evidence embeds selection/index/hashes; full roots never
        # consume temporary outputs paths or copied gate PT payloads.
        write_json(attempt / "parallel_equivalence.json", evidence)
        print(f"[PARALLEL_EQUIVALENCE_PASS] {name} n={args.gate_samples}", flush=True)
    audit = attempt / "scientific_audit"
    if unpublished:
        command = common_build(source, root, manifest, scope="production")
        command += ["--pt-worker-device", "cuda:0", "--pt-worker-device", "cuda:1",
                    "--pt-workers-per-device", str(args.workers_per_device),
                    "--pt-sample-timeout-sec", "3600", "--pt-max-tasks-per-worker", "1000",
                    "--recover-incomplete", "--pt-scientific-output", str(audit)]
        run(command, attempt / "build_and_combined_verify.log", gpus=gpus)
    else:
        command = common_build(source, root, manifest, scope="production")
        command[2] = "verify"
        command += ["--pt-scientific-output", str(audit)]
        run(command, attempt / "combined_verify_existing.log", gpus=gpus)
    published = read_json(root / "pt_v2/root_manifest.json")
    if (published["n_published"] != count or published["n_failed"] != 0
            or published["fixed_sample_manifest_sha256"] != expected_sha):
        raise RuntimeError(f"FULL_PT_SELECTION_COUNT_MISMATCH:{name}")
    write_json(attempt / "completion.json", dict(status="BUILD_VERIFY_SCIENTIFIC_PASS",
               n_published=count, root_manifest_sha256=sha(root / "pt_v2/root_manifest.json"),
               scientific_summary_sha256=sha(audit / "summary.json")))
    print(f"[FULL_PT_COMPLETE] {name} published={count} evidence={attempt}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers-per-device", type=int, choices=(1, 2), default=2)
    parser.add_argument("--gate-samples", type=int, default=8)
    args = parser.parse_args()
    if not 4 <= args.gate_samples <= 32:
        raise ValueError("gate-samples must be in [4,32]")
    if Path(__file__).resolve().parents[1] != REPO or os.name != "posix":
        raise RuntimeError(f"RUN_ONLY_FROM_DEPLOYED_SERVER_PROJECT:{REPO}")
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"launcher signal={signum}")
    signal.signal(signal.SIGTERM, interrupted)
    os.chdir(REPO)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    gate = BASE / "outputs" / f"pt_v2_parallel_equivalence_{stamp}"
    gate.mkdir(parents=True, exist_ok=False)
    import fcntl
    locks = []
    pool = None
    try:
        print("[PREFLIGHT] checking immutable manifests, ESM hash and idle GPU memory", flush=True)
        for name, source_name, root_name, _, n, digest in DATASETS:
            root = BASE / "datasets/cache" / root_name
            manifest = root / "production_manifest.jsonl"
            if sha(manifest) != digest:
                raise RuntimeError(f"PRODUCTION_MANIFEST_HASH_MISMATCH:{name}")
            lines = [line for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
            if len(lines) != n:
                raise RuntimeError(f"PRODUCTION_MANIFEST_COUNT_MISMATCH:{name}")
            handle = (root / ".parallel_launch.lock").open("a+b")
            locks.append(handle)
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            if not (BASE / "datasets/aigen_doocking" / source_name / "aidocking_v2/root_manifest.json").is_file():
                raise FileNotFoundError(source_name)
        if sha(ESM) != "ea9d0522b335a8778dea6535a65301f10208dece28cd5865482b0b1fc446168c":
            raise RuntimeError("ESM_HASH_MISMATCH")
        gpu_info = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"], text=True)
        free = {int(a.strip()): int(b.strip()) for a, b in (line.split(",") for line in gpu_info.splitlines())}
        if any(free.get(i, 0) < 60000 for i in range(4)):
            raise RuntimeError(f"FOUR_GPUS_REQUIRE_AT_LEAST_60000_MIB_FREE_EACH:{free}")
        # Conservative invalidation: any executable project change or relevant
        # runtime/GPU/numerical-environment change requires a fresh small gate.
        code_hashes = {p.relative_to(REPO).as_posix(): sha(p)
                       for folder in ("multiflowdock", "usfmdock", "scripts", "tools")
                       for p in sorted((REPO / folder).rglob("*.py"))}
        runtime = subprocess.check_output([sys.executable, "-c",
            "import sys,json,torch,rdkit,numpy,scipy,platform,importlib.metadata as m; print(json.dumps(dict(python=sys.version,"
            "torch=torch.__version__,cuda=torch.version.cuda,rdkit=rdkit.__version__,"
            "numpy=numpy.__version__,scipy=scipy.__version__,platform=platform.platform(),"
            "packages=sorted((d.metadata['Name'],d.version) for d in m.distributions() if d.metadata['Name']))))"], text=True)
        args.execution_fingerprint = dict(
            code_tree_sha256=object_sha(code_hashes), runtime=json.loads(runtime),
            esm_sha256="ea9d0522b335a8778dea6535a65301f10208dece28cd5865482b0b1fc446168c",
            gpu_runtime=subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,driver_version",
                                                 "--format=csv,noheader"], text=True),
            environment={k: os.environ.get(k) for k in ("PYTHONPATH", "PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG",
                         "NVIDIA_TF32_OVERRIDE", "PYTORCH_CUDA_ALLOC_CONF")})
        run([sys.executable, "-m", "compileall", "-q", "multiflowdock", "scripts", "tools", "tests"], gate / "compile.log")
        run([sys.executable, "scripts/check_pt_v2_parallel_contract.py", "--require-builder",
             "--work-dir", str(gate / "contract_tmp")], gate / "parallel_contract.log")
        run([sys.executable, "scripts/check_pt_v2_schema_v5_contract.py"], gate / "schema_contract.log")
        run([sys.executable, "scripts/check_pt_v2_execution_simplification_contract.py", "--require-runtime",
             "--work-dir", str(gate / "contract_tmp")], gate / "combined_execution_contract.log")
        print(f"[FULL_PT_PLAN] 4 GPUs; {4*args.workers_per_device} sample workers; "
              "12 verification/audit threads per root; no target/schema change", flush=True)
        pool = ThreadPoolExecutor(max_workers=2)
        futures = [pool.submit(dataset_job, spec, args, stamp, gate) for spec in DATASETS]
        failures = []
        for future in as_completed(futures):
            try:
                future.result()
            except Exception as exc:
                failures.append(exc)
                print(f"[DATASET_FAILED_OTHER_ROOT_CONTINUES] {type(exc).__name__}:{exc}", flush=True)
        if failures:
            raise RuntimeError(f"FULL_PT_DATASET_FAILURES:{len(failures)}") from failures[0]
        print("[BOTH_FULL_PT_BUILD_VERIFY_SCIENTIFIC_PASS] expected_total=34881", flush=True)
    except BaseException:
        stop_children()
        print(f"[STOPPED_WITH_EVIDENCE] gate={gate}; formal logs remain in each datasets/cache root/execution", flush=True)
        raise
    finally:
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)
        for handle in locks:
            handle.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
