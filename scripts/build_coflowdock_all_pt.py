from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


def _bool_int(x: Any) -> bool:
    if isinstance(x, bool):
        return x
    return str(x).strip().lower() in {"1", "true", "yes", "y", "on"}


def _fmt_duration(sec: float) -> str:
    sec = max(0.0, float(sec))
    if sec < 90:
        return f"{sec:.1f}s"
    minutes, seconds = divmod(sec, 60.0)
    if minutes < 90:
        return f"{int(minutes)}m{int(seconds):02d}s"
    hours, minutes = divmod(minutes, 60.0)
    return f"{int(hours)}h{int(minutes):02d}m"


def _format_cmd(cmd: list[str]) -> str:
    try:
        return shlex.join([str(x) for x in cmd])
    except Exception:
        return " ".join(str(x) for x in cmd)


def _stage_banner(index: int, total: int, stage: str, cmd: list[str]) -> None:
    print("", flush=True)
    print("=" * 88, flush=True)
    print(f"[PT][{index}/{total}] START {stage}", flush=True)
    print(f"[PT][{index}/{total}] CMD { _format_cmd(cmd) }", flush=True)
    print("=" * 88, flush=True)


def _run(cmd: list[str], *, stage: str, index: int, total: int, dry_run: bool = False) -> dict[str, Any]:
    _stage_banner(index, total, stage, cmd)
    t0 = time.time()
    if dry_run:
        print(f"[PT][{index}/{total}] DRY-RUN {stage}", flush=True)
        return {"cmd": cmd, "returncode": 0, "dry_run": True, "elapsed_sec": 0.0}
    proc = subprocess.run(cmd)
    elapsed = time.time() - t0
    status = "OK" if int(proc.returncode) == 0 else "FAIL"
    print(f"[PT][{index}/{total}] {status} {stage} returncode={int(proc.returncode)} elapsed={_fmt_duration(elapsed)}", flush=True)
    return {"cmd": cmd, "returncode": int(proc.returncode), "dry_run": False, "elapsed_sec": elapsed}


def _cache_dirs(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return [d for d in sorted(root.iterdir()) if d.is_dir() and (d / "graph.pt").exists()]


def _write_limit_id_list(root: Path, limit: int) -> str:
    dirs = _cache_dirs(root)
    if int(limit) > 0:
        dirs = dirs[: int(limit)]
    tmp = tempfile.NamedTemporaryFile("w", delete=False, encoding="utf-8", prefix="coflowdock_ids_", suffix=".txt")
    with tmp:
        for d in dirs:
            tmp.write(d.name + "\n")
    return str(tmp.name)


def _target_dirs(root: Path, limit: int) -> list[Path]:
    dirs = _cache_dirs(root)
    if int(limit) > 0:
        dirs = dirs[: int(limit)]
    return dirs


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _maybe_read_json(path: Path) -> dict[str, Any]:
    try:
        if path.exists():
            return _read_json(path)
    except Exception as e:
        return {"read_error": f"{type(e).__name__}: {e}", "path": str(path)}
    return {}


def _print_preflight_summary(preflight_dir: Path) -> dict[str, Any]:
    summary = _maybe_read_json(preflight_dir / "raw_pt_preflight_summary.json")
    if not summary:
        return {}
    flag_counter = summary.get("flag_counter", {}) or {}
    top_flags = sorted(flag_counter.items(), key=lambda kv: int(kv[1]), reverse=True)[:8]
    top_text = ", ".join(f"{k}={v}" for k, v in top_flags) if top_flags else "none"
    print(
        "[PT][PREFLIGHT] "
        f"n={summary.get('n')} ok={summary.get('ok_n')} flagged={summary.get('flagged_n')} "
        f"hard_fail={summary.get('hard_fail_n')} top_flags={top_text}",
        flush=True,
    )
    return summary


def _print_base_summary(cache_root: Path) -> dict[str, Any]:
    summary = _maybe_read_json(cache_root / "coflow_apo2mol_summary.json")
    if not summary:
        return {}
    n_total = int(summary.get("n_total", 0) or 0)
    n_fail = int(summary.get("n_fail", 0) or 0)
    fail_frac = float(summary.get("fail_frac", n_fail / max(1, n_total)) or 0.0)
    print(
        "[PT][BASE] "
        f"n_total={n_total} n_ok={summary.get('n_ok')} n_fail={n_fail} "
        f"fail_frac={fail_frac:.2%} policy_ok={summary.get('failure_policy_ok')} "
        f"reason={summary.get('failure_policy_reason', '')}",
        flush=True,
    )
    fails = summary.get("fails", []) or []
    for item in fails[:10]:
        print(f"[PT][BASE][SKIP] {item.get('id')} code={item.get('code')} msg={item.get('message')}", flush=True)
    if len(fails) > 10:
        print(f"[PT][BASE][SKIP] ... {len(fails) - 10} more; see coflow_apo2mol_summary.json", flush=True)
    manifest = _maybe_read_json(cache_root / "coflow_train_manifest_summary.json")
    if manifest:
        print(
            "[PT][BASE] manifest "
            f"n_total={manifest.get('n_total')} n_ok={manifest.get('n_ok')} "
            f"ok_ids_file={manifest.get('ok_ids_file')}",
            flush=True,
        )
        summary["manifest_summary"] = manifest
    return summary


def _print_output_check(stage: str, check: dict[str, Any]) -> None:
    counts = check.get("counts", {}) or {}
    counts_text = ", ".join(f"{k}={v}" for k, v in counts.items()) if counts else "none"
    print(
        f"[PT][CHECK] {stage} ok={check.get('ok')} "
        f"expected={check.get('expected')} n_graph={check.get('n_graph')} counts={counts_text}",
        flush=True,
    )
    missing = check.get("missing_examples", {}) or {}
    if missing:
        print(f"[PT][CHECK][MISSING] {stage} examples={json.dumps(missing, ensure_ascii=False)}", flush=True)


def _verify_sidecars(root: Path, limit: int, names: list[str]) -> dict[str, Any]:
    dirs = _target_dirs(root, limit)
    counts = {name: sum(1 for d in dirs if (d / name).exists()) for name in names}
    missing = {
        name: [d.name for d in dirs if not (d / name).exists()][:10]
        for name in names
        if counts.get(name, 0) < len(dirs)
    }
    return {
        "ok": bool(dirs) and all(v == len(dirs) for v in counts.values()),
        "n_graph": len(dirs),
        "expected": len(dirs),
        "counts": counts,
        "missing_examples": missing,
    }




def _verify_rdkit_outputs(root: Path, limit: int) -> dict[str, Any]:
    """Verify sibling torsion/canonical sidecars share one generation identity."""
    dirs = _target_dirs(root, limit)
    names = ["rdkit_torsion_sidecar.pt", "ligand_rdkit_min_energy_sidecar.pt"]
    counts = {name: 0 for name in names}
    counts.update({"cross_contract_ok": 0, "canonical_valid": 0, "canonical_invalid": 0})
    missing: dict[str, list[str]] = {}
    bad: list[dict[str, str]] = []
    try:
        import torch
        repo_root = str(Path(__file__).resolve().parents[1])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from multiflowdock.chemistry.rdkit_seed_contract import validate_rdkit_seed_pair
    except Exception as e:
        return {"ok": False, "n_graph": len(dirs), "expected": len(dirs), "counts": counts, "error": f"contract import failed: {e}"}
    for d in dirs:
        paths = {name: d / name for name in names}
        miss = [name for name, path in paths.items() if not path.exists()]
        if miss:
            for name in miss:
                missing.setdefault(name, [])
                if len(missing[name]) < 10:
                    missing[name].append(d.name)
            continue
        for name in names:
            counts[name] += 1
        try:
            tor = torch.load(paths[names[0]], map_location="cpu", weights_only=False)
            can = torch.load(paths[names[1]], map_location="cpu", weights_only=False)
            validate_rdkit_seed_pair(tor, can, require_valid=False)
            valid = bool(can.get("canonical_seed_valid", False))
            if valid:
                counts["canonical_valid"] += 1
            else:
                counts["canonical_invalid"] += 1
            counts["cross_contract_ok"] += 1
        except Exception as e:
            if len(bad) < 10:
                bad.append({"complex_id": d.name, "error": f"{type(e).__name__}: {e}"})
    ok = bool(dirs) and counts["cross_contract_ok"] == len(dirs)
    return {
        "ok": ok,
        "n_graph": len(dirs),
        "expected": len(dirs),
        "counts": counts,
        "missing_examples": missing,
        "contract_error_examples": bad,
    }

def _verify_legacy_inputs(root: Path, limit: int) -> dict[str, Any]:
    dirs = _target_dirs(root, limit)
    counts = {
        "input_ligand_sdf": 0,
        "interaction_protein_pdb": 0,
    }
    missing: dict[str, list[str]] = {"input_ligand_sdf": [], "interaction_protein_pdb": []}
    for d in dirs:
        try:
            meta = _read_json(d / "meta.json")
        except Exception:
            for key in missing:
                if len(missing[key]) < 10:
                    missing[key].append(d.name)
            continue
        for key in counts:
            p = Path(str(meta.get(key, "") or ""))
            if p.exists():
                counts[key] += 1
            elif len(missing[key]) < 10:
                missing[key].append(d.name)
    missing = {k: v for k, v in missing.items() if v}
    return {
        "ok": bool(dirs) and all(v == len(dirs) for v in counts.values()),
        "n_graph": len(dirs),
        "expected": len(dirs),
        "counts": counts,
        "missing_examples": missing,
    }


def _verify_stage_outputs(stage: str, root: Path, limit: int) -> dict[str, Any]:
    expected_by_stage = {
        "protein_esm": ["protein_esm_sidecar.pt"],
        "protein_atom_static": ["protein_atom_static.pt"],
        "protein_flex_topology": ["protein_flex_topology_sidecar.pt"],
        "rdkit_torsion": ["rdkit_torsion_sidecar.pt", "ligand_rdkit_min_energy_sidecar.pt"],
        "energy": ["energy_sidecar.pt"],
        "interaction": ["interaction_sidecar.pt"],
        "coflow_v05": [
            "coflow_flex_endpoint_sidecar.pt",
            "coflow_region_mechanism_sidecar.pt",
            "coflow_path_probe_sidecar.pt",
        ],
    }
    if stage == "legacy_inputs":
        return _verify_legacy_inputs(root, limit)
    if stage == "rdkit_torsion":
        return _verify_rdkit_outputs(root, limit)
    names = expected_by_stage.get(stage)
    if not names:
        dirs = _target_dirs(root, limit)
        return {"ok": bool(dirs), "n_graph": len(dirs), "expected": len(dirs), "counts": {}}
    return _verify_sidecars(root, limit, names)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="One-command CoFlowDock PT/cache builder: base v04 cache plus all required Stage2/v05 sidecars.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--cache_root", type=str, default="", help="Existing cache root to complete in place.")
    ap.add_argument("--input_root", type=str, default="", help="Raw Apo2Mol input root. If set, --output_root is used as the cache root.")
    ap.add_argument("--output_root", type=str, default="", help="Output cache root when building from --input_root.")
    ap.add_argument("--python", type=str, default=sys.executable, help="Python executable used for sub-builders.")
    ap.add_argument("--repo_root", type=str, default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--limit", type=int, default=0, help="Limit complexes for smoke tests. 0 means all.")
    ap.add_argument("--n_jobs", type=int, default=1, help="Jobs for the raw Apo2Mol base-cache builder.")
    ap.add_argument("--overwrite", type=int, nargs="?", const=1, default=0, choices=[0, 1])
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--report", type=str, default="")
    ap.add_argument("--preflight_raw", type=int, default=1, choices=[0, 1], help="Run raw apo/holo/ligand input audit before building base cache from --input_root.")
    ap.add_argument("--preflight_strict", type=int, default=1, choices=[0, 1], help="Fail before PT production if the raw input audit finds hard-fail flags.")
    ap.add_argument("--preflight_out_dir", type=str, default="", help="Directory for raw preflight CSV/JSON reports. Default: <cache_root>/_preflight_raw_inputs.")
    ap.add_argument("--base_cache_use_preflight_ok_ids", type=int, default=1, choices=[0, 1], help="When preflight is run, build base cache only for IDs without hard-fail flags.")
    ap.add_argument("--allow_base_cache_failures", type=int, default=0, choices=[0, 1], help="Allow the base raw-to-graph stage to skip bad samples and continue when failure thresholds are respected.")
    ap.add_argument("--base_cache_max_fail_frac", type=float, default=0.02, help="Maximum base-cache failed-sample fraction allowed when --allow_base_cache_failures=1.")
    ap.add_argument("--base_cache_max_fail_n", type=int, default=0, help="Maximum base-cache failed-sample count allowed when --allow_base_cache_failures=1. 0 disables this cap.")
    ap.add_argument("--progress_every", type=int, default=100, help="Compact progress interval passed to supported sub-builders.")
    ap.add_argument("--verbose_success", type=int, default=0, choices=[0, 1], help="Print per-sample success lines in supported sub-builders.")
    ap.add_argument("--interaction_n_jobs", type=int, default=1, help="Parallel workers for the PLIP interaction sidecar stage. Keep lower than raw base-cache n_jobs.")
    ap.add_argument("--interaction_plip_mode", type=str, default="auto", choices=["auto", "cmd", "docker"], help="PLIP invocation mode for the interaction sidecar stage.")
    ap.add_argument("--interaction_plip_cmd", type=str, default="", help="Custom PLIP command for interaction sidecars, for example: plip")
    ap.add_argument("--interaction_tmp_dir", type=str, default="/home/dataset-local/data_local/wuzheyu/tmp", help="Local temporary directory for PLIP interaction sidecar artifacts.")

    ap.add_argument("--skip_base_cache", action="store_true", help="Do not run build_coflowdock_apo2mol_cache.py even if --input_root is set.")
    ap.add_argument("--skip_legacy_inputs", action="store_true", help="Skip apo-frame ligand SDF/aligned-holo PDB preparation. Full v05 builds should not skip this.")
    ap.add_argument("--skip_esm", action="store_true", help="Skip protein_esm_sidecar.pt. Use only for debugging caches not intended for full Stage2 training.")
    ap.add_argument("--skip_energy", action="store_true")
    ap.add_argument("--skip_interaction", action="store_true")
    ap.add_argument("--skip_rdkit", action="store_true")
    ap.add_argument("--skip_v05", action="store_true")

    ap.add_argument("--esm_model_path", type=str, default="/home/dataset-local/data_local/wuzheyu/software/esm/esm2_t33_650M_UR50D.pt")
    ap.add_argument("--esm_device", type=str, default="cuda")
    ap.add_argument("--esm_dtype", type=str, default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--esm_chunk_len", type=int, default=1022)
    ap.add_argument("--esm_overlap", type=int, default=128)

    ap.add_argument("--rdkit_n_confs", type=int, default=32)
    ap.add_argument("--rdkit_keep_top_k", type=int, default=8)
    ap.add_argument("--rdkit_prune_rms_thresh", type=float, default=0.5)
    ap.add_argument("--rdkit_ff", type=str, default="mmff", choices=["mmff", "uff", "none"])
    ap.add_argument("--rdkit_seed", type=int, default=0)

    ap.add_argument("--flex_selection_mode", type=str, default="all_valid", choices=["all_valid", "protein_only", "topology", "seed_distance"])
    ap.add_argument("--flex_dist_core", type=float, default=3.5)
    ap.add_argument("--flex_dist_outer", type=float, default=5.0)
    ap.add_argument("--flex_top_k", type=int, default=0)

    args = ap.parse_args()
    repo = Path(args.repo_root).resolve()
    py = str(args.python)
    overwrite = _bool_int(args.overwrite)

    if args.input_root and not args.output_root:
        raise ValueError("--output_root is required when --input_root is provided.")
    if not (str(args.cache_root).strip() or str(args.output_root).strip()):
        raise ValueError("Provide either --cache_root or --input_root + --output_root.")
    cache_root = Path(args.cache_root or args.output_root).expanduser().resolve()
    cache_root.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    preflight_ok_ids_path = ""
    total_steps = 0
    if args.input_root and int(args.preflight_raw):
        total_steps += 1
    if args.input_root and not args.skip_base_cache:
        total_steps += 1
    if not args.skip_legacy_inputs:
        total_steps += 1
    if not args.skip_esm:
        total_steps += 1
    total_steps += 2  # protein_atom_static + protein_flex_topology
    if not args.skip_rdkit:
        total_steps += 1
    if not args.skip_energy:
        total_steps += 1
    if not args.skip_interaction:
        total_steps += 1
    if not args.skip_v05:
        total_steps += 1
    stage_index = 0

    print(
        "[PT] plan "
        f"cache_root={cache_root} input_root={Path(args.input_root).expanduser() if args.input_root else ''} "
        f"limit={int(args.limit)} total_steps={total_steps} n_jobs={int(args.n_jobs)} "
        f"overwrite={int(overwrite)} allow_base_cache_failures={int(args.allow_base_cache_failures)}",
        flush=True,
    )

    if args.input_root and int(args.preflight_raw):
        stage_index += 1
        preflight_dir = Path(args.preflight_out_dir).expanduser().resolve() if str(args.preflight_out_dir).strip() else (cache_root / "_preflight_raw_inputs")
        cmd = [
            py, str(repo / "scripts" / "audit_raw_pt_inputs.py"),
            "--roots", str(Path(args.input_root).expanduser()),
            "--out_dir", str(preflight_dir),
            "--strict", str(int(args.preflight_strict)),
        ]
        if int(args.limit) > 0:
            cmd += ["--limit", str(int(args.limit))]
        result = _run(cmd, stage="raw_preflight", index=stage_index, total=total_steps, dry_run=bool(args.dry_run))
        row = {"stage": "raw_preflight", "preflight_out_dir": str(preflight_dir), **result}
        if not args.dry_run:
            row["preflight_summary"] = _print_preflight_summary(preflight_dir)
            candidate = preflight_dir / "raw_pt_preflight_ok_ids.txt"
            if int(args.base_cache_use_preflight_ok_ids) and candidate.exists():
                preflight_ok_ids_path = str(candidate)
                row["preflight_ok_ids_path"] = preflight_ok_ids_path
                print(f"[PT][PREFLIGHT] base_cache_id_list={preflight_ok_ids_path}", flush=True)
        rows.append(row)
        if int(result.get("returncode", 0)) != 0:
            payload = {"cache_root": str(cache_root), "ok": False, "failed_stage": "raw_preflight", "rows": rows}
            if args.report:
                Path(args.report).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            raise SystemExit(int(result["returncode"]))

    if args.input_root and not args.skip_base_cache:
        stage_index += 1
        cmd = [
            py, str(repo / "scripts" / "build_coflowdock_apo2mol_cache.py"),
            "--input_root", str(Path(args.input_root).expanduser()),
            "--output_root", str(cache_root),
            "--n_jobs", str(int(args.n_jobs)),
            "--allow_failures", str(int(args.allow_base_cache_failures)),
            "--max_fail_frac", str(float(args.base_cache_max_fail_frac)),
            "--max_fail_n", str(int(args.base_cache_max_fail_n)),
            "--progress_every", str(int(args.progress_every)),
            "--verbose_success", str(int(args.verbose_success)),
        ]
        if preflight_ok_ids_path:
            cmd += ["--id_list", preflight_ok_ids_path]
        elif int(args.limit) > 0:
            cmd += ["--limit", str(int(args.limit))]
        if overwrite:
            cmd.append("--overwrite")
        result = _run(cmd, stage="base_cache", index=stage_index, total=total_steps, dry_run=bool(args.dry_run))
        row = {"stage": "base_cache", **result}
        if not args.dry_run:
            row["base_summary"] = _print_base_summary(cache_root)
        rows.append(row)
        if int(result.get("returncode", 0)) != 0:
            payload = {"cache_root": str(cache_root), "ok": False, "failed_stage": "base_cache", "rows": rows}
            if args.report:
                Path(args.report).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            raise SystemExit(int(result["returncode"]))

    if not args.dry_run and not _cache_dirs(cache_root):
        raise RuntimeError(f"No graph.pt cache entries found under {cache_root}")

    id_list = ""
    if int(args.limit) > 0 and not args.dry_run:
        id_list = _write_limit_id_list(cache_root, int(args.limit))

    def add_id_list(cmd: list[str]) -> list[str]:
        if id_list:
            return cmd + ["--id_list", id_list]
        return cmd

    def add_overwrite(cmd: list[str]) -> list[str]:
        if overwrite:
            return cmd + ["--overwrite"]
        return cmd

    def add_progress_args(cmd: list[str]) -> list[str]:
        out = cmd + ["--log_every", str(int(args.progress_every))]
        if int(args.verbose_success):
            out.append("--verbose")
        return out

    stages: list[tuple[str, list[str]]] = []

    if not args.skip_legacy_inputs:
        cmd = [
            py, str(repo / "scripts" / "coflowdock_prepare_legacy_inputs.py"),
            "--cache_root", str(cache_root),
        ]
        if id_list:
            cmd += ["--id_list", id_list]
        elif int(args.limit) > 0:
            cmd += ["--limit", str(int(args.limit))]
        stages.append(("legacy_inputs", add_progress_args(add_overwrite(cmd))))

    if not args.skip_esm:
        cmd = [
            py, str(repo / "scripts" / "build_protein_esmembedding_sidecar_v2.py"),
            "--cache_root", str(cache_root),
            "--esm_model_path", str(args.esm_model_path),
            "--device", str(args.esm_device),
            "--dtype", str(args.esm_dtype),
            "--chunk_len", str(int(args.esm_chunk_len)),
            "--overlap", str(int(args.esm_overlap)),
            "--require_ok",
        ]
        if int(args.limit) > 0:
            cmd += ["--limit", str(int(args.limit))]
        stages.append(("protein_esm", add_progress_args(add_overwrite(cmd))))

    stages.append((
        "protein_atom_static",
        add_progress_args(add_id_list(add_overwrite([
            py, str(repo / "scripts" / "build_protein_atom_static.py"),
            "--graph_cache_root", str(cache_root),
        ]))),
    ))

    stages.append((
        "protein_flex_topology",
        add_progress_args(add_id_list(add_overwrite([
            py, str(repo / "scripts" / "build_protein_flex_topology_sidecar.py"),
            "--graph_cache_root", str(cache_root),
            "--selection_mode", str(args.flex_selection_mode),
            "--dist_core", str(float(args.flex_dist_core)),
            "--dist_outer", str(float(args.flex_dist_outer)),
            "--top_k", str(int(args.flex_top_k)),
        ]))),
    ))

    if not args.skip_rdkit:
        stages.append((
            "rdkit_torsion",
            add_progress_args(add_id_list(add_overwrite([
                py, str(repo / "scripts" / "build_rdkit_torsion_sidecar.py"),
                "--graph_cache_root", str(cache_root),
                "--n_confs", str(int(args.rdkit_n_confs)),
                "--keep_top_k", str(int(args.rdkit_keep_top_k)),
                "--prune_rms_thresh", str(float(args.rdkit_prune_rms_thresh)),
                "--ff", str(args.rdkit_ff),
                "--seed", str(int(args.rdkit_seed)),
            ]))),
        ))

    if not args.skip_energy:
        stages.append((
            "energy",
            add_progress_args(add_id_list(add_overwrite([
                py, str(repo / "scripts" / "build_energy_sidecar_v2.py"),
                "--graph_cache_root", str(cache_root),
            ]))),
        ))

    if not args.skip_interaction:
        stages.append((
            "interaction",
            add_progress_args(add_id_list(add_overwrite([
                py, str(repo / "scripts" / "build_interaction_sidecar_v1_preparecache_compatible_v1_2.py"),
                "--cache_root", str(cache_root),
                "--n_jobs", str(int(args.interaction_n_jobs)),
                "--plip_mode", str(args.interaction_plip_mode),
                "--tmp_dir", str(args.interaction_tmp_dir),
            ]))),
        ))
        if str(args.interaction_plip_cmd).strip():
            stage, cmd = stages[-1]
            stages[-1] = (stage, cmd + ["--plip_cmd", str(args.interaction_plip_cmd)])

    if not args.skip_v05:
        cmd = [
            py, str(repo / "scripts" / "build_coflowdock_pt_v05_sidecars.py"),
            "--cache_root", str(cache_root),
        ]
        if int(args.limit) > 0:
            cmd += ["--limit", str(int(args.limit))]
        if overwrite:
            cmd += ["--overwrite", "1"]
        stages.append(("coflow_v05", add_progress_args(cmd)))

    for stage, cmd in stages:
        stage_index += 1
        result = _run(cmd, stage=stage, index=stage_index, total=total_steps, dry_run=bool(args.dry_run))
        row = {"stage": stage, **result}
        rows.append(row)
        if int(result.get("returncode", 0)) != 0:
            payload = {"cache_root": str(cache_root), "ok": False, "failed_stage": stage, "rows": rows}
            if args.report:
                Path(args.report).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            raise SystemExit(int(result["returncode"]))
        if not args.dry_run:
            check = _verify_stage_outputs(stage, cache_root, int(args.limit))
            row["output_check"] = check
            _print_output_check(stage, check)
            if not bool(check.get("ok", False)):
                payload = {"cache_root": str(cache_root), "ok": False, "failed_stage": stage, "rows": rows}
                if args.report:
                    Path(args.report).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                print(
                    json.dumps(
                        {
                            "cache_root": str(cache_root),
                            "ok": False,
                            "failed_stage": stage,
                            "output_check": check,
                        },
                        indent=2,
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                raise SystemExit(2)

    payload = {"cache_root": str(cache_root), "ok": True, "rows": rows}
    print("", flush=True)
    print("=" * 88, flush=True)
    print(f"[PT] COMPLETE ok=True cache_root={cache_root}", flush=True)
    print(f"[PT] stages={', '.join(r['stage'] for r in rows)}", flush=True)
    print("=" * 88, flush=True)
    print(json.dumps({"cache_root": str(cache_root), "ok": True, "stages": [r["stage"] for r in rows]}, ensure_ascii=False), flush=True)
    if args.report:
        Path(args.report).write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
