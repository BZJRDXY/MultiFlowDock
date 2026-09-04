#!/usr/bin/env python3
from __future__ import annotations

"""Package a read-only Static V6 training snapshot without checkpoint payloads."""

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


ALLOWED_ROOT = Path("/home/dataset-local/data_local/wuzheyu").resolve()
DEFAULT_OUTPUT_ROOT = ALLOWED_ROOT / "outputs"
TEXT_SUFFIXES = {
    ".csv",
    ".json",
    ".jsonl",
    ".log",
    ".md",
    ".tsv",
    ".txt",
    ".yaml",
    ".yml",
}
MAX_TEXT_COPY_BYTES = 256 * 1024 * 1024
TAIL_BYTES = 32 * 1024 * 1024
FRONT_OBJECTIVE_ID = "v6c_front_global_route_pf_workspace8_v1_global_ddp"
FRONT_ARCHITECTURE_ID = (
    "global_distogram_v6c_anchorfree_workspace8_"
    "pairformer6_endpoint_contract_v6c"
)
FRONT_ACTIVE_STEP_FIELDS = (
    "step_loss",
    "static_distance",
    "static_pocket_retrieval",
    "static_workspace8",
)
FRONT_INACTIVE_STEP_FIELDS = (
    "static_pocket_local_rank",
    "static_pocket_calibration",
    "static_pf_selector_rank",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package Static V6 logs, metrics, metadata, and runtime state."
    )
    parser.add_argument("--formal-outdir", required=True)
    parser.add_argument(
        "--source-outdir",
        default="",
        help="Optional predecessor run directory for cross-run metric context.",
    )
    parser.add_argument("--smoke-outdir", default="")
    parser.add_argument("--controller-dir", default="")
    parser.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--prefix", default="static_trunk_v6_anchorfree_keydiag")
    return parser.parse_args()


def _require_scoped_dir(raw: str, label: str) -> Path:
    path = Path(raw).resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"Missing {label}: {path}")
    try:
        path.relative_to(ALLOWED_ROOT)
    except ValueError as exc:
        raise RuntimeError(f"{label} is outside {ALLOWED_ROOT}: {path}") from exc
    return path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _copy_text_snapshot(source: Path, target: Path) -> dict[str, Any]:
    before = source.stat()
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = "full"
    if before.st_size <= MAX_TEXT_COPY_BYTES:
        shutil.copyfile(source, target)
    else:
        mode = "head_tail"
        with source.open("rb") as reader, target.open("wb") as writer:
            writer.write(reader.read(TAIL_BYTES))
            writer.write(b"\n\n[... LARGE LIVE FILE MIDDLE OMITTED ...]\n\n")
            reader.seek(max(0, before.st_size - TAIL_BYTES))
            writer.write(reader.read(TAIL_BYTES))
    after = source.stat()
    return {
        "source": str(source),
        "target": str(target),
        "copy_mode": mode,
        "source_size_before": before.st_size,
        "source_size_after": after.st_size,
        "source_mtime_ns_before": before.st_mtime_ns,
        "source_mtime_ns_after": after.st_mtime_ns,
        "source_changed_during_copy": (
            before.st_size != after.st_size or before.st_mtime_ns != after.st_mtime_ns
        ),
        "snapshot_size": target.stat().st_size,
        "snapshot_sha256": _sha256(target),
    }


def _snapshot_directory(source: Path, target: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in sorted(source.iterdir(), key=lambda item: item.name):
        if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
            continue
        records.append(_copy_text_snapshot(path, target / path.name))
    return records


def _flatten_numeric(value: Any, prefix: str = "") -> Iterable[tuple[str, float]]:
    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = f"{prefix}.{key}" if prefix else str(key)
            yield from _flatten_numeric(child, child_prefix)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _flatten_numeric(child, f"{prefix}[{index}]")
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield prefix, float(value)


def _valid_jsonl_and_summary(source: Path, valid_target: Path) -> dict[str, Any]:
    valid_target.parent.mkdir(parents=True, exist_ok=True)
    accumulators: dict[str, dict[str, Any]] = {}
    valid_rows = 0
    invalid_rows = 0
    last_record: dict[str, Any] | None = None
    with source.open("r", encoding="utf-8", errors="replace") as reader, valid_target.open(
        "w", encoding="utf-8"
    ) as writer:
        for raw_line in reader:
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except Exception:
                invalid_rows += 1
                continue
            valid_rows += 1
            last_record = record if isinstance(record, dict) else {"value": record}
            writer.write(json.dumps(record, ensure_ascii=False, allow_nan=True) + "\n")
            for key, number in _flatten_numeric(record):
                stats = accumulators.setdefault(
                    key,
                    {
                        "count": 0,
                        "finite_count": 0,
                        "nonfinite_count": 0,
                        "sum": 0.0,
                        "min": None,
                        "max": None,
                        "first": number,
                        "last": number,
                    },
                )
                stats["count"] += 1
                stats["last"] = number
                if math.isfinite(number):
                    stats["finite_count"] += 1
                    stats["sum"] += number
                    stats["min"] = number if stats["min"] is None else min(stats["min"], number)
                    stats["max"] = number if stats["max"] is None else max(stats["max"], number)
                else:
                    stats["nonfinite_count"] += 1
    for stats in accumulators.values():
        finite_count = int(stats["finite_count"])
        stats["mean"] = stats["sum"] / finite_count if finite_count else None
        del stats["sum"]
    return {
        "source": str(source),
        "valid_snapshot": str(valid_target),
        "valid_rows": valid_rows,
        "invalid_rows": invalid_rows,
        "last_record": last_record,
        "numeric_fields": accumulators,
    }


def _as_finite_float(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _as_int_default(value: Any, default: int = -1) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(child) for key, child in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(child) for child in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _front_epoch_projection(record: dict[str, Any]) -> dict[str, Any]:
    mean = record.get("mean", record.get("step_mean", {}))
    mean = mean if isinstance(mean, dict) else {}
    pooled = record.get("static_pooled", {})
    pooled = pooled if isinstance(pooled, dict) else {}
    rates = pooled.get("rates", {})
    rates = rates if isinstance(rates, dict) else {}

    result: dict[str, Any] = {
        "epoch": record.get("epoch"),
        "global_step": record.get("global_step"),
        "optimizer_step": record.get("optimizer_step"),
        "planned_steps": record.get("planned_steps"),
        "completed_steps": record.get("completed_steps"),
        "is_complete": bool(record.get("is_complete", False)),
        "samples_seen": record.get("samples_seen"),
        "coverage_ratio": record.get("coverage_ratio"),
        "avg_loss": record.get("avg_loss"),
    }
    for key in FRONT_ACTIVE_STEP_FIELDS + FRONT_INACTIVE_STEP_FIELDS:
        if key in mean:
            result[f"mean.{key}"] = mean[key]

    prefixes = (
        "static_global_distance_",
        "static_pairformer_distance_",
        "static_pocket_broad_",
        "static_pocket_retrieval_",
        "static_workspace8_",
    )
    for key, value in sorted(rates.items()):
        if str(key).startswith(prefixes):
            result[f"pooled.{key}"] = value

    for scope in ("pair", "res"):
        recall = _as_finite_float(
            rates.get(f"static_workspace8_{scope}_recall_u8")
        )
        precision = _as_finite_float(
            rates.get(f"static_workspace8_{scope}_precision_u8")
        )
        if recall is not None and precision is not None and recall + precision > 0.0:
            result[f"pooled.static_workspace8_{scope}_f1_u8"] = (
                2.0 * recall * precision / (recall + precision)
            )
    return result


def _numeric_delta(first: dict[str, Any], last: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in sorted(set(first).intersection(last)):
        first_value = _as_finite_float(first.get(key))
        last_value = _as_finite_float(last.get(key))
        if first_value is None or last_value is None:
            continue
        delta = last_value - first_value
        result[key] = {
            "first": first_value,
            "last": last_value,
            "delta": delta,
            "relative_delta": (
                delta / abs(first_value) if abs(first_value) > 1.0e-12 else None
            ),
        }
    return result


def _write_epoch_csv(rows: list[dict[str, Any]], target: Path) -> None:
    fieldnames = sorted({key for row in rows for key in row})
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _front_training_effect(run_dir: Path, target_dir: Path) -> dict[str, Any]:
    """Summarize FRONT optimization evidence without claiming holdout quality."""

    metrics_path = run_dir / "metrics.jsonl"
    report: dict[str, Any] = {
        "contract": "static-v6c-front-training-effect-evidence-v1",
        "run_dir": str(run_dir),
        "metrics_path": str(metrics_path),
        "scope": (
            "Training/runtime evidence only. This does not establish fixed-manifest "
            "or held-out generalization. Sparse Cross and Dynamic are outside FRONT."
        ),
        "event_counts": {},
        "invalid_json_rows": 0,
        "active_nonfinite_counts": {key: 0 for key in FRONT_ACTIVE_STEP_FIELDS},
        "epoch_summaries": [],
        "warnings": [],
    }
    if not metrics_path.is_file():
        report["warnings"].append("METRICS_JSONL_MISSING")
        return report

    epoch_rows: list[dict[str, Any]] = []
    run_start: dict[str, Any] | None = None
    run_end: dict[str, Any] | None = None
    first_train_log: dict[str, Any] | None = None
    last_train_log: dict[str, Any] | None = None
    last_optimizer_step: int | None = None
    optimizer_step_regressions = 0
    with metrics_path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except Exception:
                report["invalid_json_rows"] += 1
                continue
            if not isinstance(record, dict):
                continue
            event = str(record.get("event", "missing_event"))
            report["event_counts"][event] = int(
                report["event_counts"].get(event, 0)
            ) + 1
            if event == "run_start" and run_start is None:
                run_start = record
            elif event == "run_end":
                run_end = record
            elif event == "epoch_summary":
                epoch_rows.append(_front_epoch_projection(record))
            elif event == "train_log":
                if first_train_log is None:
                    first_train_log = record
                last_train_log = record
                optimizer_step = record.get("optimizer_step")
                if isinstance(optimizer_step, int):
                    if last_optimizer_step is not None and optimizer_step < last_optimizer_step:
                        optimizer_step_regressions += 1
                    last_optimizer_step = optimizer_step
                for key in FRONT_ACTIVE_STEP_FIELDS:
                    value = record.get(key)
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        if not math.isfinite(float(value)):
                            report["active_nonfinite_counts"][key] += 1

    report["run_start"] = run_start
    report["run_end"] = run_end
    report["optimizer_step_regressions"] = optimizer_step_regressions
    report["first_train_log"] = (
        {
            key: first_train_log.get(key)
            for key in (
                "time",
                "epoch",
                "global_step",
                "optimizer_step",
                *FRONT_ACTIVE_STEP_FIELDS,
            )
        }
        if first_train_log is not None
        else None
    )
    report["last_train_log"] = (
        {
            key: last_train_log.get(key)
            for key in (
                "time",
                "epoch",
                "global_step",
                "optimizer_step",
                *FRONT_ACTIVE_STEP_FIELDS,
            )
        }
        if last_train_log is not None
        else None
    )
    report["epoch_summaries"] = epoch_rows
    complete_rows = [row for row in epoch_rows if row.get("is_complete")]
    report["complete_epoch_count"] = len(complete_rows)
    report["incomplete_epoch_count"] = len(epoch_rows) - len(complete_rows)
    report["first_to_last_complete_epoch_delta"] = (
        _numeric_delta(complete_rows[0], complete_rows[-1])
        if len(complete_rows) >= 2
        else {}
    )
    if run_start is not None and run_end is not None:
        start_time = _as_finite_float(run_start.get("time"))
        end_time = _as_finite_float(run_end.get("time"))
        if start_time is not None and end_time is not None:
            report["elapsed_sec"] = max(0.0, end_time - start_time)
    if run_end is None:
        report["warnings"].append("RUN_END_EVENT_MISSING")
    elif str(run_end.get("status", "")) not in {"finished", "completed"}:
        report["warnings"].append(
            f"RUN_END_STATUS_NOT_COMPLETED:{run_end.get('status')}"
        )
    if not complete_rows:
        report["warnings"].append("NO_COMPLETE_EPOCH_SUMMARY")
    if report["incomplete_epoch_count"]:
        report["warnings"].append(
            f"INCOMPLETE_EPOCH_SUMMARIES:{report['incomplete_epoch_count']}"
        )
    if optimizer_step_regressions:
        report["warnings"].append(
            f"OPTIMIZER_STEP_REGRESSIONS:{optimizer_step_regressions}"
        )
    for key, count in report["active_nonfinite_counts"].items():
        if count:
            report["warnings"].append(f"ACTIVE_NONFINITE:{key}:{count}")

    _write_epoch_csv(epoch_rows, target_dir / "front_epoch_summary.csv")
    return report


def _front_launch_contract(run_dir: Path) -> dict[str, Any]:
    path = run_dir / "v6c_front_phase1_launch.json"
    report: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
        "checks": {},
        "warnings": [],
    }
    if not path.is_file():
        report["warnings"].append("V6C_FRONT_LAUNCH_JSON_MISSING")
        return report
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        report["warnings"].append(
            f"V6C_FRONT_LAUNCH_JSON_INVALID:{type(exc).__name__}:{exc}"
        )
        return report
    if not isinstance(payload, dict):
        report["warnings"].append("V6C_FRONT_LAUNCH_JSON_NOT_OBJECT")
        return report

    effective = payload.get("effective_contract", {})
    effective = effective if isinstance(effective, dict) else {}
    active = payload.get("active_objectives", {})
    active = active if isinstance(active, dict) else {}
    inactive = payload.get("inactive_objectives", [])
    inactive = inactive if isinstance(inactive, list) else []
    expected_active = {
        "global_distance": 0.5,
        "pairformer_distance_effective": 0.125,
        "route_retrieval": 0.02,
        "workspace8": 0.01,
    }
    world_size = _as_int_default(payload.get("world_size"))
    effective_global_batch = _as_int_default(payload.get("effective_global_batch"))
    formal_full_dataset_epochs = _as_int_default(
        payload.get("formal_full_dataset_epochs"), 0
    )
    resume_epoch_override = _as_int_default(payload.get("resume_epoch_override"), -1)
    migration = str(payload.get("migration", ""))
    expected_complete_epoch_summaries = formal_full_dataset_epochs
    if (
        migration == "front_world_size_transition_restart_current_epoch"
        and resume_epoch_override >= 0
    ):
        expected_complete_epoch_summaries = max(
            0,
            formal_full_dataset_epochs - resume_epoch_override,
        )
    checks = {
        "target_objective": payload.get("target_objective") == FRONT_OBJECTIVE_ID,
        "target_architecture": (
            payload.get("source_architecture") == FRONT_ARCHITECTURE_ID
        ),
        "supported_world_size": world_size in {2, 4},
        "full_dataset_epochs_positive": _as_int_default(
            payload.get("formal_full_dataset_epochs"), 0
        ) > 0,
        "effective_global_batch_four": effective_global_batch == 4,
        "active_objectives_exact": active == expected_active,
        "sparse_cross_inactive": "sparse_cross" in inactive,
        "dynamic_inactive": "dynamic" in inactive,
        "rdkit_min_energy_seed": (
            effective.get("seed_source") == "rdkit_min_energy_sidecar"
        ),
    }
    report.update(
        {
            "contract": payload.get("contract"),
            "migration": migration,
            "source_checkpoint": payload.get("source_checkpoint"),
            "source_objective": payload.get("source_objective"),
            "target_objective": payload.get("target_objective"),
            "formal_full_dataset_epochs": formal_full_dataset_epochs,
            "expected_complete_epoch_summaries_in_this_run": (
                expected_complete_epoch_summaries
            ),
            "resume_epoch_override": resume_epoch_override,
            "world_size": world_size,
            "batch_size": payload.get("batch_size"),
            "grad_accum_steps": payload.get("grad_accum_steps"),
            "effective_global_batch": payload.get("effective_global_batch"),
            "active_objectives": active,
            "inactive_objectives": inactive,
            "effective_contract": effective,
            "checks": checks,
            "all_checks_pass": all(checks.values()),
        }
    )
    if not report["all_checks_pass"]:
        report["warnings"].append("FRONT_LAUNCH_CONTRACT_CHECK_FAILED")
    return report


def _checkpoint_inventory(run_dir: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(run_dir.glob("*.pt"), key=lambda item: item.stat().st_mtime_ns):
        stat = path.stat()
        records.append(
            {
                "name": path.name,
                "size": stat.st_size,
                "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            }
        )
    return records


def _select_checkpoint(run_dir: Path) -> Path | None:
    preferred = (
        run_dir / "trunk__trunk-only__ckpt_latest.pt",
        run_dir / "trunk__trunk-only__ckpt_safe_latest.pt",
        run_dir / "ckpt_latest.pt",
        run_dir / "ckpt_safe_latest.pt",
    )
    for path in preferred:
        if path.is_file():
            return path
    candidates = [
        path
        for pattern in (
            "trunk__trunk-only__ckpt_interrupt*.pt",
            "trunk__trunk-only__ckpt_step*.pt",
            "trunk__trunk-only__ckpt_epoch*.pt",
            "ckpt_interrupt*.pt",
            "ckpt_step*.pt",
            "ckpt_epoch*.pt",
        )
        for path in run_dir.glob(pattern)
        if path.is_file() and not path.name.startswith("ckpt_emergency_oom")
    ]
    return max(candidates, key=lambda item: item.stat().st_mtime_ns) if candidates else None


def _checkpoint_metadata(path: Path) -> dict[str, Any]:
    import torch

    error = ""
    checkpoint: dict[str, Any] | None = None
    for attempt in range(1, 4):
        try:
            loaded = torch.load(path, map_location="cpu", weights_only=False)
            if not isinstance(loaded, dict):
                raise TypeError(f"checkpoint type is {type(loaded).__name__}")
            checkpoint = loaded
            break
        except Exception as exc:
            error = f"attempt={attempt} {type(exc).__name__}: {exc}"
            time.sleep(2.0)
    if checkpoint is None:
        return {"path": str(path), "load_ok": False, "error": error}
    cfg = checkpoint.get("cfg", {})
    cfg = cfg if isinstance(cfg, dict) else {}
    model = checkpoint.get("model", {})
    model = model if isinstance(model, dict) else {}
    static_items = [
        (str(key), value)
        for key, value in model.items()
        if str(key).removeprefix("module.").startswith("static_trunk.")
        and torch.is_tensor(value)
    ]
    config_keys = (
        "static_architecture_id",
        "static_training_objective_id",
        "static_trunk_only",
        "static_ligand_seed_source",
        "static_ligand_seed_sidecar_name",
        "static_workspace8_enabled",
        "static_workspace8_stage",
        "static_workspace8_auto_transition",
        "static_workspace8_threshold_logit",
        "static_workspace8_cutoff",
        "w_static_distance",
        "static_distance_pairformer_refine_weight",
        "static_distance_sparse_refine_weight",
        "w_static_pocket_retrieval",
        "w_static_pocket_local_rank",
        "w_static_pocket_calibration",
        "w_static_pf_selector_rank",
        "w_static_workspace8",
        "lr_mult_static_workspace8_head",
        "lr_mult_static_trunk_reused_sparse",
        "ddp_find_unused_parameters",
        "static_pocket_loss_warmup_updates",
        "steps_per_epoch",
        "epochs",
        "epochs_add",
        "batch_size",
        "grad_accum_steps",
        "lr",
        "grad_clip",
        "amp",
        "amp_dtype",
        "save_every_optimizer_steps",
    )
    return {
        "path": str(path),
        "load_ok": True,
        "file_size": path.stat().st_size,
        "file_mtime": datetime.fromtimestamp(path.stat().st_mtime).isoformat(),
        "static_architecture_id": checkpoint.get(
            "static_architecture_id", cfg.get("static_architecture_id")
        ),
        "static_training_objective_id": checkpoint.get(
            "static_training_objective_id",
            cfg.get("static_training_objective_id"),
        ),
        "tag": checkpoint.get("tag"),
        "epoch": checkpoint.get("epoch"),
        "resume_epoch_exact": checkpoint.get("resume_epoch_exact"),
        "completed_steps_in_epoch": checkpoint.get("completed_steps_in_epoch"),
        "resume_completed_steps_in_epoch_exact": checkpoint.get(
            "resume_completed_steps_in_epoch_exact"
        ),
        "global_step": checkpoint.get("global_step"),
        "optimizer_step": checkpoint.get("optimizer_step"),
        "static_arch_update_step": checkpoint.get("static_arch_update_step"),
        "has_optimizer": "opt" in checkpoint,
        "has_scaler": "scaler" in checkpoint and checkpoint.get("scaler") is not None,
        "has_rng": "torch_rng_state" in checkpoint,
        "model_tensor_count": sum(1 for value in model.values() if torch.is_tensor(value)),
        "static_tensor_count": len(static_items),
        "static_tensor_numel": sum(int(value.numel()) for _, value in static_items),
        "config": {key: cfg.get(key) for key in config_keys},
    }


def _run_capture(command: list[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        return {
            "command": command,
            "returncode": completed.returncode,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
        }
    except Exception as exc:
        return {
            "command": command,
            "error": f"{type(exc).__name__}: {exc}",
        }


def _code_snapshot(project: Path, target: Path) -> list[dict[str, Any]]:
    relative_paths = (
        "configs/train_coflowdock_static_trunk.yaml",
        "configs/train_coflowdock_static_trunk_rdkit_min_energy_seed.yaml",
        "configs/train_coflowdock_static_trunk_anchorfree_pocket_v6.yaml",
        "configs/train_coflowdock_static_trunk_v6c_workspace8.yaml",
        "configs/train_coflowdock_static_trunk_v6c_front_consolidation.yaml",
        "multiflowdock/models/static_apo_ligand_prior_trunk.py",
        "multiflowdock/models/static_global_pair_mixer.py",
        "multiflowdock/models/static_local_pairformer.py",
        "multiflowdock/train/static_trunk_losses.py",
        "multiflowdock/train/static_pocket_recovery_diagnostics.py",
        "multiflowdock/train/static_workspace8.py",
        "multiflowdock/train/static_workspace8_geometry.py",
        "multiflowdock/train/static_workspace8_stage.py",
        "multiflowdock/train/trainer_se3torsion_fm.py",
        "scripts/train_auto_oom_resume.py",
        "scripts/launch_static_v6_anchorfree_smoke_to_full.py",
        "scripts/launch_static_v6c_workspace8_smoke.py",
        "scripts/launch_static_v6c_front_consolidation_long.py",
        "scripts/check_static_v6c_workspace8_contract.py",
        "scripts/check_static_v6c_front_consolidation_contract.py",
        "scripts/package_static_v6_training_keydiag.py",
    )
    records = []
    for relative in relative_paths:
        source = project / relative
        if not source.is_file():
            continue
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        records.append(
            {
                "path": relative,
                "size": source.stat().st_size,
                "sha256": _sha256(source),
            }
        )
    return records


def main() -> int:
    args = _parse_args()
    formal = _require_scoped_dir(args.formal_outdir, "formal output")
    source_run = (
        _require_scoped_dir(args.source_outdir, "source output")
        if args.source_outdir
        else None
    )
    smoke = _require_scoped_dir(args.smoke_outdir, "smoke output") if args.smoke_outdir else None
    controller = (
        _require_scoped_dir(args.controller_dir, "controller output")
        if args.controller_dir
        else None
    )
    output_root = Path(args.output_root).resolve()
    try:
        output_root.relative_to(ALLOWED_ROOT)
    except ValueError as exc:
        raise RuntimeError(f"output-root is outside {ALLOWED_ROOT}: {output_root}") from exc
    output_root.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    workdir = output_root / f"{args.prefix}_{stamp}_files"
    archive = output_root / f"{args.prefix}_{stamp}.tar.gz"
    checksum = Path(str(archive) + ".sha256")
    for path in (workdir, archive, checksum):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite: {path}")
    workdir.mkdir(parents=True)

    sources = [("formal", formal)]
    if source_run is not None:
        sources.append(("source", source_run))
    if smoke is not None:
        sources.append(("smoke", smoke))
    if controller is not None:
        sources.append(("controller", controller))

    snapshot_manifest: list[dict[str, Any]] = []
    metric_summaries: dict[str, Any] = {}
    checkpoint_report: dict[str, Any] = {}
    front_training_effect: dict[str, Any] | None = None
    front_launch_contract: dict[str, Any] | None = None
    for label, source in sources:
        target = workdir / "runs" / label
        snapshot_manifest.extend(_snapshot_directory(source, target))
        for jsonl in sorted(target.glob("*.jsonl")):
            valid_target = workdir / "metrics_valid" / label / jsonl.name
            metric_summaries[f"{label}/{jsonl.name}"] = _valid_jsonl_and_summary(
                jsonl, valid_target
            )
        inventory = _checkpoint_inventory(source)
        selected_checkpoint = _select_checkpoint(source)
        checkpoint_report[label] = {
            "inventory": inventory,
            "selected_metadata": (
                _checkpoint_metadata(selected_checkpoint)
                if selected_checkpoint is not None
                else None
            ),
        }
        if label == "formal":
            front_training_effect = _front_training_effect(source, workdir)
            front_launch_contract = _front_launch_contract(source)
            expected_epochs = _as_int_default(
                front_launch_contract.get(
                    "expected_complete_epoch_summaries_in_this_run"
                ),
                0,
            )
            observed_epochs = _as_int_default(
                front_training_effect.get("complete_epoch_count"), 0
            )
            front_training_effect["formal_full_dataset_end_epoch"] = _as_int_default(
                front_launch_contract.get("formal_full_dataset_epochs"), 0
            )
            front_training_effect[
                "expected_complete_epoch_summaries_in_this_run"
            ] = expected_epochs
            front_training_effect["complete_epoch_contract_pass"] = bool(
                expected_epochs > 0 and observed_epochs == expected_epochs
            )
            if expected_epochs > 0 and observed_epochs != expected_epochs:
                front_training_effect["warnings"].append(
                    "COMPLETE_EPOCH_SUMMARY_COUNT_MISMATCH:"
                    f"expected={expected_epochs}:observed={observed_epochs}"
                )

    project = Path(__file__).resolve().parents[1]
    code_records = _code_snapshot(project, workdir / "code_snapshot")
    process_state = _run_capture(["ps", "-eo", "pid=,ppid=,stat=,etime=,args="])
    if isinstance(process_state.get("stdout"), str):
        process_state["stdout"] = "\n".join(
            line
            for line in process_state["stdout"].splitlines()
            if str(ALLOWED_ROOT) in line
        )

    runtime = {
        "created_at": datetime.now().isoformat(),
        "argv": sys.argv,
        "python": sys.version,
        "cwd": os.getcwd(),
        "formal_outdir": str(formal),
        "source_outdir": str(source_run) if source_run else None,
        "smoke_outdir": str(smoke) if smoke else None,
        "controller_dir": str(controller) if controller else None,
        "nvidia_smi": _run_capture(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
                "--format=csv,noheader,nounits",
            ]
        ),
        "training_processes": process_state,
        "memory": _run_capture(["free", "-h"]),
        "disk": _run_capture(["df", "-h", str(output_root)]),
    }
    try:
        import torch

        runtime["torch"] = {
            "version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device_count": torch.cuda.device_count(),
            "cudnn_version": torch.backends.cudnn.version(),
        }
    except Exception as exc:
        runtime["torch"] = {"error": f"{type(exc).__name__}: {exc}"}

    (workdir / "snapshot_manifest.json").write_text(
        json.dumps(snapshot_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (workdir / "metrics_summary.json").write_text(
        json.dumps(metric_summaries, indent=2, ensure_ascii=False, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    (workdir / "checkpoint_metadata.json").write_text(
        json.dumps(checkpoint_report, indent=2, ensure_ascii=False, allow_nan=True) + "\n",
        encoding="utf-8",
    )
    (workdir / "front_training_effect.json").write_text(
        json.dumps(
            _json_safe(front_training_effect or {}),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (workdir / "front_launch_contract.json").write_text(
        json.dumps(
            _json_safe(front_launch_contract or {}),
            indent=2,
            ensure_ascii=False,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    (workdir / "EVIDENCE_SCOPE.md").write_text(
        "# Static V6C FRONT training-effect evidence\n\n"
        "This package is a read-only snapshot. It contains no checkpoint payloads.\n\n"
        "It can establish run completion, effective FRONT configuration, checkpoint "
        "counters, optimizer/runtime health, and full-training-set epoch trends for "
        "Global Distance, Route/Broad, Pairformer Distance, and Workspace8.\n\n"
        "It does **not** by itself establish fixed-manifest or held-out generalization. "
        "Sparse Cross, Z_lr quality, and Dynamic docking quality are outside the FRONT "
        "phase and must not be inferred from this package.\n",
        encoding="utf-8",
    )
    (workdir / "code_manifest.json").write_text(
        json.dumps(code_records, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (workdir / "runtime_state.json").write_text(
        json.dumps(runtime, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    with tarfile.open(archive, "w:gz") as tar:
        tar.add(workdir, arcname=workdir.name)
    archive_hash = _sha256(archive)
    checksum.write_text(f"{archive_hash}  {archive.name}\n", encoding="utf-8")

    print("========== PACKAGE READY ==========")
    print(f"[WORKDIR] {workdir}")
    print(f"[ARCHIVE] {archive}")
    print(f"[SHA256] {checksum}")
    print(f"[ARCHIVE_BYTES] {archive.stat().st_size}")
    print(f"[ARCHIVE_HASH] {archive_hash}")
    print("[CHECKPOINT_PAYLOADS_INCLUDED] 0")
    if front_training_effect is not None:
        print(
            "[FRONT_COMPLETE_EPOCHS] "
            f"{front_training_effect.get('complete_epoch_count', 0)}/"
            f"{front_training_effect.get('expected_complete_epoch_summaries_in_this_run', 0)}"
        )
        print(
            "[FRONT_RUN_END_STATUS] "
            f"{(front_training_effect.get('run_end') or {}).get('status')}"
        )
        print(
            "[FRONT_WARNINGS] "
            + json.dumps(
                front_training_effect.get("warnings", []), ensure_ascii=False
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
