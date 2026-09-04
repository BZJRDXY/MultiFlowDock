#!/usr/bin/env python3
"""Resume Static Stage-3A with pocket-recovery diagnostics and timed GPUs.

This launcher is deliberately conservative about epoch semantics.  Both the
source-world -> phase-A transition and the timed phase-A -> phase-B transition
restart the checkpoint's current epoch from batch zero.  A partially consumed
epoch therefore influences the optimizer, but is explicitly abandoned and is
never reported as a complete full-dataset epoch after a world-size change.

The launcher changes no model, loss, target, PT/cache, or checkpoint schema.
It requires the pocket-recovery v2 diagnostics already present in the source
tree and reuses the saved Stage-3A child command, optimizer, counters, cache
roots, seed source, and blacklist.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import train_timed_gpu_transition as transition


EXPECTED_ARCHITECTURE = (
    "global_distogram_v5_global_belief_"
    "recycle3_pairformer6_endpoint_contract_v5"
)
OUTPUT_ROOT = Path("/home/dataset-local/data_local/wuzheyu/outputs")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--python", type=Path, required=True)
    parser.add_argument("--source-outdir", type=Path, required=True)
    parser.add_argument("--phase-a-outdir", type=Path, required=True)
    parser.add_argument("--phase-b-outdir", type=Path, required=True)
    parser.add_argument("--controller-dir", type=Path, required=True)
    parser.add_argument("--transition-at", required=True)
    parser.add_argument("--phase-a-devices", default="0,1,2,3")
    parser.add_argument("--phase-b-devices", default="2,3")
    parser.add_argument("--phase-a-grad-accum-steps", type=int, default=1)
    parser.add_argument("--phase-b-grad-accum-steps", type=int, default=2)
    parser.add_argument("--fixed-end-epoch", type=int, default=12)
    parser.add_argument("--max-auto-exclude", type=int, default=500)
    parser.add_argument("--poll-sec", type=float, default=2.0)
    parser.add_argument("--min-ckpt-size-mb", type=float, default=1.0)
    return parser.parse_args()


def _require_new_directory(path: Path, label: str) -> None:
    if path.exists() and any(path.iterdir()):
        raise RuntimeError(f"{label} must be new/empty: {path}")


def _require_under_output_root(path: Path, label: str) -> None:
    try:
        path.relative_to(OUTPUT_ROOT)
    except ValueError as exc:
        raise RuntimeError(f"{label} must stay under {OUTPUT_ROOT}: {path}") from exc


def _assert_stage3_contract(cmd: Sequence[str]) -> None:
    required_exact = {
        "--static_ligand_seed_source": "rdkit_min_energy_sidecar",
        "--static_require_min_energy_seed": "1",
        "--static_min_energy_seed_full_preflight": "1",
        "--static_trunk_enabled": "1",
        "--static_trunk_trainable": "1",
        "--static_trunk_only": "1",
        "--static_trunk_only_fast_path": "1",
        "--static_architecture_id": EXPECTED_ARCHITECTURE,
        "--steps_per_epoch": "0",
    }
    required_float = {
        "--w_static_distance": 0.50,
        "--static_distance_pairformer_refine_weight": 0.25,
        "--static_distance_sparse_refine_weight": 0.25,
        "--w_static_anchor_route": 0.08,
        "--w_static_center": 0.02,
        "--w_static_rank": 0.01,
        "--w_static_top1_rank": 0.15,
        "--static_top1_rank_margin": 0.50,
        "--grad_clip": 1.0,
    }
    mismatches: dict[str, Any] = {}
    for name, expected in required_exact.items():
        actual = transition._last_scalar(cmd, name, "")
        if actual != expected:
            mismatches[name] = {"expected": expected, "actual": actual}
    for name, expected in required_float.items():
        raw = transition._last_scalar(cmd, name, "")
        try:
            actual = float(raw)
        except (TypeError, ValueError):
            actual = None
        if actual is None or abs(actual - expected) > 1e-12:
            mismatches[name] = {"expected": expected, "actual": raw}
    configs = transition._config_values(cmd)
    required_configs = (
        "train_coflowdock_static_trunk_rdkit_min_energy_seed.yaml",
        "train_coflowdock_static_trunk_rank1_stage3a.yaml",
    )
    missing_configs = [
        name
        for name in required_configs
        if not any(str(value).endswith(name) for value in configs)
    ]
    if mismatches or missing_configs:
        raise RuntimeError(
            "Stage-3A contract mismatch: "
            + json.dumps(
                {
                    "mismatches": mismatches,
                    "missing_configs": missing_configs,
                    "configs": configs,
                },
                ensure_ascii=False,
                sort_keys=True,
            )
        )


def _run_contract_checks(project: Path, python: Path) -> None:
    subprocess.run(
        [
            str(python),
            "-m",
            "compileall",
            "-q",
            "multiflowdock",
            "scripts",
            "tools",
        ],
        cwd=project,
        check=True,
    )
    for relative in (
        "scripts/check_static_pocket_recovery_diagnostics_contract.py",
        "scripts/check_static_ddp_contract.py",
        "scripts/check_static_only_logging_contract.py",
        "scripts/check_auto_resume_interrupt_contract.py",
    ):
        subprocess.run([str(python), str(project / relative)], cwd=project, check=True)


def _copy_blacklist(source: Path, destination: Path) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if source.is_file():
        shutil.copyfile(source, destination)
    else:
        destination.write_text("", encoding="utf-8")
    return len(transition._read_blacklist(destination))


def _phase_command(
    base_cmd: Sequence[str],
    *,
    outdir: Path,
    stop_file: Path,
    devices: list[str],
    grad_accum_steps: int,
    fixed_end_epoch: int,
    checkpoint: Path,
    restart_epoch: int,
) -> list[str]:
    cmd = transition._normalize_common_command(
        base_cmd,
        outdir=outdir,
        stop_file=stop_file,
        world_size=len(devices),
        batch_size=1,
        grad_accum_steps=grad_accum_steps,
        fixed_end_epoch=fixed_end_epoch,
    )
    cmd = transition._set_exact_resume(
        cmd,
        checkpoint=checkpoint,
        resume_epoch=restart_epoch,
        completed_steps=0,
    )
    _assert_stage3_contract(cmd)
    return cmd


def _wrapper(
    *,
    python: Path,
    project: Path,
    outdir: Path,
    blacklist: Path,
    stop_file: Path,
    controller_dir: Path,
    phase: str,
    fixed_end_epoch: int,
    max_auto_exclude: int,
    child_cmd: Sequence[str],
) -> list[str]:
    return transition._build_wrapper_command(
        python=python,
        project=project,
        outdir=outdir,
        blacklist=blacklist,
        stop_file=stop_file,
        run_log=outdir / "run.log",
        event_log=outdir / "auto_resume_events.jsonl",
        state_json=outdir / "auto_resume_state.json",
        attempt_dir=outdir / "auto_resume_attempts",
        fixed_end_epoch=fixed_end_epoch,
        max_auto_exclude=max_auto_exclude,
        resume_latest_on_first=0,
        child_cmd=child_cmd,
    )


def main() -> int:
    args = _parse_args()
    project = args.project.expanduser().resolve()
    python = args.python.expanduser().resolve()
    source_outdir = args.source_outdir.expanduser().resolve()
    phase_a_outdir = args.phase_a_outdir.expanduser().resolve()
    phase_b_outdir = args.phase_b_outdir.expanduser().resolve()
    controller_dir = args.controller_dir.expanduser().resolve()
    deadline = transition._parse_absolute_time(args.transition_at)
    phase_a_devices = transition._parse_devices(args.phase_a_devices)
    phase_b_devices = transition._parse_devices(args.phase_b_devices)
    os.environ["PYTHONPATH"] = (
        f"{project}:{os.environ.get('PYTHONPATH', '')}"
    )
    os.environ.setdefault("PYTHONUNBUFFERED", "1")

    if deadline <= transition._now():
        raise RuntimeError(f"Transition deadline is not in the future: {deadline}")
    if min(
        args.phase_a_grad_accum_steps,
        args.phase_b_grad_accum_steps,
        args.fixed_end_epoch,
        args.max_auto_exclude,
    ) <= 0:
        raise ValueError("accum, fixed-end-epoch, and max-auto-exclude must be positive")
    for label, path in (
        ("project", project),
        ("python", python),
        ("source_outdir", source_outdir),
        ("source_state", source_outdir / "auto_resume_state.json"),
        ("source_config", source_outdir / "run_config_detailed.json"),
        ("source_blacklist", source_outdir / "auto_oom_blacklist.txt"),
        (
            "pocket_recovery_v2",
            project / "multiflowdock/train/static_pocket_recovery_diagnostics.py",
        ),
    ):
        if not path.exists():
            raise FileNotFoundError(f"Missing {label}: {path}")
    for label, path in (
        ("phase_a_outdir", phase_a_outdir),
        ("phase_b_outdir", phase_b_outdir),
        ("controller_dir", controller_dir),
    ):
        _require_under_output_root(path, label)
        _require_new_directory(path, label)

    source_state = json.loads(
        (source_outdir / "auto_resume_state.json").read_text(encoding="utf-8")
    )
    if str(source_state.get("status", "")) == "running":
        raise RuntimeError(
            "Source wrapper still says running. Wait for the graceful-stop shell prompt."
        )
    base_cmd = source_state.get("cmd")
    if not isinstance(base_cmd, list) or not base_cmd:
        raise RuntimeError("Source auto-resume state has no child command")

    _run_contract_checks(project, python)
    source_config = transition._load_run_config(source_outdir)
    source_runtime = source_config.get("runtime", {})
    source_world = int(source_runtime.get("world_size", 0) or 0)
    source_batch = int(source_runtime.get("batch_size", 0) or 0)
    source_accum = int(source_runtime.get("grad_accum_steps", 0) or 0)
    if min(source_world, source_batch, source_accum) <= 0:
        raise RuntimeError("Source run config has invalid world/batch/accum")
    source_effective_batch = source_world * source_batch * source_accum
    phase_a_effective_batch = len(phase_a_devices) * args.phase_a_grad_accum_steps
    phase_b_effective_batch = len(phase_b_devices) * args.phase_b_grad_accum_steps
    if not (
        source_effective_batch
        == phase_a_effective_batch
        == phase_b_effective_batch
    ):
        raise RuntimeError(
            "Effective batch mismatch: "
            f"source={source_effective_batch} phaseA={phase_a_effective_batch} "
            f"phaseB={phase_b_effective_batch}"
        )

    source_checkpoint = transition._select_full_checkpoint(
        source_outdir,
        min_size_mb=args.min_ckpt_size_mb,
        expected_architecture_id=EXPECTED_ARCHITECTURE,
    )
    restart_epoch = int(source_checkpoint["resume_epoch_exact"])
    if restart_epoch >= args.fixed_end_epoch:
        raise RuntimeError(
            f"Source already reached end epoch: restart={restart_epoch} "
            f"end={args.fixed_end_epoch}"
        )
    source_blacklist = source_outdir / "auto_oom_blacklist.txt"
    source_blacklist_n = len(transition._read_blacklist(source_blacklist))
    if source_blacklist_n > args.max_auto_exclude:
        raise RuntimeError(
            f"Blacklist count {source_blacklist_n} exceeds {args.max_auto_exclude}"
        )

    phase_a_stop = phase_a_outdir / "graceful_stop.request"
    phase_a_blacklist = phase_a_outdir / "auto_oom_blacklist.txt"
    phase_a_cmd = _phase_command(
        base_cmd,
        outdir=phase_a_outdir,
        stop_file=phase_a_stop,
        devices=phase_a_devices,
        grad_accum_steps=args.phase_a_grad_accum_steps,
        fixed_end_epoch=args.fixed_end_epoch,
        checkpoint=Path(source_checkpoint["path"]),
        restart_epoch=restart_epoch,
    )

    preflight = {
        "schema_version": "mfd_static_stage3a_pocketrec_timed_v1",
        "source_outdir": str(source_outdir),
        "source_checkpoint": source_checkpoint,
        "source_abandoned_partial_epoch": {
            "epoch": restart_epoch,
            "completed_steps": int(
                source_checkpoint["resume_completed_steps_in_epoch_exact"]
            ),
            "restart_from_zero": True,
        },
        "transition_at": deadline.isoformat(),
        "phase_a": {
            "outdir": str(phase_a_outdir),
            "devices": phase_a_devices,
            "grad_accum_steps": args.phase_a_grad_accum_steps,
        },
        "phase_b": {
            "outdir": str(phase_b_outdir),
            "devices": phase_b_devices,
            "grad_accum_steps": args.phase_b_grad_accum_steps,
            "restart_transition_epoch_from_zero": True,
        },
        "effective_batch": source_effective_batch,
        "fixed_end_epoch_exclusive": args.fixed_end_epoch,
        "steps_per_epoch": 0,
        "loss_changed": False,
        "model_or_state_dict_changed": False,
        "pocket_recovery_metric_contract": "v2",
        "phase_a_child_command": phase_a_cmd,
    }
    if args.dry_run:
        print(json.dumps(preflight, ensure_ascii=False, indent=2))
        print("[DRY_RUN_PASS]", flush=True)
        return 0

    phase_a_outdir.mkdir(parents=True)
    controller_dir.mkdir(parents=True)
    _copy_blacklist(source_blacklist, phase_a_blacklist)
    transition._atomic_write_json(controller_dir / "preflight_manifest.json", preflight)
    log = transition.ControllerLog(controller_dir)
    log.emit(
        "PREFLIGHT_PASS",
        source_checkpoint=source_checkpoint["path"],
        source_epoch=restart_epoch,
        source_completed_abandoned=source_checkpoint[
            "resume_completed_steps_in_epoch_exact"
        ],
        phase_a_devices=",".join(phase_a_devices),
        phase_b_devices=",".join(phase_b_devices),
        transition_at=deadline.isoformat(),
        effective_batch=source_effective_batch,
        fixed_end_epoch=args.fixed_end_epoch,
    )

    phase_a_wrapper = _wrapper(
        python=python,
        project=project,
        outdir=phase_a_outdir,
        blacklist=phase_a_blacklist,
        stop_file=phase_a_stop,
        controller_dir=controller_dir,
        phase="phase_a",
        fixed_end_epoch=args.fixed_end_epoch,
        max_auto_exclude=args.max_auto_exclude,
        child_cmd=phase_a_cmd,
    )
    phase_a_env = os.environ.copy()
    phase_a_env["CUDA_VISIBLE_DEVICES"] = ",".join(phase_a_devices)
    phase_a_env.setdefault("PYTHONUNBUFFERED", "1")
    phase_a_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    phase_a_rc, timed_stop, phase_a_started_at = transition._run_phase(
        phase="phase_a_4gpu",
        wrapper_cmd=phase_a_wrapper,
        env=phase_a_env,
        stop_file=phase_a_stop,
        log=log,
        poll_sec=args.poll_sec,
        deadline=deadline,
    )
    if phase_a_rc != 0:
        raise RuntimeError(f"Phase A failed with rc={phase_a_rc}")
    phase_a_stop.unlink(missing_ok=True)
    if not timed_stop:
        completed = transition._select_full_checkpoint(
            phase_a_outdir,
            min_size_mb=args.min_ckpt_size_mb,
            expected_architecture_id=EXPECTED_ARCHITECTURE,
        )
        if int(completed["resume_epoch_exact"]) >= args.fixed_end_epoch:
            log.emit("TRAINING_COMPLETE_BEFORE_TRANSITION", checkpoint=completed["path"])
            return 0
        raise RuntimeError("Phase A exited before deadline without completing training")

    phase_a_checkpoint = transition._select_full_checkpoint(
        phase_a_outdir,
        min_size_mb=args.min_ckpt_size_mb,
        expected_architecture_id=EXPECTED_ARCHITECTURE,
        newer_than=phase_a_started_at,
        require_interrupt=True,
    )
    phase_b_restart_epoch = int(phase_a_checkpoint["resume_epoch_exact"])
    if phase_b_restart_epoch >= args.fixed_end_epoch:
        log.emit("TRAINING_COMPLETE_AT_TRANSITION", checkpoint=phase_a_checkpoint["path"])
        return 0

    phase_b_outdir.mkdir(parents=True)
    phase_b_blacklist = phase_b_outdir / "auto_oom_blacklist.txt"
    _copy_blacklist(phase_a_blacklist, phase_b_blacklist)
    phase_b_stop = phase_b_outdir / "graceful_stop.request"
    phase_b_cmd = _phase_command(
        base_cmd,
        outdir=phase_b_outdir,
        stop_file=phase_b_stop,
        devices=phase_b_devices,
        grad_accum_steps=args.phase_b_grad_accum_steps,
        fixed_end_epoch=args.fixed_end_epoch,
        checkpoint=Path(phase_a_checkpoint["path"]),
        restart_epoch=phase_b_restart_epoch,
    )
    manifest = {
        **preflight,
        "phase_a_transition_checkpoint": phase_a_checkpoint,
        "phase_b_abandoned_partial_epoch": {
            "epoch": phase_b_restart_epoch,
            "completed_steps": int(
                phase_a_checkpoint["resume_completed_steps_in_epoch_exact"]
            ),
            "restart_from_zero": True,
        },
        "phase_b_child_command": phase_b_cmd,
    }
    transition._atomic_write_json(controller_dir / "world_transition_manifest.json", manifest)
    transition._atomic_write_json(phase_b_outdir / "world_transition_manifest.json", manifest)
    log.emit(
        "TRANSITION_RESTART_EPOCH",
        checkpoint=phase_a_checkpoint["path"],
        epoch=phase_b_restart_epoch,
        abandoned_completed_steps=phase_a_checkpoint[
            "resume_completed_steps_in_epoch_exact"
        ],
        phase_b_completed_steps=0,
    )

    phase_b_wrapper = _wrapper(
        python=python,
        project=project,
        outdir=phase_b_outdir,
        blacklist=phase_b_blacklist,
        stop_file=phase_b_stop,
        controller_dir=controller_dir,
        phase="phase_b",
        fixed_end_epoch=args.fixed_end_epoch,
        max_auto_exclude=args.max_auto_exclude,
        child_cmd=phase_b_cmd,
    )
    phase_b_env = os.environ.copy()
    phase_b_env["CUDA_VISIBLE_DEVICES"] = ",".join(phase_b_devices)
    phase_b_env.setdefault("PYTHONUNBUFFERED", "1")
    phase_b_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    phase_b_rc, _, _ = transition._run_phase(
        phase="phase_b_2gpu",
        wrapper_cmd=phase_b_wrapper,
        env=phase_b_env,
        stop_file=phase_b_stop,
        log=log,
        poll_sec=args.poll_sec,
        deadline=None,
    )
    if phase_b_rc != 0:
        raise RuntimeError(f"Phase B failed with rc={phase_b_rc}")
    log.emit("COMPLETE", phase_b_outdir=str(phase_b_outdir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
