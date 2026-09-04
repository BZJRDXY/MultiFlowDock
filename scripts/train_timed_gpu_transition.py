#!/usr/bin/env python3
"""Timed, checkpoint-safe GPU world-size transition for MultiFlowDock training.

This controller intentionally does not implement training itself.  It composes
the existing ``train_auto_oom_resume.py`` wrapper twice:

1. resume an existing run on the phase-A GPU set;
2. at an absolute timestamp, request the trainer's normal graceful checkpoint;
3. validate the full checkpoint and translate the intra-epoch global-slot
   offset to the phase-B world size;
4. resume in a new output directory on the phase-B GPU set.

The current Static cost-balanced sampler groups samples by ``world_size``.
Consequently, a mid-epoch 4->2 transition preserves counters, optimizer state,
effective batch and the number of consumed global sample slots, but cannot
guarantee sample-identity-exact continuation inside that epoch.  This limitation
is recorded explicitly in the transition manifest.

No model, loss, cache, PT schema, or checkpoint schema is changed by this file.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence


DEFAULT_STATIC_ARCHITECTURE_ID = (
    "global_distogram_v5_global_belief_"
    "recycle3_pairformer6_endpoint_contract_v5"
)


def _now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc).astimezone()


def _iso_now() -> str:
    return _now().isoformat(timespec="seconds")


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(
        path,
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


class ControllerLog:
    def __init__(self, controller_dir: Path):
        self.controller_dir = controller_dir
        self.controller_dir.mkdir(parents=True, exist_ok=True)
        self.text_path = controller_dir / "transition_controller.log"
        self.event_path = controller_dir / "transition_events.jsonl"
        self.state_path = controller_dir / "transition_state.json"

    def emit(self, event: str, **payload: Any) -> None:
        record = {"event": event, "time": _iso_now(), **payload}
        compact = " ".join(
            f"{key}={value}"
            for key, value in record.items()
            if key not in {"event", "time"}
        )
        line = f"[TIMED_TRANSITION][{event}] time={record['time']}"
        if compact:
            line += " " + compact
        print(line, flush=True)
        with self.text_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
        with self.event_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        _atomic_write_json(self.state_path, record)


def _parse_devices(raw: str) -> list[str]:
    devices = [part.strip() for part in str(raw).split(",") if part.strip()]
    if not devices:
        raise ValueError("GPU device list is empty")
    if len(set(devices)) != len(devices):
        raise ValueError(f"GPU device list contains duplicates: {raw}")
    for item in devices:
        if not item.isdigit() or int(item) < 0:
            raise ValueError(f"Invalid CUDA device id: {item!r}")
    return devices


def _parse_absolute_time(raw: str) -> dt.datetime:
    value = str(raw).strip()
    if not value:
        raise ValueError("--transition-at is required")
    parsed = dt.datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        raise ValueError(
            "--transition-at must include an explicit UTC offset, "
            "for example 2026-07-30T09:00:00+08:00"
        )
    return parsed


def _remove_scalar(cmd: Sequence[str], name: str) -> list[str]:
    result: list[str] = []
    i = 0
    while i < len(cmd):
        token = str(cmd[i])
        if token == name:
            i += 2
            continue
        if token.startswith(name + "="):
            i += 1
            continue
        result.append(token)
        i += 1
    return result


def _remove_nargs(cmd: Sequence[str], name: str) -> list[str]:
    result: list[str] = []
    i = 0
    while i < len(cmd):
        token = str(cmd[i])
        if token == name:
            i += 1
            while i < len(cmd) and not str(cmd[i]).startswith("--"):
                i += 1
            continue
        if token.startswith(name + "="):
            i += 1
            continue
        result.append(token)
        i += 1
    return result


def _replace_scalar(cmd: Sequence[str], name: str, value: Any) -> list[str]:
    result = _remove_scalar(cmd, name)
    result.extend([name, str(value)])
    return result


def _last_scalar(cmd: Sequence[str], name: str, default: str = "") -> str:
    value = default
    i = 0
    while i < len(cmd):
        token = str(cmd[i])
        if token == name and i + 1 < len(cmd):
            value = str(cmd[i + 1])
            i += 2
            continue
        if token.startswith(name + "="):
            value = token.split("=", 1)[1]
        i += 1
    return value


def _set_nproc(cmd: Sequence[str], world_size: int) -> list[str]:
    result: list[str] = []
    found = False
    i = 0
    while i < len(cmd):
        token = str(cmd[i])
        if token == "--nproc_per_node":
            if not found:
                result.extend(["--nproc_per_node", str(int(world_size))])
                found = True
            i += 2
            continue
        if token.startswith("--nproc_per_node="):
            if not found:
                result.append(f"--nproc_per_node={int(world_size)}")
                found = True
            i += 1
            continue
        result.append(token)
        i += 1
    if not found:
        raise ValueError("Saved child command has no --nproc_per_node")
    return result


def _config_values(cmd: Sequence[str]) -> list[str]:
    values: list[str] = []
    i = 0
    while i < len(cmd):
        if str(cmd[i]) == "--config" and i + 1 < len(cmd):
            values.append(str(cmd[i + 1]))
            i += 2
            continue
        i += 1
    return values


def _normalize_common_command(
    base_cmd: Sequence[str],
    *,
    outdir: Path,
    stop_file: Path,
    world_size: int,
    batch_size: int,
    grad_accum_steps: int,
    fixed_end_epoch: int,
) -> list[str]:
    cmd = [str(x) for x in base_cmd]
    cmd = _remove_scalar(cmd, "--sample_exclude_ids_file")
    cmd = _remove_nargs(cmd, "--sample_exclude_ids")
    cmd = _set_nproc(cmd, world_size)
    for name, value in (
        ("--outdir", outdir),
        ("--graceful_stop_file", stop_file),
        ("--graceful_stop_check_every_optimizer_steps", 1),
        ("--epochs", fixed_end_epoch),
        ("--epochs_add", 0),
        ("--steps_per_epoch", 0),
        ("--batch_size", batch_size),
        ("--grad_accum_steps", grad_accum_steps),
        ("--sample_refresh_on_resume", 1),
        ("--save_latest_every_steps", 1),
    ):
        cmd = _replace_scalar(cmd, name, value)
    return cmd


def _set_exact_resume(
    cmd: Sequence[str],
    *,
    checkpoint: Path,
    resume_epoch: int,
    completed_steps: int,
) -> list[str]:
    result = list(cmd)
    for name, value in (
        ("--resume", checkpoint),
        ("--resume_exact_within_epoch", 1),
        ("--resume_epoch_override", resume_epoch),
        ("--resume_completed_steps_in_epoch_override", completed_steps),
        ("--resume_load_optimizer", 1),
        ("--resume_load_scaler", 1),
        ("--resume_reset_epoch_counter", 0),
        ("--resume_keep_step_counters", 1),
        # This is already an exact optimizer restore.  Do not replace its
        # parameter-group LR values using the fresh-config-only contract.
        ("--resume_override_optimizer_lrs_from_config", 0),
        ("--resume_reset_optimizer_if_partial", 0),
        ("--resume_shape_safe", 0),
        ("--static_arch_migration", 0),
    ):
        result = _replace_scalar(result, name, value)
    return result


def _assert_static_clean_contract(
    cmd: Sequence[str],
    *,
    expected_architecture_id: str,
) -> None:
    required = {
        "--static_ligand_seed_source": "rdkit_min_energy_sidecar",
        "--static_require_min_energy_seed": "1",
        "--static_min_energy_seed_full_preflight": "1",
        "--static_trunk_enabled": "1",
        "--static_trunk_trainable": "1",
        "--static_trunk_only": "1",
        "--static_trunk_only_fast_path": "1",
        "--static_architecture_id": expected_architecture_id,
        "--w_static_distance": "1.0",
        "--static_distance_pairformer_refine_weight": "0.25",
        "--static_distance_sparse_refine_weight": "0.25",
        "--w_static_anchor_route": "0.08",
        "--w_static_center": "0.03",
        "--w_static_rank": "0.05",
        "--save_latest_every_steps": "1",
    }
    mismatches = {
        name: {"expected": expected, "actual": _last_scalar(cmd, name, "")}
        for name, expected in required.items()
        if _last_scalar(cmd, name, "") != expected
    }
    if mismatches:
        raise RuntimeError(
            "Saved command does not match the current clean Static V5 contract: "
            + json.dumps(mismatches, ensure_ascii=False, sort_keys=True)
        )
    configs = _config_values(cmd)
    if not configs or not configs[-1].endswith(
        "train_coflowdock_static_trunk_rdkit_min_energy_seed.yaml"
    ):
        raise RuntimeError(
            "RDKit min-energy overlay must be the last --config entry; "
            f"got {configs}"
        )


def _checkpoint_candidates(outdir: Path, min_size_mb: float) -> list[Path]:
    min_bytes = max(0, int(float(min_size_mb) * 1024 * 1024))
    patterns = (
        "*__ckpt_interrupt*.pt",
        "*__ckpt_latest.pt",
        "*__ckpt_safe_latest.pt",
        "*__ckpt_step*.pt",
        "*__ckpt_epoch*.pt",
        "*__ckpt_emergency_signal*.pt",
        "ckpt_interrupt*.pt",
        "ckpt_latest.pt",
        "ckpt_safe_latest.pt",
        "ckpt_step*.pt",
        "ckpt_epoch*.pt",
        "ckpt_emergency_signal*.pt",
    )
    candidates: dict[Path, None] = {}
    for pattern in patterns:
        for path in outdir.glob(pattern):
            try:
                if path.is_file() and path.stat().st_size >= min_bytes:
                    candidates[path.resolve()] = None
            except OSError:
                continue
    priority = {
        "interrupt": 5,
        "latest": 4,
        "safe_latest": 3,
        "step": 2,
        "epoch": 2,
        "emergency_signal": 1,
    }

    def score(path: Path) -> tuple[float, int]:
        name = path.name
        kind = next((key for key in priority if key in name), "")
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = 0.0
        return (mtime, priority.get(kind, 0))

    return sorted(candidates, key=score, reverse=True)


def _load_checkpoint_info(
    path: Path,
    *,
    expected_architecture_id: str,
    require_optimizer: bool,
) -> dict[str, Any]:
    # Keep torch optional at module import time so --self-test can run in a
    # lightweight environment.  The actual controller uses the docking Python.
    import torch

    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise RuntimeError(f"Checkpoint is not a mapping: {path}")
    actual_arch = str(checkpoint.get("static_architecture_id", ""))
    if actual_arch != str(expected_architecture_id):
        raise RuntimeError(
            f"Checkpoint architecture mismatch: expected={expected_architecture_id} "
            f"actual={actual_arch} path={path}"
        )
    if not isinstance(checkpoint.get("model"), dict):
        raise RuntimeError(f"Checkpoint has no model state: {path}")
    if require_optimizer and not isinstance(checkpoint.get("opt"), dict):
        raise RuntimeError(f"Checkpoint has no optimizer state: {path}")
    resume_epoch = int(
        checkpoint.get("resume_epoch_exact", checkpoint.get("epoch", -1))
    )
    completed = int(
        checkpoint.get(
            "resume_completed_steps_in_epoch_exact",
            checkpoint.get("completed_steps_in_epoch", -1),
        )
    )
    steps_per_epoch = int(checkpoint.get("steps_per_epoch_at_save", 0) or 0)
    if resume_epoch < 0 or completed < 0 or steps_per_epoch <= 0:
        raise RuntimeError(
            "Checkpoint lacks exact intra-epoch metadata: "
            f"epoch={resume_epoch} completed={completed} "
            f"steps_per_epoch={steps_per_epoch} path={path}"
        )
    if completed > steps_per_epoch:
        raise RuntimeError(
            f"Checkpoint completed offset exceeds steps_per_epoch: {path}"
        )
    info = {
        "path": str(path),
        "size_bytes": int(path.stat().st_size),
        "mtime": float(path.stat().st_mtime),
        "tag": str(checkpoint.get("tag", "")),
        "epoch": int(checkpoint.get("epoch", -1)),
        "resume_epoch_exact": resume_epoch,
        "resume_completed_steps_in_epoch_exact": completed,
        "steps_per_epoch_at_save": steps_per_epoch,
        "global_step": int(checkpoint.get("global_step", 0)),
        "optimizer_step": int(checkpoint.get("optimizer_step", 0)),
        "static_arch_update_step": int(
            checkpoint.get(
                "static_arch_update_step",
                checkpoint.get("optimizer_step", 0),
            )
        ),
        "has_optimizer": isinstance(checkpoint.get("opt"), dict),
        "has_scaler": isinstance(checkpoint.get("scaler"), dict),
        "static_architecture_id": actual_arch,
    }
    del checkpoint
    return info


def _select_full_checkpoint(
    outdir: Path,
    *,
    min_size_mb: float,
    expected_architecture_id: str,
    newer_than: float | None = None,
    require_interrupt: bool = False,
) -> dict[str, Any]:
    errors: list[str] = []
    for path in _checkpoint_candidates(outdir, min_size_mb):
        if newer_than is not None:
            try:
                if path.stat().st_mtime + 1.0 < float(newer_than):
                    continue
            except OSError:
                continue
        if require_interrupt and not path.name.startswith("ckpt_interrupt"):
            continue
        try:
            return _load_checkpoint_info(
                path,
                expected_architecture_id=expected_architecture_id,
                require_optimizer=True,
            )
        except Exception as exc:
            errors.append(f"{path.name}:{type(exc).__name__}:{exc}")
    raise RuntimeError(
        f"No full resumable checkpoint found in {outdir}; errors={errors[:8]}"
    )


def _load_run_config(outdir: Path) -> dict[str, Any]:
    path = outdir / "run_config_detailed.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing run config: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != "mfd_run_config_v2":
        raise RuntimeError(f"Unexpected run config schema: {path}")
    return payload


def _compute_world_transition(
    *,
    resume_epoch: int,
    old_completed_steps: int,
    old_steps_per_epoch: int,
    n_selected_samples: int,
    old_world_size: int,
    new_world_size: int,
    sampler_mode: str,
) -> dict[str, Any]:
    if min(
        old_steps_per_epoch,
        n_selected_samples,
        old_world_size,
        new_world_size,
    ) <= 0:
        raise ValueError("Transition counts/world sizes must be positive")
    expected_old_steps = int(
        math.ceil(n_selected_samples / float(old_world_size))
    )
    if int(old_steps_per_epoch) != expected_old_steps:
        raise RuntimeError(
            "Checkpoint/run-config step mismatch: "
            f"checkpoint={old_steps_per_epoch} expected={expected_old_steps} "
            f"n_selected={n_selected_samples} old_world={old_world_size}"
        )
    if old_completed_steps < 0 or old_completed_steps > old_steps_per_epoch:
        raise ValueError("old completed offset is outside the old epoch")
    global_slots = int(old_completed_steps) * int(old_world_size)
    new_completed, replay_slots = divmod(global_slots, int(new_world_size))
    new_steps_per_epoch = int(
        math.ceil(n_selected_samples / float(new_world_size))
    )
    new_epoch = int(resume_epoch)
    while new_completed >= new_steps_per_epoch and new_steps_per_epoch > 0:
        new_epoch += 1
        new_completed -= new_steps_per_epoch
    sampler_mode_norm = str(sampler_mode or "").strip().lower()
    sample_identity_exact = sampler_mode_norm in {
        "standard_world_stable",
        "global_order_world_stable",
    }
    return {
        "resume_epoch_old": int(resume_epoch),
        "resume_epoch_new": int(new_epoch),
        "old_completed_steps_in_epoch": int(old_completed_steps),
        "new_completed_steps_in_epoch": int(new_completed),
        "old_steps_per_epoch": int(old_steps_per_epoch),
        "new_steps_per_epoch_expected": int(new_steps_per_epoch),
        "old_world_size": int(old_world_size),
        "new_world_size": int(new_world_size),
        "global_sample_slots_consumed": int(global_slots),
        "replay_global_slots": int(replay_slots),
        "sampler_mode": sampler_mode_norm,
        "global_slot_continuity": bool(replay_slots == 0),
        "sample_identity_exact_within_transition_epoch": bool(
            sample_identity_exact
        ),
        "sample_identity_note": (
            "Exact sample identity is not guaranteed because the current "
            "cost-balanced sampler groups and shuffles by world_size."
            if not sample_identity_exact
            else "Sampler declares a world-size-stable global order."
        ),
    }


def _build_wrapper_command(
    *,
    python: Path,
    project: Path,
    outdir: Path,
    blacklist: Path,
    stop_file: Path,
    run_log: Path,
    event_log: Path,
    state_json: Path,
    attempt_dir: Path,
    fixed_end_epoch: int,
    max_auto_exclude: int,
    resume_latest_on_first: int,
    child_cmd: Sequence[str],
) -> list[str]:
    return [
        str(python),
        str(project / "scripts" / "train_auto_oom_resume.py"),
        "--outdir",
        str(outdir),
        "--auto-oom-blacklist",
        "1",
        "--blacklist-file",
        str(blacklist),
        "--run-log",
        str(run_log),
        "--event-log",
        str(event_log),
        "--state-json",
        str(state_json),
        "--attempt-log-dir",
        str(attempt_dir),
        "--max-restarts",
        "50",
        "--max-auto-exclude",
        str(int(max_auto_exclude)),
        "--sleep-after-fail-sec",
        "60",
        "--resume-latest-on-first",
        str(int(resume_latest_on_first)),
        "--resume-exact",
        "1",
        "--resume-optimizer-on-restart",
        "1",
        "--resume-scaler-on-restart",
        "1",
        "--fixed-end-epoch",
        str(int(fixed_end_epoch)),
        "--sample-refresh-on-resume",
        "1",
        "--graceful-stop-on-signal",
        "1",
        "--graceful-stop-file",
        str(stop_file),
        "--",
        *[str(x) for x in child_cmd],
    ]


def _write_stop_request(
    path: Path,
    *,
    phase: str,
    reason: str,
    controller_pid: int,
    child_pid: int,
) -> None:
    _atomic_write_json(
        path,
        {
            "event": "graceful_stop_request",
            "time": _iso_now(),
            "phase": phase,
            "reason": reason,
            "controller_pid": int(controller_pid),
            "wrapper_pid": int(child_pid),
        },
    )


def _run_phase(
    *,
    phase: str,
    wrapper_cmd: Sequence[str],
    env: dict[str, str],
    stop_file: Path,
    log: ControllerLog,
    poll_sec: float,
    deadline: dt.datetime | None,
) -> tuple[int, bool, float]:
    started_at = time.time()
    log.emit(
        "PHASE_START",
        phase=phase,
        cuda_visible_devices=env.get("CUDA_VISIBLE_DEVICES", ""),
        command=shlex.join([str(x) for x in wrapper_cmd]),
    )
    proc = subprocess.Popen(
        [str(x) for x in wrapper_cmd],
        env=env,
        start_new_session=(os.name == "posix"),
    )
    stop_requested = False
    stop_request_writes = 0
    try:
        while True:
            rc = proc.poll()
            if rc is not None:
                log.emit(
                    "PHASE_END",
                    phase=phase,
                    rc=int(rc),
                    stop_requested=int(stop_requested),
                )
                return int(rc), bool(stop_requested), float(started_at)
            if (
                deadline is not None
                and not stop_requested
                and _now() >= deadline
            ):
                stop_requested = True
                log.emit(
                    "DEADLINE_STOP_REQUESTED",
                    phase=phase,
                    deadline=deadline.isoformat(),
                    stop_file=str(stop_file),
                )
            # Keep the request armed until the wrapper actually exits.  This
            # closes a race where an OOM restart removes the stop file after
            # the deadline but before the trainer consumes it.
            if (
                deadline is not None
                and stop_requested
                and not stop_file.exists()
            ):
                _write_stop_request(
                    stop_file,
                    phase=phase,
                    reason="timed_world_size_transition",
                    controller_pid=os.getpid(),
                    child_pid=proc.pid,
                )
                stop_request_writes += 1
                if stop_request_writes > 1:
                    log.emit(
                        "DEADLINE_STOP_REARMED",
                        phase=phase,
                        write_count=stop_request_writes,
                        stop_file=str(stop_file),
                    )
            time.sleep(max(0.25, float(poll_sec)))
    except KeyboardInterrupt:
        if proc.poll() is None:
            _write_stop_request(
                stop_file,
                phase=phase,
                reason="controller_keyboard_interrupt",
                controller_pid=os.getpid(),
                child_pid=proc.pid,
            )
            log.emit(
                "USER_STOP_REQUESTED",
                phase=phase,
                stop_file=str(stop_file),
            )
            while proc.poll() is None:
                time.sleep(max(0.25, float(poll_sec)))
        log.emit("CONTROLLER_INTERRUPTED", phase=phase, rc=130)
        raise


def _read_blacklist(path: Path) -> set[str]:
    values: set[str] = set()
    for raw in path.read_text(encoding="utf-8").splitlines():
        value = raw.split("#", 1)[0].strip()
        if value:
            values.add(value)
    return values


def _copy_blacklist(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".tmp")
    shutil.copy2(source, tmp)
    tmp.replace(destination)


def _self_test() -> None:
    base = [
        "python",
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=4",
        "scripts/train_se3torsion_fm.py",
        "--config",
        "configs/train_coflowdock_static_trunk_rdkit_min_energy_seed.yaml",
        "--outdir",
        "/old",
        "--sample_exclude_ids_file",
        "/old/list.txt",
        "--epochs",
        "10",
        "--resume",
        "/old/ckpt.pt",
    ]
    normalized = _normalize_common_command(
        base,
        outdir=Path("/new"),
        stop_file=Path("/new/stop"),
        world_size=2,
        batch_size=1,
        grad_accum_steps=2,
        fixed_end_epoch=10,
    )
    resumed = _set_exact_resume(
        normalized,
        checkpoint=Path("/src/ckpt.pt"),
        resume_epoch=2,
        completed_steps=200,
    )
    assert _last_scalar(resumed, "--outdir") == str(Path("/new"))
    assert _last_scalar(resumed, "--grad_accum_steps") == "2"
    assert _last_scalar(resumed, "--resume_load_optimizer") == "1"
    assert _last_scalar(
        resumed, "--resume_override_optimizer_lrs_from_config"
    ) == "0"
    assert "--sample_exclude_ids_file" not in resumed
    assert any(x in {"--nproc_per_node=2", "2"} for x in resumed)
    transition = _compute_world_transition(
        resume_epoch=2,
        old_completed_steps=100,
        old_steps_per_epoch=7791,
        n_selected_samples=31164,
        old_world_size=4,
        new_world_size=2,
        sampler_mode="cost_balanced",
    )
    assert transition["new_completed_steps_in_epoch"] == 200
    assert transition["new_steps_per_epoch_expected"] == 15582
    assert transition["replay_global_slots"] == 0
    assert not transition["sample_identity_exact_within_transition_epoch"]
    print("[PASS] timed GPU transition command/offset contract")


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Resume a MultiFlowDock run on one GPU set, checkpoint at an "
            "absolute time, then continue on another GPU set."
        )
    )
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--project", default="")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--source-outdir", default="")
    parser.add_argument("--phase-b-outdir", default="")
    parser.add_argument("--controller-dir", default="")
    parser.add_argument("--transition-at", default="")
    parser.add_argument("--phase-a-devices", default="0,1,2,3")
    parser.add_argument("--phase-b-devices", default="2,3")
    parser.add_argument("--phase-b-grad-accum-steps", type=int, default=2)
    parser.add_argument("--fixed-end-epoch", type=int, default=10)
    parser.add_argument("--max-auto-exclude", type=int, default=500)
    parser.add_argument("--poll-sec", type=float, default=2.0)
    parser.add_argument("--min-ckpt-size-mb", type=float, default=1.0)
    parser.add_argument(
        "--expected-static-architecture-id",
        default=DEFAULT_STATIC_ARCHITECTURE_ID,
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_argparser().parse_args(
        list(sys.argv[1:] if argv is None else argv)
    )
    if args.self_test:
        _self_test()
        return 0

    project = Path(args.project).expanduser().resolve()
    python = Path(args.python).expanduser().resolve()
    source_outdir = Path(args.source_outdir).expanduser().resolve()
    phase_b_outdir = Path(args.phase_b_outdir).expanduser().resolve()
    controller_dir = Path(args.controller_dir).expanduser().resolve()
    deadline = _parse_absolute_time(args.transition_at)
    phase_a_devices = _parse_devices(args.phase_a_devices)
    phase_b_devices = _parse_devices(args.phase_b_devices)
    phase_a_world = len(phase_a_devices)
    phase_b_world = len(phase_b_devices)

    required_paths = {
        "project": project,
        "python": python,
        "auto_wrapper": project / "scripts" / "train_auto_oom_resume.py",
        "source_outdir": source_outdir,
        "source_state": source_outdir / "auto_resume_state.json",
        "source_blacklist": source_outdir / "auto_oom_blacklist.txt",
        "source_run_config": source_outdir / "run_config_detailed.json",
    }
    missing = {
        name: str(path)
        for name, path in required_paths.items()
        if not path.exists()
    }
    if missing:
        raise FileNotFoundError(
            "Timed transition preflight is missing required paths: "
            + json.dumps(missing, ensure_ascii=False, sort_keys=True)
        )
    if deadline <= _now():
        raise RuntimeError(
            f"Transition deadline is not in the future: {deadline.isoformat()}"
        )
    if phase_a_world <= 0 or phase_b_world <= 0:
        raise ValueError("Both phase world sizes must be positive")
    if int(args.phase_b_grad_accum_steps) <= 0:
        raise ValueError("--phase-b-grad-accum-steps must be positive")
    if int(args.fixed_end_epoch) <= 0:
        raise ValueError("--fixed-end-epoch must be positive")
    if int(args.max_auto_exclude) <= 0:
        raise ValueError("--max-auto-exclude must be positive")
    if phase_b_outdir.exists() and any(phase_b_outdir.iterdir()):
        raise RuntimeError(
            f"Phase-B output directory must be new/empty: {phase_b_outdir}"
        )

    source_state = json.loads(
        (source_outdir / "auto_resume_state.json").read_text(encoding="utf-8")
    )
    if str(source_state.get("status", "")) == "running":
        raise RuntimeError(
            "Source wrapper state still says running. Press Ctrl+C once, wait "
            "for [GRACEFUL_STOP] and the shell prompt, then launch this controller."
        )
    base_cmd = source_state.get("cmd")
    if not isinstance(base_cmd, list) or not base_cmd:
        raise RuntimeError("Source auto-resume state has no child command")

    source_blacklist = source_outdir / "auto_oom_blacklist.txt"
    excluded = _read_blacklist(source_blacklist)
    if len(excluded) > int(args.max_auto_exclude):
        raise RuntimeError(
            f"Blacklist has {len(excluded)} IDs, exceeding "
            f"max_auto_exclude={args.max_auto_exclude}"
        )

    source_config = _load_run_config(source_outdir)
    source_runtime = source_config.get("runtime", {})
    source_data = source_config.get("data_config", {})
    old_batch_size = int(source_runtime.get("batch_size", 0) or 0)
    old_grad_accum = int(source_runtime.get("grad_accum_steps", 0) or 0)
    source_world = int(source_runtime.get("world_size", 0) or 0)
    if source_world != phase_a_world:
        raise RuntimeError(
            f"Source world_size={source_world} does not match "
            f"phase-A devices={phase_a_world}"
        )
    if old_batch_size <= 0 or old_grad_accum <= 0:
        raise RuntimeError("Source run config has invalid batch/accum values")
    expected_effective_batch = (
        phase_a_world * old_batch_size * old_grad_accum
    )
    phase_b_effective_batch = (
        phase_b_world * old_batch_size * int(args.phase_b_grad_accum_steps)
    )
    if phase_b_effective_batch != expected_effective_batch:
        raise RuntimeError(
            "Effective batch would change across transition: "
            f"phaseA={expected_effective_batch} phaseB={phase_b_effective_batch}"
        )

    initial_ckpt = _select_full_checkpoint(
        source_outdir,
        min_size_mb=float(args.min_ckpt_size_mb),
        expected_architecture_id=str(args.expected_static_architecture_id),
    )
    phase_a_cmd = _normalize_common_command(
        base_cmd,
        outdir=source_outdir,
        stop_file=source_outdir / "graceful_stop.request",
        world_size=phase_a_world,
        batch_size=old_batch_size,
        grad_accum_steps=old_grad_accum,
        fixed_end_epoch=int(args.fixed_end_epoch),
    )
    phase_a_cmd = _set_exact_resume(
        phase_a_cmd,
        checkpoint=Path(initial_ckpt["path"]),
        resume_epoch=int(initial_ckpt["resume_epoch_exact"]),
        completed_steps=int(
            initial_ckpt["resume_completed_steps_in_epoch_exact"]
        ),
    )
    _assert_static_clean_contract(
        phase_a_cmd,
        expected_architecture_id=str(args.expected_static_architecture_id),
    )

    log = ControllerLog(controller_dir)
    log.emit(
        "PREFLIGHT_PASS",
        source_outdir=str(source_outdir),
        source_checkpoint=initial_ckpt["path"],
        source_checkpoint_epoch=initial_ckpt["resume_epoch_exact"],
        source_checkpoint_offset=initial_ckpt[
            "resume_completed_steps_in_epoch_exact"
        ],
        transition_at=deadline.isoformat(),
        phase_a_devices=",".join(phase_a_devices),
        phase_b_devices=",".join(phase_b_devices),
        effective_batch=expected_effective_batch,
        blacklist_count=len(excluded),
    )

    phase_a_wrapper = _build_wrapper_command(
        python=python,
        project=project,
        outdir=source_outdir,
        blacklist=source_blacklist,
        stop_file=source_outdir / "graceful_stop.request",
        run_log=source_outdir / "run.log",
        event_log=controller_dir / "phase_a_auto_resume_events.jsonl",
        state_json=controller_dir / "phase_a_auto_resume_state.json",
        attempt_dir=controller_dir / "phase_a_attempts",
        fixed_end_epoch=int(args.fixed_end_epoch),
        max_auto_exclude=int(args.max_auto_exclude),
        resume_latest_on_first=0,
        child_cmd=phase_a_cmd,
    )
    if args.dry_run:
        log.emit(
            "DRY_RUN",
            phase_a_command=shlex.join(phase_a_wrapper),
            phase_b_note=(
                "Phase-B exact command is built only after the timed "
                "phase-A checkpoint exists."
            ),
        )
        return 0

    base_env = os.environ.copy()
    base_env.setdefault("PYTHONUNBUFFERED", "1")
    base_env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    base_env["CUDA_VISIBLE_DEVICES"] = ",".join(phase_a_devices)

    try:
        phase_a_rc, timed_stop_requested, phase_a_started_at = _run_phase(
            phase="phase_a_4gpu",
            wrapper_cmd=phase_a_wrapper,
            env=base_env,
            stop_file=source_outdir / "graceful_stop.request",
            log=log,
            poll_sec=float(args.poll_sec),
            deadline=deadline,
        )
    except KeyboardInterrupt:
        return 130
    if phase_a_rc != 0:
        raise RuntimeError(f"Phase A failed with rc={phase_a_rc}")
    # The controller may have re-armed the request during the narrow interval
    # after the trainer removed it and before the wrapper exited.
    (source_outdir / "graceful_stop.request").unlink(missing_ok=True)

    if timed_stop_requested:
        transition_ckpt = _select_full_checkpoint(
            source_outdir,
            min_size_mb=float(args.min_ckpt_size_mb),
            expected_architecture_id=str(args.expected_static_architecture_id),
            newer_than=phase_a_started_at,
            require_interrupt=True,
        )
    else:
        transition_ckpt = _select_full_checkpoint(
            source_outdir,
            min_size_mb=float(args.min_ckpt_size_mb),
            expected_architecture_id=str(args.expected_static_architecture_id),
        )
        if int(transition_ckpt["resume_epoch_exact"]) >= int(
            args.fixed_end_epoch
        ):
            log.emit(
                "TRAINING_ALREADY_COMPLETE",
                checkpoint=transition_ckpt["path"],
                resume_epoch=transition_ckpt["resume_epoch_exact"],
                fixed_end_epoch=int(args.fixed_end_epoch),
            )
            return 0
        raise RuntimeError(
            "Phase A exited successfully before the transition deadline but "
            "training is not complete; refusing an unexplained phase switch."
        )

    # Re-read after phase A because an auto-OOM restart may have changed both
    # the blacklist and selected sample count.
    current_config = _load_run_config(source_outdir)
    current_runtime = current_config.get("runtime", {})
    current_data = current_config.get("data_config", {})
    n_selected = int(
        current_data.get("n_samples_after_selection", 0) or 0
    )
    sampler_mode = str(
        current_config.get("train_config_full", {}).get(
            "static_ddp_sampler_mode", ""
        )
    )
    if n_selected <= 0:
        raise RuntimeError(
            "Current run config has no positive selected sample count"
        )
    if int(current_runtime.get("world_size", 0) or 0) != phase_a_world:
        raise RuntimeError("Phase-A final run config world size changed")

    transition = _compute_world_transition(
        resume_epoch=int(transition_ckpt["resume_epoch_exact"]),
        old_completed_steps=int(
            transition_ckpt["resume_completed_steps_in_epoch_exact"]
        ),
        old_steps_per_epoch=int(
            transition_ckpt["steps_per_epoch_at_save"]
        ),
        n_selected_samples=n_selected,
        old_world_size=phase_a_world,
        new_world_size=phase_b_world,
        sampler_mode=sampler_mode,
    )
    if not transition["global_slot_continuity"]:
        raise RuntimeError(
            "World-size translation would replay partial global slots: "
            + json.dumps(transition, ensure_ascii=False, sort_keys=True)
        )

    phase_b_outdir.mkdir(parents=True, exist_ok=True)
    phase_b_blacklist = phase_b_outdir / "auto_oom_blacklist.txt"
    _copy_blacklist(source_blacklist, phase_b_blacklist)
    phase_b_stop_file = phase_b_outdir / "graceful_stop.request"
    phase_b_cmd = _normalize_common_command(
        base_cmd,
        outdir=phase_b_outdir,
        stop_file=phase_b_stop_file,
        world_size=phase_b_world,
        batch_size=old_batch_size,
        grad_accum_steps=int(args.phase_b_grad_accum_steps),
        fixed_end_epoch=int(args.fixed_end_epoch),
    )
    phase_b_cmd = _set_exact_resume(
        phase_b_cmd,
        checkpoint=Path(transition_ckpt["path"]),
        resume_epoch=int(transition["resume_epoch_new"]),
        completed_steps=int(
            transition["new_completed_steps_in_epoch"]
        ),
    )
    _assert_static_clean_contract(
        phase_b_cmd,
        expected_architecture_id=str(args.expected_static_architecture_id),
    )

    manifest = {
        "schema_version": "mfd_timed_gpu_world_transition_v1",
        "created_at": _iso_now(),
        "controller_dir": str(controller_dir),
        "source_outdir": str(source_outdir),
        "phase_b_outdir": str(phase_b_outdir),
        "transition_deadline": deadline.isoformat(),
        "transition_checkpoint": transition_ckpt,
        "transition": transition,
        "phase_a": {
            "visible_devices": phase_a_devices,
            "world_size": phase_a_world,
            "batch_size": old_batch_size,
            "grad_accum_steps": old_grad_accum,
            "effective_batch": expected_effective_batch,
        },
        "phase_b": {
            "visible_devices": phase_b_devices,
            "world_size": phase_b_world,
            "batch_size": old_batch_size,
            "grad_accum_steps": int(args.phase_b_grad_accum_steps),
            "effective_batch": phase_b_effective_batch,
        },
        "blacklist": {
            "source": str(source_blacklist),
            "destination": str(phase_b_blacklist),
            "count": len(_read_blacklist(phase_b_blacklist)),
        },
        "checkpoint_compatibility": {
            "model_shape_changed": False,
            "optimizer_restored": True,
            "scaler_restore_requested": True,
            "counters_preserved": True,
            "static_architecture_id": str(
                args.expected_static_architecture_id
            ),
        },
    }
    _atomic_write_json(
        controller_dir / "world_transition_manifest.json",
        manifest,
    )
    _atomic_write_json(
        phase_b_outdir / "world_transition_manifest.json",
        manifest,
    )
    log.emit(
        "TRANSITION_CHECKPOINT_PASS",
        checkpoint=transition_ckpt["path"],
        resume_epoch=transition["resume_epoch_new"],
        new_completed_steps=transition[
            "new_completed_steps_in_epoch"
        ],
        new_steps_per_epoch=transition[
            "new_steps_per_epoch_expected"
        ],
        global_slots=transition["global_sample_slots_consumed"],
        sample_identity_exact=int(
            transition[
                "sample_identity_exact_within_transition_epoch"
            ]
        ),
    )

    phase_b_wrapper = _build_wrapper_command(
        python=python,
        project=project,
        outdir=phase_b_outdir,
        blacklist=phase_b_blacklist,
        stop_file=phase_b_stop_file,
        run_log=phase_b_outdir / "run.log",
        event_log=phase_b_outdir / "auto_resume_events.jsonl",
        state_json=phase_b_outdir / "auto_resume_state.json",
        attempt_dir=phase_b_outdir / "auto_resume_attempts",
        fixed_end_epoch=int(args.fixed_end_epoch),
        max_auto_exclude=int(args.max_auto_exclude),
        resume_latest_on_first=0,
        child_cmd=phase_b_cmd,
    )
    phase_b_env = os.environ.copy()
    phase_b_env.setdefault("PYTHONUNBUFFERED", "1")
    phase_b_env.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
    )
    phase_b_env["CUDA_VISIBLE_DEVICES"] = ",".join(phase_b_devices)

    try:
        phase_b_rc, _, _ = _run_phase(
            phase="phase_b_2gpu",
            wrapper_cmd=phase_b_wrapper,
            env=phase_b_env,
            stop_file=phase_b_stop_file,
            log=log,
            poll_sec=float(args.poll_sec),
            deadline=None,
        )
    except KeyboardInterrupt:
        return 130
    if phase_b_rc != 0:
        raise RuntimeError(f"Phase B failed with rc={phase_b_rc}")
    log.emit(
        "COMPLETE",
        phase_b_outdir=str(phase_b_outdir),
        fixed_end_epoch=int(args.fixed_end_epoch),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
