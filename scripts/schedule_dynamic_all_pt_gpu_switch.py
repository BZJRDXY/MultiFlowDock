#!/usr/bin/env python3
"""Gracefully switch one existing all-PT Dynamic run from 2 to 4 to 2 GPUs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


BASE = Path("/home/dataset-local/data_local/wuzheyu")
PROJECT = BASE / "projects/MultiFlowDock"
LAUNCHER = PROJECT / "scripts/run_dynamic_all_pt.sh"
EXPECTED_SAMPLES = 35252


def log(message: str) -> None:
    print(f"[{datetime.now().astimezone().isoformat(timespec='seconds')}] {message}", flush=True)


def wrappers(run: Path) -> list[int]:
    found = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdecimal():
            continue
        try:
            argv = (entry / "cmdline").read_bytes().split(b"\0")
            args = [item.decode(errors="replace") for item in argv if item]
            if (not any(Path(item).name == "run_dynamic_v2_auto_oom.py" for item in args)
                    or "--outdir" not in args):
                continue
            if Path(args[args.index("--outdir") + 1]).resolve() != run:
                continue
            if (entry / "stat").read_text().split()[2] != "Z":
                found.append(int(entry.name))
        except (OSError, IndexError, ValueError):
            continue
    return sorted(found)


def state(run: Path) -> dict:
    path = run / "auto_oom_state.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def recovery(run: Path) -> Path:
    path = run / "recovery/training_state_latest.pt"
    if not path.is_file():
        raise FileNotFoundError(f"RECOVERY_STATE_MISSING:{path}")
    return path


def check_recovery(run: Path, expected_world: int, *, stopped: bool) -> dict:
    import torch

    payload = torch.load(recovery(run), map_location="cpu", weights_only=False)
    contract = payload["training_contract"]
    world = int(contract["world_size"])
    accumulation = int(contract["grad_accum_steps"])
    if (world != expected_world or world * accumulation != 4
            or int(contract["batch_size_per_rank"]) != 1
            or int(contract["dataset_sample_n"]) != EXPECTED_SAMPLES
            or int(contract["epochs"]) != 100):
        raise ValueError(f"UNEXPECTED_TRAINING_CONTRACT:{world=}:{accumulation=}:{contract=}")
    if stopped and payload.get("save_reason") != "graceful_interrupt":
        raise ValueError(f"NOT_A_GRACEFUL_STOP:{payload.get('save_reason')}")
    log(f"[RECOVERY] world={world} accumulation={accumulation} "
        f"step={payload['global_step']} epoch={payload['epoch']} "
        f"position={payload['completed_batches_in_epoch']} reason={payload.get('save_reason')}")
    return payload


def gpu_used(index: int) -> int:
    result = subprocess.run(
        ["nvidia-smi", "-i", str(index), "--query-gpu=memory.used",
         "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    return int(result.stdout.strip().splitlines()[0].strip())


def wait_free(indices: tuple[int, ...], timeout: int = 90) -> None:
    deadline = time.monotonic() + timeout
    while True:
        used = {index: gpu_used(index) for index in indices}
        if all(value <= 1000 for value in used.values()):
            log(f"[GPUS_FREE] {used}")
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(f"REQUESTED_GPUS_BUSY:{used}")
        time.sleep(5)


def stop_and_verify(run: Path, expected_world: int,
                    baseline_mtime_ns: int | None = None) -> None:
    live = wrappers(run)
    if len(live) != 1:
        raise RuntimeError(f"EXPECTED_ONE_ACTIVE_WRAPPER:{live}")
    checkpoint = recovery(run)
    before = checkpoint.stat().st_mtime_ns if baseline_mtime_ns is None else baseline_mtime_ns
    request = run / "graceful_stop.request"
    if not request.exists():
        log(f"[STOP_REQUEST] wrapper_pid={live[0]} world={expected_world}")
        request.write_text(json.dumps({"requested_at": datetime.now().astimezone().isoformat(),
                                       "reason": "scheduled_world_size_transition"}) + "\n",
                           encoding="utf-8")
    else:
        log(f"[STOP_ALREADY_REQUESTED] wrapper_pid={live[0]} world={expected_world}")
    deadline = time.monotonic() + 7200
    next_report = time.monotonic() + 60
    while wrappers(run):
        if time.monotonic() >= deadline:
            raise TimeoutError("GRACEFUL_STOP_TIMEOUT; no force kill was sent")
        if time.monotonic() >= next_report:
            log("[WAITING_FOR_GRACEFUL_STOP]")
            next_report = time.monotonic() + 60
        time.sleep(5)
    for _ in range(12):
        status = state(run)
        if status.get("status") == "stopped":
            break
        time.sleep(5)
    else:
        raise RuntimeError(f"WRAPPER_DID_NOT_REPORT_STOPPED:{state(run)}")
    if status.get("return_code") != 0 or checkpoint.stat().st_mtime_ns <= before:
        raise RuntimeError("STOP_DID_NOT_WRITE_NEW_SUCCESSFUL_RECOVERY")
    check_recovery(run, expected_world, stopped=True)


def launch(run: Path, gpus: str, stop_at: str | None) -> None:
    if wrappers(run):
        raise RuntimeError("REFUSING_DUPLICATE_TRAINING_WRAPPER")
    selected = tuple(int(x) for x in gpus.split(","))
    wait_free(selected)
    env = dict(os.environ, RUN=str(run), GPUS=gpus, EPOCHS="100",
               ALLOW_WORLD_SIZE_TRANSITION="1")
    env.pop("STOP_AT", None)
    if stop_at is not None:
        env["STOP_AT"] = stop_at
    completed = subprocess.run(["bash", str(LAUNCHER)], cwd=PROJECT,
                               env=env, capture_output=True, text=True)
    log(completed.stdout[-6000:])
    if completed.returncode:
        raise RuntimeError(f"LAUNCH_FAILED:{completed.returncode}:{completed.stderr[-2000:]}")
    for _ in range(30):
        live = wrappers(run)
        if len(live) == 1 and state(run).get("status") == "running":
            log(f"[LAUNCHED] gpus={gpus} wrapper_pid={live[0]} stop_at={stop_at or 'none'}")
            return
        if state(run).get("status") in {"failed_non_oom", "failed_no_recovery_state",
                                      "failed_unlocalized_or_quarantined_oom"}:
            raise RuntimeError(f"LAUNCHER_FAILED:{state(run)}")
        time.sleep(2)
    raise RuntimeError(f"NEW_TRAINING_WRAPPER_NOT_RUNNING:{wrappers(run)}:{state(run)}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--switch-at", required=True,
                        help="Timezone-aware ISO time, e.g. 2026-09-26T09:00:00+08:00")
    args = parser.parse_args()
    run = Path(args.run).resolve()
    switch = datetime.fromisoformat(args.switch_at)
    if switch.tzinfo is None or switch.timestamp() <= time.time():
        raise ValueError("SWITCH_TIME_MUST_BE_FUTURE_AND_TIMEZONE_AWARE")
    if run != (BASE / "outputs/dynamic_all_pt_20260922_143428_1712823"):
        raise ValueError(f"UNEXPECTED_RUN:{run}")
    if not LAUNCHER.is_file():
        raise FileNotFoundError(LAUNCHER)
    check_recovery(run, 2, stopped=False)
    if len(wrappers(run)) != 1:
        raise RuntimeError(f"OLD_TRAINING_NOT_UNIQUELY_RUNNING:{wrappers(run)}")
    wait_free((0, 1), timeout=1)
    stop_and_verify(run, 2)
    if time.time() < switch.timestamp():
        four_gpu_start_mtime_ns = recovery(run).stat().st_mtime_ns
        launch(run, "0,1,2,3", args.switch_at)
        while time.time() < switch.timestamp():
            live = wrappers(run)
            if len(live) != 1:
                if (time.time() >= switch.timestamp() - 5
                        and state(run).get("status") == "stopped"):
                    break
                raise RuntimeError(f"FOUR_GPU_RUN_ENDED_EARLY:{state(run)}")
            time.sleep(min(30, max(1, switch.timestamp() - time.time())))
        if wrappers(run):
            stop_and_verify(run, 4, baseline_mtime_ns=four_gpu_start_mtime_ns)
        else:
            if state(run).get("status") != "stopped":
                raise RuntimeError(f"FOUR_GPU_RUN_DID_NOT_STOP_CLEANLY:{state(run)}")
            check_recovery(run, 4, stopped=True)
    else:
        log("[DEADLINE_REACHED_DURING_INITIAL_STOP] skipping four-GPU stage")
    launch(run, "2,3", None)
    log("[SCHEDULE_COMPLETE] two-GPU training continues under the existing auto-OOM wrapper")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        log(f"[SCHEDULE_FAILED] {type(exc).__name__}: {exc}")
        raise
