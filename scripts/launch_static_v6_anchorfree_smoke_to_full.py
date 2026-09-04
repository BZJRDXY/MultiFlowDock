#!/usr/bin/env python3
from __future__ import annotations

"""Launch Static V6 as a gated V5 -> smoke -> formal migration.

The source V5 checkpoint supplies model weights only. The 200-update smoke and
the following formal run each start with fresh optimizer/scaler/counters. A
formal epoch always uses the natural DataLoader length (steps_per_epoch=0).
"""

import argparse
import importlib.util
import json
import math
import os
import shutil
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch


PROJECT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path("/home/dataset-local/data_local/wuzheyu/outputs")
WRAPPER = PROJECT / "scripts/train_auto_oom_resume.py"
TRAIN_ENTRY = PROJECT / "scripts/train_se3torsion_fm.py"

EXPECTED_V5 = (
    "global_distogram_v5_global_belief_"
    "recycle3_pairformer6_endpoint_contract_v5"
)
EXPECTED_V6 = (
    "global_distogram_v6_anchorfree_residue_"
    "recovery_pairformer6_endpoint_contract_v6"
)

CONFIG_CHAIN = (
    PROJECT / "configs/train_coflowdock_static_trunk.yaml",
    PROJECT / "configs/train_coflowdock_static_trunk_rdkit_min_energy_seed.yaml",
    PROJECT / "configs/train_coflowdock_static_trunk_anchorfree_pocket_v6.yaml",
)

OBSOLETE_V5_ARGS = (
    "--w_static_anchor_route",
    "--w_static_center",
    "--w_static_rank",
    "--w_static_top1_rank",
    "--static_top1_rank_margin",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Migrate a stopped V5 Static checkpoint to V6, run a gated smoke, "
            "then train complete formal epochs."
        )
    )
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--source-state", default="")
    parser.add_argument("--source-blacklist", default="")
    parser.add_argument("--cuda-visible-devices", default="0,1,2,3")
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.666666667e-6)
    parser.add_argument("--smoke-steps", type=int, default=200)
    parser.add_argument("--formal-epochs", type=int, default=10)
    parser.add_argument("--max-restarts", type=int, default=50)
    parser.add_argument("--max-auto-exclude-floor", type=int, default=500)
    parser.add_argument("--skip-contracts", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {description}: {path}")


def _architecture(checkpoint: dict[str, Any]) -> str:
    cfg = checkpoint.get("cfg", {})
    cfg = cfg if isinstance(cfg, dict) else {}
    return str(
        checkpoint.get(
            "static_architecture_id",
            cfg.get("static_architecture_id", ""),
        )
    )


def _strip_configs(command: list[str]) -> list[str]:
    cleaned: list[str] = []
    index = 0
    while index < len(command):
        token = command[index]
        if token == "--config":
            if index + 1 >= len(command):
                raise RuntimeError("Source command ends with a bare --config")
            index += 2
            continue
        if token.startswith("--config="):
            index += 1
            continue
        cleaned.append(token)
        index += 1
    return cleaned


def _drop_scalar(command: list[str], name: str) -> list[str]:
    cleaned: list[str] = []
    index = 0
    while index < len(command):
        token = command[index]
        if token == name:
            if index + 1 >= len(command):
                raise RuntimeError(f"Source command ends with a bare {name}")
            index += 2
            continue
        if token.startswith(name + "="):
            index += 1
            continue
        cleaned.append(token)
        index += 1
    return cleaned


def _replace_scalar(command: list[str], name: str, value: Any) -> list[str]:
    return [*_drop_scalar(command, name), name, str(value)]


def _set_nproc(command: list[str], world_size: int) -> list[str]:
    command = list(command)
    found = False
    index = 0
    while index < len(command):
        token = command[index]
        if token.startswith("--nproc_per_node="):
            command[index] = f"--nproc_per_node={world_size}"
            found = True
        elif token == "--nproc_per_node" and index + 1 < len(command):
            command[index + 1] = str(world_size)
            found = True
            index += 1
        index += 1
    if not found:
        raise RuntimeError("Source command has no --nproc_per_node")
    return command


def _copy_blacklist(source: Path, outdir: Path) -> tuple[Path, int]:
    outdir.mkdir(parents=True)
    target = outdir / "auto_oom_blacklist.txt"
    if source.is_file():
        shutil.copyfile(source, target)
    else:
        target.write_text("", encoding="utf-8")
    identifiers = {
        line.split("#", 1)[0].strip()
        for line in target.read_text(encoding="utf-8").splitlines()
        if line.split("#", 1)[0].strip()
    }
    return target, len(identifiers)


def _load_train_entry() -> Any:
    spec = importlib.util.spec_from_file_location(
        "mfd_train_entry_v6_launcher",
        TRAIN_ENTRY,
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load training entry: {TRAIN_ENTRY}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _build_child_command(
    *,
    base_command: list[str],
    resume: Path,
    outdir: Path,
    blacklist: Path,
    epochs: int,
    steps_per_epoch: int,
    architecture_migration: bool,
    save_every_steps: int,
    args: argparse.Namespace,
) -> list[str]:
    command = list(base_command)
    overrides = {
        "--outdir": outdir,
        "--resume": resume,
        "--resume_shape_safe": 1,
        "--resume_exact_within_epoch": 0,
        "--resume_load_optimizer": 0,
        "--resume_load_scaler": 0,
        "--resume_reset_optimizer_if_partial": 1,
        "--resume_reset_epoch_counter": 1,
        "--resume_keep_step_counters": 0,
        "--resume_override_optimizer_lrs_from_config": 0,
        "--resume_epoch_override": -1,
        "--resume_completed_steps_in_epoch_override": -1,
        "--load_backbone_only": 0,
        "--resume_force_static_trunk_cold_start": 0,
        "--static_architecture_id": EXPECTED_V6,
        "--static_arch_migration": int(architecture_migration),
        "--static_arch_migration_reset_epoch_counter": int(architecture_migration),
        "--static_arch_migration_reset_all_counters": int(architecture_migration),
        "--static_arch_migration_min_reuse_ratio": 0.99,
        "--static_arch_migration_min_module_reuse_ratio": 1.0,
        "--static_trunk_enabled": 1,
        "--static_trunk_trainable": 1,
        "--static_trunk_only": 1,
        "--static_trunk_only_fast_path": 1,
        "--static_ligand_seed_source": "rdkit_min_energy_sidecar",
        "--static_ligand_seed_sidecar_name": "ligand_rdkit_min_energy_sidecar.pt",
        "--static_require_min_energy_seed": 1,
        "--static_min_energy_seed_full_preflight": 1,
        "--w_static_distance": 0.50,
        "--static_distance_pairformer_refine_weight": 0.25,
        "--static_distance_pairformer_refine_warmup_updates": 0,
        "--static_distance_pairformer_refine_ramp_updates": 0,
        "--static_distance_sparse_refine_weight": 0.25,
        "--static_distance_sparse_refine_warmup_updates": 0,
        "--static_distance_sparse_refine_ramp_updates": 0,
        "--w_static_pocket_retrieval": 0.02,
        "--w_static_pocket_local_rank": 0.02,
        "--w_static_pocket_calibration": 0.01,
        "--static_pocket_loss_warmup_updates": 500,
        "--static_pocket_core_cutoff": 4.5,
        "--static_pocket_positive_cutoff": 6.0,
        "--static_pocket_far_cutoff": 10.0,
        "--static_pocket_retrieval_margin": 0.5,
        "--static_pocket_local_margin": 0.5,
        "--static_pocket_hard_positive_k": 8,
        "--static_pocket_hard_negative_k": 16,
        "--epochs": epochs,
        "--epochs_add": 0,
        "--steps_per_epoch": steps_per_epoch,
        "--batch_size": args.batch_size,
        "--grad_accum_steps": args.grad_accum_steps,
        "--lr": args.lr,
        "--optimizer_state_cpu_offload": 0,
        "--sample_exclude_ids_file": blacklist,
        "--sample_refresh_on_resume": 1,
        "--graceful_stop_file": outdir / "graceful_stop.request",
        "--graceful_stop_check_every_optimizer_steps": 1,
        "--save_every_epoch": 1,
        "--save_every_steps": save_every_steps,
        "--save_latest_every_steps": 1,
        "--save_safe_latest_every_steps": 1,
        "--save_optimizer_in_step_ckpt": 1,
        "--save_scaler_in_step_ckpt": 1,
        "--save_rng_state_in_ckpt": 1,
        "--log_every": 1,
        "--detail_log_every": 10,
    }
    for name, value in overrides.items():
        command = _replace_scalar(command, name, value)
    return command


def _preflight_child(
    command: list[str],
    *,
    expected_epochs: int,
    expected_steps: int,
    args: argparse.Namespace,
) -> None:
    module = _load_train_entry()
    try:
        script_index = next(
            index
            for index, token in enumerate(command)
            if Path(token).name == TRAIN_ENTRY.name
        )
    except StopIteration as exc:
        raise RuntimeError("Child command does not contain train_se3torsion_fm.py") from exc
    parser = module.build_argparser()
    effective, config_paths, _warnings = module._expand_config_argv(
        parser,
        command[script_index + 1 :],
    )
    parsed = parser.parse_args(effective)
    required = {
        "static_architecture_id": EXPECTED_V6,
        "static_ligand_seed_source": "rdkit_min_energy_sidecar",
        "static_require_min_energy_seed": 1,
        "static_min_energy_seed_full_preflight": 1,
        "static_trunk_only": 1,
        "steps_per_epoch": expected_steps,
        "epochs": expected_epochs,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
    }
    mismatch = {
        key: {"expected": expected, "actual": getattr(parsed, key)}
        for key, expected in required.items()
        if getattr(parsed, key) != expected
    }
    if mismatch:
        raise RuntimeError(
            "Child command contract mismatch: "
            + json.dumps(mismatch, ensure_ascii=False, sort_keys=True)
        )
    if list(config_paths) != [str(path) for path in CONFIG_CHAIN]:
        raise RuntimeError(f"Unexpected config order: {config_paths}")


def _wrapper_command(
    *,
    python: Path,
    outdir: Path,
    blacklist: Path,
    initial_excluded_n: int,
    fixed_end_epoch: int,
    child_command: list[str],
    args: argparse.Namespace,
) -> list[str]:
    max_auto_exclude = max(
        int(args.max_auto_exclude_floor),
        int(initial_excluded_n) + 200,
    )
    return [
        str(python),
        str(WRAPPER),
        "--outdir",
        str(outdir),
        "--auto-oom-blacklist",
        "1",
        "--blacklist-file",
        str(blacklist),
        "--max-restarts",
        str(args.max_restarts),
        "--max-auto-exclude",
        str(max_auto_exclude),
        "--sleep-after-fail-sec",
        "60",
        "--resume-latest-on-first",
        "0",
        "--resume-exact",
        "1",
        "--resume-optimizer-on-restart",
        "1",
        "--resume-scaler-on-restart",
        "1",
        "--fixed-end-epoch",
        str(fixed_end_epoch),
        "--sample-refresh-on-resume",
        "1",
        "--graceful-stop-on-signal",
        "1",
        "--",
        *child_command,
    ]


def _run_stream(command: list[str], *, label: str) -> None:
    print(f"\n========== {label} ==========", flush=True)
    process = subprocess.Popen(command, cwd=PROJECT)
    interrupted = {"value": False}

    def _handle_signal(signum: int, _frame: Any) -> None:
        interrupted["value"] = True
        print(
            f"[CONTROLLER] signal={signum}; waiting for wrapper checkpoint/exit",
            flush=True,
        )

    previous_int = signal.signal(signal.SIGINT, _handle_signal)
    previous_term = signal.signal(signal.SIGTERM, _handle_signal)
    try:
        return_code = process.wait()
    finally:
        signal.signal(signal.SIGINT, previous_int)
        signal.signal(signal.SIGTERM, previous_term)
    if return_code != 0:
        raise RuntimeError(f"{label} failed with rc={return_code}")
    if interrupted["value"]:
        raise RuntimeError(f"{label} was stopped; refusing to start the next phase")


def _collect_numeric_values(value: Any, output: dict[str, list[float]]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(child, (int, float)) and not isinstance(child, bool):
                output.setdefault(str(key), []).append(float(child))
            else:
                _collect_numeric_values(child, output)
    elif isinstance(value, list):
        for child in value:
            _collect_numeric_values(child, output)


def _smoke_gate(outdir: Path, *, expected_steps: int) -> Path:
    checkpoint_path = outdir / "ckpt_latest.pt"
    _require_file(checkpoint_path, "smoke checkpoint")
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    if _architecture(checkpoint) != EXPECTED_V6:
        raise RuntimeError(
            f"Smoke checkpoint architecture mismatch: {_architecture(checkpoint)}"
        )
    global_step = int(checkpoint.get("global_step", -1))
    optimizer_step = int(checkpoint.get("optimizer_step", -1))
    static_step = int(checkpoint.get("static_arch_update_step", optimizer_step))
    if (global_step, optimizer_step, static_step) != (
        expected_steps,
        expected_steps,
        expected_steps,
    ):
        raise RuntimeError(
            "Smoke did not complete the requested updates: "
            f"global={global_step} optimizer={optimizer_step} static={static_step} "
            f"expected={expected_steps}"
        )

    values: dict[str, list[float]] = {}
    for name in ("metrics.jsonl", "metrics_detail.jsonl"):
        path = outdir / name
        if not path.is_file():
            continue
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                record = json.loads(raw_line)
            except Exception:
                continue
            _collect_numeric_values(record, values)

    required_finite = (
        "static_distance",
        "static_pocket_retrieval",
        "static_pocket_local_rank",
        "static_pocket_calibration",
        "static_pocket_route_ap_exact",
        "static_pocket_route_ap_strict",
        "static_pocket_local_ap_exact",
        "static_pocket_local_ap_strict",
        "static_pocket_final_ap_exact",
        "static_pocket_final_ap_strict",
        "static_pocket_loss_warmup_scale",
    )
    missing = [key for key in required_finite if not values.get(key)]
    if missing:
        raise RuntimeError(f"Smoke is missing V6 metrics: {missing}")
    nonfinite = [
        key
        for key in required_finite
        if not all(math.isfinite(value) for value in values[key])
    ]
    if nonfinite:
        raise RuntimeError(f"Smoke has nonfinite required metrics: {nonfinite}")
    for key in (
        "static_distance",
        "static_pocket_retrieval",
        "static_pocket_local_rank",
        "static_pocket_calibration",
    ):
        if not any(value > 0.0 for value in values[key]):
            raise RuntimeError(f"Smoke objective never activated: {key}")
    score_nonfinite = values.get("static_pocket_nonfinite_score_frac", [])
    if not score_nonfinite:
        raise RuntimeError("Smoke did not record static_pocket_nonfinite_score_frac")
    if any(
        (not math.isfinite(value)) or value > 0.0
        for value in score_nonfinite
    ):
        raise RuntimeError("Smoke detected nonfinite residue scores")

    report = {
        "schema": "mfd_static_v6_smoke_gate_v1",
        "passed": True,
        "checkpoint": str(checkpoint_path),
        "architecture": EXPECTED_V6,
        "global_step": global_step,
        "optimizer_step": optimizer_step,
        "static_arch_update_step": static_step,
        "nonfinite_score_frac_max": max(score_nonfinite),
        "metrics": {
            key: {
                "n": len(values[key]),
                "last": values[key][-1],
                "min": min(values[key]),
                "max": max(values[key]),
            }
            for key in required_finite
        },
    }
    (outdir / "smoke_gate.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return checkpoint_path


def _run_contracts(python: Path) -> None:
    commands = (
        [str(python), "-m", "compileall", "-q", "multiflowdock", "scripts", "tools"],
        [str(python), "scripts/check_static_anchorfree_training_contract.py"],
        [str(python), "scripts/check_static_pocket_recovery_diagnostics_contract.py"],
        [str(python), "scripts/check_static_ddp_contract.py"],
        [str(python), "scripts/check_static_only_logging_contract.py"],
        [
            str(python),
            "tools/check_static_trunk_contract.py",
            "--device",
            "cuda",
            "--tolerance",
            "5e-5",
            "--min-params-m",
            "50",
            "--max-params-m",
            "54",
        ],
    )
    for command in commands:
        subprocess.run(command, cwd=PROJECT, check=True)


def _find_live_source_training_processes(source_outdir: Path) -> list[str]:
    """Return live trainer/wrapper processes that still reference source_outdir."""
    if os.name != "posix":
        return []
    completed = subprocess.run(
        ["ps", "-eo", "pid=,stat=,args="],
        check=True,
        capture_output=True,
        text=True,
    )
    source_text = str(source_outdir)
    training_markers = (
        "train_auto_oom_resume.py",
        "train_se3torsion_fm.py",
        "torch.distributed.run",
        "torchrun",
    )
    matches: list[str] = []
    for raw_line in completed.stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pid_text, process_state, command = parts
        try:
            pid = int(pid_text)
        except ValueError:
            continue
        if pid == os.getpid() or process_state.startswith("Z"):
            continue
        if source_text not in command:
            continue
        if not any(marker in command for marker in training_markers):
            continue
        matches.append(line)
    return matches


def main() -> int:
    args = _parse_args()
    python = Path(sys.executable).resolve()
    source_checkpoint = Path(args.source_checkpoint).resolve()
    source_outdir = source_checkpoint.parent
    source_state = Path(args.source_state).resolve() if args.source_state else (
        source_outdir / "auto_resume_state.json"
    )
    source_blacklist = (
        Path(args.source_blacklist).resolve()
        if args.source_blacklist
        else source_outdir / "auto_oom_blacklist.txt"
    )

    _require_file(source_checkpoint, "source checkpoint")
    _require_file(source_state, "source auto-resume state")
    _require_file(WRAPPER, "auto-OOM wrapper")
    _require_file(TRAIN_ENTRY, "training entry")
    for config in CONFIG_CHAIN:
        _require_file(config, "V6 config")

    devices = [value.strip() for value in args.cuda_visible_devices.split(",") if value.strip()]
    if len(devices) != int(args.world_size):
        raise ValueError(
            f"CUDA device count {len(devices)} != world_size {args.world_size}"
        )
    if args.smoke_steps <= 0 or args.formal_epochs <= 0:
        raise ValueError("smoke-steps and formal-epochs must both be positive")
    if args.batch_size != 1 or args.grad_accum_steps != 1:
        raise ValueError(
            "This launcher defines smoke-steps as optimizer updates and currently "
            "requires batch_size=1 and grad_accum_steps=1"
        )

    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    os.environ["PYTHONPATH"] = (
        f"{PROJECT}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"
    )
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ.setdefault(
        "PYTORCH_CUDA_ALLOC_CONF",
        "expandable_segments:True",
    )

    checkpoint = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
    source_architecture = _architecture(checkpoint)
    if source_architecture != EXPECTED_V5:
        raise RuntimeError(
            f"Expected V5 source architecture {EXPECTED_V5}, got {source_architecture!r}"
        )
    model_state = checkpoint.get("model")
    if not isinstance(model_state, dict):
        raise RuntimeError("Source checkpoint has no model state")
    static_tensor_n = sum(
        1
        for key, value in model_state.items()
        if str(key).removeprefix("module.").startswith("static_trunk.")
        and torch.is_tensor(value)
    )
    if static_tensor_n <= 0:
        raise RuntimeError("Source checkpoint has no Static Trunk tensors")

    state = json.loads(source_state.read_text(encoding="utf-8"))
    if str(state.get("status", "")).lower() == "running":
        live_source_processes = _find_live_source_training_processes(source_outdir)
        if live_source_processes:
            preview = "\n".join(live_source_processes[:8])
            raise RuntimeError(
                "Source auto-resume state says running and live source training "
                f"processes still exist:\n{preview}"
            )
        print(
            "[STALE_SOURCE_STATE_WARNING] auto_resume_state.json says running, "
            "but no live trainer/wrapper process references the source output; "
            "continuing from the explicit completed checkpoint without modifying "
            "the source state file",
            flush=True,
        )
    source_command = [str(value) for value in state.get("cmd", [])]
    if not source_command:
        raise RuntimeError("Source auto-resume state has no child command")
    base_command = _strip_configs(source_command)
    for name in OBSOLETE_V5_ARGS:
        base_command = _drop_scalar(base_command, name)
    base_command = _set_nproc(base_command, args.world_size)
    for config in CONFIG_CHAIN:
        base_command.extend(["--config", str(config)])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    smoke_outdir = OUTPUT_ROOT / (
        "static_trunk_v6_anchorfree_rdkitmin_"
        f"{args.world_size}gpu{''.join(devices)}_from_E6S82209_"
        f"smoke{args.smoke_steps}_{stamp}"
    )
    formal_outdir = OUTPUT_ROOT / (
        "static_trunk_v6_anchorfree_rdkitmin_"
        f"{args.world_size}gpu{''.join(devices)}_from_smoke{args.smoke_steps}_"
        f"full{args.formal_epochs}epoch_{stamp}"
    )
    controller_dir = OUTPUT_ROOT / (
        "static_trunk_v6_anchorfree_smoke_to_full_controller_" + stamp
    )
    for path in (smoke_outdir, formal_outdir, controller_dir):
        if path.exists():
            raise FileExistsError(f"Refusing to reuse output path: {path}")

    if not args.skip_contracts:
        print("========== V6 CONTRACT PREFLIGHT ==========", flush=True)
        _run_contracts(python)
        print("[ALL_CONTRACTS_PASS]", flush=True)

    controller_dir.mkdir(parents=True)

    smoke_blacklist, smoke_excluded_n = _copy_blacklist(
        source_blacklist,
        smoke_outdir,
    )
    smoke_command = _build_child_command(
        base_command=base_command,
        resume=source_checkpoint,
        outdir=smoke_outdir,
        blacklist=smoke_blacklist,
        epochs=1,
        steps_per_epoch=args.smoke_steps,
        architecture_migration=True,
        save_every_steps=max(1, min(50, args.smoke_steps)),
        args=args,
    )
    _preflight_child(
        smoke_command,
        expected_epochs=1,
        expected_steps=args.smoke_steps,
        args=args,
    )

    manifest = {
        "schema": "mfd_static_v6_smoke_then_formal_v1",
        "created_at": datetime.now().isoformat(),
        "source_checkpoint": str(source_checkpoint),
        "source_architecture": source_architecture,
        "source_global_step": checkpoint.get("global_step"),
        "source_optimizer_step": checkpoint.get("optimizer_step"),
        "source_static_tensor_n": static_tensor_n,
        "resume_mode": "V5_to_V6_weights_only",
        "optimizer_scaler_counters": "reset_for_smoke_and_formal",
        "cuda_visible_devices": args.cuda_visible_devices,
        "world_size": args.world_size,
        "batch_size_per_rank": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_global_batch": (
            args.world_size * args.batch_size * args.grad_accum_steps
        ),
        "smoke": {
            "outdir": str(smoke_outdir),
            "optimizer_steps": args.smoke_steps,
            "formal_epoch": False,
        },
        "formal": {
            "outdir": str(formal_outdir),
            "epochs": args.formal_epochs,
            "steps_per_epoch": 0,
            "complete_dataset_passes": args.formal_epochs,
        },
        "loss": {
            "distance": 0.50,
            "pairformer_effective": 0.125,
            "sparse_effective": 0.125,
            "pocket_retrieval": 0.02,
            "pocket_local_rank": 0.02,
            "pocket_calibration": 0.01,
            "pocket_warmup_updates": 500,
        },
    }
    (controller_dir / "launch_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("========== LAUNCH SUMMARY ==========", flush=True)
    print(f"[SOURCE] {source_checkpoint}", flush=True)
    print(f"[SMOKE_OUTDIR] {smoke_outdir}", flush=True)
    print(f"[FORMAL_OUTDIR] {formal_outdir}", flush=True)
    print(f"[CONTROLLER_DIR] {controller_dir}", flush=True)
    print(
        f"[GPU] {args.cuda_visible_devices} effective_batch="
        f"{args.world_size * args.batch_size * args.grad_accum_steps}",
        flush=True,
    )
    print(
        f"[PLAN] smoke={args.smoke_steps} updates -> gate -> "
        f"formal={args.formal_epochs} complete epochs",
        flush=True,
    )
    if args.dry_run:
        print("[DRY_RUN_PASS] no training process started", flush=True)
        return 0

    smoke_wrapper = _wrapper_command(
        python=python,
        outdir=smoke_outdir,
        blacklist=smoke_blacklist,
        initial_excluded_n=smoke_excluded_n,
        fixed_end_epoch=1,
        child_command=smoke_command,
        args=args,
    )
    _run_stream(smoke_wrapper, label=f"V6 SMOKE {args.smoke_steps}")
    smoke_checkpoint = _smoke_gate(
        smoke_outdir,
        expected_steps=args.smoke_steps,
    )
    print(f"[SMOKE_GATE_PASS] {smoke_checkpoint}", flush=True)

    formal_blacklist, formal_excluded_n = _copy_blacklist(
        smoke_blacklist,
        formal_outdir,
    )
    formal_command = _build_child_command(
        base_command=base_command,
        resume=smoke_checkpoint,
        outdir=formal_outdir,
        blacklist=formal_blacklist,
        epochs=args.formal_epochs,
        steps_per_epoch=0,
        architecture_migration=False,
        save_every_steps=250,
        args=args,
    )
    _preflight_child(
        formal_command,
        expected_epochs=args.formal_epochs,
        expected_steps=0,
        args=args,
    )
    formal_wrapper = _wrapper_command(
        python=python,
        outdir=formal_outdir,
        blacklist=formal_blacklist,
        initial_excluded_n=formal_excluded_n,
        fixed_end_epoch=args.formal_epochs,
        child_command=formal_command,
        args=args,
    )
    print(
        f"[FORMAL_START] epochs={args.formal_epochs} steps_per_epoch=0 "
        f"outdir={formal_outdir}",
        flush=True,
    )
    _run_stream(
        formal_wrapper,
        label=f"V6 FORMAL {args.formal_epochs} COMPLETE EPOCHS",
    )
    print("[ALL_TRAINING_COMPLETE]", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
