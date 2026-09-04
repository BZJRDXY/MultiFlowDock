#!/usr/bin/env python3
from __future__ import annotations

"""Launch formal V6C Phase-I Static-front consolidation training.

The source run remains authoritative for cache roots, RDKit seed provenance,
data selection, learning rate and all established Static hyperparameters.  This
launcher appends one final overlay that changes only the Phase-I objective:
Global/Route/Broad + Pairformer geometry + Workspace8.  Sparse Cross and
Dynamic are not executed or trained.
"""

import argparse
import importlib.util
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import torch


PROJECT = Path(__file__).resolve().parents[1]
TRAIN_ENTRY = PROJECT / "scripts/train_se3torsion_fm.py"
WRAPPER = PROJECT / "scripts/train_auto_oom_resume.py"
FRONT_CONFIG = (
    PROJECT / "configs/train_coflowdock_static_trunk_v6c_front_consolidation.yaml"
)
TARGET_ARCHITECTURE = (
    "global_distogram_v6c_anchorfree_workspace8_"
    "pairformer6_endpoint_contract_v6c"
)
TARGET_OBJECTIVE = "v6c_front_global_route_pf_workspace8_v1_global_ddp"
ALLOWED_SOURCE_OBJECTIVES = {
    "v6c_workspace8_admission_v1_global_ddp",
    TARGET_OBJECTIVE,
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--source-state", default="")
    parser.add_argument("--source-blacklist", default="")
    parser.add_argument("--outdir", default="")
    parser.add_argument("--cuda-visible-devices", default="0,1,2,3")
    parser.add_argument("--world-size", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--formal-epochs", type=int, default=10)
    parser.add_argument(
        "--component-checkpoint-root",
        default="/home/dataset-local/data_local/wuzheyu/outputs/ckpt",
    )
    parser.add_argument(
        "--save-component-checkpoints",
        type=int,
        choices=(0, 1),
        default=1,
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _drop_scalar(command: list[str], name: str) -> list[str]:
    result: list[str] = []
    index = 0
    while index < len(command):
        token = command[index]
        if token == name:
            index += 2
            continue
        if token.startswith(name + "="):
            index += 1
            continue
        result.append(token)
        index += 1
    return result


def _replace_scalar(command: list[str], name: str, value: Any) -> list[str]:
    return [*_drop_scalar(command, name), name, str(value)]


def _set_nproc(command: list[str], world_size: int) -> list[str]:
    result = list(command)
    for index, token in enumerate(result):
        if token.startswith("--nproc_per_node="):
            result[index] = f"--nproc_per_node={world_size}"
            return result
        if token == "--nproc_per_node" and index + 1 < len(result):
            result[index + 1] = str(world_size)
            return result
    raise RuntimeError("SOURCE_COMMAND_MISSING_NPROC_PER_NODE")


def _get_nproc(command: list[str]) -> int:
    for index, token in enumerate(command):
        if token.startswith("--nproc_per_node="):
            return int(token.split("=", 1)[1])
        if token == "--nproc_per_node" and index + 1 < len(command):
            return int(command[index + 1])
    raise RuntimeError("SOURCE_COMMAND_MISSING_NPROC_PER_NODE")


def _checkpoint_resume_position(checkpoint: dict[str, Any]) -> tuple[int, int]:
    epoch = int(checkpoint.get("resume_epoch_exact", checkpoint.get("epoch", -1)))
    completed = int(
        checkpoint.get(
            "resume_completed_steps_in_epoch_exact",
            checkpoint.get("completed_steps_in_epoch", -1),
        )
    )
    if epoch < 0 or completed < 0:
        raise RuntimeError(
            "SOURCE_CHECKPOINT_MISSING_EXACT_RESUME_POSITION:"
            f"epoch={epoch}:completed={completed}"
        )
    steps_per_epoch = int(checkpoint.get("steps_per_epoch_at_save", 0) or 0)
    if steps_per_epoch > 0:
        if completed > steps_per_epoch:
            raise RuntimeError(
                "SOURCE_CHECKPOINT_INVALID_RESUME_POSITION:"
                f"completed={completed}:steps_per_epoch={steps_per_epoch}"
            )
        if completed == steps_per_epoch:
            epoch += 1
            completed = 0
    return epoch, completed


def _validate_target_resources(args: argparse.Namespace) -> int:
    devices = tuple(
        item.strip() for item in str(args.cuda_visible_devices).split(",") if item.strip()
    )
    if len(devices) != int(args.world_size) or len(set(devices)) != len(devices):
        raise ValueError(
            "V6C_FRONT_LONG_DEVICE_WORLD_SIZE_MISMATCH:"
            f"devices={devices}:world_size={args.world_size}"
        )
    if int(args.world_size) not in {2, 4}:
        raise ValueError("V6C_FRONT_LONG_REQUIRES_WORLD_SIZE_2_OR_4")
    if int(args.batch_size) != 1:
        raise ValueError("V6C_FRONT_LONG_REQUIRES_BATCH_SIZE_1")
    effective_global_batch = (
        int(args.world_size) * int(args.batch_size) * int(args.grad_accum_steps)
    )
    if effective_global_batch != 4:
        raise ValueError(
            "V6C_FRONT_LONG_REQUIRES_EFFECTIVE_GLOBAL_BATCH_4:"
            f"actual={effective_global_batch}"
        )
    return effective_global_batch


def _load_train_entry() -> Any:
    spec = importlib.util.spec_from_file_location("mfd_v6c_front_entry", TRAIN_ENTRY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {TRAIN_ENTRY}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _strip_front_cli_conflicts(
    command: list[str], module: Any
) -> tuple[list[str], list[str]]:
    config_map, _warnings = module._load_config_mapping(str(FRONT_CONFIG))
    keys = sorted(str(key) for key in config_map)
    cleaned = list(command)
    for key in keys:
        cleaned = _drop_scalar(cleaned, "--" + key)
    return cleaned, keys


def _checkpoint_cfg(checkpoint: dict[str, Any]) -> dict[str, Any]:
    cfg = checkpoint.get("cfg", {})
    return cfg if isinstance(cfg, dict) else {}


def _checkpoint_value(checkpoint: dict[str, Any], key: str) -> str:
    cfg = _checkpoint_cfg(checkpoint)
    return str(checkpoint.get(key, cfg.get(key, "")) or "").strip()


def _resolve_source_checkpoint(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(path)
    candidates: list[Path] = []
    for pattern in (
        "trunk__trunk-only__ckpt_latest.pt",
        "trunk__trunk-only__ckpt_safe_latest.pt",
        "trunk__trunk-only__ckpt_interrupt*.pt",
        "trunk__trunk-only__ckpt_step*.pt",
        "trunk__trunk-only__ckpt_epoch*.pt",
        "ckpt_latest.pt",
        "ckpt_safe_latest.pt",
        "ckpt_interrupt*.pt",
        "ckpt_step*.pt",
        "ckpt_epoch*.pt",
    ):
        candidates.extend(candidate for candidate in path.glob(pattern) if candidate.is_file())
    candidates = [candidate for candidate in candidates if candidate.stat().st_size >= 1_000_000]
    if not candidates:
        raise RuntimeError(f"SOURCE_RUN_HAS_NO_REGULAR_CHECKPOINT:{path}")
    checkpoint = max(candidates, key=lambda candidate: (candidate.stat().st_mtime, candidate.name))
    print(f"[SOURCE_CHECKPOINT_RESOLVED] {checkpoint}", flush=True)
    return checkpoint


def _assert_source_not_running(source_outdir: Path) -> None:
    proc = Path("/proc")
    if not proc.is_dir():
        return
    needle = str(source_outdir).encode()
    matches: list[int] = []
    for entry in proc.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if needle in command and (
            b"train_se3torsion_fm.py" in command
            or b"train_auto_oom_resume.py" in command
        ):
            matches.append(int(entry.name))
    if matches:
        raise RuntimeError(f"SOURCE_RUN_STILL_RUNNING:pids={matches}")


def _run_contract_preflight(cuda_visible_device: str) -> None:
    """Run the executable admission gate before creating a formal run root."""

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_device)
    env["PYTHONPATH"] = f"{PROJECT}:{env.get('PYTHONPATH', '')}"
    commands = (
        [sys.executable, "-m", "compileall", "-q", "multiflowdock", "scripts", "tools"],
        [sys.executable, "scripts/check_static_anchorfree_training_contract.py"],
        [sys.executable, "scripts/check_static_ddp_contract.py"],
        [sys.executable, "scripts/check_static_v6c_workspace8_contract.py", "--device", "cuda"],
        [sys.executable, "scripts/check_static_v6c_front_consolidation_contract.py"],
    )
    print("========== V6C FRONT FORMAL PREFLIGHT ==========", flush=True)
    for command in commands:
        print("[PREFLIGHT_COMMAND] " + " ".join(command), flush=True)
        subprocess.run(command, cwd=PROJECT, env=env, check=True)
    print("[V6C_FRONT_FORMAL_CONTRACTS_PASS]", flush=True)


def _parse_effective(command: list[str], module: Any) -> tuple[Any, list[str], list[str]]:
    try:
        script_index = next(
            index
            for index, token in enumerate(command)
            if Path(token).name == TRAIN_ENTRY.name
        )
    except StopIteration as exc:
        raise RuntimeError("SOURCE_COMMAND_MISSING_TRAIN_ENTRY") from exc
    parser = module.build_argparser()
    effective, config_paths, warnings = module._expand_config_argv(
        parser, command[script_index + 1 :]
    )
    return parser.parse_args(effective), [str(path) for path in config_paths], list(warnings)


def _preflight(
    command: list[str], args: argparse.Namespace, module: Any,
    *, resume_epoch_override: int, resume_completed_override: int,
) -> dict[str, Any]:
    parsed, config_paths, warnings = _parse_effective(command, module)
    expected = {
        "static_architecture_id": TARGET_ARCHITECTURE,
        "static_training_objective_id": TARGET_OBJECTIVE,
        "static_trunk_only": 1,
        "static_workspace8_enabled": 1,
        "static_workspace8_stage": "FRONT",
        "static_workspace8_auto_transition": 0,
        "static_arch_migration": 0,
        "resume_shape_safe": 1,
        "resume_load_optimizer": 1,
        "resume_require_optimizer_state": 1,
        "resume_reset_epoch_counter": 0,
        "resume_keep_step_counters": 1,
        "resume_epoch_override": resume_epoch_override,
        "resume_completed_steps_in_epoch_override": resume_completed_override,
        "w_static_distance": 0.5,
        "static_distance_pairformer_refine_weight": 0.25,
        "static_distance_sparse_refine_weight": 0.0,
        "w_static_pocket_retrieval": 0.02,
        "w_static_pocket_local_rank": 0.0,
        "w_static_pocket_calibration": 0.0,
        "w_static_pf_selector_rank": 0.0,
        "w_static_workspace8": 0.01,
        "lr_mult_static_trunk_reused_sparse": 0.0,
        "ddp_find_unused_parameters": 1,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "steps_per_epoch": 0,
        "epochs": args.formal_epochs,
        "epochs_add": 0,
        "save_every_optimizer_steps": 2000,
        "amp": True,
        "amp_dtype": "bf16",
    }
    mismatch = {
        key: {"expected": value, "actual": getattr(parsed, key)}
        for key, value in expected.items()
        if getattr(parsed, key) != value
    }
    if mismatch:
        raise RuntimeError(
            "V6C_FRONT_LONG_CONTRACT_MISMATCH:"
            + json.dumps(mismatch, ensure_ascii=False, sort_keys=True)
        )
    if not config_paths or config_paths[-1] != str(FRONT_CONFIG):
        raise RuntimeError(
            "V6C_FRONT_CONFIG_NOT_LAST:"
            + json.dumps(config_paths, ensure_ascii=False)
        )
    if str(parsed.static_ligand_seed_source) != "rdkit_min_energy_sidecar":
        raise RuntimeError("V6C_FRONT_SOURCE_SEED_CONTRACT_MISMATCH")
    cache_roots = list(getattr(parsed, "cache_roots", []) or [])
    if not cache_roots:
        raise RuntimeError("V6C_FRONT_SOURCE_CACHE_ROOTS_MISSING")
    return {
        "config_paths": config_paths,
        "config_warnings": warnings,
        "cache_roots": cache_roots,
        "seed_source": str(parsed.static_ligand_seed_source),
        "learning_rate": float(parsed.lr),
        "amp": bool(parsed.amp),
        "amp_dtype": str(parsed.amp_dtype),
        "grad_clip": float(parsed.grad_clip),
        "effective_global_batch": args.world_size * args.batch_size * args.grad_accum_steps,
    }


def main() -> int:
    args = _parse_args()
    target_effective_global_batch = _validate_target_resources(args)
    if args.formal_epochs <= 0:
        raise ValueError("FORMAL_EPOCHS_MUST_BE_POSITIVE")

    preflight_cuda_device = str(args.cuda_visible_devices).split(",", 1)[0].strip()
    _run_contract_preflight(preflight_cuda_device)

    checkpoint_path = _resolve_source_checkpoint(args.source_checkpoint)
    source_outdir = checkpoint_path.parent
    source_state = (
        Path(args.source_state).expanduser().resolve()
        if args.source_state
        else source_outdir / "auto_resume_state.json"
    )
    source_blacklist = (
        Path(args.source_blacklist).expanduser().resolve()
        if args.source_blacklist
        else source_outdir / "auto_oom_blacklist.txt"
    )
    if not source_state.is_file():
        raise FileNotFoundError(source_state)
    _assert_source_not_running(source_outdir)

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    workspace_keys = [
        key for key in checkpoint.get("model", {})
        if str(key).startswith("static_trunk.workspace8_pair_head.")
        or str(key).startswith("module.static_trunk.workspace8_pair_head.")
    ]
    if not workspace_keys:
        raise RuntimeError("V6C_FRONT_SOURCE_MISSING_WORKSPACE8_HEAD")

    state = json.loads(source_state.read_text(encoding="utf-8"))
    base_command = state.get("cmd")
    if not isinstance(base_command, list) or not base_command:
        raise RuntimeError("SOURCE_STATE_CMD_IS_NOT_A_NONEMPTY_LIST")
    base_command = [str(token) for token in base_command]
    source_world_size = _get_nproc(base_command)
    module = _load_train_entry()
    source_parsed, _source_configs, _source_warnings = _parse_effective(
        base_command, module
    )
    source_effective_global_batch = (
        int(source_world_size)
        * int(source_parsed.batch_size)
        * int(source_parsed.grad_accum_steps)
    )
    if source_effective_global_batch != target_effective_global_batch:
        raise RuntimeError(
            "V6C_FRONT_EFFECTIVE_GLOBAL_BATCH_MISMATCH:"
            f"source={source_effective_global_batch}:"
            f"target={target_effective_global_batch}"
        )
    source_architecture = _checkpoint_value(checkpoint, "static_architecture_id")
    if not source_architecture:
        source_architecture = str(source_parsed.static_architecture_id)
    if source_architecture != TARGET_ARCHITECTURE:
        raise RuntimeError(
            "V6C_FRONT_SOURCE_ARCHITECTURE_MISMATCH:"
            f"expected={TARGET_ARCHITECTURE}:actual={source_architecture}"
        )
    source_objective = _checkpoint_value(checkpoint, "static_training_objective_id")
    if not source_objective:
        source_objective = str(source_parsed.static_training_objective_id)
    if source_objective not in ALLOWED_SOURCE_OBJECTIVES:
        raise RuntimeError(
            "V6C_FRONT_SOURCE_OBJECTIVE_MISMATCH:"
            f"allowed={sorted(ALLOWED_SOURCE_OBJECTIVES)}:actual={source_objective}"
        )

    objective_migration = source_objective != TARGET_OBJECTIVE
    world_size_transition = source_world_size != int(args.world_size)
    if objective_migration and world_size_transition:
        raise RuntimeError(
            "V6C_FRONT_OBJECTIVE_AND_WORLD_SIZE_MIGRATION_MUST_NOT_BE_COMBINED"
        )
    source_resume_epoch, source_completed_steps = _checkpoint_resume_position(checkpoint)
    resume_epoch_override = source_resume_epoch if world_size_transition else -1
    resume_completed_override = 0 if world_size_transition else -1

    base_command = _set_nproc(base_command, args.world_size)
    base_command, stripped_keys = _strip_front_cli_conflicts(base_command, module)
    base_command.extend(["--config", str(FRONT_CONFIG)])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = (
        Path(args.outdir).expanduser().resolve()
        if args.outdir
        else Path("/home/dataset-local/data_local/wuzheyu/outputs")
        / f"static_trunk_v6c_front_phase1_4gpu0123_full{args.formal_epochs}epoch_{stamp}"
    )
    if outdir.exists():
        raise FileExistsError(f"OUTDIR_ALREADY_EXISTS:{outdir}")
    blacklist = outdir / "auto_oom_blacklist.txt"
    blacklist_text = (
        source_blacklist.read_text(encoding="utf-8")
        if source_blacklist.is_file()
        else ""
    )
    excluded_n = len(
        {
            line.split("#", 1)[0].strip()
            for line in blacklist_text.splitlines()
            if line.split("#", 1)[0].strip()
        }
    )
    overrides = {
        "--outdir": outdir,
        "--resume": checkpoint_path,
        "--static_architecture_id": TARGET_ARCHITECTURE,
        "--static_training_objective_id": TARGET_OBJECTIVE,
        "--static_arch_migration": 0,
        "--resume_shape_safe": 1,
        "--resume_load_optimizer": 1,
        "--resume_load_scaler": 1,
        "--resume_require_optimizer_state": 1,
        "--resume_require_scaler_state": 0,
        "--resume_reset_optimizer_if_partial": 1,
        "--resume_exact_within_epoch": 0 if objective_migration else 1,
        "--resume_epoch_override": resume_epoch_override,
        "--resume_completed_steps_in_epoch_override": resume_completed_override,
        "--resume_reset_epoch_counter": 0,
        "--resume_keep_step_counters": 1,
        "--static_workspace8_stage": "FRONT",
        "--static_workspace8_auto_transition": 0,
        "--batch_size": args.batch_size,
        "--grad_accum_steps": args.grad_accum_steps,
        "--steps_per_epoch": 0,
        "--epochs": args.formal_epochs,
        "--epochs_add": 0,
        "--sample_exclude_ids_file": blacklist,
        "--sample_refresh_on_resume": 1,
        "--graceful_stop_file": outdir / "graceful_stop.request",
        "--graceful_stop_check_every_optimizer_steps": 1,
        "--save_every_epoch": 1,
        "--save_every_steps": 0,
        "--save_every_optimizer_steps": 2000,
        "--save_latest_every_steps": 1,
        "--save_optimizer_in_step_ckpt": 1,
        "--save_scaler_in_step_ckpt": 1,
        "--save_rng_state_in_ckpt": 1,
        "--save_component_checkpoints": args.save_component_checkpoints,
        "--component_checkpoint_root": Path(args.component_checkpoint_root).expanduser().resolve(),
        "--component_checkpoint_run_name": outdir.name,
    }
    child_command = list(base_command)
    for name, value in overrides.items():
        child_command = _replace_scalar(child_command, name, value)
    effective = _preflight(
        child_command,
        args,
        module,
        resume_epoch_override=resume_epoch_override,
        resume_completed_override=resume_completed_override,
    )

    wrapper_command = [
        sys.executable,
        str(WRAPPER),
        "--outdir", str(outdir),
        "--auto-oom-blacklist", "1",
        "--blacklist-file", str(blacklist),
        "--max-restarts", "20",
        "--max-auto-exclude", str(max(500, excluded_n + 200)),
        "--sleep-after-fail-sec", "30",
        "--resume-latest-on-first", "0",
        "--resume-exact", "1",
        "--resume-optimizer-on-restart", "1",
        "--resume-scaler-on-restart", "1",
        "--fixed-end-epoch", str(args.formal_epochs),
        "--sample-refresh-on-resume", "1",
        "--graceful-stop-on-signal", "1",
        "--",
        *child_command,
    ]
    if objective_migration:
        migration = "same_architecture_all_model_tensors_fresh_optimizer_scaler_counters"
    elif world_size_transition:
        migration = "front_world_size_transition_restart_current_epoch"
    else:
        migration = "exact_front_resume"
    launch = {
        "contract": "static-v6c-front-phase1-formal-long-v1",
        "source_checkpoint": str(checkpoint_path),
        "source_architecture": source_architecture,
        "source_objective": source_objective,
        "target_objective": TARGET_OBJECTIVE,
        "migration": migration,
        "source_world_size": source_world_size,
        "target_world_size": args.world_size,
        "world_size_transition": world_size_transition,
        "source_effective_global_batch": source_effective_global_batch,
        "target_effective_global_batch": target_effective_global_batch,
        "resume_epoch_override": resume_epoch_override,
        "resume_completed_steps_in_epoch_override": resume_completed_override,
        "abandoned_source_partial_epoch_steps": (
            source_completed_steps if world_size_transition else 0
        ),
        "formal_full_dataset_epochs": args.formal_epochs,
        "cuda_visible_devices": args.cuda_visible_devices,
        "world_size": args.world_size,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_global_batch": args.world_size * args.batch_size * args.grad_accum_steps,
        "outdir": str(outdir),
        "inherited_blacklist_count": excluded_n,
        "stripped_inherited_front_cli_keys": stripped_keys,
        "effective_contract": effective,
        "active_objectives": {
            "global_distance": 0.5,
            "pairformer_distance_effective": 0.125,
            "route_retrieval": 0.02,
            "workspace8": 0.01,
        },
        "inactive_objectives": [
            "sparse_distance",
            "legacy_pf_selector_rank",
            "local_pocket_rank",
            "pocket_calibration",
            "sparse_cross",
            "dynamic",
        ],
        "command": wrapper_command,
    }
    print(json.dumps(launch, ensure_ascii=False, indent=2), flush=True)
    print("[V6C_FRONT_LONG_PREFLIGHT_PASS]", flush=True)
    if args.dry_run:
        print("[DRY_RUN_NO_OUTPUT_DIRECTORY_CREATED]", flush=True)
        return 0

    outdir.mkdir(parents=True)
    blacklist.write_text(blacklist_text, encoding="utf-8")
    (outdir / "v6c_front_phase1_launch.json").write_text(
        json.dumps(launch, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    env["PYTHONPATH"] = f"{PROJECT}:{env.get('PYTHONPATH', '')}"
    env["PYTHONUNBUFFERED"] = "1"
    return subprocess.call(wrapper_command, cwd=PROJECT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
