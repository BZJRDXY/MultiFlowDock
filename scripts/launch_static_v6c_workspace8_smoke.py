#!/usr/bin/env python3
from __future__ import annotations

"""Launch the bounded four-GPU V6B-E17 -> V6C Workspace8 A1 smoke.

The source run command remains the authority for PT-V1 cache roots, RDKit seed
provenance, Static losses, and dataloader settings.  This launcher appends the
V6C overlay last and changes only the architecture-migration, bounded-smoke,
GPU/effective-batch, output, checkpoint, and restart contracts.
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
V6C_CONFIG = PROJECT / "configs/train_coflowdock_static_trunk_v6c_workspace8.yaml"
SOURCE_ARCHITECTURE = (
    "global_distogram_v6_anchorfree_residue_"
    "recovery_pairformer6_endpoint_contract_v6"
)
TARGET_ARCHITECTURE = (
    "global_distogram_v6c_anchorfree_workspace8_"
    "pairformer6_endpoint_contract_v6c"
)
OBJECTIVE_ID = "v6c_workspace8_admission_v1_global_ddp"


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
    parser.add_argument("--smoke-optimizer-steps", type=int, default=500)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _drop_scalar(command: list[str], name: str) -> list[str]:
    result: list[str] = []
    index = 0
    while index < len(command):
        token = command[index]
        if token == name:
            if index + 1 >= len(command):
                raise RuntimeError(f"Source command ends with bare {name}")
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
    command = list(command)
    found = False
    for index, token in enumerate(command):
        if token.startswith("--nproc_per_node="):
            command[index] = f"--nproc_per_node={world_size}"
            found = True
        elif token == "--nproc_per_node" and index + 1 < len(command):
            command[index + 1] = str(world_size)
            found = True
    if not found:
        raise RuntimeError("SOURCE_COMMAND_MISSING_NPROC_PER_NODE")
    return command


def _load_train_entry() -> Any:
    spec = importlib.util.spec_from_file_location("mfd_v6c_smoke_entry", TRAIN_ENTRY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {TRAIN_ENTRY}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _strip_v6c_cli_conflicts(command: list[str]) -> tuple[list[str], list[str]]:
    """Let the V6C overlay own every key it declares.

    Training config values are expanded before explicit CLI arguments, so an
    inherited V6B CLI scalar would otherwise override even the last config.
    """
    module = _load_train_entry()
    config_map, _warnings = module._load_config_mapping(str(V6C_CONFIG))
    keys = sorted(str(key) for key in config_map)
    cleaned = list(command)
    for key in keys:
        cleaned = _drop_scalar(cleaned, "--" + key)
    return cleaned, keys


def _checkpoint_architecture(checkpoint: dict[str, Any]) -> str:
    cfg = checkpoint.get("cfg", {})
    cfg = cfg if isinstance(cfg, dict) else {}
    return str(
        checkpoint.get(
            "static_architecture_id",
            cfg.get("static_architecture_id", ""),
        )
    )


def _assert_source_not_running(source_outdir: Path) -> None:
    proc = Path("/proc")
    if not proc.is_dir():
        return
    needle = str(source_outdir).encode()
    matches: list[int] = []
    for entry in proc.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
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


def _preflight(command: list[str], args: argparse.Namespace) -> dict[str, Any]:
    module = _load_train_entry()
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
        parser,
        command[script_index + 1 :],
    )
    parsed = parser.parse_args(effective)
    expected = {
        "static_architecture_id": TARGET_ARCHITECTURE,
        "static_training_objective_id": OBJECTIVE_ID,
        "static_trunk_only": 1,
        "static_workspace8_enabled": 1,
        "static_workspace8_stage": "A1",
        "w_static_workspace8": 0.01,
        "static_arch_migration": 1,
        "resume_shape_safe": 1,
        "resume_load_optimizer": 1,
        "resume_require_optimizer_state": 1,
        "static_arch_migration_reset_epoch_counter": 1,
        "static_arch_migration_reset_all_counters": 1,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "steps_per_epoch": args.smoke_optimizer_steps * args.grad_accum_steps,
        "epochs_add": 1,
        "save_every_optimizer_steps": 0,
        "static_pf_selector_rank_ramp_updates": 0,
        "static_pf_selector_rank_start_update": 0,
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
            "V6C_SMOKE_CONTRACT_MISMATCH:"
            + json.dumps(mismatch, ensure_ascii=False, sort_keys=True)
        )
    resolved_configs = [str(path) for path in config_paths]
    if not resolved_configs or resolved_configs[-1] != str(V6C_CONFIG):
        raise RuntimeError(
            "V6C_CONFIG_NOT_LAST:"
            + json.dumps(resolved_configs, ensure_ascii=False)
        )
    if str(parsed.static_ligand_seed_source) != "rdkit_min_energy_sidecar":
        raise RuntimeError("V6C_SOURCE_SEED_CONTRACT_MISMATCH")
    cache_roots = list(getattr(parsed, "cache_roots", []) or [])
    if not cache_roots:
        raise RuntimeError("V6C_SOURCE_CACHE_ROOTS_MISSING")
    return {
        "config_paths": resolved_configs,
        "config_warnings": list(warnings),
        "cache_roots": cache_roots,
        "seed_source": str(parsed.static_ligand_seed_source),
        "learning_rate": float(parsed.lr),
        "amp": bool(parsed.amp),
        "amp_dtype": str(parsed.amp_dtype),
        "grad_clip": float(parsed.grad_clip),
    }


def main() -> int:
    args = _parse_args()
    if args.world_size != 4 or args.cuda_visible_devices != "0,1,2,3":
        raise ValueError("V6C_A1_SMOKE_REQUIRES_GPU_0_1_2_3")
    if args.batch_size != 1 or args.grad_accum_steps != 1:
        raise ValueError("V6C_A1_SMOKE_REQUIRES_BATCH1_ACCUM1")
    if args.smoke_optimizer_steps != 500:
        raise ValueError("V6C_A1_SMOKE_REQUIRES_EXACTLY_500_OPTIMIZER_STEPS")

    checkpoint_path = Path(args.source_checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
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
    source_architecture = _checkpoint_architecture(checkpoint)
    if source_architecture != SOURCE_ARCHITECTURE:
        raise RuntimeError(
            "V6C_SMOKE_SOURCE_ARCHITECTURE_MISMATCH:"
            f"expected={SOURCE_ARCHITECTURE}:actual={source_architecture}"
        )
    if not isinstance(checkpoint.get("opt"), dict):
        raise RuntimeError("SOURCE_CHECKPOINT_MISSING_OPTIMIZER_AUDIT_PAYLOAD")

    state = json.loads(source_state.read_text(encoding="utf-8"))
    base_command = state.get("cmd")
    if not isinstance(base_command, list) or not base_command:
        raise RuntimeError("SOURCE_STATE_CMD_IS_NOT_A_NONEMPTY_LIST")
    base_command = _set_nproc([str(token) for token in base_command], args.world_size)
    base_command, stripped_v6c_cli_keys = _strip_v6c_cli_conflicts(base_command)
    base_command.extend(["--config", str(V6C_CONFIG)])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = (
        Path(args.outdir).expanduser().resolve()
        if args.outdir
        else Path("/home/dataset-local/data_local/wuzheyu/outputs")
        / f"static_trunk_v6c_workspace8_A1_smoke500_4gpu0123_from_E17S192441_{stamp}"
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
        # Config files are expanded as a prefix and explicit CLI values win.
        # The inherited V6B command already carries these four scalars, so the
        # migration launcher must replace them explicitly rather than relying
        # on the V6C overlay alone.
        "--static_architecture_id": TARGET_ARCHITECTURE,
        "--static_training_objective_id": OBJECTIVE_ID,
        "--resume_shape_safe": 1,
        "--resume_exact_within_epoch": 0,
        "--resume_epoch_override": -1,
        "--resume_completed_steps_in_epoch_override": -1,
        "--resume_load_optimizer": 1,
        "--resume_load_scaler": 1,
        "--resume_require_optimizer_state": 1,
        "--resume_require_scaler_state": 0,
        "--resume_reset_optimizer_if_partial": 1,
        "--resume_reset_epoch_counter": 0,
        "--resume_keep_step_counters": 1,
        "--resume_override_optimizer_lrs_from_config": 0,
        "--static_arch_migration": 1,
        "--static_arch_migration_reset_epoch_counter": 1,
        "--static_arch_migration_reset_all_counters": 1,
        "--static_workspace8_stage": "A1",
        "--batch_size": 1,
        "--grad_accum_steps": 1,
        "--steps_per_epoch": args.smoke_optimizer_steps,
        "--epochs_add": 1,
        "--sample_exclude_ids_file": blacklist,
        "--sample_refresh_on_resume": 1,
        "--graceful_stop_file": outdir / "graceful_stop.request",
        "--graceful_stop_check_every_optimizer_steps": 1,
        "--save_every_epoch": 1,
        "--save_every_steps": 0,
        "--save_every_optimizer_steps": 0,
        "--save_latest_every_steps": 1,
        "--save_optimizer_in_step_ckpt": 1,
        "--save_scaler_in_step_ckpt": 1,
        "--save_rng_state_in_ckpt": 1,
    }
    child_command = list(base_command)
    for name, value in overrides.items():
        child_command = _replace_scalar(child_command, name, value)
    effective = _preflight(child_command, args)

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
        "--fixed-end-epoch", "1",
        "--sample-refresh-on-resume", "1",
        "--graceful-stop-on-signal", "1",
        "--",
        *child_command,
    ]
    launch = {
        "schema": "mfd_static_v6c_workspace8_a1_smoke_v1",
        "mode": "bounded_smoke",
        "source_checkpoint": str(checkpoint_path),
        "source_architecture": source_architecture,
        "target_architecture": TARGET_ARCHITECTURE,
        "migration": "shape_safe_weights_only_fresh_optimizer_scaler_counters",
        "cuda_visible_devices": args.cuda_visible_devices,
        "world_size": args.world_size,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_global_batch": 4,
        "smoke_optimizer_steps": args.smoke_optimizer_steps,
        "workspace8_initial_stage": "A1",
        "outdir": str(outdir),
        "inherited_blacklist_count": excluded_n,
        "stripped_inherited_v6c_cli_keys": stripped_v6c_cli_keys,
        "effective_contract": effective,
        "command": wrapper_command,
    }
    print(json.dumps(launch, ensure_ascii=False, indent=2), flush=True)
    print("[V6C_A1_SMOKE_PREFLIGHT_PASS]", flush=True)
    if args.dry_run:
        print("[DRY_RUN_NO_OUTPUT_DIRECTORY_CREATED]", flush=True)
        return 0

    outdir.mkdir(parents=True)
    blacklist.write_text(blacklist_text, encoding="utf-8")
    (outdir / "v6c_a1_smoke_launch.json").write_text(
        json.dumps(launch, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    env["PYTHONPATH"] = f"{PROJECT}:{env.get('PYTHONPATH', '')}"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    return subprocess.call(wrapper_command, cwd=PROJECT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
