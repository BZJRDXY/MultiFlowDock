#!/usr/bin/env python3
from __future__ import annotations

"""Launch a 2-GPU V6b PF-selector smoke or formal continuation.

The source run command supplies the frozen data/cache and Static architecture
contract. This launcher changes only the training objective, output directory,
GPU/effective-batch contract, and either bounded smoke length or the number of
complete formal DataLoader epochs.  A source checkpoint that still contains
the retired non-Static low-rank tensors uses the narrow audited Static-only
exact retirement path exactly once.  A checkpoint produced by that smoke no
longer contains retired tensors and resumes normally with its restored Static
optimizer state.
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

from multiflowdock.utils.retired_lowrank_contract import (
    find_retired_lowrank_config_keys,
    find_retired_lowrank_weight_keys,
)


PROJECT = Path(__file__).resolve().parents[1]
TRAIN_ENTRY = PROJECT / "scripts/train_se3torsion_fm.py"
WRAPPER = PROJECT / "scripts/train_auto_oom_resume.py"
SELECTOR_CONFIG_V1 = (
    PROJECT / "configs/train_coflowdock_static_trunk_v6b_pf_selector_rank_v1.yaml"
)
SELECTOR_CONFIG_V2_GLOBAL_DDP = (
    PROJECT
    / "configs/train_coflowdock_static_trunk_v6b_pf_selector_rank_v2_globalddp.yaml"
)
OBJECTIVE_SPECS: dict[str, tuple[str, tuple[Path, ...]]] = {
    "v1": (
        "v6b_distance_heavyaux_pf_atom_selector_rank_v1",
        (SELECTOR_CONFIG_V1,),
    ),
    "v2_global_ddp": (
        "v6b_distance_heavyaux_pf_atom_selector_rank_v2_global_ddp",
        (SELECTOR_CONFIG_V1, SELECTOR_CONFIG_V2_GLOBAL_DDP),
    ),
}
EXPECTED_ARCHITECTURE = (
    "global_distogram_v6_anchorfree_residue_"
    "recovery_pairformer6_endpoint_contract_v6"
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-checkpoint", required=True)
    parser.add_argument("--source-state", default="")
    parser.add_argument("--source-blacklist", default="")
    parser.add_argument("--outdir", default="")
    parser.add_argument("--cuda-visible-devices", default="2,3")
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--smoke-optimizer-steps", type=int, default=200)
    parser.add_argument(
        "--objective-version",
        choices=tuple(OBJECTIVE_SPECS),
        default="v1",
        help=(
            "Selector objective contract. v2_global_ddp fixes all Static "
            "coverage-weighted DDP reductions and must use a new smoke root."
        ),
    )
    parser.add_argument(
        "--formal-epochs",
        type=int,
        default=0,
        help=(
            "Run this many complete natural-DataLoader epochs instead of a "
            "bounded smoke. Must be positive when supplied."
        ),
    )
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
    spec = importlib.util.spec_from_file_location("mfd_pf_selector_launch", TRAIN_ENTRY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {TRAIN_ENTRY}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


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


def _preflight_child(
    command: list[str],
    args: argparse.Namespace,
    *,
    formal: bool,
    retired_static_exact: bool,
    objective_id: str,
    selector_configs: tuple[Path, ...],
) -> None:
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
    effective, config_paths, _warnings = module._expand_config_argv(
        parser,
        command[script_index + 1 :],
    )
    parsed = parser.parse_args(effective)
    expected = {
        "static_architecture_id": EXPECTED_ARCHITECTURE,
        "static_training_objective_id": objective_id,
        "static_trunk_only": 1,
        "w_static_pf_selector_rank": 0.01,
        "static_pf_selector_diagnostics": 1,
        "resume_load_optimizer": 1,
        "resume_require_optimizer_state": 1,
        "resume_retired_feature_migration": 0,
        "resume_retired_static_exact": int(retired_static_exact),
        "resume_reset_epoch_counter": 0,
        "resume_keep_step_counters": 1,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "steps_per_epoch": (
            0
            if formal
            else args.smoke_optimizer_steps * args.grad_accum_steps
        ),
        "epochs_add": args.formal_epochs if formal else 1,
        "save_every_optimizer_steps": 2000 if formal else 0,
    }
    mismatch = {
        key: {"expected": value, "actual": getattr(parsed, key)}
        for key, value in expected.items()
        if getattr(parsed, key) != value
    }
    if mismatch:
        raise RuntimeError(
            "PF_SELECTOR_SMOKE_CONTRACT_MISMATCH:"
            + json.dumps(mismatch, ensure_ascii=False, sort_keys=True)
        )
    missing_configs = [
        str(path) for path in selector_configs if str(path) not in list(config_paths)
    ]
    if missing_configs:
        raise RuntimeError(
            "PF_SELECTOR_CONFIG_NOT_LOADED:" + json.dumps(missing_configs)
        )


def main() -> int:
    args = _parse_args()
    if args.formal_epochs < 0:
        raise ValueError("--formal-epochs must be >= 0")
    formal = args.formal_epochs > 0
    if not formal and args.smoke_optimizer_steps <= 0:
        raise ValueError("--smoke-optimizer-steps must be positive for a smoke")
    objective_id, selector_configs = OBJECTIVE_SPECS[args.objective_version]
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
    if _checkpoint_architecture(checkpoint) != EXPECTED_ARCHITECTURE:
        raise RuntimeError(
            "SOURCE_ARCHITECTURE_MISMATCH:"
            f"{_checkpoint_architecture(checkpoint)}"
        )
    if not isinstance(checkpoint.get("opt"), dict):
        raise RuntimeError("SOURCE_CHECKPOINT_MISSING_OPTIMIZER_STATE")
    checkpoint_cfg = checkpoint.get("cfg", {})
    checkpoint_cfg = checkpoint_cfg if isinstance(checkpoint_cfg, dict) else {}
    checkpoint_static_only_value = checkpoint_cfg.get("static_trunk_only", None)
    if checkpoint_static_only_value is not None and not bool(
        checkpoint_static_only_value
    ):
        raise RuntimeError(
            "SOURCE_CHECKPOINT_EXPLICITLY_NOT_STATIC_ONLY"
        )
    retired_static_exact = bool(
        find_retired_lowrank_config_keys(checkpoint_cfg)
        or find_retired_lowrank_weight_keys(checkpoint.get("model"))
    )
    source_epoch = int(checkpoint.get("epoch", -1))
    source_global_step = int(checkpoint.get("global_step", -1))
    source_optimizer_step = int(checkpoint.get("optimizer_step", -1))
    source_static_step = int(
        checkpoint.get("static_arch_update_step", source_optimizer_step)
    )
    if min(source_epoch, source_global_step, source_optimizer_step, source_static_step) < 0:
        raise RuntimeError("SOURCE_CHECKPOINT_MISSING_COUNTERS")

    state = json.loads(source_state.read_text(encoding="utf-8"))
    base_command = state.get("cmd")
    if not isinstance(base_command, list) or not base_command:
        raise RuntimeError("SOURCE_STATE_CMD_IS_NOT_A_NONEMPTY_LIST")
    base_command = [str(token) for token in base_command]
    base_command = _set_nproc(base_command, args.world_size)
    for config_path in selector_configs:
        base_command.extend(["--config", str(config_path)])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    default_outdir_name = (
        f"static_trunk_v6b_pfselector_{args.objective_version}_full{args.formal_epochs}epoch_"
        f"2gpu23_from_E{source_epoch}_{stamp}"
        if formal
        else f"static_trunk_v6b_pfselector_{args.objective_version}_smoke{args.smoke_optimizer_steps}_"
        f"2gpu23_from_E{source_epoch}_{stamp}"
    )
    outdir = (
        Path(args.outdir).expanduser().resolve()
        if args.outdir
        else Path("/home/dataset-local/data_local/wuzheyu/outputs")
        / default_outdir_name
    )
    if outdir.exists():
        raise FileExistsError(f"OUTDIR_ALREADY_EXISTS:{outdir}")
    blacklist = outdir / "auto_oom_blacklist.txt"
    blacklist_source = source_blacklist if source_blacklist.is_file() else None
    blacklist_text = (
        blacklist_source.read_text(encoding="utf-8")
        if blacklist_source is not None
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
        "--resume_shape_safe": 0,
        "--resume_exact_within_epoch": 0,
        "--resume_epoch_override": -1,
        "--resume_completed_steps_in_epoch_override": -1,
        "--resume_load_optimizer": 1,
        "--resume_load_scaler": 1,
        "--resume_require_optimizer_state": 1,
        "--resume_require_scaler_state": 0,
        "--resume_retired_feature_migration": 0,
        "--resume_retired_static_exact": int(retired_static_exact),
        "--resume_reset_optimizer_if_partial": 0,
        "--resume_reset_epoch_counter": 0,
        "--resume_keep_step_counters": 1,
        "--resume_override_optimizer_lrs_from_config": 0,
        "--static_arch_migration": 0,
        "--static_training_objective_id": objective_id,
        "--static_pf_selector_diagnostics": 1,
        "--w_static_pf_selector_rank": 0.01,
        "--static_pf_selector_rank_positive_cutoff": 6.0,
        "--static_pf_selector_rank_far_cutoff": 10.0,
        "--static_pf_selector_rank_hard_positive_k": 4,
        "--static_pf_selector_rank_hard_negative_k": 8,
        "--static_pf_selector_rank_ramp_updates": 1000,
        "--static_pf_selector_rank_start_update": -1,
        "--w_static_distance": 0.50,
        "--static_distance_pairformer_refine_weight": 0.25,
        "--static_distance_sparse_refine_weight": 0.25,
        "--w_static_pocket_retrieval": 0.02,
        "--w_static_pocket_local_rank": 0.04,
        "--w_static_pocket_calibration": 0.02,
        "--lr": 1.666666667e-6,
        "--grad_clip": 1.0,
        "--use_ema": 0,
        "--static_trunk_max_refined_edges": 768,
        "--static_global_route_residue_quota": 0.30,
        "--batch_size": args.batch_size,
        "--grad_accum_steps": args.grad_accum_steps,
        "--steps_per_epoch": (
            0
            if formal
            else args.smoke_optimizer_steps * args.grad_accum_steps
        ),
        "--epochs_add": args.formal_epochs if formal else 1,
        "--sample_exclude_ids_file": blacklist,
        "--sample_refresh_on_resume": 1,
        "--graceful_stop_file": outdir / "graceful_stop.request",
        "--graceful_stop_check_every_optimizer_steps": 1,
        "--save_every_epoch": 1,
        "--save_every_steps": 0,
        "--save_every_optimizer_steps": 2000 if formal else 0,
        "--save_latest_every_steps": 1,
        "--save_optimizer_in_step_ckpt": 1,
        "--save_scaler_in_step_ckpt": 1,
        "--save_rng_state_in_ckpt": 1,
    }
    child_command = list(base_command)
    for name, value in overrides.items():
        child_command = _replace_scalar(child_command, name, value)
    _preflight_child(
        child_command,
        args,
        formal=formal,
        retired_static_exact=retired_static_exact,
        objective_id=objective_id,
        selector_configs=selector_configs,
    )

    fixed_end_epoch = source_epoch + 1 + (
        args.formal_epochs if formal else 1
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
        "--fixed-end-epoch", str(fixed_end_epoch),
        "--sample-refresh-on-resume", "1",
        "--graceful-stop-on-signal", "1",
        "--",
        *child_command,
    ]
    launch = {
        "schema": "mfd_static_v6b_pf_selector_launch_v2",
        "objective_version": args.objective_version,
        "static_training_objective_id": objective_id,
        "selector_configs": [str(path) for path in selector_configs],
        "mode": "formal_full_epoch" if formal else "bounded_smoke",
        "source_checkpoint": str(checkpoint_path),
        "source_epoch": source_epoch,
        "source_global_step": source_global_step,
        "source_optimizer_step": source_optimizer_step,
        "source_static_arch_update_step": source_static_step,
        "source_checkpoint_static_only_evidence": (
            "checkpoint_cfg"
            if checkpoint_static_only_value is not None
            else "legacy_checkpoint_missing_cfg_key_requires_exact_static_optimizer_audit"
        ),
        "source_checkpoint_retired_static_exact": retired_static_exact,
        "cuda_visible_devices": args.cuda_visible_devices,
        "world_size": args.world_size,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_global_batch": args.world_size * args.batch_size * args.grad_accum_steps,
        "smoke_optimizer_steps": 0 if formal else args.smoke_optimizer_steps,
        "smoke_batch_steps": (
            0
            if formal
            else args.smoke_optimizer_steps * args.grad_accum_steps
        ),
        "formal_epochs": args.formal_epochs,
        "formal_epoch_contract": (
            "natural_dataloader_steps_per_epoch=0"
            if formal
            else "not_applicable_bounded_smoke"
        ),
        "outdir": str(outdir),
        "command": wrapper_command,
    }
    print(json.dumps(launch, ensure_ascii=False, indent=2), flush=True)
    print("[PREFLIGHT_PASS]", flush=True)
    if args.dry_run:
        print("[DRY_RUN_NO_OUTPUT_DIRECTORY_CREATED]", flush=True)
        return 0
    outdir.mkdir(parents=True)
    blacklist.write_text(blacklist_text, encoding="utf-8")
    (outdir / "pf_selector_smoke_launch.json").write_text(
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
