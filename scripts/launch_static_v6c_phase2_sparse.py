#!/usr/bin/env python3
from __future__ import annotations

"""Thin formal launcher for V6C Phase-II recall-first Sparse training.

This is intentionally not a second training framework. It reuses the exact
source run command recorded by the existing bounded/OOM wrapper, appends the
Phase-II overlay, and delegates execution to the existing
``train_auto_oom_resume.py`` infrastructure.
"""

import argparse
import hashlib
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
PHASE2_CONFIG = PROJECT / "configs/train_coflowdock_static_trunk_v6c_phase2_sparse.yaml"
TARGET_ARCHITECTURE = "global_distogram_v6c_anchorfree_workspace8_pairformer6_endpoint_contract_v6c"
TARGET_OBJECTIVE = "v6c_phase2_recall_safety_sparse_v1_global_ddp"
TARGET_HEAD_VARIANT = "capacity_upper_bound_v1"
TARGET_HEAD_PARAMETERS = 247_105
SOURCE_HEAD_VARIANT = "small_v1"
SOURCE_HEAD_PARAMETERS = 13_281
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
FRONT_OBJECTIVE = "v6c_front_global_route_pf_workspace8_v1_global_ddp"
ALLOWED_SOURCE_OBJECTIVES = {FRONT_OBJECTIVE, TARGET_OBJECTIVE}
SUPPORTED_CAPS = (768, 1024, 1536, 2048)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Launch V6C Phase-II recall-first Sparse training")
    p.add_argument("--source-checkpoint", required=True)
    p.add_argument("--source-state", default="")
    p.add_argument("--source-blacklist", default="")
    p.add_argument("--outdir", default="")
    p.add_argument("--cuda-visible-devices", default="0,1,2,3")
    p.add_argument("--world-size", type=int, default=4)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum-steps", type=int, default=1)
    p.add_argument("--formal-epochs", type=int, default=10)
    p.add_argument(
        "--smoke-optimizer-steps",
        type=int,
        default=0,
        help="Run one automatically bounded Phase-II smoke of 200-500 optimizer updates; 0 selects formal full-epoch training",
    )
    p.add_argument("--tau-low", type=float, default=None, help="Replay-frozen tau_low; omit to use provisional overlay value")
    p.add_argument(
        "--cap",
        type=int,
        choices=SUPPORTED_CAPS,
        default=None,
        help="Replay-frozen maximum pair capacity",
    )
    p.add_argument("--sparse-distance-weight", type=float, default=None, help="Smoke-frozen Sparse Distance target weight")
    p.add_argument(
        "--component-checkpoint-root",
        default="/home/dataset-local/data_local/wuzheyu/outputs/ckpt",
        help="Shared root for independently saved Static-Trunk and denoiser weights.",
    )
    p.add_argument(
        "--save-component-checkpoints",
        type=int,
        choices=(0, 1),
        default=1,
        help="Archive the terminal Trunk-only checkpoint under the shared component root.",
    )
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def _drop_scalar(command: list[str], name: str) -> list[str]:
    result: list[str] = []
    i = 0
    while i < len(command):
        token = command[i]
        if token == name:
            i += 2
            continue
        if token.startswith(name + "="):
            i += 1
            continue
        result.append(token)
        i += 1
    return result


def _replace_scalar(command: list[str], name: str, value: Any) -> list[str]:
    return [*_drop_scalar(command, name), name, str(value)]


def _set_nproc(command: list[str], world_size: int) -> list[str]:
    result = list(command)
    for i, token in enumerate(result):
        if token.startswith("--nproc_per_node="):
            result[i] = f"--nproc_per_node={world_size}"
            return result
        if token == "--nproc_per_node" and i + 1 < len(result):
            result[i + 1] = str(world_size)
            return result
    raise RuntimeError("SOURCE_COMMAND_MISSING_NPROC_PER_NODE")


def _get_nproc(command: list[str]) -> int:
    for i, token in enumerate(command):
        if token.startswith("--nproc_per_node="):
            return int(token.split("=", 1)[1])
        if token == "--nproc_per_node" and i + 1 < len(command):
            return int(command[i + 1])
    raise RuntimeError("SOURCE_COMMAND_MISSING_NPROC_PER_NODE")


def _load_train_entry() -> Any:
    spec = importlib.util.spec_from_file_location("mfd_v6c_phase2_entry", TRAIN_ENTRY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {TRAIN_ENTRY}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _parse_effective(command: list[str], module: Any) -> Any:
    try:
        script_i = next(i for i, token in enumerate(command) if Path(token).name == TRAIN_ENTRY.name)
    except StopIteration as exc:
        raise RuntimeError("SOURCE_COMMAND_MISSING_TRAIN_ENTRY") from exc
    parser = module.build_argparser()
    effective, _, warnings = module._expand_config_argv(parser, command[script_i + 1 :])
    if warnings:
        raise RuntimeError(f"SOURCE_CONFIG_WARNINGS:{warnings}")
    return parser.parse_args(effective)


def _strip_overlay_conflicts(command: list[str], module: Any) -> tuple[list[str], list[str]]:
    mapping, warnings = module._load_config_mapping(str(PHASE2_CONFIG))
    if warnings:
        raise RuntimeError(f"PHASE2_CONFIG_WARNINGS:{warnings}")
    cleaned = list(command)
    keys = sorted(str(k) for k in mapping)
    for key in keys:
        cleaned = _drop_scalar(cleaned, "--" + key)
    return cleaned, keys


def _checkpoint_value(checkpoint: dict[str, Any], key: str) -> str:
    cfg = checkpoint.get("cfg", {}) if isinstance(checkpoint.get("cfg", {}), dict) else {}
    return str(checkpoint.get(key, cfg.get(key, "")) or "").strip()


def _workspace8_head_parameter_n(checkpoint: dict[str, Any]) -> int:
    state = checkpoint.get("model", {})
    if not isinstance(state, dict):
        raise RuntimeError("PHASE2_SOURCE_MODEL_STATE_MISSING")
    prefix = "static_trunk.workspace8_pair_head."
    return int(
        sum(
            int(value.numel())
            for raw_key, value in state.items()
            if torch.is_tensor(value)
            and str(raw_key).removeprefix("module.").startswith(prefix)
        )
    )


def _resolve_source_contract(objective: str, head_parameter_n: int) -> dict[str, Any]:
    if objective == FRONT_OBJECTIVE:
        if head_parameter_n != SOURCE_HEAD_PARAMETERS:
            raise RuntimeError(
                "PHASE2_SOURCE_WORKSPACE8_HEAD_MISMATCH:"
                f"objective={objective}:expected_variant={SOURCE_HEAD_VARIANT}:"
                f"expected_parameter_n={SOURCE_HEAD_PARAMETERS}:"
                f"actual_parameter_n={head_parameter_n}"
            )
        return {
            "source_variant": SOURCE_HEAD_VARIANT,
            "head_shape_migration_active": True,
            "migration": (
                "workspace8_head_only_shape_migration_changed_forward_routing_"
                "changed_objective_fresh_optimizer_scaler_counters"
            ),
        }
    if objective == TARGET_OBJECTIVE:
        if head_parameter_n != TARGET_HEAD_PARAMETERS:
            raise RuntimeError(
                "PHASE2_SOURCE_WORKSPACE8_HEAD_MISMATCH:"
                f"objective={objective}:expected_variant={TARGET_HEAD_VARIANT}:"
                f"expected_parameter_n={TARGET_HEAD_PARAMETERS}:"
                f"actual_parameter_n={head_parameter_n}"
            )
        return {
            "source_variant": TARGET_HEAD_VARIANT,
            "head_shape_migration_active": False,
            "migration": (
                "same_architecture_phase2_weights_only_routing_implementation_"
                "and_cap_migration_fresh_optimizer_scaler_counters"
            ),
        }
    raise RuntimeError(
        f"PHASE2_SOURCE_OBJECTIVE_MISMATCH:allowed={sorted(ALLOWED_SOURCE_OBJECTIVES)}:"
        f"actual={objective}"
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resolve_run_plan(args: argparse.Namespace) -> dict[str, int | str | None]:
    smoke_steps = int(args.smoke_optimizer_steps)
    if smoke_steps:
        if not 200 <= smoke_steps <= 500:
            raise ValueError("PHASE2_SMOKE_OPTIMIZER_STEPS_MUST_BE_IN_200_500")
        return {
            "run_kind": "bounded_smoke",
            "epochs": 1,
            "steps_per_epoch": smoke_steps * int(args.grad_accum_steps),
            "fixed_end_epoch": 1,
            "save_every_optimizer_steps": 0,
            "smoke_optimizer_steps": smoke_steps,
            # A bounded smoke must exercise Sparse supervision and parameter
            # updates inside its own step budget.  The formal 500/1000
            # warmup/ramp would otherwise keep Sparse Distance at zero for
            # every allowed 200-500 update smoke.
            "sparse_warmup_updates": 0,
            "sparse_ramp_updates": smoke_steps,
        }
    if int(args.formal_epochs) <= 0:
        raise ValueError("PHASE2_FORMAL_EPOCHS_MUST_BE_POSITIVE")
    return {
        "run_kind": "formal_full_epoch",
        "epochs": int(args.formal_epochs),
        "steps_per_epoch": 0,
        "fixed_end_epoch": int(args.formal_epochs),
        "save_every_optimizer_steps": 2000,
        "smoke_optimizer_steps": 0,
        # None means retain the conservative schedule from the Phase-II
        # overlay for a formal full-dataset run.
        "sparse_warmup_updates": None,
        "sparse_ramp_updates": None,
    }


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
            cmdline = (entry / "cmdline").read_bytes()
        except OSError:
            continue
        if needle in cmdline and (b"train_se3torsion_fm.py" in cmdline or b"train_auto_oom_resume.py" in cmdline):
            matches.append(int(entry.name))
    if matches:
        raise RuntimeError(f"SOURCE_RUN_STILL_RUNNING:pids={matches}")


def _validate_resources(args: argparse.Namespace, source_world_size: int, source_effective_batch: int) -> int:
    devices = tuple(x.strip() for x in str(args.cuda_visible_devices).split(",") if x.strip())
    if len(devices) != args.world_size or len(set(devices)) != len(devices):
        raise ValueError(f"PHASE2_DEVICE_WORLD_SIZE_MISMATCH:devices={devices}:world_size={args.world_size}")
    if args.world_size not in {2, 4}:
        raise ValueError("PHASE2_REQUIRES_WORLD_SIZE_2_OR_4")
    if args.batch_size != 1:
        raise ValueError("PHASE2_REQUIRES_BATCH_SIZE_1")
    effective = args.world_size * args.batch_size * args.grad_accum_steps
    if effective != source_effective_batch:
        raise ValueError(
            f"PHASE2_EFFECTIVE_GLOBAL_BATCH_CHANGE_FORBIDDEN:source={source_effective_batch}:target={effective}"
        )
    if args.world_size != source_world_size:
        raise ValueError(
            "PHASE2_FIRST_MIGRATION_WORLD_SIZE_CHANGE_FORBIDDEN: keep the FRONT source world size for the first migration"
        )
    return effective


def _run_preflight(cuda_device: str) -> None:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(cuda_device)
    env["PYTHONPATH"] = f"{PROJECT}:{env.get('PYTHONPATH', '')}"
    commands = [
        [sys.executable, "-m", "compileall", "-q", "multiflowdock", "scripts", "tools", "tests"],
        [sys.executable, "scripts/check_static_anchorfree_training_contract.py"],
        [sys.executable, "scripts/check_static_ddp_contract.py"],
        [sys.executable, "scripts/check_static_v6c_workspace8_contract.py", "--device", "cuda"],
        [sys.executable, "scripts/check_static_v6c_front_consolidation_contract.py"],
        [sys.executable, "scripts/check_static_v6c_phase2_contract.py", "--device", "cuda"],
    ]
    if importlib.util.find_spec("pytest") is not None:
        commands.append(
            [sys.executable, "-m", "pytest", "-q", "tests/test_static_v6c_phase2_routing.py", "tests/test_static_v6c_phase2_replay.py"]
        )
    else:
        print(
            "[PREFLIGHT_PYTEST_SKIPPED_UNAVAILABLE] executable Phase-II and CUDA contracts remain mandatory; "
            "the delivered unit-test evidence is not being re-claimed as a server run",
            flush=True,
        )
    print("========== V6C PHASE-II FORMAL PREFLIGHT ==========", flush=True)
    for command in commands:
        print("[PREFLIGHT_COMMAND] " + " ".join(command), flush=True)
        subprocess.run(command, cwd=PROJECT, env=env, check=True)
    print("[V6C_PHASE2_FORMAL_CONTRACTS_PASS]", flush=True)


def main() -> int:
    args = _parse_args()
    checkpoint_path = Path(args.source_checkpoint).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    source_outdir = checkpoint_path.parent
    source_state = Path(args.source_state).expanduser().resolve() if args.source_state else source_outdir / "auto_resume_state.json"
    if not source_state.is_file():
        raise FileNotFoundError(source_state)
    source_run_dir = source_state.parent
    source_blacklist = (
        Path(args.source_blacklist).expanduser().resolve()
        if args.source_blacklist
        else source_run_dir / "auto_oom_blacklist.txt"
    )
    _assert_source_not_running(source_run_dir)

    # Run code contracts before creating a new run directory. CUDA is mandatory
    # on the actual training server; local artifact tests use the CPU contract.
    first_cuda = str(args.cuda_visible_devices).split(",")[0].strip()
    _run_preflight(first_cuda)

    source_checkpoint_sha256 = _sha256(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    architecture = _checkpoint_value(checkpoint, "static_architecture_id")
    objective = _checkpoint_value(checkpoint, "static_training_objective_id")
    if architecture != TARGET_ARCHITECTURE:
        raise RuntimeError(f"PHASE2_SOURCE_ARCHITECTURE_MISMATCH:expected={TARGET_ARCHITECTURE}:actual={architecture}")
    source_head_parameter_n = _workspace8_head_parameter_n(checkpoint)
    source_contract = _resolve_source_contract(objective, source_head_parameter_n)

    state = json.loads(source_state.read_text(encoding="utf-8"))
    base_command = state.get("cmd")
    if not isinstance(base_command, list) or not base_command:
        raise RuntimeError("SOURCE_STATE_CMD_IS_NOT_A_NONEMPTY_LIST")
    base_command = [str(x) for x in base_command]
    source_world_size = _get_nproc(base_command)
    module = _load_train_entry()
    parsed_source = _parse_effective(base_command, module)
    parsed_source_objective = str(parsed_source.static_training_objective_id).strip()
    if parsed_source_objective != objective:
        raise RuntimeError(
            "PHASE2_SOURCE_STATE_OBJECTIVE_MISMATCH:"
            f"checkpoint={objective}:source_state={parsed_source_objective}"
        )
    source_effective_batch = source_world_size * int(parsed_source.batch_size) * int(parsed_source.grad_accum_steps)
    effective_batch = _validate_resources(args, source_world_size, source_effective_batch)
    run_plan = _resolve_run_plan(args)

    base_command = _set_nproc(base_command, args.world_size)
    base_command, stripped = _strip_overlay_conflicts(base_command, module)
    base_command.extend(["--config", str(PHASE2_CONFIG)])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = Path(args.outdir).expanduser().resolve() if args.outdir else Path("/home/dataset-local/data_local/wuzheyu/outputs") / f"static_trunk_v6c_phase2_sparse_{stamp}"
    if outdir.exists():
        raise FileExistsError(f"OUTDIR_ALREADY_EXISTS:{outdir}")
    blacklist = outdir / "auto_oom_blacklist.txt"
    blacklist_text = source_blacklist.read_text(encoding="utf-8") if source_blacklist.is_file() else ""
    excluded_n = len({line.split("#", 1)[0].strip() for line in blacklist_text.splitlines() if line.split("#", 1)[0].strip()})

    overrides: dict[str, Any] = {
        "--outdir": outdir,
        "--resume": checkpoint_path,
        "--batch_size": args.batch_size,
        "--grad_accum_steps": args.grad_accum_steps,
        "--epochs": run_plan["epochs"],
        "--epochs_add": 0,
        "--steps_per_epoch": run_plan["steps_per_epoch"],
        "--sample_exclude_ids_file": blacklist,
        "--sample_refresh_on_resume": 1,
        "--graceful_stop_file": outdir / "graceful_stop.request",
        "--graceful_stop_check_every_optimizer_steps": 1,
        "--save_every_epoch": 1,
        "--save_every_steps": 0,
        "--save_every_optimizer_steps": run_plan["save_every_optimizer_steps"],
        "--save_latest_every_steps": 1,
        "--save_optimizer_in_step_ckpt": 1,
        "--save_scaler_in_step_ckpt": 1,
        "--save_rng_state_in_ckpt": 1,
        "--save_component_checkpoints": args.save_component_checkpoints,
        "--component_checkpoint_root": Path(args.component_checkpoint_root).expanduser().resolve(),
        "--component_checkpoint_run_name": outdir.name,
    }
    if args.tau_low is not None:
        overrides["--static_workspace8_tau_low_logit"] = args.tau_low
    if args.cap is not None:
        overrides["--static_trunk_max_refined_edges"] = args.cap
    if args.sparse_distance_weight is not None:
        overrides["--static_distance_sparse_refine_weight"] = args.sparse_distance_weight
    if run_plan["sparse_warmup_updates"] is not None:
        overrides["--static_distance_sparse_refine_warmup_updates"] = run_plan["sparse_warmup_updates"]
    if run_plan["sparse_ramp_updates"] is not None:
        overrides["--static_distance_sparse_refine_ramp_updates"] = run_plan["sparse_ramp_updates"]
    child = list(base_command)
    for name, value in overrides.items():
        child = _replace_scalar(child, name, value)

    effective_cfg = _parse_effective(child, module)
    # Execute the trainer's objective validator now, before launch.
    from multiflowdock.train.trainer_se3torsion_fm import _configure_static_trunk_only_mode
    _configure_static_trunk_only_mode(effective_cfg)
    if str(effective_cfg.static_training_objective_id) != TARGET_OBJECTIVE:
        raise RuntimeError("PHASE2_OVERLAY_DID_NOT_WIN_OBJECTIVE")
    effective_head_variant = str(
        effective_cfg.static_workspace8_head_variant
    ).strip().lower()
    if (
        effective_head_variant != TARGET_HEAD_VARIANT
        or not bool(effective_cfg.resume_static_workspace8_head_shape_migration)
    ):
        raise RuntimeError(
            "PHASE2_FORMAL_WORKSPACE8_HEAD_MISMATCH:"
            f"expected_variant={TARGET_HEAD_VARIANT}:"
            f"expected_parameter_n={TARGET_HEAD_PARAMETERS}:"
            f"actual_variant={effective_head_variant}:"
            "head_only_shape_migration="
            f"{int(bool(effective_cfg.resume_static_workspace8_head_shape_migration))}"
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
        # After the first fresh Phase-II migration, auto-restarts are same-objective
        # and therefore restore optimizer/scaler/counters exactly.
        "--resume-exact", "1",
        "--resume-optimizer-on-restart", "1",
        "--resume-scaler-on-restart", "1",
        "--fixed-end-epoch", str(run_plan["fixed_end_epoch"]),
        "--sample-refresh-on-resume", "1",
        "--graceful-stop-on-signal", "1",
        "--",
        *child,
    ]
    launch = {
        "contract": "static-v6c-phase2-recall-safety-sparse-v1",
        "run_kind": run_plan["run_kind"],
        "smoke_optimizer_steps": run_plan["smoke_optimizer_steps"],
        "source_checkpoint": str(checkpoint_path),
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_epoch": int(checkpoint.get("epoch", -1)),
        "source_global_step": int(checkpoint.get("global_step", -1)),
        "source_optimizer_step": int(checkpoint.get("optimizer_step", -1)),
        "source_static_arch_update_step": int(checkpoint.get("static_arch_update_step", -1)),
        "source_objective": objective,
        "target_objective": TARGET_OBJECTIVE,
        "migration": source_contract["migration"],
        "source_workspace8_head_variant": source_contract["source_variant"],
        "source_workspace8_head_parameter_n": source_head_parameter_n,
        "target_workspace8_head_variant": TARGET_HEAD_VARIANT,
        "target_workspace8_head_parameter_n": TARGET_HEAD_PARAMETERS,
        "workspace8_head_shape_migration_active": int(
            bool(source_contract["head_shape_migration_active"])
        ),
        "workspace8_head_migration_allowed_prefix": "static_trunk.workspace8_pair_head.",
        "source_world_size": source_world_size,
        "target_world_size": args.world_size,
        "effective_global_batch": effective_batch,
        "tau_low": float(effective_cfg.static_workspace8_tau_low_logit),
        "tau_core": float(effective_cfg.static_workspace8_threshold_logit),
        "cap": int(effective_cfg.static_trunk_max_refined_edges),
        "sparse_distance_weight": float(effective_cfg.static_distance_sparse_refine_weight),
        "sparse_distance_warmup_updates": int(effective_cfg.static_distance_sparse_refine_warmup_updates),
        "sparse_distance_ramp_updates": int(effective_cfg.static_distance_sparse_refine_ramp_updates),
        "outdir": str(outdir),
        "save_component_checkpoints": int(args.save_component_checkpoints),
        "component_checkpoint_root": str(Path(args.component_checkpoint_root).expanduser().resolve()),
        "component_checkpoint_run_name": outdir.name,
        "stripped_inherited_phase2_cli_keys": stripped,
        "command": wrapper_command,
    }
    print(json.dumps(launch, ensure_ascii=False, indent=2), flush=True)
    print("[V6C_PHASE2_LAUNCH_PREFLIGHT_PASS]", flush=True)
    if args.dry_run:
        print("[DRY_RUN_NO_OUTPUT_DIRECTORY_CREATED]", flush=True)
        return 0

    outdir.mkdir(parents=True)
    blacklist.write_text(blacklist_text, encoding="utf-8")
    (outdir / "v6c_phase2_launch.json").write_text(json.dumps(launch, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    env["PYTHONPATH"] = f"{PROJECT}:{env.get('PYTHONPATH', '')}"
    env["PYTHONUNBUFFERED"] = "1"
    return subprocess.call(wrapper_command, cwd=PROJECT, env=env)


if __name__ == "__main__":
    raise SystemExit(main())
