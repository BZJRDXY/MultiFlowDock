#!/usr/bin/env python3
from __future__ import annotations

"""Run the fixed64 Workspace8 capacity/loss A/B diagnostic.

Arm A (physical GPUs 0,1): current 13,281-parameter head + balanced BCE.
Arm B (physical GPUs 2,3): identical initialization/data/budget + Workspace8
hard-positive/far-negative ranking.  Both arms freeze pf_z via stage A1 and
save Trunk-only checkpoints.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
import tarfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

PROJECT = Path(__file__).resolve().parents[1]
TRAIN_ENTRY = PROJECT / "scripts/train_se3torsion_fm.py"
REPLAY_ENTRY = PROJECT / "scripts/evaluate_static_v6c_phase2_routing_replay.py"
AUDIT_ENTRY = PROJECT / "scripts/audit_static_v6c_workspace8_fixed64_ab.py"
OVERLAY = PROJECT / "configs/train_coflowdock_static_trunk_v6c_workspace8_fixed64_overfit.yaml"
TARGET_ARCHITECTURE = "global_distogram_v6c_anchorfree_workspace8_pairformer6_endpoint_contract_v6c"
TARGET_OBJECTIVE = "v6c_workspace8_fixed64_dropoutfree_overfit_v2_global_ddp"
SOURCE_OBJECTIVE = "v6c_front_global_route_pf_workspace8_v1_global_ddp"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fixed64 Workspace8 A/B overfit diagnostic")
    parser.add_argument("--source-trunk-checkpoint", required=True)
    parser.add_argument("--source-state", required=True)
    parser.add_argument("--replay-dir", required=True)
    parser.add_argument("--cache-root", action="append", required=True)
    parser.add_argument("--output-root", default="/home/dataset-local/data_local/wuzheyu/outputs")
    parser.add_argument("--component-checkpoint-root", default="/home/dataset-local/data_local/wuzheyu/outputs/ckpt")
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--optimizer-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--rank-weight", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _load_entry() -> Any:
    spec = importlib.util.spec_from_file_location("mfd_fixed64_entry", TRAIN_ENTRY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {TRAIN_ENTRY}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _drop_scalar(command: list[str], name: str) -> list[str]:
    result: list[str] = []
    index = 0
    while index < len(command):
        token = command[index]
        if token == name:
            if index + 1 >= len(command):
                raise RuntimeError(f"SOURCE_COMMAND_ENDS_WITH_BARE_OPTION:{name}")
            index += 2
            continue
        if token.startswith(name + "="):
            index += 1
            continue
        result.append(token)
        index += 1
    return result


def _drop_overlay_option(
    command: list[str], name: str, module: Any
) -> list[str]:
    """Drop an inherited option according to the real training parser action.

    In particular ``--amp`` is a zero-argument flag. Treating it like a scalar
    would consume the following ``--amp_dtype`` token and leave a bare
    ``bf16`` in argv.
    """
    parser = module.build_argparser()
    action = parser._option_string_actions.get(name)  # noqa: SLF001
    if action is None:
        return _drop_scalar(command, name)
    if action.nargs == 0:
        return [token for token in command if token != name and not token.startswith(name + "=")]
    return _drop_scalar(command, name)


def _replace(command: list[str], name: str, value: Any) -> list[str]:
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


def _checkpoint_value(payload: dict[str, Any], key: str) -> str:
    cfg = payload.get("cfg", {}) if isinstance(payload.get("cfg"), dict) else {}
    return str(payload.get(key, cfg.get(key, "")) or "").strip()


def _select_fixed64(
    *, replay_dir: Path, roots: list[str], seed: int
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    replay_path = replay_dir / "routing_replay_per_complex.jsonl"
    manifest_path = replay_dir / "manifest_snapshot.jsonl"
    if not replay_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("REPLAY_DIR_MISSING_PER_COMPLEX_OR_MANIFEST_SNAPSHOT")
    replay_rows = _jsonl(replay_path)
    manifest_rows = _jsonl(manifest_path)
    manifest_by_index = {int(row["manifest_index"]): row for row in manifest_rows}
    expected_roots = {str(Path(root)) for root in roots}
    candidates: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in replay_rows:
        root = str(Path(row.get("cache_root", "")))
        if root not in expected_roots or row.get("status") != "OK":
            continue
        index = int(row["manifest_index"])
        manifest = manifest_by_index.get(index)
        if manifest is None:
            raise RuntimeError(f"REPLAY_MANIFEST_JOIN_MISSING:{index}")
        candidates[root].append({"replay": row, "manifest": manifest})
    selected: list[dict[str, Any]] = []
    bucket_counts: dict[str, dict[str, int]] = {}
    for root in roots:
        root = str(Path(root))
        rows = sorted(
            candidates.get(root, []),
            key=lambda item: (
                float(item["manifest"].get("cost_proxy", item["replay"].get("cost_proxy", 0.0)) or 0.0),
                str(item["replay"].get("complex_id", "")),
            ),
        )
        if len(rows) < 32:
            raise RuntimeError(f"FIXED64_ROOT_HAS_FEWER_THAN_32_VALID_ROWS:{root}:{len(rows)}")
        bucket_counts[root] = {}
        for quartile in range(4):
            lo = (len(rows) * quartile) // 4
            hi = (len(rows) * (quartile + 1)) // 4
            bucket = rows[lo:hi]
            ranked = sorted(
                bucket,
                key=lambda item: hashlib.sha256(
                    f"{seed}|{root}|{quartile}|{item['replay']['complex_id']}".encode("utf-8")
                ).hexdigest(),
            )
            chosen = ranked[:8]
            if len(chosen) != 8:
                raise RuntimeError(f"FIXED64_QUARTILE_UNDERFLOW:{root}:q={quartile}")
            for item in chosen:
                item = dict(item)
                item["quartile"] = quartile
                selected.append(item)
            bucket_counts[root][f"q{quartile}"] = len(chosen)
    selected.sort(
        key=lambda item: (
            int(item["quartile"]),
            roots.index(str(Path(item["replay"]["cache_root"]))),
            str(item["replay"]["complex_id"]),
        )
    )
    if len(selected) != 64:
        raise RuntimeError(f"FIXED64_SELECTION_SIZE_MISMATCH:{len(selected)}")
    training_manifest = {
        "stage": "workspace8_fixed64_overfit",
        "summary": {
            "contract": "static-v6c-workspace8-fixed64-selection-v1",
            "n_selected": 64,
            "selection": "32 per cache root; 8 deterministic samples per within-root cost quartile; status=OK",
            "seed": int(seed),
            "bucket_counts": bucket_counts,
        },
        "ids_by_root": {
            str(Path(root)): [
                str(item["replay"]["complex_id"])
                for item in selected
                if str(Path(item["replay"]["cache_root"])) == str(Path(root))
            ]
            for root in roots
        },
    }
    replay_subset = [item["replay"] for item in selected]
    eval_manifest = []
    for item in selected:
        row = dict(item["manifest"])
        row.pop("manifest_index", None)
        row.pop("split", None)
        row["manifest_strategy"] = "cost_stratified"
        eval_manifest.append(row)
    return eval_manifest, replay_subset, training_manifest


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def _package_evidence(root: Path) -> tuple[Path, Path]:
    archive = root.with_name(root.name + "_evidence.tar.gz")
    required = [
        root / "experiment_contract.json",
        root / "fixed64_training_manifest.json",
        root / "fixed64_eval_manifest.jsonl",
        root / "fixed64_source_replay_rows.jsonl",
        root / "source_baseline_and_oracle.json",
        root / "fixed64_ab_audit.json",
        root / "fixed64_ab_audit.log",
    ]
    optional: list[Path] = []
    for arm in ("A_bce", "B_bce_rank"):
        arm_root = root / arm
        required.extend(
            [
                arm_root / "run.log",
                arm_root / "fixed64_post_replay.log",
                arm_root / "fixed64_post_replay" / "routing_replay_summary.json",
                arm_root / "fixed64_post_replay" / "routing_replay_per_complex.jsonl",
            ]
        )
        optional.extend(
            [
                arm_root / "args.json",
                arm_root / "run_config_detailed.json",
                arm_root / "metrics.jsonl",
                arm_root / "metrics_detail.jsonl",
            ]
        )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"FIXED64_EVIDENCE_FILES_MISSING:{missing}")
    include = required + [path for path in optional if path.is_file()]
    with tarfile.open(archive, "w:gz") as handle:
        for path in include:
            handle.add(path, arcname=str(Path(root.name) / path.relative_to(root)))
    sha_path = archive.with_suffix(archive.suffix + ".sha256")
    sha_path.write_text(f"{_sha256(archive)}  {archive.name}\n", encoding="utf-8")
    return archive, sha_path


def _parse_effective(command: list[str], module: Any) -> Any:
    entry_index = next(
        index for index, token in enumerate(command) if Path(token).name == TRAIN_ENTRY.name
    )
    parser = module.build_argparser()
    effective, _, warnings = module._expand_config_argv(parser, command[entry_index + 1 :])
    if warnings:
        raise RuntimeError(f"CONFIG_WARNINGS:{warnings}")
    return parser.parse_args(effective)


def _build_arm_command(
    *,
    base_command: list[str],
    module: Any,
    source_checkpoint: Path,
    source_sha256: str,
    manifest: Path,
    outdir: Path,
    component_root: Path,
    optimizer_steps: int,
    batch_size: int,
    grad_accum_steps: int,
    seed: int,
    head_lr: float,
    rank_weight: float,
    overlay: Path = OVERLAY,
    target_objective: str = TARGET_OBJECTIVE,
    head_variant: str = "small_v1",
    allow_head_shape_migration: bool = False,
    expected_stage: str = "A1",
    component_run_name: str | None = None,
    extra_overrides: dict[str, Any] | None = None,
) -> tuple[list[str], Any]:
    command = _set_nproc(base_command, 2)
    mapping, warnings = module._load_config_mapping(str(overlay))
    if warnings:
        raise RuntimeError(f"OVERLAY_WARNINGS:{warnings}")
    for key in sorted(str(key) for key in mapping):
        command = _drop_overlay_option(command, "--" + key, module)
    command.extend(["--config", str(overlay)])
    for name in ("--resume", "--resume_denoiser_component"):
        command = _drop_scalar(command, name)
    # 64 samples / (2 ranks * batch1) = 32 microsteps per complete pass.
    # accum2 gives 16 optimizer updates/pass; 128 passes = 2048 updates.
    updates_per_epoch = 64 // (2 * int(batch_size) * int(grad_accum_steps))
    if updates_per_epoch <= 0 or optimizer_steps % updates_per_epoch != 0:
        raise ValueError(
            f"OPTIMIZER_STEPS_MUST_BE_DIVISIBLE_BY_FIXED64_UPDATES_PER_EPOCH:{updates_per_epoch}"
        )
    epochs = optimizer_steps // updates_per_epoch
    overrides: dict[str, Any] = {
        "--outdir": outdir,
        "--resume_static_trunk_component": source_checkpoint,
        "--resume_static_trunk_component_sha256": source_sha256,
        "--resume_load_optimizer": 0,
        "--resume_require_optimizer_state": 0,
        "--resume_load_scaler": 0,
        "--resume_require_scaler_state": 0,
        "--resume_exact_within_epoch": 0,
        "--resume_reset_epoch_counter": 1,
        "--resume_keep_step_counters": 0,
        "--load_backbone_only": 0,
        "--static_arch_migration": 0,
        "--sample_policy": "curated_core",
        "--sample_manifest_in": manifest,
        "--sample_refresh_on_resume": 0,
        "--batch_size": batch_size,
        "--grad_accum_steps": grad_accum_steps,
        "--epochs": epochs,
        "--epochs_add": 0,
        "--steps_per_epoch": 0,
        "--seed": seed,
        "--lr": head_lr,
        "--weight_decay": 0.0,
        "--static_training_objective_id": target_objective,
        "--static_workspace8_head_variant": head_variant,
        "--resume_static_workspace8_head_shape_migration": int(
            bool(allow_head_shape_migration)
        ),
        "--w_static_workspace8_rank": rank_weight,
        "--checkpoint_model_scope": "trunk-only",
        "--save_component_checkpoints": 1,
        "--component_checkpoint_root": component_root,
        "--component_checkpoint_run_name": component_run_name or outdir.name,
        "--graceful_stop_file": outdir / "graceful_stop.request",
        "--graceful_stop_check_every_optimizer_steps": 1,
        "--save_every_epoch": epochs,
        "--save_every_optimizer_steps": 256,
        "--save_every_steps": 0,
        "--save_optimizer_in_step_ckpt": 1,
        "--save_scaler_in_step_ckpt": 1,
        "--save_optimizer_in_epoch_ckpt": 1,
        "--save_scaler_in_epoch_ckpt": 1,
        "--save_rng_state_in_ckpt": 1,
    }
    overrides.update(extra_overrides or {})
    for name, value in overrides.items():
        command = _replace(command, name, value)
    parsed = _parse_effective(command, module)
    expected = {
        "static_training_objective_id": target_objective,
        "static_workspace8_head_variant": head_variant,
        "resume_static_workspace8_head_shape_migration": int(
            bool(allow_head_shape_migration)
        ),
        "static_workspace8_stage": str(expected_stage),
        "static_workspace8_auto_transition": 0,
        "static_trunk_only": 1,
        "static_ligand_geometry_dropout": 0.0,
        "static_trunk_global_recycle_feedback_dropout": 0.0,
        "static_global_pair_mixer_dropout": 0.0,
        "checkpoint_model_scope": "trunk-only",
        "w_static_workspace8": 1.0,
        "w_static_workspace8_rank": float(rank_weight),
        "batch_size": int(batch_size),
        "grad_accum_steps": int(grad_accum_steps),
        "epochs": int(epochs),
        "steps_per_epoch": 0,
    }
    mismatch = {
        key: {"expected": value, "actual": getattr(parsed, key)}
        for key, value in expected.items()
        if getattr(parsed, key) != value
    }
    if mismatch:
        raise RuntimeError("FIXED64_EFFECTIVE_CONFIG_MISMATCH:" + json.dumps(mismatch, sort_keys=True))
    from multiflowdock.train.trainer_se3torsion_fm import _configure_static_trunk_only_mode
    _configure_static_trunk_only_mode(parsed)
    return command, parsed


def _wait_pair(processes: list[tuple[str, subprocess.Popen[Any], Any]], root: Path) -> None:
    try:
        while True:
            pending = [(name, process) for name, process, _ in processes if process.poll() is None]
            if not pending:
                break
            print(
                "[FIXED64_AB_RUNNING] "
                + " ".join(f"{name}_pid={process.pid}" for name, process in pending),
                flush=True,
            )
            time.sleep(30.0)
    except KeyboardInterrupt:
        print("[FIXED64_AB_GRACEFUL_STOP_REQUESTED]", flush=True)
        for arm in ("A_bce", "B_bce_rank"):
            (root / arm / "graceful_stop.request").touch()
        deadline = time.time() + 120.0
        while time.time() < deadline and any(process.poll() is None for _, process, _ in processes):
            time.sleep(2.0)
        for _, process, _ in processes:
            if process.poll() is None:
                process.send_signal(signal.SIGINT)
        raise
    finally:
        for _, _, handle in processes:
            handle.close()
    failures = {name: process.returncode for name, process, _ in processes if process.returncode != 0}
    if failures:
        raise RuntimeError(f"FIXED64_AB_TRAINING_FAILURES:{failures}")


def _latest_trunk(outdir: Path) -> Path:
    preferred = outdir / "trunk__trunk-only__ckpt_latest.pt"
    if preferred.is_file():
        return preferred
    candidates = sorted(outdir.glob("trunk__trunk-only__ckpt_epoch*.pt"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"NO_TRUNK_ONLY_CHECKPOINT:{outdir}")
    return candidates[-1]


def _replay_command(checkpoint: Path, manifest: Path, roots: list[str], output: Path, devices: str) -> list[str]:
    command = [
        sys.executable,
        str(REPLAY_ENTRY),
        "--checkpoint", str(checkpoint),
        "--manifest", str(manifest),
        "--manifest-size", "64",
        "--manifest-strategy", "cost_stratified",
        "--fixed64-overfit-diagnostic",
        "--caps", "768,1024",
        "--devices", devices,
        "--output-dir", str(output),
        "--progress-every", "8",
    ]
    for root in roots:
        command.extend(["--cache-root", root])
    return command


def main() -> int:
    args = _args()
    if len(args.cache_root) != 2:
        raise ValueError("FIXED64_REQUIRES_EXACTLY_TWO_CACHE_ROOTS")
    if args.batch_size != 1 or args.grad_accum_steps != 2:
        raise ValueError("FIXED64_AB_FREEZES_BATCH1_ACCUM2_ON_EACH_TWO_GPU_ARM")
    source = Path(args.source_trunk_checkpoint).expanduser().resolve()
    state_path = Path(args.source_state).expanduser().resolve()
    replay_dir = Path(args.replay_dir).expanduser().resolve()
    roots = [str(Path(root).expanduser().resolve()) for root in args.cache_root]
    for path in (source, state_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in (replay_dir, *map(Path, roots)):
        if not path.is_dir():
            raise NotADirectoryError(path)
    source_payload = torch.load(source, map_location="cpu", weights_only=False)
    if str(source_payload.get("component")) != "static_trunk":
        raise RuntimeError("SOURCE_MUST_BE_STATIC_TRUNK_COMPONENT_CHECKPOINT")
    if _checkpoint_value(source_payload, "static_architecture_id") != TARGET_ARCHITECTURE:
        raise RuntimeError("FIXED64_SOURCE_ARCHITECTURE_MISMATCH")
    if _checkpoint_value(source_payload, "static_training_objective_id") != SOURCE_OBJECTIVE:
        raise RuntimeError("FIXED64_SOURCE_OBJECTIVE_MISMATCH")
    source_sha256 = _sha256(source)
    state = json.loads(state_path.read_text(encoding="utf-8"))
    base_command = state.get("cmd")
    if not isinstance(base_command, list) or not base_command:
        raise RuntimeError("SOURCE_STATE_CMD_IS_NOT_A_NONEMPTY_LIST")
    base_command = [str(token) for token in base_command]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = Path(args.output_root).expanduser().resolve() / f"static_v6c_workspace8_fixed64_ab_{stamp}"
    if root.exists():
        raise FileExistsError(root)
    eval_manifest, replay_subset, training_manifest = _select_fixed64(
        replay_dir=replay_dir, roots=roots, seed=args.seed
    )
    module = _load_entry()
    arm_specs = {
        "A_bce": {"devices": "0,1", "rank_weight": 0.0},
        "B_bce_rank": {"devices": "2,3", "rank_weight": float(args.rank_weight)},
    }
    # Build and validate both commands before creating output state.
    commands: dict[str, list[str]] = {}
    parsed: dict[str, Any] = {}
    component_root = Path(args.component_checkpoint_root).expanduser().resolve()
    manifest_path = root / "fixed64_training_manifest.json"
    for arm, spec in arm_specs.items():
        command, parsed_cfg = _build_arm_command(
            base_command=base_command,
            module=module,
            source_checkpoint=source,
            source_sha256=source_sha256,
            manifest=manifest_path,
            outdir=root / arm,
            component_root=component_root,
            optimizer_steps=args.optimizer_steps,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum_steps,
            seed=args.seed,
            head_lr=args.head_lr,
            rank_weight=float(spec["rank_weight"]),
        )
        commands[arm] = command
        parsed[arm] = parsed_cfg
    contract = {
        "contract": "static-v6c-workspace8-fixed64-ab-v2",
        "source_trunk_checkpoint": str(source),
        "source_trunk_checkpoint_sha256": source_sha256,
        "source_state": str(state_path),
        "source_replay_dir": str(replay_dir),
        "selection": training_manifest["summary"],
        "fairness": {
            "same_fixed64": True,
            "same_source_trunk": True,
            "same_seed": int(args.seed),
            "same_head_architecture": True,
            "same_optimizer_budget": int(args.optimizer_steps),
            "same_head_lr": float(args.head_lr),
            "same_effective_global_batch": 4,
            "pf_z_detached": True,
            "frozen_trunk_parameters": True,
            "static_feature_dropout_disabled": True,
            "cuda_bitwise_determinism_asserted": False,
            "static_feature_dropouts": {
                "static_ligand_geometry_dropout": 0.0,
                "static_trunk_global_recycle_feedback_dropout": 0.0,
                "static_global_pair_mixer_dropout": 0.0,
            },
            "only_difference": "w_static_workspace8_rank: A=0, B=" + str(args.rank_weight),
        },
        "arms": {
            arm: {
                **spec,
                "outdir": str(root / arm),
                "epochs": int(parsed[arm].epochs),
                "command": commands[arm],
            }
            for arm, spec in arm_specs.items()
        },
    }
    print(json.dumps(contract, ensure_ascii=False, indent=2), flush=True)
    print("[FIXED64_AB_PREFLIGHT_PASS]", flush=True)
    if args.dry_run:
        print("[DRY_RUN_NO_OUTPUT_CREATED]", flush=True)
        return 0

    root.mkdir(parents=True)
    for arm in arm_specs:
        (root / arm).mkdir()
    _write_json(manifest_path, training_manifest)
    _write_jsonl(root / "fixed64_eval_manifest.jsonl", eval_manifest)
    _write_jsonl(root / "fixed64_source_replay_rows.jsonl", replay_subset)
    _write_json(root / "experiment_contract.json", contract)
    from scripts.evaluate_static_v6c_phase2_routing_replay import _aggregate_variant
    ok_subset = [row for row in replay_subset if row.get("status") == "OK"]
    baseline = {
        "checkpoint": str(source),
        "checkpoint_sha256": source_sha256,
        "threshold_v1_cap1024": _aggregate_variant(ok_subset, "threshold_v1|cap=1024"),
        "pure_oracle_cap1024": _aggregate_variant(ok_subset, "pure_oracle|cap=1024", oracle=True),
        "anchor_oracle_cap1024": _aggregate_variant(ok_subset, "anchor_constrained_oracle|cap=1024", oracle=True),
    }
    _write_json(root / "source_baseline_and_oracle.json", baseline)

    processes: list[tuple[str, subprocess.Popen[Any], Any]] = []
    for arm, spec in arm_specs.items():
        log = (root / arm / "run.log").open("w", encoding="utf-8")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(spec["devices"])
        env["PYTHONPATH"] = f"{PROJECT}:{env.get('PYTHONPATH', '')}"
        env["PYTHONUNBUFFERED"] = "1"
        process = subprocess.Popen(
            commands[arm], cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT
        )
        processes.append((arm, process, log))
        print(f"[FIXED64_AB_LAUNCH] arm={arm} physical_gpus={spec['devices']} pid={process.pid}", flush=True)
    _wait_pair(processes, root)

    eval_processes: list[tuple[str, subprocess.Popen[Any], Any]] = []
    for arm, spec in arm_specs.items():
        checkpoint = _latest_trunk(root / arm)
        eval_out = root / arm / "fixed64_post_replay"
        command = _replay_command(
            checkpoint,
            root / "fixed64_eval_manifest.jsonl",
            roots,
            eval_out,
            str(spec["devices"]),
        )
        log = (root / arm / "fixed64_post_replay.log").open("w", encoding="utf-8")
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{PROJECT}:{env.get('PYTHONPATH', '')}"
        env["PYTHONUNBUFFERED"] = "1"
        process = subprocess.Popen(command, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)
        eval_processes.append((arm, process, log))
    _wait_pair(eval_processes, root)
    audit_log = root / "fixed64_ab_audit.log"
    with audit_log.open("w", encoding="utf-8") as handle:
        audit = subprocess.run(
            [
                sys.executable,
                str(AUDIT_ENTRY),
                "--experiment-root",
                str(root),
            ],
            cwd=PROJECT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if audit.returncode != 0:
        raise RuntimeError(f"FIXED64_AB_AUDIT_FAILED:rc={audit.returncode}:log={audit_log}")
    archive, sha_path = _package_evidence(root)
    print(f"[FIXED64_AB_COMPLETE] {root}", flush=True)
    print(f"[AUDIT] {root / 'fixed64_ab_audit.json'}", flush=True)
    print(f"[ARCHIVE] {archive}", flush=True)
    print(f"[SHA256] {sha_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
