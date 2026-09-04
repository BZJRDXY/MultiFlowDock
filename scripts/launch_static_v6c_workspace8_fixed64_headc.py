#!/usr/bin/env python3
from __future__ import annotations

"""Run matched fixed64 Workspace8 Head C frozen/readout or PF-joint probes."""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.launch_static_v6c_workspace8_fixed64_ab import (
    PROJECT,
    _build_arm_command,
    _latest_trunk,
    _load_entry,
    _replay_command,
    _sha256,
    _write_json,
)

AUDIT_ENTRY = PROJECT / "scripts/audit_static_v6c_workspace8_fixed64_headc.py"
OVERLAY = PROJECT / "configs/train_coflowdock_static_trunk_v6c_workspace8_fixed64_headc.yaml"
TARGET_OBJECTIVE = "v6c_workspace8_fixed64_headc_capacity_probe_v1_global_ddp"
PF_JOINT_OVERLAY = PROJECT / "configs/train_coflowdock_static_trunk_v6c_workspace8_fixed64_headc_pf_joint.yaml"
PF_JOINT_OBJECTIVE = "v6c_workspace8_fixed64_headc_pairformer_joint_probe_v1_global_ddp"
SOURCE_OBJECTIVE = "v6c_front_global_route_pf_workspace8_v1_global_ddp"
TARGET_ARCHITECTURE = "global_distogram_v6c_anchorfree_workspace8_pairformer6_endpoint_contract_v6c"


def _args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fixed64 Workspace8 Head C capacity probe")
    parser.add_argument("--source-trunk-checkpoint", required=True)
    parser.add_argument("--source-state", required=True)
    parser.add_argument("--ab-experiment-root", required=True)
    parser.add_argument("--cache-root", action="append", required=True)
    parser.add_argument("--output-root", default="/home/dataset-local/data_local/wuzheyu/outputs")
    parser.add_argument("--component-checkpoint-root", default="/home/dataset-local/data_local/wuzheyu/outputs/ckpt")
    parser.add_argument("--devices", default="0,1")
    parser.add_argument("--seed", type=int, default=20260812)
    parser.add_argument("--optimizer-steps", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--head-lr", type=float, default=3e-4)
    parser.add_argument("--pairformer-lr", type=float, default=1e-5)
    parser.add_argument(
        "--probe-mode",
        choices=("frozen_head", "pairformer_joint"),
        default="frozen_head",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _checkpoint_value(payload: dict[str, Any], key: str) -> str:
    cfg = payload.get("cfg") if isinstance(payload.get("cfg"), dict) else {}
    return str(payload.get(key, cfg.get(key, "")))


def _wait(
    process: subprocess.Popen[Any], *, root: Path, label: str, arm_name: str
) -> None:
    try:
        while process.poll() is None:
            print(f"[FIXED64_HEAD_C_RUNNING] stage={label} pid={process.pid}", flush=True)
            time.sleep(30.0)
    except KeyboardInterrupt:
        print("[FIXED64_HEAD_C_GRACEFUL_STOP_REQUESTED]", flush=True)
        (root / arm_name / "graceful_stop.request").touch()
        deadline = time.time() + 120.0
        while time.time() < deadline and process.poll() is None:
            time.sleep(2.0)
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        raise
    if process.returncode != 0:
        raise RuntimeError(
            f"FIXED64_HEAD_C_STAGE_FAILED:stage={label}:rc={process.returncode}"
        )


def _package(root: Path, *, arm_name: str) -> tuple[Path, Path]:
    required = [
        root / "experiment_contract.json",
        root / "fixed64_training_manifest.json",
        root / "fixed64_eval_manifest.jsonl",
        root / "fixed64_source_replay_rows.jsonl",
        root / "source_baseline_and_oracle.json",
        root / "fixed64_headc_audit.json",
        root / "fixed64_headc_audit.log",
        root / arm_name / "run.log",
        root / arm_name / "fixed64_post_replay.log",
        root / arm_name / "fixed64_post_replay" / "routing_replay_summary.json",
        root / arm_name / "fixed64_post_replay" / "routing_replay_per_complex.jsonl",
    ]
    optional = [
        root / arm_name / "args.json",
        root / arm_name / "run_config_detailed.json",
        root / arm_name / "metrics.jsonl",
        root / arm_name / "metrics_detail.jsonl",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"FIXED64_HEAD_C_EVIDENCE_MISSING:{missing}")
    archive = root.with_name(root.name + "_evidence.tar.gz")
    with tarfile.open(archive, "w:gz") as handle:
        for path in required + [path for path in optional if path.is_file()]:
            handle.add(path, arcname=str(Path(root.name) / path.relative_to(root)))
    sha_path = archive.with_suffix(archive.suffix + ".sha256")
    sha_path.write_text(f"{_sha256(archive)}  {archive.name}\n", encoding="utf-8")
    return archive, sha_path


def main() -> int:
    args = _args()
    if len(args.cache_root) != 2:
        raise ValueError("FIXED64_HEAD_C_REQUIRES_EXACTLY_TWO_CACHE_ROOTS")
    if args.batch_size != 1 or args.grad_accum_steps != 2:
        raise ValueError("FIXED64_HEAD_C_FREEZES_BATCH1_ACCUM2_ON_TWO_GPUS")
    devices = [item.strip() for item in str(args.devices).split(",") if item.strip()]
    if len(devices) != 2 or len(set(devices)) != 2:
        raise ValueError("FIXED64_HEAD_C_REQUIRES_TWO_DISTINCT_PHYSICAL_GPUS")
    probe_mode = str(args.probe_mode)
    pairformer_joint = probe_mode == "pairformer_joint"
    if float(args.head_lr) <= 0.0:
        raise ValueError("FIXED64_HEAD_C_REQUIRES_POSITIVE_HEAD_LR")
    if pairformer_joint and not (0.0 < float(args.pairformer_lr) <= float(args.head_lr)):
        raise ValueError("PAIRFORMER_JOINT_REQUIRES_0_LT_PAIRFORMER_LR_LE_HEAD_LR")
    arm_name = "D_pairformer_joint" if pairformer_joint else "C_head_capacity"
    overlay = PF_JOINT_OVERLAY if pairformer_joint else OVERLAY
    target_objective = PF_JOINT_OBJECTIVE if pairformer_joint else TARGET_OBJECTIVE
    expected_stage = "FRONT" if pairformer_joint else "A1"
    pairformer_multiplier = (
        float(args.pairformer_lr) / float(args.head_lr) if pairformer_joint else 0.0
    )
    extra_overrides: dict[str, Any] = {}
    if pairformer_joint:
        extra_overrides = {
            "--lr_mult_static_trunk": 0.0,
            "--lr_mult_static_trunk_reused_intra": 0.0,
            "--lr_mult_static_trunk_reused_global": 0.0,
            "--lr_mult_static_trunk_reused_sparse": 0.0,
            "--lr_mult_static_trunk_reused_pairformer": pairformer_multiplier,
            "--lr_mult_static_workspace8_head": 1.0,
            "--lr_mult_static_trunk_new_global_mixer": 0.0,
            "--lr_mult_static_trunk_new_pairformer_tail": pairformer_multiplier,
            "--lr_mult_static_trunk_new_global_recycle": 0.0,
            "--lr_mult_static_trunk_new": 0.0,
            "--lr_mult_static_fusion": 0.0,
            "--lr_mult_other": 0.0,
        }

    source = Path(args.source_trunk_checkpoint).expanduser().resolve()
    state_path = Path(args.source_state).expanduser().resolve()
    ab_root = Path(args.ab_experiment_root).expanduser().resolve()
    roots = [str(Path(root).expanduser().resolve()) for root in args.cache_root]
    for path in (source, state_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    for path in (ab_root, *map(Path, roots)):
        if not path.is_dir():
            raise NotADirectoryError(path)

    ab_contract_path = ab_root / "experiment_contract.json"
    required_ab = {
        "training_manifest": ab_root / "fixed64_training_manifest.json",
        "eval_manifest": ab_root / "fixed64_eval_manifest.jsonl",
        "source_replay": ab_root / "fixed64_source_replay_rows.jsonl",
        "baseline": ab_root / "source_baseline_and_oracle.json",
        "a_summary": ab_root / "A_bce" / "fixed64_post_replay" / "routing_replay_summary.json",
    }
    if not ab_contract_path.is_file() or any(not path.is_file() for path in required_ab.values()):
        raise FileNotFoundError("FIXED64_HEAD_C_REQUIRES_COMPLETE_MATCHED_AB_EVIDENCE")
    ab_contract = json.loads(ab_contract_path.read_text(encoding="utf-8"))
    source_sha256 = _sha256(source)
    if (
        str(Path(ab_contract["source_trunk_checkpoint"]).resolve()) != str(source)
        or str(ab_contract["source_trunk_checkpoint_sha256"]) != source_sha256
    ):
        raise RuntimeError("FIXED64_HEAD_C_SOURCE_DOES_NOT_MATCH_AB")
    source_payload = torch.load(source, map_location="cpu", weights_only=False)
    if source_payload.get("component") != "static_trunk":
        raise RuntimeError("HEAD_C_SOURCE_MUST_BE_STATIC_TRUNK_COMPONENT")
    if _checkpoint_value(source_payload, "static_architecture_id") != TARGET_ARCHITECTURE:
        raise RuntimeError("HEAD_C_SOURCE_ARCHITECTURE_MISMATCH")
    if _checkpoint_value(source_payload, "static_training_objective_id") != SOURCE_OBJECTIVE:
        raise RuntimeError("HEAD_C_SOURCE_OBJECTIVE_MISMATCH")

    state = json.loads(state_path.read_text(encoding="utf-8"))
    base_command = state.get("cmd")
    if not isinstance(base_command, list) or not base_command:
        raise RuntimeError("SOURCE_STATE_CMD_IS_NOT_A_NONEMPTY_LIST")
    base_command = [str(token) for token in base_command]

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root_suffix = "headc_pf_joint" if pairformer_joint else "headc"
    root = Path(args.output_root).expanduser().resolve() / f"static_v6c_workspace8_fixed64_{root_suffix}_{stamp}"
    manifest_path = root / "fixed64_training_manifest.json"
    module = _load_entry()
    command, parsed = _build_arm_command(
        base_command=base_command,
        module=module,
        source_checkpoint=source,
        source_sha256=source_sha256,
        manifest=manifest_path,
        outdir=root / arm_name,
        component_root=Path(args.component_checkpoint_root).expanduser().resolve(),
        optimizer_steps=args.optimizer_steps,
        batch_size=args.batch_size,
        grad_accum_steps=args.grad_accum_steps,
        seed=args.seed,
        head_lr=args.head_lr,
        rank_weight=0.0,
        overlay=overlay,
        target_objective=target_objective,
        head_variant="capacity_upper_bound_v1",
        allow_head_shape_migration=True,
        expected_stage=expected_stage,
        component_run_name=f"{root.name}__{arm_name}",
        extra_overrides=extra_overrides,
    )
    if pairformer_joint:
        lr_contract = {
            "lr_mult_static_trunk": 0.0,
            "lr_mult_static_trunk_reused_intra": 0.0,
            "lr_mult_static_trunk_reused_global": 0.0,
            "lr_mult_static_trunk_reused_sparse": 0.0,
            "lr_mult_static_trunk_reused_pairformer": pairformer_multiplier,
            "lr_mult_static_workspace8_head": 1.0,
            "lr_mult_static_trunk_new_global_mixer": 0.0,
            "lr_mult_static_trunk_new_pairformer_tail": pairformer_multiplier,
            "lr_mult_static_trunk_new_global_recycle": 0.0,
            "lr_mult_static_trunk_new": 0.0,
            "lr_mult_static_fusion": 0.0,
            "lr_mult_other": 0.0,
        }
        lr_mismatch = {
            key: {"expected": expected, "actual": getattr(parsed, key)}
            for key, expected in lr_contract.items()
            if abs(float(getattr(parsed, key)) - float(expected)) > 1e-12
        }
        if lr_mismatch:
            raise RuntimeError(
                "FIXED64_HEAD_C_PF_JOINT_LR_CONTRACT_MISMATCH:"
                + json.dumps(lr_mismatch, sort_keys=True)
            )
    contract = {
        "contract": "static-v6c-workspace8-fixed64-headc-probe-v2",
        "probe_mode": probe_mode,
        "arm_name": arm_name,
        "source_trunk_checkpoint": str(source),
        "source_trunk_checkpoint_sha256": source_sha256,
        "source_state": str(state_path),
        "ab_experiment_root": str(ab_root),
        "ab_experiment_contract_sha256": _sha256(ab_contract_path),
        "matched_ab_inputs": {name: {"path": str(path), "sha256": _sha256(path)} for name, path in required_ab.items()},
        "head": {
            "variant": "capacity_upper_bound_v1",
            "layers": [160, 512, 256, 128, 1],
            "parameter_n": 247105,
            "pointwise_only": True,
            "diagnostic_not_production_default": True,
        },
        "optimizer_steps": int(args.optimizer_steps),
        "epochs": int(parsed.epochs),
        "effective_global_batch": 4,
        "head_lr": float(args.head_lr),
        "seed": int(args.seed),
        "physical_gpus": devices,
        "pf_z_detached": not pairformer_joint,
        "pairformer_trainable": pairformer_joint,
        "pairformer_lr": float(args.pairformer_lr) if pairformer_joint else 0.0,
        "nonhead_trunk_frozen": not pairformer_joint,
        "allowed_trainable_prefixes": (
            ["static_trunk.workspace8_pair_head.", "static_trunk.local_pairformer.", "static_trunk.local_pairformer_bridge_scale"]
            if pairformer_joint
            else ["static_trunk.workspace8_pair_head."]
        ),
        "ranking_loss_weight": 0.0,
        "command": command,
    }
    print(json.dumps(contract, indent=2, ensure_ascii=False), flush=True)
    print("[FIXED64_HEAD_C_PREFLIGHT_PASS]", flush=True)
    if args.dry_run:
        print("[DRY_RUN_NO_OUTPUT_CREATED]", flush=True)
        return 0
    if root.exists():
        raise FileExistsError(root)

    (root / arm_name).mkdir(parents=True)
    shutil.copy2(required_ab["training_manifest"], manifest_path)
    shutil.copy2(required_ab["eval_manifest"], root / "fixed64_eval_manifest.jsonl")
    shutil.copy2(required_ab["source_replay"], root / "fixed64_source_replay_rows.jsonl")
    shutil.copy2(required_ab["baseline"], root / "source_baseline_and_oracle.json")
    _write_json(root / "experiment_contract.json", contract)

    train_log = (root / arm_name / "run.log").open("w", encoding="utf-8")
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(devices)
    env["PYTHONPATH"] = f"{PROJECT}:{env.get('PYTHONPATH', '')}"
    env["PYTHONUNBUFFERED"] = "1"
    process = subprocess.Popen(command, cwd=PROJECT, env=env, stdout=train_log, stderr=subprocess.STDOUT)
    print(f"[FIXED64_HEAD_C_LAUNCH] physical_gpus={','.join(devices)} pid={process.pid}", flush=True)
    try:
        _wait(process, root=root, label="train", arm_name=arm_name)
    finally:
        train_log.close()

    checkpoint = _latest_trunk(root / arm_name)
    replay_output = root / arm_name / "fixed64_post_replay"
    replay_command = _replay_command(
        checkpoint,
        root / "fixed64_eval_manifest.jsonl",
        roots,
        replay_output,
        ",".join(devices),
    )
    replay_log = (root / arm_name / "fixed64_post_replay.log").open("w", encoding="utf-8")
    replay = subprocess.Popen(replay_command, cwd=PROJECT, env=env, stdout=replay_log, stderr=subprocess.STDOUT)
    try:
        _wait(replay, root=root, label="post_replay", arm_name=arm_name)
    finally:
        replay_log.close()

    audit_log = root / "fixed64_headc_audit.log"
    with audit_log.open("w", encoding="utf-8") as handle:
        audit = subprocess.run(
            [sys.executable, str(AUDIT_ENTRY), "--experiment-root", str(root)],
            cwd=PROJECT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    if audit.returncode != 0:
        raise RuntimeError(f"FIXED64_HEAD_C_AUDIT_FAILED:rc={audit.returncode}:log={audit_log}")
    archive, sha_path = _package(root, arm_name=arm_name)
    print(f"[FIXED64_HEAD_C_COMPLETE] {root}", flush=True)
    print(f"[AUDIT] {root / 'fixed64_headc_audit.json'}", flush=True)
    print(f"[ARCHIVE] {archive}", flush=True)
    print(f"[SHA256] {sha_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
