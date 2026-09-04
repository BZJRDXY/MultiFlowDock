#!/usr/bin/env python3
"""Launch checkpoint-compatible Static V5 Rank-1 Stage-3A calibration.

The source run command is reused so cache roots, strict clean-seed contracts,
sampler settings, and inactive objectives stay identical. Stage-3A overrides
only the loss distribution, optimizer/counter resume semantics, and short-run
budget. The first attempt is a model-only warm start; automatic OOM restarts
resume exactly from checkpoints produced inside the new output directory.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime

import torch


EXPECTED_ARCHITECTURE = (
    "global_distogram_v5_global_belief_"
    "recycle3_pairformer6_endpoint_contract_v5"
)
DEFAULT_SOURCE_CHECKPOINT = Path(
    "/home/dataset-local/data_local/wuzheyu/outputs/"
    "static_trunk_v5_rdkitmin_clean2root_2gpu23_accum2_lrHalf_"
    "timed_from_run4_to_E10_run1/ckpt_interrupt_E5_S72629.pt"
)
OUTPUT_ROOT = Path("/home/dataset-local/data_local/wuzheyu/outputs")


def _replace_scalar(cmd: list[str], name: str, value: object) -> list[str]:
    cleaned: list[str] = []
    i = 0
    while i < len(cmd):
        token = cmd[i]
        if token == name:
            if i + 1 >= len(cmd):
                raise RuntimeError(f"Malformed source command: {name} has no value")
            i += 2
            continue
        if token.startswith(name + "="):
            i += 1
            continue
        cleaned.append(token)
        i += 1
    cleaned.extend([name, str(value)])
    return cleaned


def _set_nproc(cmd: list[str], world_size: int) -> list[str]:
    found = False
    out = list(cmd)
    for i, token in enumerate(out):
        if token.startswith("--nproc_per_node="):
            out[i] = f"--nproc_per_node={world_size}"
            found = True
        elif token == "--nproc_per_node" and i + 1 < len(out):
            out[i + 1] = str(world_size)
            found = True
    if not found:
        raise RuntimeError("Source command has no --nproc_per_node")
    return out


def _checkpoint_architecture(checkpoint: dict) -> str:
    cfg = checkpoint.get("cfg", {})
    if not isinstance(cfg, dict):
        cfg = {}
    return str(
        checkpoint.get("static_architecture_id")
        or cfg.get("static_architecture_id")
        or ""
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        default=DEFAULT_SOURCE_CHECKPOINT,
    )
    parser.add_argument("--outdir", type=Path, default=None)
    parser.add_argument("--cuda-visible-devices", default="2,3")
    parser.add_argument("--world-size", type=int, default=2)
    parser.add_argument(
        "--steps-per-epoch",
        type=int,
        default=2000,
        help="Microsteps per rank; with accum=2 this is 1000 optimizer updates.",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.666666667e-6)
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    project = Path(__file__).resolve().parents[1]
    python = Path(sys.executable).resolve()
    os.environ["PYTHONPATH"] = f"{project}:{os.environ.get('PYTHONPATH', '')}"
    os.environ["PYTHONUNBUFFERED"] = "1"
    source_checkpoint = args.source_checkpoint.resolve()
    source_run = source_checkpoint.parent
    source_state = source_run / "auto_resume_state.json"
    source_blacklist = source_run / "auto_oom_blacklist.txt"
    stage3_config = project / "configs/train_coflowdock_static_trunk_rank1_stage3a.yaml"
    wrapper_script = project / "scripts/train_auto_oom_resume.py"

    devices = [item.strip() for item in args.cuda_visible_devices.split(",") if item.strip()]
    if len(devices) != args.world_size:
        raise RuntimeError(
            f"CUDA_VISIBLE_DEVICES has {len(devices)} entries but world_size={args.world_size}"
        )
    if args.steps_per_epoch <= 0 or args.epochs <= 0 or args.grad_accum_steps <= 0:
        raise RuntimeError("epochs, steps_per_epoch, and grad_accum_steps must be positive")
    for required in (source_checkpoint, source_state, stage3_config, wrapper_script):
        if not required.is_file():
            raise FileNotFoundError(required)

    subprocess.run(
        [
            str(python),
            "-m",
            "compileall",
            "-q",
            str(project / "multiflowdock"),
            str(project / "scripts"),
        ],
        cwd=project,
        check=True,
    )
    subprocess.run(
        [str(python), str(project / "scripts/check_static_trunk_training_contracts.py")],
        cwd=project,
        check=True,
    )
    print("[PREFLIGHT_PASS] compileall + Static training contracts", flush=True)

    checkpoint = torch.load(source_checkpoint, map_location="cpu", weights_only=False)
    architecture = _checkpoint_architecture(checkpoint)
    if architecture != EXPECTED_ARCHITECTURE:
        raise RuntimeError(
            f"Stage-3A requires {EXPECTED_ARCHITECTURE}, got {architecture!r}"
        )
    if "model" not in checkpoint:
        raise RuntimeError(f"Source checkpoint has no model state: {source_checkpoint}")

    state = json.loads(source_state.read_text(encoding="utf-8"))
    cmd = [str(item) for item in state.get("cmd", [])]
    if not cmd:
        raise RuntimeError(f"Source wrapper state has no child command: {source_state}")
    cmd = _set_nproc(cmd, args.world_size)
    cmd.extend(["--config", str(stage3_config)])

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = args.outdir
    if outdir is None:
        gpu_tag = args.cuda_visible_devices.replace(",", "")
        outdir = OUTPUT_ROOT / (
            "static_trunk_v5_rdkitmin_rank1_stage3a_"
            f"{args.world_size}gpu{gpu_tag}_accum{args.grad_accum_steps}_"
            f"from_E5S72629_{stamp}"
        )
    outdir = outdir.resolve()
    try:
        outdir.relative_to(OUTPUT_ROOT)
    except ValueError as exc:
        raise RuntimeError(f"OUTDIR must stay under {OUTPUT_ROOT}: {outdir}") from exc
    if outdir.exists():
        raise FileExistsError(f"Refusing to reuse existing Stage-3A OUTDIR: {outdir}")
    outdir.mkdir(parents=True)
    blacklist = outdir / "auto_oom_blacklist.txt"
    if source_blacklist.is_file():
        shutil.copyfile(source_blacklist, blacklist)
    else:
        blacklist.write_text("", encoding="utf-8")
    initial_excluded_ids = {
        line.split("#", 1)[0].strip()
        for line in blacklist.read_text(encoding="utf-8").splitlines()
        if line.split("#", 1)[0].strip()
    }
    max_auto_exclude = max(500, len(initial_excluded_ids) + 200)

    overrides = {
        "--outdir": outdir,
        "--sample_exclude_ids_file": blacklist,
        "--sample_refresh_on_resume": 1,
        "--graceful_stop_file": outdir / "graceful_stop.request",
        "--graceful_stop_check_every_optimizer_steps": 1,
        "--resume": source_checkpoint,
        "--resume_exact_within_epoch": 0,
        "--resume_load_optimizer": 0,
        "--resume_load_scaler": 0,
        "--resume_reset_optimizer_if_partial": 1,
        "--resume_reset_epoch_counter": 1,
        "--resume_keep_step_counters": 0,
        "--resume_override_optimizer_lrs_from_config": 0,
        "--resume_epoch_override": -1,
        "--resume_completed_steps_in_epoch_override": -1,
        "--static_arch_migration": 0,
        "--static_arch_migration_reset_epoch_counter": 0,
        "--static_arch_migration_reset_all_counters": 0,
        "--epochs": args.epochs,
        "--epochs_add": 0,
        "--steps_per_epoch": args.steps_per_epoch,
        "--batch_size": 1,
        "--grad_accum_steps": args.grad_accum_steps,
        "--lr": args.lr,
        "--optimizer_state_cpu_offload": 0,
        "--static_ligand_seed_source": "rdkit_min_energy_sidecar",
        "--static_require_min_energy_seed": 1,
        "--static_min_energy_seed_full_preflight": 1,
        "--w_static_distance": 0.50,
        "--static_distance_pairformer_refine_weight": 0.25,
        "--static_distance_pairformer_refine_warmup_updates": 0,
        "--static_distance_pairformer_refine_ramp_updates": 0,
        "--static_distance_sparse_refine_weight": 0.25,
        "--static_distance_sparse_refine_warmup_updates": 0,
        "--static_distance_sparse_refine_ramp_updates": 0,
        "--w_static_anchor_route": 0.08,
        "--w_static_center": 0.02,
        "--w_static_rank": 0.01,
        "--w_static_top1_rank": 0.15,
        "--static_top1_rank_margin": 0.50,
        "--lr_mult_static_trunk": 1.0,
        "--lr_mult_static_trunk_reused_intra": 0.50,
        "--lr_mult_static_trunk_reused_global": 1.00,
        "--lr_mult_static_trunk_reused_sparse": 0.50,
        "--lr_mult_static_trunk_reused_pairformer": 0.50,
        "--lr_mult_static_trunk_new": 1.00,
        "--lr_mult_static_trunk_new_global_mixer": 1.00,
        "--lr_mult_static_trunk_new_pairformer_tail": 0.50,
        "--lr_mult_static_trunk_new_global_recycle": 1.00,
        "--static_v5_new_module_warmup_updates": 0,
        "--save_every_epoch": 1,
        "--save_every_steps": 250,
        "--save_latest_every_steps": 1,
        "--save_safe_latest_every_steps": 1,
        "--save_optimizer_in_step_ckpt": 1,
        "--save_scaler_in_step_ckpt": 1,
        "--save_rng_state_in_ckpt": 1,
        "--log_every": 1,
        "--detail_log_every": 10,
    }
    for name, value in overrides.items():
        cmd = _replace_scalar(cmd, name, value)

    launch_manifest = {
        "schema": "coflowdock_static_rank1_stage3a_launch_v1",
        "source_checkpoint": str(source_checkpoint),
        "source_architecture": architecture,
        "source_global_step": checkpoint.get("global_step"),
        "source_optimizer_step": checkpoint.get("optimizer_step"),
        "source_optimizer_restored": False,
        "source_scaler_restored": False,
        "stage3_config": str(stage3_config),
        "cuda_visible_devices": args.cuda_visible_devices,
        "world_size": args.world_size,
        "batch_size_per_rank": 1,
        "grad_accum_steps": args.grad_accum_steps,
        "effective_batch": args.world_size * args.grad_accum_steps,
        "epochs": args.epochs,
        "steps_per_epoch_per_rank": args.steps_per_epoch,
        "planned_optimizer_updates": (
            args.epochs * args.steps_per_epoch // args.grad_accum_steps
        ),
        "initial_blacklist_n": len(initial_excluded_ids),
        "max_auto_exclude": max_auto_exclude,
        "outdir": str(outdir),
        "child_cmd": cmd,
    }
    (outdir / "stage3a_launch_manifest.json").write_text(
        json.dumps(launch_manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    os.environ["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    print(f"[SOURCE_CHECKPOINT] {source_checkpoint}", flush=True)
    print(f"[SOURCE_ARCHITECTURE] {architecture}", flush=True)
    print("[RESUME_MODE] model-only warm start; optimizer/scaler/counters reset", flush=True)
    print(f"[GPU] {args.cuda_visible_devices} world_size={args.world_size}", flush=True)
    print(
        f"[BUDGET] epochs={args.epochs} microsteps/rank={args.steps_per_epoch} "
        f"planned_optimizer_updates={launch_manifest['planned_optimizer_updates']}",
        flush=True,
    )
    print(f"[OUTDIR] {outdir}", flush=True)

    wrapper = [
        str(python),
        str(wrapper_script),
        "--outdir",
        str(outdir),
        "--auto-oom-blacklist",
        "1",
        "--blacklist-file",
        str(blacklist),
        "--max-restarts",
        "50",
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
        str(args.epochs),
        "--sample-refresh-on-resume",
        "1",
        "--graceful-stop-on-signal",
        "1",
        "--",
        *cmd,
    ]
    os.chdir(project)
    os.execv(str(python), wrapper)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
