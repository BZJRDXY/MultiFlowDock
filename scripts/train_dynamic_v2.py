from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path


PINNED_EQUIFORMER_V3_COMMIT = "a7300c58df683dc99cb48027d5bfd4c887486c48"
stop_requested = False


def _signal_handler(_signum, _frame):
    global stop_requested
    stop_requested = True


def _activate_upstream(root: Path) -> str:
    root = root.resolve()
    marker = root / "PINNED_UPSTREAM_COMMIT.txt"
    if (root / ".git").exists() and shutil.which("git"):
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
    elif marker.is_file():
        commit = marker.read_text(encoding="utf-8").strip()
    else:
        raise RuntimeError("DYNAMIC_V2_EQUIFORMER_COMMIT_UNVERIFIABLE")
    if commit != PINNED_EQUIFORMER_V3_COMMIT:
        raise RuntimeError(f"DYNAMIC_V2_EQUIFORMER_COMMIT_MISMATCH:{commit}")
    sys.path[:0] = [str(root), str(root / "packages/fairchem-core/src")]
    return commit


def _move(obj, device):
    import torch
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in obj.items()}


def _load_initial_weights(model, checkpoint_path: Path) -> dict[str, object]:
    """Strictly reuse current weights or perform one documented scoped migration."""
    import torch
    from multiflowdock.dynamic_v2.contracts import (
        DYNAMIC_V2_ARCHITECTURE_ID, GEOMETRIC_DYNAMIC_V2_ARCHITECTURE_ID,
        LEGACY_DYNAMIC_V2_ARCHITECTURE_ID,
        DYNAMIC_V2_PROTEIN_STATE_PROTOCOL,
    )

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or payload.get("component") != "dynamic_denoiser":
        raise ValueError("DYNAMIC_V2_INIT_CHECKPOINT_COMPONENT_INVALID")
    raw_source = payload.get("model")
    if not isinstance(raw_source, dict):
        raise ValueError("DYNAMIC_V2_INIT_CHECKPOINT_MODEL_MISSING")
    source = {}
    for key, value in raw_source.items():
        name = str(key)[len("module."):] if str(key).startswith("module.") else str(key)
        if name in source:
            raise ValueError(f"DYNAMIC_V2_INIT_CHECKPOINT_DUPLICATE:{name}")
        source[name] = value
    source_architecture = payload.get("architecture_id")
    if source_architecture is None and isinstance(payload.get("cfg"), dict):
        source_architecture = payload["cfg"].get("architecture_id")
    source_protocol = payload.get("training_protein_state_protocol")
    source_commit = payload.get("equiformer_v3_upstream_commit")
    if source_protocol != DYNAMIC_V2_PROTEIN_STATE_PROTOCOL:
        raise ValueError(f"DYNAMIC_V2_INIT_SOURCE_STATE_PROTOCOL:{source_protocol}")
    if source_commit != PINNED_EQUIFORMER_V3_COMMIT:
        raise ValueError(f"DYNAMIC_V2_INIT_SOURCE_UPSTREAM:{source_commit}")
    provenance = {
        "source_checkpoint": str(checkpoint_path.resolve()),
        "source_training_protein_state_protocol": source_protocol,
        "source_equiformer_v3_upstream_commit": source_commit,
        "source_protein_source_policy": payload.get("protein_source_policy", "exact_apo"),
        "source_ligand_endpoint_target_policy": payload.get(
            "ligand_endpoint_target_policy", "measured_holo_minus_seed_v1"
        ),
    }

    if source_architecture == DYNAMIC_V2_ARCHITECTURE_ID:
        model.load_state_dict(source, strict=True)
        return {
            **provenance,
            "mode": "same-architecture-weights-only",
            "source_architecture_id": source_architecture,
            "target_architecture_id": DYNAMIC_V2_ARCHITECTURE_ID,
            "loaded_tensor_n": len(source),
            "rebuilt_prefixes": [],
            "frame_input_columns_reused": 11,
        }
    if source_architecture == GEOMETRIC_DYNAMIC_V2_ARCHITECTURE_ID:
        rebuilt_prefixes = ("lig_rotation_head.", "prot_chi_head.")
        for prefix in rebuilt_prefixes:
            if not any(key.startswith(prefix) for key in source):
                raise ValueError(
                    f"DYNAMIC_V2_INIT_SOURCE_REBUILT_PREFIX_MISSING:{prefix[:-1]}"
                )
        target = model.state_dict()
        reused = 0
        for key, value in target.items():
            if key.startswith(rebuilt_prefixes):
                continue
            if key not in source:
                raise ValueError(f"DYNAMIC_V2_INIT_UNAUTHORIZED_MISSING:{key}")
            if tuple(source[key].shape) != tuple(value.shape):
                raise ValueError(f"DYNAMIC_V2_INIT_UNAUTHORIZED_SHAPE:{key}")
            target[key] = source[key]
            reused += 1
        unexpected = [
            key for key in source
            if not key.startswith(rebuilt_prefixes) and key not in target
        ]
        if unexpected:
            raise ValueError(
                f"DYNAMIC_V2_INIT_UNAUTHORIZED_UNEXPECTED:{unexpected[:8]}"
            )
        model.load_state_dict(target, strict=True)
        return {
            **provenance,
            "mode": "geometric-v2-to-angular-v3-two-head-weights-only",
            "source_architecture_id": source_architecture,
            "target_architecture_id": DYNAMIC_V2_ARCHITECTURE_ID,
            "loaded_tensor_n": reused,
            "rebuilt_prefixes": [prefix[:-1] for prefix in rebuilt_prefixes],
            "frame_input_columns_reused": 11,
        }
    if source_architecture != LEGACY_DYNAMIC_V2_ARCHITECTURE_ID:
        raise ValueError(
            f"DYNAMIC_V2_INIT_CHECKPOINT_ARCHITECTURE_UNSUPPORTED:{source_architecture}"
        )

    rebuilt_prefixes = (
        "lig_rotation_head.",
        "prot_frame_translation_head.",
        "prot_frame_rotation_head.",
        "prot_chi_head.",
    )
    target = model.state_dict()
    reused = 0
    for key, value in target.items():
        if key == "frame_vector_input.weight" or key.startswith(rebuilt_prefixes):
            continue
        if key not in source:
            raise ValueError(f"DYNAMIC_V2_INIT_UNAUTHORIZED_MISSING:{key}")
        if tuple(source[key].shape) != tuple(value.shape):
            raise ValueError(f"DYNAMIC_V2_INIT_UNAUTHORIZED_SHAPE:{key}")
        target[key] = source[key]
        reused += 1
    unexpected = [
        key for key in source
        if key != "frame_vector_input.weight"
        and not key.startswith(rebuilt_prefixes)
        and key not in target
    ]
    if unexpected:
        raise ValueError(f"DYNAMIC_V2_INIT_UNAUTHORIZED_UNEXPECTED:{unexpected[:8]}")
    old_frame = source.get("frame_vector_input.weight")
    new_frame = target["frame_vector_input.weight"].clone()
    if (not torch.is_tensor(old_frame)
            or tuple(old_frame.shape) != (new_frame.shape[0], 7)
            or new_frame.shape[1] != 11):
        raise ValueError("DYNAMIC_V2_INIT_FRAME_INPUT_MIGRATION_SHAPE")
    new_frame[:, :7].copy_(old_frame.to(new_frame))
    new_frame[:, 7:].zero_()
    target["frame_vector_input.weight"] = new_frame
    model.load_state_dict(target, strict=True)
    return {
        **provenance,
        "mode": "legacy-v1-to-v2-scoped-weights-only",
        "source_architecture_id": source_architecture,
        "target_architecture_id": DYNAMIC_V2_ARCHITECTURE_ID,
        "loaded_tensor_n": reused + 1,
        "rebuilt_prefixes": [prefix[:-1] for prefix in rebuilt_prefixes],
        "frame_input_columns_reused": 7,
        "frame_input_columns_zero_initialized": 4,
    }


class PTDatasetView:
    """Module-level so DataLoader spawn workers can pickle the dataset."""

    def __init__(self, root):
        from multiflowdock.data_v2.contracts import BuildProfile
        from multiflowdock.data_v2.loader import StrictPTV2Loader
        self.loader = StrictPTV2Loader(root, profile=BuildProfile.GENERATOR_TRAINING)

    def __len__(self):
        return len(self.loader)

    def __getitem__(self, index):
        return self.loader.load_index(index)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pt-root", action="append", required=True)
    ap.add_argument("--equiformer-root", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--component-checkpoint-root", required=True)
    ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--prefetch-factor", type=int, default=2)
    ap.add_argument("--cpu-threads", type=int, default=4)
    ap.add_argument("--activation-checkpointing", type=int, choices=(0, 1), default=1)
    ap.add_argument("--activation-cpu-offload", type=int, choices=(0, 1), default=0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--coordinate-aux-weight", type=float, default=0.0)
    ap.add_argument(
        "--time-sampling-policy",
        choices=("startup_mixture_v1", "uniform_v1"),
        default="startup_mixture_v1",
    )
    ap.add_argument(
        "--init-checkpoint",
        help="Denoiser-only weights initialization; this is never exact resume",
    )
    ap.add_argument("--protein-source-policy", choices=("apo_near_v1", "exact_apo"),
                    default="apo_near_v1")
    ap.add_argument(
        "--ligand-endpoint-target-policy",
        choices=("measured_holo_minus_seed_v1", "best_legal_reachable_v1"),
        default="measured_holo_minus_seed_v1",
        help=(
            "Legacy measured-angle endpoint, or strict per-sample selection of the "
            "stored legal reachable witness. Existing commands keep legacy behavior."
        ),
    )
    ap.add_argument("--seed", type=int, default=20260907)
    ap.add_argument("--save-every-steps", type=int, default=2000)
    ap.add_argument("--max-steps", type=int, default=0, help="0 means natural full epochs; positive is smoke/overfit only")
    ap.add_argument("--sample-limit", type=int, default=0,
                    help="positive selects the first N samples for an explicit smoke/overfit run")
    args = ap.parse_args()
    if args.cpu_threads < 1 or args.prefetch_factor < 1:
        raise ValueError("DYNAMIC_V2_CPU_PIPELINE_CONFIG_INVALID")
    if args.coordinate_aux_weight != 0:
        raise ValueError("DYNAMIC_V2_COORDINATE_AUX_REQUIRES_CONSTRAINED_ROLLOUT")
    os.environ.setdefault("OMP_NUM_THREADS", str(args.cpu_threads))
    os.environ.setdefault("MKL_NUM_THREADS", str(args.cpu_threads))
    upstream_commit = _activate_upstream(Path(args.equiformer_root))
    init_checkpoint = Path(args.init_checkpoint).resolve() if args.init_checkpoint else None
    if init_checkpoint is not None and not init_checkpoint.is_file():
        raise FileNotFoundError(init_checkpoint)

    import torch
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from torch.utils.data import ConcatDataset, DataLoader, DistributedSampler, Subset
    from multiflowdock.data_v2.collate import collate_strict_pt_v2
    from multiflowdock.dynamic_v2.contracts import DynamicV2Config
    from multiflowdock.dynamic_v2.loss import DynamicV2LossConfig, dynamic_v2_flow_loss
    from multiflowdock.dynamic_v2.evaluation import (
        inter_residue_covalent_metrics,
        velocity_amplitude_alignment,
    )
    from multiflowdock.dynamic_v2.model import DynamicV2Denoiser
    from multiflowdock.dynamic_v2.state import (
        build_fm_training_state, build_true_pocket_training_mask, PROTEIN_SOURCE_NOISE,
    )

    distributed = "RANK" in os.environ
    if distributed:
        dist.init_process_group("nccl")
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda": torch.cuda.set_device(device)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed + rank)
    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    outdir = Path(args.outdir).resolve()
    component_base = Path(args.component_checkpoint_root).resolve()
    outputs = Path("/home/dataset-local/data_local/wuzheyu/outputs").resolve()
    if (not outdir.is_relative_to(outputs) or outdir == outputs
            or component_base != outputs / "ckpt"
            or outdir.is_relative_to(component_base)):
        raise ValueError("DYNAMIC_V2_OUTPUT_SCOPE_INVALID")
    component_root = component_base / "denoiser" / outdir.name
    if rank == 0:
        outdir.mkdir(parents=True, exist_ok=False)
        component_root.mkdir(parents=True, exist_ok=True)
    if distributed: dist.barrier()

    dataset = ConcatDataset([PTDatasetView(root) for root in args.pt_root])
    if args.sample_limit > 0:
        if args.max_steps <= 0:
            raise ValueError("DYNAMIC_V2_SAMPLE_LIMIT_REQUIRES_MAX_STEPS")
        if args.sample_limit > len(dataset):
            raise ValueError("DYNAMIC_V2_SAMPLE_LIMIT_EXCEEDS_DATASET")
        dataset = Subset(dataset, range(args.sample_limit))
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, shuffle=True,
                                 seed=args.seed, drop_last=False) if distributed else None
    loader_kwargs = {
        "batch_size": args.batch_size,
        "sampler": sampler,
        "shuffle": sampler is None,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_strict_pt_v2,
        "persistent_workers": args.num_workers > 0,
    }
    if args.num_workers > 0:
        loader_kwargs.update(
            prefetch_factor=args.prefetch_factor,
            multiprocessing_context="spawn",
        )
    loader = DataLoader(dataset, **loader_kwargs)
    probe = next(iter(loader))
    cfg = DynamicV2Config(
        lig_atom_feat_dim=int(probe.inputs["lig_atom_feat"].shape[-1]),
        prot_res_feat_dim=int(probe.inputs["prot_res_feat"].shape[-1]),
        prot_atom_feat_dim=int(probe.inputs["prot_atom_feat"].shape[-1]),
        esm_dim=int(probe.inputs["esm_res_emb"].shape[-1]),
        activation_checkpointing=bool(args.activation_checkpointing),
    )
    model = DynamicV2Denoiser(cfg).to(device)
    initialization = (
        _load_initial_weights(model, init_checkpoint)
        if init_checkpoint is not None else {
            "mode": "fresh-random-initialization",
            "source_architecture_id": None,
            "target_architecture_id": cfg.architecture_id,
        }
    )
    budget = model.parameter_budget()
    if not budget["within_70_80m"]:
        raise RuntimeError(f"DYNAMIC_V2_PARAMETER_BUDGET_FAILED:{budget}")
    # Optional context adapters may be absent from this forward graph.  They
    # must not leave the DDP reducer waiting for nonexistent gradients.
    train_model = DistributedDataParallel(model, device_ids=[local_rank],
                                          find_unused_parameters=True) if distributed else model
    optimizer = torch.optim.AdamW(train_model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_cfg = DynamicV2LossConfig(coordinate_aux=args.coordinate_aux_weight)
    global_step = 0
    time_bucket_counts = torch.zeros(3, dtype=torch.long, device=device)
    head_prefixes = (
        "lig_translation_head", "lig_rotation_head", "lig_torsion_head",
        "prot_frame_translation_head", "prot_frame_rotation_head", "prot_chi_head",
    )

    def save_checkpoint(name: str, reason: str) -> Path | None:
        if rank != 0: return None
        core = train_model.module if distributed else train_model
        payload = {
            "checkpoint_format": "coflowdock-training-component-v1",
            "component_contract": "coflowdock-training-component-v1",
            "component": "dynamic_denoiser",
            "checkpoint_scope": "denoiser-only",
            "weights_only": True,
            "architecture_id": cfg.architecture_id,
            "training_protein_state_protocol": cfg.protein_state_protocol,
            "equiformer_v3_upstream_commit": upstream_commit,
            "model": core.state_dict(), "cfg": asdict(cfg),
            "global_step": global_step, "save_reason": reason,
            "initialization": initialization,
            "time_sampling_policy": args.time_sampling_policy,
            "protein_source_policy": args.protein_source_policy,
            "ligand_endpoint_target_policy": args.ligand_endpoint_target_policy,
            "protein_source_noise": PROTEIN_SOURCE_NOISE if args.protein_source_policy == "apo_near_v1" else None,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "pt_roots": [str(Path(x).resolve()) for x in args.pt_root],
        }
        path = outdir / name.replace("denoiser__", "denoiser__denoiser-only__", 1)
        torch.save(payload, path)
        return path

    def publish_component(saved: Path | None) -> Path | None:
        if rank != 0 or saved is None:
            return None
        destination = component_root / saved.name
        shutil.copy2(saved, destination)
        return destination

    if rank == 0:
        (outdir / "run_config.json").write_text(json.dumps({
            "args": vars(args), "dynamic_config": asdict(cfg),
            "parameter_budget": budget, "world_size": world,
            "optimizer_fresh": True, "static_context": None,
            "initialization": initialization,
            "time_sampling_policy": args.time_sampling_policy,
            "protein_source_policy": args.protein_source_policy,
            "ligand_endpoint_target_policy": args.ligand_endpoint_target_policy,
            "protein_source_noise": PROTEIN_SOURCE_NOISE if args.protein_source_policy == "apo_near_v1" else None,
            "pocket_source": "target-derived training curriculum",
            "activation_cpu_offload": bool(args.activation_cpu_offload),
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(
            "[DYNAMIC_V2_INITIALIZATION] "
            + json.dumps(initialization, sort_keys=True),
            flush=True,
        )
        print(f"[DYNAMIC_V2_START] samples={len(dataset)} world={world} budget={budget}", flush=True)

    finished = False
    try:
        for epoch in range(args.epochs):
            if sampler is not None: sampler.set_epoch(epoch)
            for packed in loader:
                measure_step = rank == 0 and (global_step + 1) % 10 == 0
                if measure_step and device.type == "cuda":
                    torch.cuda.synchronize(device)
                    torch.cuda.reset_peak_memory_stats(device)
                step_started = time.perf_counter()
                inputs = _move(packed.inputs, device)
                if packed.targets is None: raise RuntimeError("DYNAMIC_V2_TRAIN_TARGETS_MISSING")
                targets = _move(packed.targets, device)
                pocket = build_true_pocket_training_mask(inputs, targets)
                state, teacher = build_fm_training_state(
                    inputs, targets, pocket,
                    time_sampling_policy=args.time_sampling_policy,
                    protein_source_policy=args.protein_source_policy,
                    ligand_endpoint_target_policy=args.ligand_endpoint_target_policy,
                )
                if rank == 0:
                    time_bucket_counts += torch.stack((
                        (state.t == 0).sum(),
                        ((state.t > 0) & (state.t <= .05)).sum(),
                        (state.t > .05).sum(),
                    ))
                optimizer.zero_grad(set_to_none=True)
                core_model = train_model.module if distributed else train_model
                head_before = ({
                    name: parameter.detach().clone()
                    for name, parameter in core_model.named_parameters()
                    if name.startswith(head_prefixes)
                } if measure_step else {})
                offload_context = (
                    torch.autograd.graph.save_on_cpu(pin_memory=True)
                    if args.activation_cpu_offload and device.type == "cuda"
                    else nullcontext()
                )
                with offload_context:
                    with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                        enabled=device.type == "cuda"):
                        pred = train_model(inputs, state, pocket)
                        loss, terms = dynamic_v2_flow_loss(
                            pred, teacher, targets, loss_cfg, inputs=inputs, state=state
                        )
                loss.backward()
                head_grad_norm = {}
                if measure_step:
                    for prefix in head_prefixes:
                        squared = sum(
                            float(parameter.grad.detach().float().square().sum())
                            for name, parameter in core_model.named_parameters()
                            if name.startswith(prefix + ".") and parameter.grad is not None
                        )
                        head_grad_norm[prefix] = squared ** .5
                grad_norm = torch.nn.utils.clip_grad_norm_(train_model.parameters(), args.grad_clip,
                                                          error_if_nonfinite=True)
                optimizer.step()
                head_update_norm = {}
                if measure_step:
                    for prefix in head_prefixes:
                        squared = sum(
                            float((parameter.detach() - head_before[name]).float().square().sum())
                            for name, parameter in core_model.named_parameters()
                            if name.startswith(prefix + ".")
                        )
                        head_update_norm[prefix] = squared ** .5
                global_step += 1
                if rank == 0 and global_step % 10 == 0:
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
                    velocity_diagnostics = {
                        "lig_translation": velocity_amplitude_alignment(
                            pred.lig_translation_velocity, teacher.lig_translation_velocity,
                            torch.ones(state.t.numel(), dtype=torch.bool, device=device)),
                        "lig_rotation": velocity_amplitude_alignment(
                            pred.lig_rotation_velocity, teacher.lig_rotation_velocity,
                            teacher.lig_rotation_mask),
                        "lig_torsion": velocity_amplitude_alignment(
                            pred.lig_torsion_velocity, teacher.lig_torsion_velocity,
                            teacher.lig_torsion_mask),
                        "prot_frame_translation": velocity_amplitude_alignment(
                            pred.prot_frame_translation_velocity,
                            teacher.prot_frame_translation_velocity,
                            teacher.prot_frame_mask & (targets["target_res_frame_loss_weight"] > 0)),
                        "prot_frame_rotation": velocity_amplitude_alignment(
                            pred.prot_frame_rotation_velocity,
                            teacher.prot_frame_rotation_velocity,
                            teacher.prot_frame_mask & (targets["target_res_frame_loss_weight"] > 0)),
                        "prot_chi": velocity_amplitude_alignment(
                            pred.prot_chi_velocity, teacher.prot_chi_velocity,
                            teacher.prot_chi_mask & (targets["target_chi_loss_weight"] > 0)),
                    }
                    selected_mask = teacher.lig_endpoint_optimized_selected_mask
                    measured_rmsd = teacher.lig_endpoint_measured_rmsd_a
                    optimized_rmsd = teacher.lig_endpoint_optimized_rmsd_a
                    chosen_rmsd = teacher.lig_endpoint_chosen_rmsd_a
                    if any(value is None for value in (
                        selected_mask, measured_rmsd, optimized_rmsd, chosen_rmsd,
                    )):
                        raise RuntimeError("DYNAMIC_V2_LIGAND_ENDPOINT_DIAGNOSTICS_MISSING")
                    optimized_finite = torch.isfinite(optimized_rmsd)
                    endpoint_diagnostics = {
                        "policy": args.ligand_endpoint_target_policy,
                        "scope": "rank0_current_local_batch_every_10_updates",
                        "sample_n": int(selected_mask.numel()),
                        "optimized_selected_n": int(selected_mask.sum()),
                        "measured_selected_n": int((~selected_mask).sum()),
                        "measured_rmsd_mean_a": float(measured_rmsd.mean()),
                        "chosen_rmsd_mean_a": float(chosen_rmsd.mean()),
                        "optimized_rmsd_mean_a": (
                            float(optimized_rmsd[optimized_finite].mean())
                            if bool(optimized_finite.any()) else None
                        ),
                    }
                    row = {"epoch": epoch, "step": global_step, "loss": float(loss.detach()),
                           "grad_norm": float(grad_norm),
                           "head_grad_norm": head_grad_norm,
                           "head_update_norm": head_update_norm,
                           "time_bucket_counts_rank0_cumulative": {
                               key: int(value) for key, value in zip(
                                   ("exact_zero", "positive_le_0p05", "above_0p05"),
                                   time_bucket_counts.tolist(),
                               )
                           },
                           "velocity_amplitude_alignment": velocity_diagnostics,
                           "ligand_endpoint_target": endpoint_diagnostics,
                           "state_covalent_geometry": inter_residue_covalent_metrics(
                               state, inputs
                           ),
                           "step_elapsed_sec": time.perf_counter() - step_started,
                           "node_n": pred.diagnostics.get("node_n") if pred.diagnostics else None,
                           "edge_n": pred.diagnostics.get("edge_n") if pred.diagnostics else None,
                           "cuda_peak_allocated_bytes": (
                               int(torch.cuda.max_memory_allocated(device))
                               if device.type == "cuda" else None
                           ),
                           **{k: float(v.detach()) for k, v in terms.items()}}
                    with (outdir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(row, sort_keys=True) + "\n")
                    print(f"[DYNAMIC_V2] epoch={epoch} step={global_step} loss={row['loss']:.5f}", flush=True)
                if args.save_every_steps > 0 and global_step % args.save_every_steps == 0:
                    save_checkpoint(f"denoiser__periodic__step{global_step}.pt", "periodic")
                local_stop = stop_requested or (outdir / "graceful_stop.request").exists()
                if distributed:
                    flag = torch.tensor(int(local_stop), device=device)
                    dist.all_reduce(flag, op=dist.ReduceOp.MAX)
                    local_stop = bool(flag.item())
                if local_stop:
                    saved = save_checkpoint(f"denoiser__interrupt__step{global_step}.pt", "graceful_interrupt")
                    if rank == 0 and saved is not None:
                        final = publish_component(saved)
                        print(f"[DYNAMIC_V2_STOPPED] {final}", flush=True)
                    return 0
                if args.max_steps > 0 and global_step >= args.max_steps:
                    finished = True; break
            if finished: break
        finished = True
    except BaseException:
        publish_component(save_checkpoint(
            f"denoiser__emergency__step{global_step}.pt", "exception"
        ))
        raise
    finally:
        if distributed: dist.destroy_process_group()
    if rank == 0 and finished:
        saved = save_checkpoint(f"denoiser__final__step{global_step}.pt", "training_complete")
        final = publish_component(saved)
        print(f"[DYNAMIC_V2_DONE] {final}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
