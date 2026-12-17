from __future__ import annotations

import argparse
from dataclasses import replace
from datetime import datetime, timezone
from functools import partial
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import traceback

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


PINNED_EQUIFORMER_V3_COMMIT = "a7300c58df683dc99cb48027d5bfd4c887486c48"
OUTPUTS_ROOT = Path(
    os.environ.get(
        "MULTIFLOWDOCK_OUTPUTS_ROOT",
        "/home/dataset-local/data_local/wuzheyu/outputs",
    )
)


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


def _move(values, device):
    import torch

    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
        for key, value in values.items()
    }


def _mean(values):
    usable = [float(value) for value in values if value is not None]
    return sum(usable) / len(usable) if usable else None


def _fraction_better(rows, final_key: str, initial_key: str):
    usable = [
        row["rollout"] for row in rows
    ]
    usable = [
        row for row in usable
        if row.get(final_key) is not None and row.get(initial_key) is not None
    ]
    if not usable:
        return None
    return sum(row[final_key] < row[initial_key] for row in usable) / len(usable)


def _candidate_seed(base_seed: int, sample_index: int, candidate_index: int) -> int:
    if candidate_index < 0:
        raise ValueError("DYNAMIC_V2_EVAL_CANDIDATE_INDEX_INVALID")
    # Candidate zero remains bit-for-bit compatible with the former single-sample run.
    return int(base_seed) + 1009 * int(sample_index) + 1_000_003 * int(candidate_index)


def _read_completed_candidates(directory, selected_indices, candidate_n, seed, steps, times, policy):
    """Import completed candidate rows without modifying the interrupted run."""
    rows = {}
    for path in sorted((Path(directory) / 'parts').glob('rank*.jsonl')):
        if path.name.endswith('.failures.jsonl'):
            continue
        with path.open(encoding='utf-8') as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)  # Corrupt records must not silently disappear.
                key = (row['sample_index'], row['candidate_index'])
                if (key[0] not in selected_indices or not 0 <= key[1] < candidate_n
                        or row['fixed_seed'] != _candidate_seed(seed, *key)
                        or row['rollout_ligand_policy'] != policy
                        or len(row['peptide_trajectory']) != steps + 1
                        or tuple(p['time'] for p in row['velocity']) != tuple(times)):
                    raise ValueError(f'COMPLETED_CANDIDATE_CONFIGURATION_MISMATCH:{key}')
                if key in rows:
                    raise ValueError(f'DUPLICATE_COMPLETED_CANDIDATE:{key}')
                _assert_finite(row)
                rows[key] = row
    if not rows:
        raise ValueError('NO_COMPLETED_CANDIDATES_FOUND')
    return rows


def _rmsd_distribution(values) -> dict[str, float | int | None]:
    usable = sorted(float(value) for value in values if value is not None)
    if not usable:
        return {"n": 0, "mean_a": None, "median_a": None,
                "lt2a_n": 0, "lt2a_fraction": None,
                "lt5a_n": 0, "lt5a_fraction": None}
    count = len(usable)
    middle = count // 2
    median = (usable[middle] if count % 2 else
              (usable[middle - 1] + usable[middle]) / 2)
    lt2 = sum(value < 2.0 for value in usable)
    lt5 = sum(value < 5.0 for value in usable)
    return {"n": count, "mean_a": sum(usable) / count, "median_a": median,
            "lt2a_n": lt2, "lt2a_fraction": lt2 / count,
            "lt5a_n": lt5, "lt5a_fraction": lt5 / count}


def _sampling_coverage_summary(rows, samples_per_complex: int) -> dict[str, object]:
    metric = (
        "ligand_holo_symmetry_rmsd_final_a"
        if rows and all(row["rollout"].get("ligand_holo_symmetry_rmsd_final_a") is not None
                        for row in rows)
        else "ligand_holo_rmsd_final_a"
    )
    initial_metric = metric.replace("_final_a", "_initial_a")
    grouped: dict[int, list[dict]] = {}
    for row in rows:
        grouped.setdefault(int(row["sample_index"]), []).append(row)
    candidate_zero = [row for row in rows if int(row.get("candidate_index", 0)) == 0]
    best_final = [min(group, key=lambda row: row["rollout"][metric])["rollout"][metric]
                  for group in grouped.values()]
    best_initial = [min(group, key=lambda row: row["rollout"][initial_metric])["rollout"][initial_metric]
                    for group in grouped.values()]
    complete_complex_n = sum(
        len({int(row.get("candidate_index", 0)) for row in group}) == samples_per_complex
        for group in grouped.values()
    )
    return {
        "primary_metric": metric,
        "metric_semantics": (
            "Measured-holo heavy-atom RMSD in the fixed protein frame, minimized over "
            "stereo-respecting ligand graph automorphisms; no pose alignment."
            if "symmetry" in metric else
            "Measured-holo heavy-atom RMSD in canonical atom order and the fixed protein frame."
        ),
        "samples_per_complex": int(samples_per_complex),
        "complex_n_with_any_candidate": len(grouped),
        "complex_n_with_all_candidates": complete_complex_n,
        "candidate_zero": _rmsd_distribution(
            row["rollout"].get(metric) for row in candidate_zero
        ),
        "all_candidates": _rmsd_distribution(
            row["rollout"].get(metric) for row in rows
        ),
        "oracle_best_of_k": _rmsd_distribution(best_final),
        "initial_oracle_best_of_k": _rmsd_distribution(best_initial),
        "oracle_warning": (
            "Oracle best-of-k uses measured holo coordinates to select a candidate and is "
            "a sampling-coverage upper bound, not deployable Top-1 performance."
        ),
    }


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _replace_ligand_with_teacher_state(free_state, teacher_state):
    """Inject only the oracle ligand path; preserve every protein state field."""

    import torch

    if free_state.t.shape != teacher_state.t.shape or not torch.allclose(
        free_state.t, teacher_state.t, atol=1e-6, rtol=0,
    ):
        raise ValueError("DYNAMIC_V2_ORACLE_LIGAND_TIME_MISMATCH")
    result = replace(
        free_state,
        lig_translation=teacher_state.lig_translation,
        lig_rotation=teacher_state.lig_rotation,
        lig_torsion=teacher_state.lig_torsion,
        lig_atom_pos=teacher_state.lig_atom_pos,
    )
    for name in (
        "prot_frame_translation", "prot_frame_rotation", "prot_chi",
        "prot_atom_pos", "prot_frame_translation_raw", "prot_frame_rotation_raw",
    ):
        if getattr(result, name) is not getattr(free_state, name):
            raise RuntimeError(f"DYNAMIC_V2_ORACLE_LIGAND_CHANGED_PROTEIN:{name}")
    return result


def _assert_finite(value, path: str = "result") -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_finite(item, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _assert_finite(item, f"{path}[{index}]")
    elif isinstance(value, float) and not math.isfinite(value):
        raise RuntimeError(f"DYNAMIC_V2_EVAL_NONFINITE:{path}:{value}")


def _parse_times(value: str) -> tuple[float, ...]:
    times = tuple(float(item) for item in value.split(",") if item.strip())
    if not times or any(not math.isfinite(item) or item < 0 or item > 1 for item in times):
        raise ValueError("DYNAMIC_V2_EVAL_TIME_GRID_INVALID")
    return times


def _parse_indices(value: str) -> tuple[int, ...]:
    if not value.strip():
        return ()
    indices = tuple(int(item) for item in value.split(",") if item.strip())
    if not indices or any(index < 0 for index in indices) or len(set(indices)) != len(indices):
        raise ValueError("DYNAMIC_V2_EVAL_SAMPLE_INDICES_INVALID")
    return indices


def _validate_aidocking_root_binding(pt_root: str, aidocking_root: str) -> None:
    pt_manifest = json.loads(
        (Path(pt_root) / "root_manifest.json").read_text(encoding="utf-8")
    )
    source_manifest = json.loads(
        (Path(aidocking_root) / "root_manifest.json").read_text(encoding="utf-8")
    )
    if str(pt_manifest.get("aidocking_root_build_uid", "")) != str(
        source_manifest.get("root_build_uid", "")
    ):
        raise ValueError("DYNAMIC_V2_ROTATION_AUDIT_AIDOCKING_ROOT_BINDING_MISMATCH")


def _load_bound_canonical_ligand(sample, aidocking_root: str):
    from multiflowdock.chemistry.torsion_v2.topology import build_torsion_v2_topology
    from multiflowdock.data_v2.aidocking import read_admitted_ligand_identity
    from multiflowdock.data_v2.contracts import safe_raw_sample_component
    from multiflowdock.data_v2_candidate.identity import sha256_file

    sample_dir = (
        Path(aidocking_root) / "samples" / safe_raw_sample_component(sample.complex_id)
    )
    manifest = json.loads(
        (sample_dir / "artifact_manifest.json").read_text(encoding="utf-8")
    )
    for key in ("sample_uid", "source_snapshot_uid"):
        if str(manifest.get(key, "")) != str(sample.meta.get(key, "")):
            raise ValueError(
                f"DYNAMIC_V2_ROTATION_AUDIT_SOURCE_{key.upper()}_MISMATCH"
            )
    for key, input_key in (
        ("ligand_identity_uid", "ligand_identity_uid"),
        ("ligand_atom_order_uid", "aidocking_ligand_artifact_atom_order_uid"),
    ):
        if str(manifest.get(key, "")) != str(sample.inputs.get(input_key, "")):
            raise ValueError(
                f"DYNAMIC_V2_ROTATION_AUDIT_SOURCE_{key.upper()}_MISMATCH"
            )
    identity_rel = "input/ligand_identity.sdf"
    entries = [
        entry
        for entry in manifest.get("artifacts", [])
        if str(entry.get("relative_path", "")) == identity_rel
    ]
    if len(entries) != 1:
        raise ValueError("DYNAMIC_V2_ROTATION_AUDIT_IDENTITY_ARTIFACT_MISSING")
    identity_path = sample_dir / identity_rel
    if sha256_file(identity_path) != str(entries[0].get("content_sha256", "")):
        raise ValueError("DYNAMIC_V2_ROTATION_AUDIT_IDENTITY_ARTIFACT_HASH_MISMATCH")
    identity_mol, identity_meta = read_admitted_ligand_identity(identity_path)
    if identity_meta.artifact_atom_order_uid != str(manifest["ligand_atom_order_uid"]):
        raise ValueError("DYNAMIC_V2_ROTATION_AUDIT_ARTIFACT_ORDER_MISMATCH")
    canonical_mol, topology = build_torsion_v2_topology(identity_mol)
    if (
        topology.identity.identity_uid != str(sample.inputs["ligand_identity_uid"])
        or topology.identity.atom_order_uid
        != str(sample.inputs["ligand_atom_order_uid"])
    ):
        raise ValueError("DYNAMIC_V2_ROTATION_AUDIT_CANONICAL_IDENTITY_MISMATCH")
    return canonical_mol


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fixed-initialization six-DOF and free-rollout evaluation."
    )
    parser.add_argument("--pt-root", action="append", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--equiformer-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--completed-from", help="Read-only interrupted-run results; use a NEW output directory and the same checkpoint/config")
    parser.add_argument("--sample-limit", type=int, default=64)
    parser.add_argument("--subset-file", help="Root-bound population selection; evaluates validation")
    parser.add_argument(
        "--sample-indices", default="",
        help="Optional comma-separated global PT indices; overrides the first-N selection.",
    )
    parser.add_argument("--rollout-steps", type=int, default=16)
    parser.add_argument("--samples-per-complex", type=int, default=1)
    parser.add_argument("--time-grid", default="0,0.25,0.5,0.75,0.99")
    parser.add_argument("--protein-source-policy", choices=("exact_apo", "apo_near_v1"), default="exact_apo",
                        help="Teacher-state diagnostic source; free rollout always starts from exact apo")
    parser.add_argument("--seed", type=int, default=20260908)
    parser.add_argument("--cpu-threads", type=int, default=4)
    parser.add_argument("--save-final-predictions", action="store_true",
                        help="Save initial/final coordinates and fixed target masks for later review")
    parser.add_argument("--startup-diagnostics", action="store_true",
                        help="Add frame displacement-feature sensitivity and local/remote chi-order metrics; no weight updates")
    parser.add_argument(
        "--trajectory-diagnostics", action="store_true",
        help="Record per-step prediction versus current-to-endpoint corrective velocity; no weight updates.",
    )
    parser.add_argument(
        "--rollout-ligand-policy",
        choices=("free", "teacher_path_oracle_v1"),
        default="free",
        help=(
            "Free learned ligand integration, or target-derived teacher ligand path for an "
            "explicit oracle attribution diagnostic. Protein remains freely integrated."
        ),
    )
    parser.add_argument("--ligand-sensitivity", action="store_true",
                        help="Paired FP32 ligand interventions at free rollout steps 0,4,8,12; no updates")
    parser.add_argument(
        "--rotation-semantics-audit", action="store_true",
        help="Audit SO(3) teacher closure and ligand graph/rigid symmetry; no updates.",
    )
    parser.add_argument(
        "--aidocking-root", action="append", default=[],
        help="AIDocking root aligned one-to-one with --pt-root; required by the symmetry audit.",
    )
    parser.add_argument("--symmetry-max-automorphisms", type=int, default=4096)
    parser.add_argument("--rigid-symmetry-tolerance-a", type=float, default=1e-3)
    args = parser.parse_args()
    if args.ligand_sensitivity and args.rollout_ligand_policy != "free":
        raise ValueError("SENSITIVITY_REQUIRES_FREE_REFERENCE_ROLLOUT")
    if (args.sample_limit <= 0 or args.rollout_steps <= 0 or args.cpu_threads <= 0
            or args.samples_per_complex <= 0):
        raise ValueError("DYNAMIC_V2_EVAL_BOUNDS_INVALID")
    if args.rotation_semantics_audit:
        if len(args.aidocking_root) != len(args.pt_root):
            raise ValueError("DYNAMIC_V2_ROTATION_AUDIT_ROOT_COUNT_MISMATCH")
        if args.symmetry_max_automorphisms <= 0 or not math.isfinite(
            args.rigid_symmetry_tolerance_a
        ) or args.rigid_symmetry_tolerance_a < 0:
            raise ValueError("DYNAMIC_V2_ROTATION_AUDIT_CONFIG_INVALID")
        for pt_root, aidocking_root in zip(args.pt_root, args.aidocking_root):
            _validate_aidocking_root_binding(pt_root, aidocking_root)
    elif args.aidocking_root:
        raise ValueError("DYNAMIC_V2_AIDOCKING_ROOT_REQUIRES_ROTATION_AUDIT")
    times = _parse_times(args.time_grid)
    requested_indices = _parse_indices(args.sample_indices)
    if args.subset_file:
        if requested_indices:
            raise ValueError("SUBSET_FILE_AND_SAMPLE_INDICES_ARE_EXCLUSIVE")
        from multiflowdock.dynamic_v2.subset import load_subset
        requested_indices = tuple(load_subset(args.subset_file, args.pt_root, "validation"))
    upstream_commit = _activate_upstream(Path(args.equiformer_root))

    import torch
    import torch.distributed as dist
    from multiflowdock.data_v2.collate import collate_strict_pt_v2
    from multiflowdock.data_v2.contracts import BuildProfile
    from multiflowdock.data_v2.loader import StrictPTV2Loader
    from multiflowdock.dynamic_v2.contracts import (
        LEGACY_LIGAND_ENDPOINT_TARGET_POLICY,
        LIGAND_ENDPOINT_TARGET_POLICIES,
        DYNAMIC_V2_PROTEIN_STATE_PROTOCOL,
        LEGACY_DYNAMIC_V2_PROTEIN_STATE_PROTOCOL,
        DynamicV2Config,
    )
    from multiflowdock.dynamic_v2.evaluation import (
        SIX_DOF_TERMS,
        endpoint_corrective_velocities,
        endpoint_state_errors,
        masked_periodic_error,
        masked_rmsd,
        masked_rotation_error,
        masked_vector_error,
        inter_residue_covalent_metrics,
        ligand_automorphism_permutations,
        ligand_rotation_path_consistency,
        ligand_symmetry_pose_rmsd,
        ligand_symmetry_errors,
        peptide_length_metrics,
        six_dof_total,
        velocity_amplitude_alignment,
        zero_output_like,
    )
    from multiflowdock.dynamic_v2.loss import DynamicV2LossConfig, dynamic_v2_flow_loss
    from multiflowdock.dynamic_v2.model import DynamicV2Denoiser
    from multiflowdock.dynamic_v2.state import (
        build_fm_training_state,
        build_inference_state,
        build_true_pocket_training_mask,
        integrate_state,
        apply_packed_ligand_torsions,
        so3_exp,
    )
    from multiflowdock.dynamic_v2.evaluation import assert_finite_state, assert_finite_output
    torch.set_num_threads(args.cpu_threads)

    distributed = "RANK" in os.environ
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if distributed:
        # Explicit barrier devices below cover NCCL; gloo must not receive a
        # CPU device_id (PyTorch rejects it).
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")

    output = Path(args.output_dir).resolve()
    outputs_root = OUTPUTS_ROOT.resolve()
    if (not output.is_relative_to(outputs_root) or output == outputs_root
            or output.is_relative_to(outputs_root / "ckpt")):
        raise ValueError("DYNAMIC_V2_EVAL_OUTPUT_SCOPE_INVALID")
    if rank == 0:
        output.mkdir(parents=True, exist_ok=False)
        (output / "parts").mkdir()
    if distributed:
        dist.barrier(device_ids=[local_rank] if device.type == "cuda" else None)

    checkpoint_path = Path(args.checkpoint).resolve()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("component") != "dynamic_denoiser" or checkpoint.get("checkpoint_scope") != "denoiser-only":
        raise ValueError("DYNAMIC_V2_EVAL_CHECKPOINT_COMPONENT_INVALID")
    if checkpoint.get("equiformer_v3_upstream_commit") != upstream_commit:
        raise ValueError("DYNAMIC_V2_EVAL_UPSTREAM_COMMIT_MISMATCH")
    checkpoint_state_protocol = checkpoint.get(
        "training_protein_state_protocol",
        checkpoint["cfg"].get(
            "protein_state_protocol", LEGACY_DYNAMIC_V2_PROTEIN_STATE_PROTOCOL
        ),
    )
    checkpoint_ligand_endpoint_target_policy = checkpoint.get(
        "ligand_endpoint_target_policy",
        LEGACY_LIGAND_ENDPOINT_TARGET_POLICY,
    )
    if checkpoint_ligand_endpoint_target_policy not in LIGAND_ENDPOINT_TARGET_POLICIES:
        raise ValueError(
            "DYNAMIC_V2_EVAL_LIGAND_ENDPOINT_TARGET_POLICY:"
            f"{checkpoint_ligand_endpoint_target_policy}"
        )
    build_fm_training_state = partial(
        build_fm_training_state,
        ligand_endpoint_target_policy=checkpoint_ligand_endpoint_target_policy,
    )
    # Weight compatibility does not imply identical teacher/integration semantics.
    # This evaluator runs the current path; retain the source protocol in reports.
    cfg = DynamicV2Config(**{**checkpoint["cfg"],
                            "protein_state_protocol": DYNAMIC_V2_PROTEIN_STATE_PROTOCOL})
    if checkpoint_state_protocol != DYNAMIC_V2_PROTEIN_STATE_PROTOCOL:
        print(f"[STATE_PROTOCOL_COMPARISON_ONLY] source={checkpoint_state_protocol} "
              f"evaluation={DYNAMIC_V2_PROTEIN_STATE_PROTOCOL}", flush=True)
    cfg.validate()
    if cfg.use_static_context:
        raise ValueError("DYNAMIC_V2_EVAL_REQUIRES_STANDALONE_CHECKPOINT")
    model = DynamicV2Denoiser(replace(cfg, activation_checkpointing=False)).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.eval()
    velocity_loss_cfg = DynamicV2LossConfig(coordinate_aux=0.)

    loaders = [StrictPTV2Loader(root, profile=BuildProfile.GENERATOR_TRAINING) for root in args.pt_root]
    total = sum(len(loader) for loader in loaders)
    if requested_indices and max(requested_indices) >= total:
        raise ValueError("DYNAMIC_V2_EVAL_SAMPLE_INDEX_EXCEEDS_DATASET")
    if not requested_indices and args.sample_limit > total:
        raise ValueError("DYNAMIC_V2_EVAL_SAMPLE_LIMIT_EXCEEDS_DATASET")
    selected_indices = requested_indices or tuple(range(args.sample_limit))
    requested_candidate_n = len(selected_indices) * args.samples_per_complex
    completed = (_read_completed_candidates(args.completed_from, selected_indices,
        args.samples_per_complex, args.seed, args.rollout_steps, times, args.rollout_ligand_policy)
        if args.completed_from else {})

    def load_index(index: int):
        local = index
        for root_index, loader in enumerate(loaders):
            if local < len(loader):
                return loader.load_index(local), root_index
            local -= len(loader)
        raise IndexError(index)

    if completed:
        # Old interrupted runs may lack run_config.json; checkpoint provenance
        # must then be supplied by the caller, not inferred from row content.
        previous_config = Path(args.completed_from) / 'run_config.json'
        if previous_config.exists():
            old_args = json.loads(previous_config.read_text(encoding='utf-8'))['args']
            for key in ('checkpoint', 'pt_root', 'protein_source_policy', 'startup_diagnostics',
                        'trajectory_diagnostics', 'ligand_sensitivity', 'rotation_semantics_audit'):
                if old_args[key] != vars(args)[key]:
                    raise ValueError(f'COMPLETED_RUN_CONFIGURATION_MISMATCH:{key}')
        elif rank == 0:
            print('[PROVENANCE_NOTE] interrupted run lacks config; using caller-specified checkpoint; old weights cannot be verified from result rows', flush=True)
        for index in {key[0] for key in completed}:
            sample, _ = load_index(index)
            uid = collate_strict_pt_v2([sample]).inputs['sample_uid'][0]
            if any(row['sample_uid'] != uid for key, row in completed.items() if key[0] == index):
                raise ValueError(f'COMPLETED_SAMPLE_UID_MISMATCH:{index}')
    if rank == 0:
        _write_json(output / 'run_config.json', {'args': vars(args)})
        print(f'[CANDIDATE_RESUME] completed={len(completed)} pending={requested_candidate_n-len(completed)} world={world}', flush=True)

    part = output / "parts" / f"rank{rank}.jsonl"
    failures = output / "parts" / f"rank{rank}.failures.jsonl"
    local_failure_n = 0
    cached_sample_index = None
    cached_sample = None
    cached_source_root_index = None
    symmetry_cache = {}
    with part.open("w", encoding="utf-8") as result_handle, failures.open("w", encoding="utf-8") as failure_handle:
        for task_position in range(rank, requested_candidate_n, world):
            selected_position = task_position // args.samples_per_complex
            candidate_index = task_position % args.samples_per_complex
            index = selected_indices[selected_position]
            if (index, candidate_index) in completed:
                result_handle.write(json.dumps(completed[(index, candidate_index)], sort_keys=True) + '\n')
                result_handle.flush()
                continue
            sample_seed = _candidate_seed(args.seed, index, candidate_index)
            try:
                if cached_sample_index != index:
                    cached_sample, cached_source_root_index = load_index(index)
                    cached_sample_index = index
                sample = cached_sample
                source_root_index = cached_source_root_index
                if args.rotation_semantics_audit:
                    if index not in symmetry_cache:
                        canonical_mol = _load_bound_canonical_ligand(
                            sample, args.aidocking_root[source_root_index],
                        )
                        symmetry_cache[index] = ligand_automorphism_permutations(
                            canonical_mol, max_matches=args.symmetry_max_automorphisms,
                        )
                    permutations, symmetry_truncated = symmetry_cache[index]
                packed = collate_strict_pt_v2([sample])
                if packed.targets is None:
                    raise RuntimeError("DYNAMIC_V2_EVAL_TARGETS_MISSING")
                inputs = _move(packed.inputs, device)
                targets = _move(packed.targets, device)
                pocket = build_true_pocket_training_mask(inputs, targets)
                # Upstream blocks can use global RNG as well as the explicit
                # q0 generator. Keep both independent of worker assignment.
                torch.manual_seed(sample_seed)

                velocity_rows = []
                rotation_path_rows = []
                with torch.no_grad():
                    semantics_endpoint = None
                    if args.rotation_semantics_audit:
                        semantics_endpoint, _ = build_fm_training_state(
                            inputs, targets, pocket,
                            generator=torch.Generator(device=device).manual_seed(sample_seed),
                            time=1.0, protein_source_policy="exact_apo",
                        )
                    for time_value in times:
                        generator = torch.Generator(device=device).manual_seed(sample_seed)
                        state, teacher = build_fm_training_state(
                            inputs, targets, pocket, generator=generator, time=time_value,
                            protein_source_policy=args.protein_source_policy,
                        )
                        with torch.autocast(
                            device_type=device.type,
                            dtype=torch.bfloat16,
                            enabled=device.type == "cuda",
                        ):
                            prediction = model(inputs, state, pocket)
                        assert_finite_output(prediction)
                        _, model_terms = dynamic_v2_flow_loss(
                            prediction, teacher, targets, velocity_loss_cfg, inputs=inputs, state=state
                        )
                        _, zero_terms = dynamic_v2_flow_loss(
                            zero_output_like(prediction), teacher, targets,
                            velocity_loss_cfg, inputs=inputs, state=state,
                        )
                        diagnostic_values = {
                            "lig_translation": (
                                prediction.lig_translation_velocity,
                                teacher.lig_translation_velocity,
                                torch.ones(state.t.numel(), dtype=torch.bool, device=device)),
                            "lig_rotation": (
                                prediction.lig_rotation_velocity,
                                teacher.lig_rotation_velocity,
                                teacher.lig_rotation_mask),
                            "lig_torsion": (
                                prediction.lig_torsion_velocity,
                                teacher.lig_torsion_velocity,
                                teacher.lig_torsion_mask),
                            "prot_frame_translation": (
                                prediction.prot_frame_translation_velocity,
                                teacher.prot_frame_translation_velocity,
                                teacher.prot_frame_mask & (targets["target_res_frame_loss_weight"] > 0)),
                            "prot_frame_rotation": (
                                prediction.prot_frame_rotation_velocity,
                                teacher.prot_frame_rotation_velocity,
                                teacher.prot_frame_mask & (targets["target_res_frame_loss_weight"] > 0)),
                            "prot_chi": (
                                prediction.prot_chi_velocity,
                                teacher.prot_chi_velocity,
                                teacher.prot_chi_mask & (targets["target_chi_loss_weight"] > 0)),
                        }
                        velocity_rows.append({
                            "protein_source_policy": args.protein_source_policy,
                            "time": time_value,
                            "model_six_dof_mse": six_dof_total(model_terms),
                            "zero_six_dof_mse": six_dof_total(zero_terms),
                            "model_terms": {name: float(model_terms[name]) for name in SIX_DOF_TERMS},
                            "zero_terms": {name: float(zero_terms[name]) for name in SIX_DOF_TERMS},
                            "valid_n": {
                                "lig_translation": int(state.t.numel()),
                                "lig_rotation": int(teacher.lig_rotation_mask.sum()),
                                "lig_torsion": int(teacher.lig_torsion_mask.sum()),
                                "prot_frame_translation": int((teacher.prot_frame_mask & (targets["target_res_frame_loss_weight"] > 0)).sum()),
                                "prot_frame_rotation": int((teacher.prot_frame_mask & (targets["target_res_frame_loss_weight"] > 0)).sum()),
                                "prot_chi": int((teacher.prot_chi_mask & (targets["target_chi_loss_weight"] > 0)).sum()),
                            },
                            "amplitude_alignment": {
                                name: velocity_amplitude_alignment(*values)
                                for name, values in diagnostic_values.items()
                            },
                        })
                        if args.rotation_semantics_audit:
                            path_report = ligand_rotation_path_consistency(
                                state.lig_rotation,
                                semantics_endpoint.lig_rotation,
                                teacher.lig_rotation_velocity,
                                state.t,
                                teacher.lig_rotation_mask,
                            )
                            if time_value < 1.0:
                                probe_dt = min(1e-3, (1.0 - time_value) * 0.5)
                                rotation_only = replace(
                                    zero_output_like(teacher),
                                    lig_rotation_velocity=teacher.lig_rotation_velocity,
                                )
                                integrated_probe = integrate_state(
                                    inputs, state, rotation_only, probe_dt,
                                )
                                expected_rotation = (
                                    so3_exp(probe_dt * teacher.lig_rotation_velocity)
                                    @ state.lig_rotation
                                )
                                path_report[
                                    "integrator_rotation_matrix_max_abs_error"
                                ] = float(
                                    (integrated_probe.lig_rotation - expected_rotation)
                                    .abs().max()
                                )
                            else:
                                path_report[
                                    "integrator_rotation_matrix_max_abs_error"
                                ] = None
                            rotation_path_rows.append({
                                "time": time_value,
                                **path_report,
                            })
                        if args.startup_diagnostics:
                            from multiflowdock.dynamic_v2.evaluation import startup_diagnostics
                            with torch.autocast(device_type=device.type, dtype=torch.bfloat16,
                                                enabled=device.type == "cuda"):
                                velocity_rows[-1]["startup_diagnostics"] = startup_diagnostics(
                                    model, inputs, state, pocket, prediction, teacher, targets,
                                )

                    initial = build_inference_state(
                        inputs, pocket,
                        generator=torch.Generator(device=device).manual_seed(sample_seed),
                    )
                    training_zero, _ = build_fm_training_state(
                        inputs, targets, pocket,
                        generator=torch.Generator(device=device).manual_seed(sample_seed), time=0,
                    )
                    q0_max_error = max(
                        float((initial.lig_atom_pos - training_zero.lig_atom_pos).abs().max()),
                        float((initial.prot_atom_pos - training_zero.prot_atom_pos).abs().max()),
                    )
                    if q0_max_error > 1e-4:
                        raise RuntimeError(f"DYNAMIC_V2_FIXED_INITIALIZATION_MISMATCH:{q0_max_error}")
                    endpoint, endpoint_teacher = build_fm_training_state(
                        inputs, targets, pocket,
                        generator=torch.Generator(device=device).manual_seed(sample_seed), time=1,
                    )
                    frame_mask = endpoint_teacher.prot_frame_mask
                    chi_mask = endpoint_teacher.prot_chi_mask
                    rotation_mask = endpoint_teacher.lig_rotation_mask
                    torsion_mask = endpoint_teacher.lig_torsion_mask
                    apo_pocket_center = inputs["prot_res_pos"][pocket].mean(0)
                    target_pocket_valid = pocket & targets["target_res_frame_valid"].bool()
                    holo_pocket_center = (
                        targets["target_res_frame_t"][target_pocket_valid].mean(0)
                        if bool(target_pocket_valid.any()) else None
                    )
                    target_ligand_center = targets["target_lig_atom_pos_holo_apo"][
                        targets["target_lig_atom_valid"].bool()
                    ].mean(0)
                    initialization_decomposition = {
                        "q0_to_apo_pocket_center_a": float(
                            (initial.lig_translation[0] - apo_pocket_center).norm()),
                        "apo_pocket_to_target_ligand_center_a": float(
                            (apo_pocket_center - target_ligand_center).norm()),
                        "q0_to_target_ligand_center_a": float(
                            (initial.lig_translation[0] - target_ligand_center).norm()),
                        "apo_to_holo_pocket_center_a": (
                            float((apo_pocket_center - holo_pocket_center).norm())
                            if holo_pocket_center is not None else None),
                        "holo_pocket_to_target_ligand_center_a": (
                            float((holo_pocket_center - target_ligand_center).norm())
                            if holo_pocket_center is not None else None),
                    }
                    final = initial
                    assert_finite_state(initial)
                    trajectory = [{"step": 0, "t": 0.,
                                   **peptide_length_metrics(initial, endpoint, inputs),
                                   **inter_residue_covalent_metrics(initial, inputs)}]
                    def state_errors(current):
                        return endpoint_state_errors(
                            current, endpoint, inputs["prot_chi_period_rad"],
                            rotation_mask, torsion_mask, frame_mask, chi_mask,
                        )
                    if args.trajectory_diagnostics:
                        trajectory[0]["endpoint_errors"] = state_errors(initial)
                    dt = 1.0 / args.rollout_steps
                    sensitivity_rows = []
                    for rollout_step in range(args.rollout_steps):
                        if args.ligand_sensitivity and rollout_step in (0, 4, 8, 12):
                            from multiflowdock.dynamic_v2.evaluation import ligand_intervention_sensitivity
                            teacher_state, _ = build_fm_training_state(
                                inputs, targets, pocket, time=rollout_step * dt,
                                generator=torch.Generator(device=device).manual_seed(sample_seed),
                                protein_source_policy="exact_apo",
                            )
                            sensitivity_rows.append(ligand_intervention_sensitivity(
                                model, inputs, final, teacher_state, endpoint, pocket,
                                frame_mask & (targets["target_res_frame_loss_weight"] > 0),
                                chi_mask & (targets["target_chi_loss_weight"] > 0),
                            ))
                        step_row = {
                            "step": rollout_step + 1,
                            "t_before": float(final.t.item()),
                        }
                        with torch.autocast(
                            device_type=device.type,
                            dtype=torch.bfloat16,
                            enabled=device.type == "cuda",
                        ):
                            prediction = model(inputs, final, pocket)
                        assert_finite_output(prediction)
                        if args.trajectory_diagnostics:
                            corrective = endpoint_corrective_velocities(inputs, final, endpoint)
                            diagnostic_values = {
                                "lig_translation": (
                                    prediction.lig_translation_velocity,
                                    corrective["lig_translation"],
                                    torch.ones(final.t.numel(), dtype=torch.bool, device=device),
                                ),
                                "lig_rotation": (
                                    prediction.lig_rotation_velocity,
                                    corrective["lig_rotation"],
                                    rotation_mask,
                                ),
                                "lig_torsion": (
                                    prediction.lig_torsion_velocity,
                                    corrective["lig_torsion"],
                                    torsion_mask,
                                ),
                                "prot_frame_translation": (
                                    prediction.prot_frame_translation_velocity,
                                    corrective["prot_frame_translation"],
                                    frame_mask & (targets["target_res_frame_loss_weight"] > 0),
                                ),
                                "prot_frame_rotation": (
                                    prediction.prot_frame_rotation_velocity,
                                    corrective["prot_frame_rotation"],
                                    frame_mask & (targets["target_res_frame_loss_weight"] > 0),
                                ),
                                "prot_chi": (
                                    prediction.prot_chi_velocity,
                                    corrective["prot_chi"],
                                    chi_mask & (targets["target_chi_loss_weight"] > 0),
                                ),
                            }
                            step_row["corrective_velocity_alignment"] = {
                                name: velocity_amplitude_alignment(*values)
                                for name, values in diagnostic_values.items()
                            }
                        final = integrate_state(inputs, final, prediction, dt)
                        if args.rollout_ligand_policy == "teacher_path_oracle_v1":
                            oracle_time = (rollout_step + 1) / args.rollout_steps
                            teacher_ligand_state, _ = build_fm_training_state(
                                inputs, targets, pocket,
                                generator=torch.Generator(device=device).manual_seed(sample_seed),
                                time=oracle_time,
                                protein_source_policy="exact_apo",
                            )
                            final = _replace_ligand_with_teacher_state(
                                final, teacher_ligand_state,
                            )
                        assert_finite_state(final)
                        if args.trajectory_diagnostics:
                            step_row["endpoint_errors"] = state_errors(final)
                        step_row.update({
                            "t": float(final.t.item()),
                            **peptide_length_metrics(final, endpoint, inputs),
                            **inter_residue_covalent_metrics(final, inputs),
                        })
                        trajectory.append(step_row)

                lig_mask = targets["target_lig_atom_valid"].bool()
                atom_res = inputs["prot_atom_res_index"].long()
                atom_names = inputs["prot_atom_name"]
                backbone = torch.tensor(
                    [name.strip() in {"N", "CA", "C", "O"} for name in atom_names],
                    device=device,
                )
                protein_valid = targets["target_prot_atom_valid"].bool()
                frame_atom_mask = (
                    protein_valid & backbone & endpoint_teacher.prot_frame_mask[atom_res]
                )
                metrics = {
                    "ligand_holo_rmsd_initial_a": masked_rmsd(
                        initial.lig_atom_pos, targets["target_lig_atom_pos_holo_apo"], lig_mask),
                    "ligand_holo_rmsd_final_a": masked_rmsd(
                        final.lig_atom_pos, targets["target_lig_atom_pos_holo_apo"], lig_mask),
                    "ligand_reachable_to_holo_rmsd_a": masked_rmsd(
                        endpoint.lig_atom_pos, targets["target_lig_atom_pos_holo_apo"], lig_mask),
                    "protein_holo_rmsd_initial_a": masked_rmsd(
                        initial.prot_atom_pos, targets["target_prot_atom_pos_holo_aligned"], protein_valid),
                    "protein_holo_rmsd_final_a": masked_rmsd(
                        final.prot_atom_pos, targets["target_prot_atom_pos_holo_aligned"], protein_valid),
                    "protein_reachable_to_holo_rmsd_a": masked_rmsd(
                        endpoint.prot_atom_pos, targets["target_prot_atom_pos_holo_aligned"], protein_valid),
                    "ligand_pose_rmsd_initial_a": masked_rmsd(
                        initial.lig_atom_pos, endpoint.lig_atom_pos, lig_mask
                    ),
                    "ligand_pose_rmsd_final_a": masked_rmsd(
                        final.lig_atom_pos, endpoint.lig_atom_pos, lig_mask
                    ),
                    "protein_all_valid_rmsd_initial_a": masked_rmsd(
                        initial.prot_atom_pos, endpoint.prot_atom_pos, protein_valid
                    ),
                    "protein_all_valid_rmsd_final_a": masked_rmsd(
                        final.prot_atom_pos, endpoint.prot_atom_pos, protein_valid
                    ),
                    "protein_frame_backbone_rmsd_initial_a": masked_rmsd(
                        initial.prot_atom_pos, endpoint.prot_atom_pos, frame_atom_mask
                    ),
                    "protein_frame_backbone_rmsd_final_a": masked_rmsd(
                        final.prot_atom_pos, endpoint.prot_atom_pos, frame_atom_mask
                    ),
                    "lig_translation_error_initial_a": masked_vector_error(
                        initial.lig_translation, endpoint.lig_translation,
                        torch.ones_like(rotation_mask),
                    ),
                    "lig_translation_error_final_a": masked_vector_error(
                        final.lig_translation, endpoint.lig_translation,
                        torch.ones_like(rotation_mask),
                    ),
                    "lig_rotation_error_initial_rad": masked_rotation_error(
                        initial.lig_rotation, endpoint.lig_rotation, rotation_mask
                    ),
                    "lig_rotation_error_final_rad": masked_rotation_error(
                        final.lig_rotation, endpoint.lig_rotation, rotation_mask
                    ),
                    "lig_torsion_error_initial_rad": masked_periodic_error(
                        initial.lig_torsion, endpoint.lig_torsion, 2 * torch.pi, torsion_mask
                    ),
                    "lig_torsion_error_final_rad": masked_periodic_error(
                        final.lig_torsion, endpoint.lig_torsion, 2 * torch.pi, torsion_mask
                    ),
                    "prot_frame_translation_error_initial_a": masked_vector_error(
                        initial.prot_frame_translation, endpoint.prot_frame_translation, frame_mask
                    ),
                    "prot_frame_translation_error_final_a": masked_vector_error(
                        final.prot_frame_translation, endpoint.prot_frame_translation, frame_mask
                    ),
                    "prot_chi_error_initial_rad": masked_periodic_error(
                        initial.prot_chi, endpoint.prot_chi,
                        inputs["prot_chi_period_rad"], chi_mask,
                    ),
                    "prot_chi_error_final_rad": masked_periodic_error(
                        final.prot_chi, endpoint.prot_chi,
                        inputs["prot_chi_period_rad"], chi_mask,
                    ),
                }
                metrics["prot_frame_rotation_error_initial_rad"] = masked_rotation_error(
                    so3_exp(initial.prot_frame_rotation),
                    so3_exp(endpoint.prot_frame_rotation), frame_mask,
                )
                metrics["prot_frame_rotation_error_final_rad"] = masked_rotation_error(
                    so3_exp(final.prot_frame_rotation),
                    so3_exp(endpoint.prot_frame_rotation), frame_mask,
                )
                metrics.update(peptide_length_metrics(final, endpoint, inputs))
                rotation_semantics = None
                if args.rotation_semantics_audit:
                    endpoint_internal = apply_packed_ligand_torsions(
                        inputs, inputs["lig_atom_pos_seed"], endpoint.lig_torsion,
                    )
                    shared_symmetry = {
                        "endpoint_atom_pos": endpoint.lig_atom_pos,
                        "endpoint_internal_pos": endpoint_internal,
                        "endpoint_rotation": endpoint.lig_rotation[0],
                        "atom_valid": lig_mask,
                        "permutations": permutations,
                        "search_truncated": symmetry_truncated,
                        "rigid_tolerance_a": args.rigid_symmetry_tolerance_a,
                    }
                    rotation_semantics = {
                        "path": rotation_path_rows,
                        "symmetry_definition": (
                            "Pose error minimizes atom relabelling in the fixed protein frame. "
                            "Rotation error minimizes only automorphisms rigidly realizable by "
                            "the endpoint internal conformer; no predicted-pose alignment is used."
                        ),
                        "initial": ligand_symmetry_errors(
                            predicted_atom_pos=initial.lig_atom_pos,
                            predicted_rotation=initial.lig_rotation[0],
                            **shared_symmetry,
                        ),
                        "final": ligand_symmetry_errors(
                            predicted_atom_pos=final.lig_atom_pos,
                            predicted_rotation=final.lig_rotation[0],
                            **shared_symmetry,
                        ),
                    }
                    holo_initial = ligand_symmetry_pose_rmsd(
                        predicted_atom_pos=initial.lig_atom_pos,
                        target_atom_pos=targets["target_lig_atom_pos_holo_apo"],
                        atom_valid=lig_mask,
                        permutations=permutations,
                    )
                    holo_final = ligand_symmetry_pose_rmsd(
                        predicted_atom_pos=final.lig_atom_pos,
                        target_atom_pos=targets["target_lig_atom_pos_holo_apo"],
                        atom_valid=lig_mask,
                        permutations=permutations,
                    )
                    rotation_semantics["measured_holo"] = {
                        "initial": holo_initial,
                        "final": holo_final,
                        "definition": (
                            "Measured holo coordinates in the fixed apo-protein frame; "
                            "atom relabelling only, with no pose alignment."
                        ),
                    }
                    metrics.update({
                        "ligand_holo_symmetry_rmsd_initial_a": holo_initial["symmetry_rmsd_a"],
                        "ligand_holo_symmetry_rmsd_final_a": holo_final["symmetry_rmsd_a"],
                    })
                alignment_provenance = {"available": False}
                sample_artifacts = getattr(sample, "artifacts", None)
                if isinstance(sample_artifacts, dict) and isinstance(
                    sample_artifacts.get("alignment_target_provenance"), dict
                ):
                    provenance = sample_artifacts["alignment_target_provenance"]
                    alignment_provenance = {
                        "available": True,
                        "preferred_stable_core_valid": bool(torch.as_tensor(
                            provenance["target_alignment_valid"]
                        ).reshape(-1)[0]),
                        "stable_core_residue_n": int(torch.as_tensor(
                            provenance["target_stable_core_mask"]
                        ).bool().sum()),
                        "stable_core_residue_fraction": float(torch.as_tensor(
                            provenance["target_stable_core_mask"]
                        ).float().mean()),
                        "mapping_method": str(provenance["target_mapping_method"]),
                        "alignment_translation_norm_a": float(torch.as_tensor(
                            provenance["target_alignment_t"]
                        ).float().norm()),
                        "selection_mode_available_in_pt_v2": False,
                    }
                row = {
                    "sample_index": index,
                    "candidate_index": candidate_index,
                    "sample_uid": inputs["sample_uid"][0],
                    "complex_id": inputs["complex_id"][0],
                    "fixed_seed": sample_seed,
                    "rollout_ligand_policy": args.rollout_ligand_policy,
                    "oracle_diagnostic": (
                        args.rollout_ligand_policy == "teacher_path_oracle_v1"
                    ),
                    "q0_max_abs_coordinate_error_a": q0_max_error,
                    "velocity": velocity_rows,
                    "initialization_decomposition": initialization_decomposition,
                    "ligand_sensitivity": sensitivity_rows,
                    "rollout": metrics,
                    "peptide_trajectory": trajectory,
                    "target_alignment_provenance": alignment_provenance,
                }
                if rotation_semantics is not None:
                    row["rotation_semantics"] = rotation_semantics
                _assert_finite(row)
                if args.save_final_predictions:
                    prediction_dir = output / "predictions" / f"sample_{index:06d}"
                    prediction_dir.mkdir(parents=True, exist_ok=True)
                    torch.save({
                        "sample_index": index, "candidate_index": candidate_index,
                        "sample_uid": row["sample_uid"], "complex_id": row["complex_id"],
                        "fixed_seed": sample_seed, "coordinate_gauge": "PT fixed apo gauge",
                        "initial_protein_pos": initial.prot_atom_pos.detach().cpu(),
                        "final_protein_pos": final.prot_atom_pos.detach().cpu(),
                        "initial_ligand_pos": initial.lig_atom_pos.detach().cpu(),
                        "final_ligand_pos": final.lig_atom_pos.detach().cpu(),
                        "holo_protein_pos": targets["target_prot_atom_pos_holo_aligned"].detach().cpu(),
                        "holo_ligand_pos": targets["target_lig_atom_pos_holo_apo"].detach().cpu(),
                        "protein_target_valid": protein_valid.detach().cpu(),
                        "ligand_target_valid": lig_mask.detach().cpu(),
                        "pocket_condition": pocket.detach().cpu(),
                        "protein_atom_names": atom_names,
                        "protein_atom_res_index": atom_res.detach().cpu(),
                    }, prediction_dir / f"candidate_{candidate_index:03d}.pt")
                result_handle.write(json.dumps(row, sort_keys=True) + "\n")
                result_handle.flush()
                print(
                    f"[DYNAMIC_V2_EVAL] rank={rank} sample={selected_position + 1}/"
                    f"{len(selected_indices)} candidate={candidate_index + 1}/"
                    f"{args.samples_per_complex} sample_index={index}", flush=True,
                )
            except Exception as exc:
                local_failure_n += 1
                failure_handle.write(json.dumps({
                    "sample_index": index,
                    "candidate_index": candidate_index,
                    "fixed_seed": sample_seed,
                    "error": f"{type(exc).__name__}:{exc}",
                    "traceback": traceback.format_exc(limit=8),
                }, sort_keys=True) + "\n")
                failure_handle.flush()
                print(f"[DYNAMIC_V2_EVAL_FAIL] rank={rank} sample={index} error={type(exc).__name__}:{exc}", flush=True)

    failure_tensor = torch.tensor(local_failure_n, device=device)
    if distributed:
        dist.all_reduce(failure_tensor)
        dist.barrier(device_ids=[local_rank] if device.type == "cuda" else None)

    if rank == 0:
        rows = []
        all_failures = []
        for rank_index in range(world):
            result_path = output / "parts" / f"rank{rank_index}.jsonl"
            failure_path = output / "parts" / f"rank{rank_index}.failures.jsonl"
            rows.extend(json.loads(line) for line in result_path.read_text(encoding="utf-8").splitlines() if line)
            all_failures.extend(json.loads(line) for line in failure_path.read_text(encoding="utf-8").splitlines() if line)
        rows.sort(key=lambda row: (row["sample_index"], row.get("candidate_index", 0)))
        with (output / "per_sample.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        with (output / "failures.jsonl").open("w", encoding="utf-8") as handle:
            for row in all_failures:
                handle.write(json.dumps(row, sort_keys=True) + "\n")

        rollout_keys = sorted({key for row in rows for key in row["rollout"]})
        velocity_summary = {}
        for term in SIX_DOF_TERMS:
            points = [point for row in rows for point in row["velocity"] if point["valid_n"][term] > 0]
            model_values = [point["model_terms"][term] for point in points]
            zero_values = [point["zero_terms"][term] for point in points]
            model_mean, zero_mean = _mean(model_values), _mean(zero_values)
            velocity_summary[term] = {
                "valid_sample_time_n": len(points),
                "model_mse_mean": model_mean,
                "zero_mse_mean": zero_mean,
                "model_over_zero": model_mean / zero_mean if zero_mean and zero_mean > 0 else None,
            }
        pairs = (
            ("ligand_holo_rmsd_final_a", "ligand_holo_rmsd_initial_a"),
            ("protein_holo_rmsd_final_a", "protein_holo_rmsd_initial_a"),
            ("ligand_pose_rmsd_final_a", "ligand_pose_rmsd_initial_a"),
            ("protein_all_valid_rmsd_final_a", "protein_all_valid_rmsd_initial_a"),
            ("protein_frame_backbone_rmsd_final_a", "protein_frame_backbone_rmsd_initial_a"),
            ("lig_translation_error_final_a", "lig_translation_error_initial_a"),
            ("lig_rotation_error_final_rad", "lig_rotation_error_initial_rad"),
            ("lig_torsion_error_final_rad", "lig_torsion_error_initial_rad"),
            ("prot_frame_translation_error_final_a", "prot_frame_translation_error_initial_a"),
            ("prot_frame_rotation_error_final_rad", "prot_frame_rotation_error_initial_rad"),
            ("prot_chi_error_final_rad", "prot_chi_error_initial_rad"),
        )
        trajectory_points = [point for row in rows for point in row["peptide_trajectory"] if point["peptide_pair_n"] > 0]
        corrective_summary = {}
        if args.trajectory_diagnostics:
            for term in SIX_DOF_TERMS:
                term_steps = []
                for step_number in range(1, args.rollout_steps + 1):
                    values = [
                        row["peptide_trajectory"][step_number]["corrective_velocity_alignment"][term]
                        for row in rows
                        if len(row["peptide_trajectory"]) > step_number
                        and "corrective_velocity_alignment" in row["peptide_trajectory"][step_number]
                        and row["peptide_trajectory"][step_number]["corrective_velocity_alignment"][term]["valid_n"] > 0
                    ]
                    cosines = [value["cosine"] for value in values if value["cosine"] is not None]
                    prediction_rms = [
                        value["prediction_rms"] for value in values if value["prediction_rms"] is not None
                    ]
                    target_rms = [value["target_rms"] for value in values if value["target_rms"] is not None]
                    term_steps.append({
                        "step": step_number,
                        "sample_n": len(values),
                        "valid_element_n": sum(value["valid_n"] for value in values),
                        "cosine_mean": _mean(cosines),
                        "positive_cosine_fraction": (
                            sum(value > 0 for value in cosines) / len(cosines) if cosines else None
                        ),
                        "prediction_rms_mean": _mean(prediction_rms),
                        "corrective_target_rms_mean": _mean(target_rms),
                    })
                corrective_summary[term] = term_steps
        provenance_rows = [
            row for row in rows if row["target_alignment_provenance"].get("available")
        ]
        large_frame_rows = [
            row for row in provenance_rows
            if (row["rollout"].get("prot_frame_translation_error_initial_a") or 0) >= 5.0
        ]
        summary = {
            "status": "COMPLETED" if not all_failures and len(rows) == requested_candidate_n else "INCOMPLETE",
            "interpretation": "Execution status only; no automatic learned-capability pass threshold.",
            "checkpoint_training_protein_state_protocol": checkpoint_state_protocol,
            "ligand_endpoint_target_policy": checkpoint_ligand_endpoint_target_policy,
            "evaluation_protein_state_protocol": DYNAMIC_V2_PROTEIN_STATE_PROTOCOL,
            "state_protocol_match": (
                checkpoint_state_protocol == DYNAMIC_V2_PROTEIN_STATE_PROTOCOL
            ),
            "metric_semantics": {
                "coordinates": "Canonical atom order in the apo coordinate system; no post-hoc rigid alignment or symmetry minimization.",
                "targets": "DOF and pose/backbone metrics use the decoder-reachable endpoint; explicitly named holo metrics use measured holo coordinates.",
                "peptide": "All authoritative pairs, including missing-target context. Length diagnostic only, not complete stereochemical closure.",
                "oracle_ligand": (
                    "teacher_path_oracle_v1 is target-derived attribution only: ligand is reset "
                    "after every integration step to the fixed-source teacher path while protein "
                    "frame/chi state and coordinates remain freely integrated. It is not blind "
                    "inference capability."
                ),
            },
            "created_at": datetime.now(timezone.utc).isoformat(),
            "checkpoint": str(checkpoint_path),
            "checkpoint_global_step": checkpoint.get("global_step"),
            "architecture_id": cfg.architecture_id,
            "equiformer_v3_upstream_commit": upstream_commit,
            "pt_roots": [str(Path(root).resolve()) for root in args.pt_root],
            "sample_limit": args.sample_limit if not requested_indices else None,
            "sample_indices": list(selected_indices),
            "samples_per_complex": args.samples_per_complex,
            "requested_candidate_n": requested_candidate_n,
            "evaluated_complex_n": len({row["sample_index"] for row in rows}),
            "evaluated_candidate_n": len(rows),
            "evaluated_n": len(rows),
            "failure_n": len(all_failures),
            "fixed_seed_base": args.seed,
            "time_grid": list(times),
            "rollout_steps": args.rollout_steps,
            "rollout_ligand_policy": args.rollout_ligand_policy,
            "oracle_diagnostic": (
                args.rollout_ligand_policy == "teacher_path_oracle_v1"
            ),
            "rotation_semantics_audit": {
                "enabled": bool(args.rotation_semantics_audit),
                "sample_n": sum(
                    row.get("rotation_semantics") is not None for row in rows
                ),
                "path_velocity_max_abs_error": max((
                    point["velocity_max_abs_error"]
                    for row in rows
                    if row.get("rotation_semantics") is not None
                    for point in row["rotation_semantics"]["path"]
                    if point["velocity_max_abs_error"] is not None
                ), default=None),
                "endpoint_reconstruction_max_error_rad": max((
                    point["endpoint_reconstruction_error_rad"]
                    for row in rows
                    if row.get("rotation_semantics") is not None
                    for point in row["rotation_semantics"]["path"]
                    if point["endpoint_reconstruction_error_rad"] is not None
                ), default=None),
                "integrator_rotation_matrix_max_abs_error": max((
                    point["integrator_rotation_matrix_max_abs_error"]
                    for row in rows
                    if row.get("rotation_semantics") is not None
                    for point in row["rotation_semantics"]["path"]
                    if point["integrator_rotation_matrix_max_abs_error"] is not None
                ), default=None),
                "automorphism_search_truncated_n": sum(
                    bool(row["rotation_semantics"]["final"][
                        "automorphism_search_truncated"
                    ])
                    for row in rows
                    if row.get("rotation_semantics") is not None
                ),
                "canonical_pose_rmsd_final_mean_a": _mean(
                    row["rotation_semantics"]["final"]["canonical_pose_rmsd_a"]
                    for row in rows
                    if row.get("rotation_semantics") is not None
                ),
                "symmetry_pose_rmsd_final_mean_a": _mean(
                    row["rotation_semantics"]["final"]["symmetry_pose_rmsd_a"]
                    for row in rows
                    if row.get("rotation_semantics") is not None
                ),
                "canonical_rotation_error_final_mean_rad": _mean(
                    row["rotation_semantics"]["final"][
                        "canonical_rotation_error_rad"
                    ]
                    for row in rows
                    if row.get("rotation_semantics") is not None
                ),
                "rigid_symmetry_rotation_error_final_mean_rad": _mean(
                    row["rotation_semantics"]["final"][
                        "rigid_symmetry_rotation_error_rad"
                    ]
                    for row in rows
                    if row.get("rotation_semantics") is not None
                ),
                "interpretation": (
                    "Read-only audit, not an automatic target/path redesign gate. "
                    "Truncated automorphism searches remain explicitly unresolved."
                ),
            },
            "world_size": world,
            "pocket_source": "target-derived fixed-subset evaluation only",
            "static_context": None,
            "velocity_vs_zero": velocity_summary,
            "peptide_trajectory_extrema": {
                "min_length_a": min((p["peptide_length_min_a"] for p in trajectory_points), default=None),
                "max_length_a": max((p["peptide_length_max_a"] for p in trajectory_points), default=None),
                "max_error_to_reachable_endpoint_a": max((p["peptide_length_max_error_to_target_a"] for p in trajectory_points), default=None),
                "sample_n_with_any_deviation_gt_0p2": sum(any(
                    p["peptide_length_deviation_gt_0p2_n"] > 0 for p in row["peptide_trajectory"]
                ) for row in rows),
            },
            "current_to_endpoint_corrective_velocity_by_step": corrective_summary,
            "endpoint_errors_by_step": [
                {"step": step, "t": step / args.rollout_steps,
                 "metrics": {
                     key: {"mean": _mean(values), "sample_n": sum(v is not None for v in values)}
                     for key in rows[0]["peptide_trajectory"][step]["endpoint_errors"]
                     for values in [[row["peptide_trajectory"][step]["endpoint_errors"][key] for row in rows]]
                 }}
                for step in range(args.rollout_steps + 1)
            ] if args.trajectory_diagnostics and rows else [],
            "target_alignment_provenance": {
                "available_n": len(provenance_rows),
                "preferred_stable_core_valid_n": sum(
                    bool(row["target_alignment_provenance"]["preferred_stable_core_valid"])
                    for row in provenance_rows
                ),
                "stable_core_residue_fraction_mean": _mean(
                    row["target_alignment_provenance"]["stable_core_residue_fraction"]
                    for row in provenance_rows
                ),
                "large_initial_frame_translation_ge_5a_n": len(large_frame_rows),
                "large_initial_frame_translation_ge_5a_preferred_stable_core_valid_n": sum(
                    bool(row["target_alignment_provenance"]["preferred_stable_core_valid"])
                    for row in large_frame_rows
                ),
                "large_initial_frame_translation_ge_5a_stable_core_fraction_mean": _mean(
                    row["target_alignment_provenance"]["stable_core_residue_fraction"]
                    for row in large_frame_rows
                ),
                "selection_mode_available_in_pt_v2": False,
                "interpretation": (
                    "PT V2 retains the preferred stable-core condition, not an alignment-success flag. "
                    "A false value can still have fallback Kabsch alignment; the exact fallback mode is not retained."
                ),
            },
            "rollout_metric_means": {
                key: _mean(row["rollout"].get(key) for row in rows) for key in rollout_keys
            },
            "rollout_improved_fraction": {
                final_key.removesuffix("_final_a").removesuffix("_final_rad"):
                    _fraction_better(rows, final_key, initial_key)
                for final_key, initial_key in pairs
            },
            "sampling_coverage": _sampling_coverage_summary(
                rows, args.samples_per_complex,
            ),
        }
        _assert_finite(summary)
        if not args.rotation_semantics_audit:
            summary.pop("rotation_semantics_audit")
        _write_json(output / "summary.json", summary)
        _write_json(output / "run_config.json", {
            "args": vars(args),
            "checkpoint_training_protein_state_protocol": checkpoint_state_protocol,
            "evaluation_protein_state_protocol": DYNAMIC_V2_PROTEIN_STATE_PROTOCOL,
        })
        print(f"[DYNAMIC_V2_EVAL_DONE] status={summary['status']} output={output}", flush=True)

    if distributed:
        dist.destroy_process_group()
    return 0 if int(failure_tensor.item()) == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
