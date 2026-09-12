from __future__ import annotations

import argparse
from functools import partial
from contextlib import nullcontext
import gc
import json
import shutil
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path


PINNED_EQUIFORMER_V3_COMMIT = "a7300c58df683dc99cb48027d5bfd4c887486c48"


def _activate_upstream(root: Path) -> None:
    root = root.resolve()
    if not (root / "experimental/models/equiformer_v3/equiformer_v3.py").is_file():
        raise FileNotFoundError(f"DYNAMIC_V2_EQUIFORMER_ROOT_INVALID:{root}")
    marker = root / "PINNED_UPSTREAM_COMMIT.txt"
    if (root / ".git").exists() and shutil.which("git"):
        commit = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
        ).strip()
        authority = "git"
    elif marker.is_file():
        commit = marker.read_text(encoding="utf-8").strip()
        authority = "archive_marker"
    else:
        raise RuntimeError(
            "DYNAMIC_V2_EQUIFORMER_COMMIT_UNVERIFIABLE: expected a git checkout "
            f"or {marker} created after archive SHA256 verification"
        )
    if commit != PINNED_EQUIFORMER_V3_COMMIT:
        raise RuntimeError(
            f"DYNAMIC_V2_EQUIFORMER_COMMIT_MISMATCH:actual={commit}:"
            f"expected={PINNED_EQUIFORMER_V3_COMMIT}"
        )
    print(f"[DYNAMIC_V2_EQUIFORMER_COMMIT_VERIFIED] authority={authority} commit={commit}")
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "packages/fairchem-core/src"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--equiformer-root", required=True)
    parser.add_argument("--pt-root", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--ligand-endpoint-target-policy",
                        choices=("measured_holo_minus_seed_v1", "best_legal_reachable_v1"),
                        default="measured_holo_minus_seed_v1")
    parser.add_argument("--protein-source-policy", choices=("apo_near_v1", "exact_apo"), default="apo_near_v1")
    parser.add_argument("--output-json")
    parser.add_argument("--max-scan-samples", type=int, default=32)
    parser.add_argument("--state-scan-only", action="store_true",
                        help="Only construct CPU teacher states; never instantiate or train the model")
    parser.add_argument("--collect-state-failures", action="store_true",
                        help="State scan only: save each failed state and continue; return nonzero if any fail")
    parser.add_argument("--selection-mode", choices=("lowest", "highest"), default="lowest")
    parser.add_argument("--activation-checkpointing", type=int, choices=(0, 1), default=1)
    parser.add_argument("--activation-cpu-offload", type=int, choices=(0, 1), default=0)
    parser.add_argument("--geometry-only", action="store_true",
                        help="Inspect teacher peptide geometry without model construction or updates")
    parser.add_argument("--sample-index", type=int,
                        help="Inspect an exact PT row instead of scanning candidates")
    args = parser.parse_args()
    if args.collect_state_failures and (not args.state_scan_only or not args.output_json):
        parser.error("--collect-state-failures requires --state-scan-only and --output-json")
    _activate_upstream(Path(args.equiformer_root))

    import torch
    from multiflowdock.data_v2.collate import collate_strict_pt_v2
    from multiflowdock.data_v2.contracts import BuildProfile
    from multiflowdock.data_v2.loader import StrictPTV2Loader
    from multiflowdock.dynamic_v2.contracts import DynamicV2Config
    from multiflowdock.dynamic_v2.loss import dynamic_v2_flow_loss
    from multiflowdock.dynamic_v2.state import (
        build_fm_training_state,
        build_true_pocket_training_mask,
        decode_state_coordinates,
        integrate_state,
    )

    build_fm_training_state = partial(
        build_fm_training_state,
        ligand_endpoint_target_policy=args.ligand_endpoint_target_policy,
    )
    print(f"[LIGAND_ENDPOINT_TARGET_POLICY] {args.ligand_endpoint_target_policy}", flush=True)
    loader = StrictPTV2Loader(args.pt_root, profile=BuildProfile.GENERATOR_TRAINING)
    if args.geometry_only:
        if args.sample_index is None or not 0 <= args.sample_index < len(loader):
            raise ValueError("geometry-only requires an in-range --sample-index")
        batch = collate_strict_pt_v2([loader.load_index(args.sample_index)])
        inputs, targets = batch.inputs, batch.targets
        if targets is None:
            raise RuntimeError("DYNAMIC_V2_CONTRACT_TARGETS_MISSING")
        pocket = build_true_pocket_training_mask(inputs, targets)
        pairs = inputs["prot_peptide_atom_pair_index"].long()
        residues = inputs["prot_atom_res_index"].long()[pairs]
        apo = inputs["prot_atom_pos_apo"]
        raw = targets["target_prot_atom_pos_holo_aligned"]
        valid = targets["target_prot_atom_valid"].bool()
        frames = targets["target_res_frame_valid"].bool()
        def lengths(x):
            return (x[pairs[0]] - x[pairs[1]]).norm(dim=-1)
        apo_d, raw_d = lengths(apo), lengths(raw)
        report = {"mode": "TEACHER_GEOMETRY_ONLY", "sample_index": args.sample_index,
                  "timepoints": []}
        with torch.no_grad():
            for t in (0., .25, .5, .75, 1.):
                state_started = time.perf_counter()
                state, teacher = build_fm_training_state(
                    inputs, targets, pocket, time=t,
                    generator=torch.Generator().manual_seed(20260907))
                state_elapsed = time.perf_counter() - state_started
                d = lengths(state.prot_atom_pos)
                order = torch.argsort(d)
                ids = list(dict.fromkeys(order[:10].tolist() + order[-10:].tolist()))
                details = []
                for i in ids:
                    rr, aa = residues[:, i], pairs[:, i]
                    details.append({
                        "peptide_id": i, "residue_indices": rr.tolist(),
                        "atom_indices": aa.tolist(), "distance_a": float(d[i]),
                        "apo_distance_a": float(apo_d[i]),
                        "raw_holo_distance_a": float(raw_d[i]) if bool(valid[aa].all()) else None,
                        "target_frame_valid": frames[rr].tolist(),
                        "teacher_frame_mask": teacher.prot_frame_mask[rr].tolist(),
                    })
                row = {"t": t, "min_a": float(d.min()), "max_a": float(d.max()),
                       "n": d.numel(), "shortest_and_longest": details,
                       "state_construction_sec": state_elapsed}
                # The constrained protein path preserves INPUT covalent lengths
                # instead of accepting an independently decoded broken endpoint.
                wanted = apo_d
                row["peptide_length_residual_max_a"] = float((d-wanted).abs().max())
                row["frame_translation_velocity_max_a"] = float(
                    teacher.prot_frame_translation_velocity.norm(dim=-1).max())
                if t == 1.:
                    keep = teacher.prot_frame_mask
                    row["reachable_vs_measured_frame_translation_max_error_a"] = float(
                        (state.prot_frame_translation[keep]
                         - targets["target_res_frame_delta_trans"][keep]).abs().max()) if bool(keep.any()) else 0.
                if t == .5:
                    from multiflowdock.dynamic_v2.state import (
                        _fill_unsupervised_frame_context, _protein_frame_path)
                    # Sweep float64 too: tiny float32 coordinate differences
                    # lose precision and can conceal finite-difference convergence.
                    sweep = []
                    references = {}
                    for dtype in (torch.float32, torch.float64):
                        data = {k: v.to(dtype) if torch.is_tensor(v) and v.is_floating_point()
                                else v for k, v in inputs.items()}
                        keep = teacher.prot_frame_mask
                        tr = torch.where(keep[:, None], targets["target_res_frame_delta_trans"].to(dtype), 0.)
                        rot = torch.where(keep[:, None], targets["target_res_frame_delta_rotvec"].to(dtype), 0.)
                        tr, rot = _fill_unsupervised_frame_context(data, tr, rot, keep)
                        clock = torch.tensor([t], dtype=dtype)
                        _, _, velocity, _, _, _ = _protein_frame_path(
                            data, tr, rot, keep, clock)
                        references[str(dtype)] = velocity
                        for h in (.01, .003, .001, .0003, .0001):
                            plus = _protein_frame_path(data, tr, rot, keep, clock+h)[0]
                            minus = _protein_frame_path(data, tr, rot, keep, clock-h)[0]
                            fd = (plus-minus)/(2*h)
                            error = fd-velocity
                            result = {"dtype": str(dtype), "h": h,
                                      "max_abs_error": float(error.abs().max()),
                                      "relative_l2_error": float(error.norm()/velocity.norm().clamp_min(1e-12))}
                            sweep.append(result)
                            print(f"[VELOCITY_FD] {result}", flush=True)
                    row["velocity_fd_sweep"] = sweep
                    row["velocity_float32_float64_max_abs_error"] = float(
                        (references["torch.float32"].double()-references["torch.float64"]).abs().max())
                report["timepoints"].append(row)
                print(f"[TEACHER_GEOMETRY] index={args.sample_index} t={t} "
                      f"min_a={row['min_a']:.6f} max_a={row['max_a']:.6f} "
                      f"residual_a={row['peptide_length_residual_max_a']:.6f}", flush=True)
        if args.output_json:
            Path(args.output_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print("[GEOMETRY_DIAGNOSTIC_COMPLETE] no training or geometry acceptance claimed")
        return 0

    from multiflowdock.dynamic_v2.model import DynamicV2Denoiser
    if args.max_scan_samples < 1:
        raise ValueError("max-scan-samples must be positive")
    # Select only samples that add an effectively supervised DOF. This is
    # bounded diagnostic selection, not a change to the training population.
    required_coverage = {
        "lig_translation", "lig_rotation", "lig_torsion",
        "prot_frame_translation", "prot_frame_rotation", "prot_chi",
    }
    complete_candidates = []
    state_failures = []
    if args.sample_index is not None and not 0 <= args.sample_index < len(loader):
        raise ValueError("sample-index must be an in-range PT row")
    scan_indices = ([args.sample_index] if args.sample_index is not None else
                    range(min(len(loader), args.max_scan_samples)))
    for index in scan_indices:
        sample = loader.load_index(index)
        print(f"[DYNAMIC_V2_SCAN_SAMPLE] index={index} "
              f"sample_uid={sample.meta.get('sample_uid')} "
              f"raw_sample_id={sample.meta.get('raw_sample_id')}", flush=True)
        candidate = collate_strict_pt_v2([sample])
        if candidate.targets is None:
            raise RuntimeError("DYNAMIC_V2_CONTRACT_TARGETS_MISSING")
        pocket_cpu = build_true_pocket_training_mask(candidate.inputs, candidate.targets)
        try:
            state_cpu, target_cpu = build_fm_training_state(
                candidate.inputs, candidate.targets, pocket_cpu,
                generator=torch.Generator().manual_seed(20260907), time=.75,
                protein_source_policy=args.protein_source_policy,
            )
        except (RuntimeError, ValueError) as exc:
            if args.output_json and (args.collect_state_failures or
                    "DYNAMIC_V2_COVALENT_PROJECTION_NOT_CONVERGED" in str(exc)):
                # Capture only the failing CPU sample, not the full dataset.
                # This is diagnostic TARGET data, never model conditioning.
                destination = Path(args.output_json).with_suffix(
                    f".failure_{index:05d}.pt" if args.collect_state_failures else ".failure.pt")
                torch.save({"inputs": candidate.inputs, "targets": candidate.targets,
                            "pocket": pocket_cpu, "sample_meta": sample.meta,
                            "index": index, "pt_root": args.pt_root,
                            "time": .75, "seed": 20260907, "error": str(exc)}, destination)
                print(f"[DYNAMIC_V2_FAILURE_SAMPLE_SAVED] {destination}", flush=True)
            if args.collect_state_failures:
                state_failures.append({"index": index, "sample_uid": sample.meta.get("sample_uid"),
                                       "raw_sample_id": sample.meta.get("raw_sample_id"),
                                       "error": str(exc), "evidence": destination.name})
                print(f"[DYNAMIC_V2_SCAN_FAILED_CONTINUING] index={index} error={exc}", flush=True)
                continue
            raise
        if args.state_scan_only:
            continue
        available = {"lig_translation"}
        masks = {
            "lig_rotation": target_cpu.lig_rotation_mask,
            "lig_torsion": target_cpu.lig_torsion_mask,
            "prot_frame_translation": target_cpu.prot_frame_mask & (candidate.targets["target_res_frame_loss_weight"] > 0),
            "prot_frame_rotation": target_cpu.prot_frame_mask & (candidate.targets["target_res_frame_loss_weight"] > 0),
            "prot_chi": target_cpu.prot_chi_mask & (candidate.targets["target_chi_loss_weight"] > 0),
        }
        available.update(name for name, mask in masks.items() if bool(mask.any()))
        if available == required_coverage:
            inputs_cpu = candidate.inputs
            atom_res = inputs_cpu["prot_atom_res_index"].long()
            local_res = pocket_cpu.bool().clone()
            ligand = state_cpu.lig_atom_pos
            atoms = inputs_cpu["prot_atom_pos_apo"]
            for part in torch.arange(atoms.shape[0]).split(512):
                near = torch.cdist(atoms[part], ligand).amin(-1) <= 12.0
                local_res[atom_res[part[near]]] = True
            lig_n = int(inputs_cpu["lig_atom_feat"].shape[0])
            res_n = int(inputs_cpu["prot_res_feat"].shape[0])
            local_atom_n = int(local_res[atom_res].sum())
            anchor_n = max(1, (res_n + 15) // 16)
            node_n = lig_n + res_n + local_atom_n + anchor_n
            pressure = node_n * 96 + anchor_n * anchor_n + 2 * lig_n * anchor_n
            complete_candidates.append((pressure, node_n, res_n, local_atom_n,
                                        lig_n, index, sample))
    if args.state_scan_only:
        scanned = len(scan_indices)
        report = {"status": "FAIL" if state_failures else "PASS", "scanned": scanned,
                  "passed": scanned-len(state_failures), "failed": len(state_failures),
                  "failures": state_failures, "pt_root": args.pt_root,
                  "interpretation": "CPU state construction only; no model updates or admission changes"}
        if args.output_json:
            Path(args.output_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[DYNAMIC_V2_STATE_SCAN_COMPLETE] scanned={scanned} failed={len(state_failures)} no model updates", flush=True)
        return 1 if state_failures else 0
    if not complete_candidates:
        raise RuntimeError(
            "DYNAMIC_V2_INSUFFICIENT_DOF_COVERAGE: no single complete sample in "
            f"first {min(len(loader), args.max_scan_samples)} rows; increase "
            "--max-scan-samples or use another root"
        )
    choose = min if args.selection_mode == "lowest" else max
    chosen = choose(complete_candidates, key=lambda item: item[:-1])
    pressure, proxy_nodes, proxy_res, proxy_atoms, proxy_lig, selected_index, selected = chosen
    covered, selected_indices = required_coverage, [selected_index]
    print(
        "[DYNAMIC_V2_SELECTED] "
        f"index={selected_index} complete_candidates={len(complete_candidates)} "
        f"selection_mode={args.selection_mode} "
        f"coverage={sorted(covered)} edge_pressure_proxy={pressure} "
        f"node_proxy={proxy_nodes} residues={proxy_res} "
        f"local_atoms={proxy_atoms} ligand_atoms={proxy_lig}", flush=True,
    )
    batch = collate_strict_pt_v2([selected])
    if batch.targets is None:
        raise RuntimeError("DYNAMIC_V2_CONTRACT_TARGETS_MISSING")
    device = torch.device(args.device)
    inputs = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.inputs.items()}
    targets = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.targets.items()}
    cfg = DynamicV2Config(
        lig_atom_feat_dim=int(inputs["lig_atom_feat"].shape[-1]),
        prot_res_feat_dim=int(inputs["prot_res_feat"].shape[-1]),
        prot_atom_feat_dim=int(inputs["prot_atom_feat"].shape[-1]),
        esm_dim=int(inputs["esm_res_emb"].shape[-1]),
        activation_checkpointing=bool(args.activation_checkpointing),
    )
    model = DynamicV2Denoiser(cfg).to(device)
    budget = model.parameter_budget()
    if not budget["within_70_80m"]:
        raise RuntimeError(f"DYNAMIC_V2_PARAMETER_BUDGET_FAILED:{budget}")
    pocket = build_true_pocket_training_mask(inputs, targets)
    state, teacher = build_fm_training_state(
        inputs, targets, pocket, generator=torch.Generator(device=device).manual_seed(20260907), time=.75,
        protein_source_policy=args.protein_source_policy,
    )
    with torch.no_grad():
        graph_nodes = model._nodes(inputs, state, pocket, None)
        _, node_type, pos, node_batch, local_atom_index, anchor_owner, lig_n, res_n, anchor_n = graph_nodes
        graph_edges, _ = model._radius_graph(
            pos, node_type, node_batch, lig_n=lig_n, res_n=res_n,
            anchor_n=anchor_n, anchor_owner=anchor_owner, batch=inputs,
            local_atom_index=local_atom_index,
        )
        graph_diagnostics = {
            "node_n": int(pos.shape[0]), "edge_n": int(graph_edges.shape[1]),
            "ligand_atom_n": int(lig_n), "residue_n": int(res_n),
            "anchor_n": int(anchor_n),
            "local_protein_atom_n": int(local_atom_index.numel()),
        }
        print(f"[DYNAMIC_V2_GRAPH] {graph_diagnostics}", flush=True)
        del graph_nodes, graph_edges, node_type, pos, node_batch, local_atom_index, anchor_owner
    prefixes = ("backbone", "lig_translation_head", "lig_rotation_head", "lig_torsion_head",
                "prot_frame_translation_head", "prot_frame_rotation_head", "prot_chi_head")
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=1e-4, weight_decay=0)

    def reset_cuda_peak() -> None:
        if device.type != "cuda":
            return
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    def cuda_memory() -> dict[str, int] | None:
        if device.type != "cuda":
            return None
        torch.cuda.synchronize(device)
        return {
            "allocated_bytes": int(torch.cuda.memory_allocated(device)),
            "reserved_bytes": int(torch.cuda.memory_reserved(device)),
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "peak_reserved_bytes": int(torch.cuda.max_memory_reserved(device)),
        }

    if device.type == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("DYNAMIC_V2_CUDA_BF16_UNSUPPORTED")
    reset_cuda_peak()
    with torch.no_grad():
        reference = model(inputs, state, pocket)
        reference_loss, _ = dynamic_v2_flow_loss(reference, teacher, targets, inputs=inputs, state=state)
        reference_value = float(reference_loss)
        if not bool(torch.isfinite(reference_loss)):
            raise RuntimeError("DYNAMIC_V2_NONFINITE_FP32_REFERENCE")
    fp32_reference_memory = cuda_memory()
    print(f"[DYNAMIC_V2_MEMORY] phase=fp32_reference {fp32_reference_memory}", flush=True)
    del reference, reference_loss
    reset_cuda_peak()
    updates = []
    last_loss_value = None
    last_loss_terms = None
    last_edge_n = None
    for step in range(2):
        started = time.perf_counter()
        reset_cuda_peak()
        optimizer.zero_grad(set_to_none=True)
        before = {n: p.detach().cpu().clone() for n, p in model.named_parameters()
                  if any(n.startswith(prefix + ".") for prefix in prefixes)}
        offload_context = (
            torch.autograd.graph.save_on_cpu(pin_memory=True)
            if args.activation_cpu_offload and device.type == "cuda"
            else nullcontext()
        )
        with offload_context:
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                pred = model(inputs, state, pocket)
                loss, terms = dynamic_v2_flow_loss(pred, teacher, targets, inputs=inputs, state=state)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("DYNAMIC_V2_NONFINITE_LOSS")
        loss.backward()
        norms = {prefix: 0.0 for prefix in prefixes}
        gradient_parameter_n = 0
        for name, p in model.named_parameters():
            if p.grad is None:
                continue
            if not bool(torch.isfinite(p.grad).all()):
                raise RuntimeError(f"DYNAMIC_V2_NONFINITE_GRADIENT:{name}")
            gradient_parameter_n += p.numel()
            for prefix in prefixes:
                if name.startswith(prefix + "."):
                    norms[prefix] += float(p.grad.detach().float().square().sum())
        if any(v <= 0 for v in norms.values()):
            raise RuntimeError(f"DYNAMIC_V2_MISSING_GROUP_GRADIENT:{norms}")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        changed = {prefix: 0 for prefix in prefixes}
        for name, p in model.named_parameters():
            if not bool(torch.isfinite(p).all()):
                raise RuntimeError(f"DYNAMIC_V2_NONFINITE_PARAMETER:{name}")
            if name in before and not torch.equal(before[name], p.detach().cpu()):
                for prefix in prefixes:
                    if name.startswith(prefix + "."):
                        changed[prefix] += 1
        if any(v == 0 for v in changed.values()):
            raise RuntimeError(f"DYNAMIC_V2_MISSING_GROUP_UPDATE:{changed}")
        update_memory = cuda_memory()
        last_loss_value = float(loss.detach())
        last_loss_terms = {k: float(v.detach()) for k, v in terms.items()}
        last_edge_n = pred.diagnostics["edge_n"] if pred.diagnostics else None
        updates.append({"step": step + 1, "gradient_norm": {k: v ** .5 for k, v in norms.items()},
                        "changed_tensors": changed, "loss": float(loss.detach()),
                        "loss_terms": {k: float(v.detach()) for k, v in terms.items()},
                        "elapsed_sec": time.perf_counter() - started,
                        "cuda_memory": update_memory})
        del before, pred, loss, terms
        print(f"[DYNAMIC_V2_MEMORY] phase=bf16_update_{step + 1} {update_memory}", flush=True)
        print(f"[DYNAMIC_V2_UPDATE_PASS] step={step + 1} loss={updates[-1]['loss']:.6g}", flush=True)
    # Report geometry, not a new admission gate or a claim of learned docking.
    # Connectivity comes from PT polymer topology, never residue-number gaps.
    peptide = inputs["prot_peptide_atom_pair_index"].long()
    def peptide_lengths(xyz, pair_mask=None):
        lengths = (xyz[peptide[0]] - xyz[peptide[1]]).float().norm(dim=-1)
        if pair_mask is not None:
            lengths = lengths[pair_mask]
        if not bool(torch.isfinite(lengths).all()):
            raise RuntimeError("DYNAMIC_V2_NONFINITE_PEPTIDE_GEOMETRY")
        return {"n": lengths.numel(), "mean_a": float(lengths.mean()) if lengths.numel() else None,
                "max_a": float(lengths.max()) if lengths.numel() else None,
                "min_a": float(lengths.min()) if lengths.numel() else None}

    zero_chi = torch.zeros_like(teacher.prot_chi_velocity)
    endpoint_state, _ = build_fm_training_state(
        inputs, targets, pocket, time=1.,
        generator=torch.Generator(device=device).manual_seed(20260907))
    ligand_endpoint_decode_error = float(
        (endpoint_state.lig_atom_pos - teacher.reachable_lig_target_pos).abs().max()
    )
    if ligand_endpoint_decode_error > 1e-5:
        raise RuntimeError(f"DYNAMIC_V2_LIGAND_ENDPOINT_DECODE_MISMATCH:{ligand_endpoint_decode_error}")
    _, frame_only_prot = decode_state_coordinates(
        inputs,
        lig_translation=state.lig_translation,
        lig_rotation=state.lig_rotation,
        lig_torsion=state.lig_torsion,
        prot_frame_translation=endpoint_state.prot_frame_translation,
        prot_frame_rotation=endpoint_state.prot_frame_rotation,
        prot_chi=zero_chi,
    )
    _, frame_chi_prot = decode_state_coordinates(
        inputs,
        lig_translation=state.lig_translation,
        lig_rotation=state.lig_rotation,
        lig_torsion=state.lig_torsion,
        prot_frame_translation=endpoint_state.prot_frame_translation,
        prot_frame_rotation=endpoint_state.prot_frame_rotation,
        # With a random source, velocity is chi1-chi0, not the endpoint chi1.
        prot_chi=endpoint_state.prot_chi,
    )
    endpoint_decode_max_abs_a = float(
        (frame_chi_prot - teacher.reachable_prot_target_pos).abs().max()
    )
    if endpoint_decode_max_abs_a > 1e-5:
        raise RuntimeError(
            f"DYNAMIC_V2_TEACHER_ENDPOINT_DECODE_MISMATCH:{endpoint_decode_max_abs_a}"
        )

    raw_holo = targets["target_prot_atom_pos_holo_aligned"]
    atom_valid = targets["target_prot_atom_valid"].bool()
    peptide_res = inputs["prot_peptide_res_pair_index"].long()
    atom_res = inputs["prot_atom_res_index"].long()
    atom_names = inputs["prot_atom_name"]
    action_valid = inputs["prot_res_frame_action_valid"].bool()
    target_frame_valid = targets["target_res_frame_valid"].bool()
    target_frame_weight = targets["target_res_frame_loss_weight"].float()
    chi_atom = torch.zeros(
        inputs["prot_atom_pos_apo"].shape[0], dtype=torch.bool, device=device
    )
    if inputs["prot_chi_group_index"].numel():
        chi_atom[inputs["prot_chi_group_index"].long().unique()] = True

    def peptide_length_vector(xyz):
        return (xyz[peptide[0]] - xyz[peptide[1]]).float().norm(dim=-1)

    apo_lengths = peptide_length_vector(inputs["prot_atom_pos_apo"])
    raw_lengths = peptide_length_vector(raw_holo)
    frame_lengths = peptide_length_vector(frame_only_prot)
    endpoint_lengths = peptide_length_vector(frame_chi_prot)
    peptide_pair_valid = atom_valid[peptide[0]] & atom_valid[peptide[1]]
    outlier_details = []
    for peptide_id in torch.argsort(endpoint_lengths, descending=True)[:10].tolist():
        atom_pair = peptide[:, peptide_id]
        if peptide_res.shape[1] == peptide.shape[1]:
            res_pair = peptide_res[:, peptide_id]
        else:
            res_pair = atom_res[atom_pair]
        raw_valid = bool(peptide_pair_valid[peptide_id])
        raw_value = float(raw_lengths[peptide_id]) if raw_valid else None
        frame_value = float(frame_lengths[peptide_id])
        endpoint_value = float(endpoint_lengths[peptide_id])
        if raw_value is None:
            origin = "RAW_HOLO_PAIR_INVALID"
        elif raw_value > 2.0:
            origin = "RAW_HOLO_ALREADY_LONG"
        elif frame_value > 2.0:
            origin = "FRAME_ENDPOINT_INTRODUCES_BREAK"
        elif endpoint_value > 2.0:
            origin = "CHI_ENDPOINT_INTRODUCES_BREAK"
        else:
            origin = "NO_GT2A_BREAK"
        outlier_details.append({
            "peptide_id": int(peptide_id),
            "atom_indices": [int(v) for v in atom_pair.tolist()],
            "atom_names": [str(atom_names[int(v)]) for v in atom_pair.tolist()],
            "residue_indices": [int(v) for v in res_pair.tolist()],
            "apo_distance_a": float(apo_lengths[peptide_id]),
            "raw_holo_distance_a": raw_value,
            "frame_only_distance_a": frame_value,
            "frame_plus_chi_distance_a": endpoint_value,
            "origin_classification": origin,
            "target_atom_pair_valid": raw_valid,
            "frame_action_valid": [bool(v) for v in action_valid[res_pair].tolist()],
            "teacher_frame_mask": [bool(v) for v in teacher.prot_frame_mask[res_pair].tolist()],
            "target_frame_valid": [bool(v) for v in target_frame_valid[res_pair].tolist()],
            "target_frame_loss_weight": [
                float(v) for v in target_frame_weight[res_pair].tolist()
            ],
            "frame_translation_norm_a": [
                float(v)
                for v in endpoint_state.prot_frame_translation[res_pair].norm(dim=-1).tolist()
            ],
            "frame_rotation_norm_rad": [
                float(v)
                for v in endpoint_state.prot_frame_rotation[res_pair].norm(dim=-1).tolist()
            ],
            "peptide_atom_in_chi_group": [
                bool(v) for v in chi_atom[atom_pair].tolist()
            ],
        })

    geometry = {"apo": peptide_lengths(inputs["prot_atom_pos_apo"]),
                "raw_holo_valid_pairs": peptide_lengths(raw_holo, peptide_pair_valid),
                "frame_only_endpoint": peptide_lengths(frame_only_prot),
                "teacher_endpoint": peptide_lengths(teacher.reachable_prot_target_pos),
                "teacher_endpoint_decode_max_abs_a": endpoint_decode_max_abs_a,
                "largest_teacher_endpoint_peptide_pairs": outlier_details,
                "rollout_status": "TWO_UPDATE_UNTRAINED_DIAGNOSTIC", "rollout": []}
    model.eval()
    with torch.no_grad():
        rollout, _ = build_fm_training_state(
            inputs, targets, pocket, generator=torch.Generator(device=device).manual_seed(20260907), time=0.)
        geometry["rollout"].append({"t": 0., **peptide_lengths(rollout.prot_atom_pos)})
        for step in range(4):
            velocity = model(inputs, rollout, pocket)
            rollout = integrate_state(inputs, rollout, velocity, .25)
            if not bool(torch.isfinite(rollout.lig_atom_pos).all()) or not bool(torch.isfinite(rollout.prot_atom_pos).all()):
                raise RuntimeError("DYNAMIC_V2_NONFINITE_FREE_ROLLOUT")
            geometry["rollout"].append({"t": (step + 1) / 4, **peptide_lengths(rollout.prot_atom_pos)})
    print("[DYNAMIC_V2_GEOMETRY_DIAGNOSTIC_COMPLETE] not a learned-rollout acceptance", flush=True)
    report = {
        "status": "PASS",
        "architecture": cfg.architecture_id,
        "protein_source_policy": args.protein_source_policy,
        "ligand_endpoint_target_policy": args.ligand_endpoint_target_policy,
        "ligand_endpoint_optimized_selected": teacher.lig_endpoint_optimized_selected_mask.tolist(),
        "ligand_endpoint_measured_rmsd_a": teacher.lig_endpoint_measured_rmsd_a.tolist(),
        "ligand_endpoint_chosen_rmsd_a": teacher.lig_endpoint_chosen_rmsd_a.tolist(),
        "ligand_endpoint_decode_max_abs_error_a": ligand_endpoint_decode_error,
        "upstream_equiformer_v3_commit": PINNED_EQUIFORMER_V3_COMMIT,
        "config": asdict(cfg),
        "parameter_budget": budget,
        "loss": last_loss_value,
        "loss_terms": last_loss_terms,
        "gradient_parameter_n": gradient_parameter_n,
        "selected_indices": selected_indices,
        "selection_mode": args.selection_mode,
        "dof_coverage": sorted(covered),
        "graph": graph_diagnostics,
        "fixed_time": .75,
        "fp32_reference_loss": reference_value,
        "precision": "cuda_bf16" if device.type == "cuda" else "cpu_fp32",
        "activation_cpu_offload": bool(args.activation_cpu_offload),
        "optimizer_updates": updates,
        "peptide_geometry_diagnostic": geometry,
        "cuda_memory_by_phase": {
            "fp32_reference": fp32_reference_memory,
            "bf16_updates": [item["cuda_memory"] for item in updates],
        },
        "peak_cuda_memory_bytes": max(
            [fp32_reference_memory["peak_allocated_bytes"]]
            + [item["cuda_memory"]["peak_allocated_bytes"] for item in updates]
        ) if device.type == "cuda" else None,
        "edge_n": last_edge_n,
        "static_context": "STANDALONE_NONE",
        "pocket_source": "TARGET_DERIVED_TRAINING_ONLY",
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.output_json:
        Path(args.output_json).write_text(text + "\n", encoding="utf-8")
    print("[PASS] Dynamic V2 official EquiformerV3 standalone six-head/backbone two-update contract")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
