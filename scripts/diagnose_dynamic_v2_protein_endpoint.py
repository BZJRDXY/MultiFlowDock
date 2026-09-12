from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path


OUTPUTS_ROOT = Path("/home/dataset-local/data_local/wuzheyu/outputs")
DEFAULT_SAMPLE_IDS = ("1avd", "1a99")


def _write_json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _as_bool(value, index: int) -> bool | None:
    if value is None:
        return None
    return bool(value[index])


def _as_int(value, index: int) -> int | None:
    if value is None:
        return None
    return int(value[index])


def _classify_edge(row: dict[str, object], threshold_a: float) -> str:
    if not row["direct_holo_pair_valid"]:
        return "DIRECT_HOLO_PAIR_UNAVAILABLE"
    if float(row["dynamic_endpoint_vs_direct_holo_abs_a"]) <= threshold_a:
        return "DYNAMIC_ENDPOINT_MATCHES_DIRECT_HOLO"
    left, right = row["left"], row["right"]
    if left["frame_action_valid"] != right["frame_action_valid"]:
        return "ACTION_BOUNDARY_CONFLICT_CANDIDATE"
    if left["frame_target_valid"] != right["frame_target_valid"]:
        return "TARGET_VALID_BOUNDARY_CONFLICT_CANDIDATE"
    if not left["frame_action_valid"] and not right["frame_action_valid"]:
        return "BOTH_FRAMES_ACTION_LOCKED"
    if not left["frame_target_valid"] and not right["frame_target_valid"]:
        return "BOTH_FRAME_TARGETS_UNAVAILABLE"
    return "OTHER_DYNAMIC_ENDPOINT_HOLO_MISMATCH"


def diagnose_packed_sample(inputs, targets, endpoint, *, threshold_a: float):
    import torch

    pairs = inputs["prot_peptide_atom_pair_index"].long()
    atom_res = inputs["prot_atom_res_index"].long()
    apo = inputs["prot_atom_pos_apo"].float()
    holo = targets["target_prot_atom_pos_holo_aligned"].float()
    holo_valid = targets["target_prot_atom_valid"].bool()
    reachable = endpoint.prot_atom_pos.float()
    res_ids = inputs["prot_res_ids"][0]
    atom_names = inputs["prot_atom_name"]
    frame_input = inputs["prot_res_frame_input_valid"].bool()
    frame_action = inputs["prot_res_frame_action_valid"].bool()
    frame_target = targets["target_res_frame_valid"].bool()
    frame_loss = targets["target_res_frame_loss_weight"].float()
    target_delta = targets["target_res_frame_delta_trans"].float()
    endpoint_delta = endpoint.prot_frame_translation.float()

    optional = {
        key: inputs.get(key)
        for key in (
            "prot_res_is_modified",
            "prot_res_is_disulfide",
            "prot_res_has_covalent_crosslink",
            "prot_observed_segment_id",
            "prot_chain_break_after",
        )
    }
    rows = []
    for edge_index in range(int(pairs.shape[1])):
        atom_left, atom_right = (int(value) for value in pairs[:, edge_index])
        res_left, res_right = int(atom_res[atom_left]), int(atom_res[atom_right])
        apo_length = float(torch.linalg.vector_norm(apo[atom_right] - apo[atom_left]))
        endpoint_length = float(
            torch.linalg.vector_norm(reachable[atom_right] - reachable[atom_left])
        )
        direct_valid = bool(holo_valid[atom_left] and holo_valid[atom_right])
        direct_length = (
            float(torch.linalg.vector_norm(holo[atom_right] - holo[atom_left]))
            if direct_valid
            else None
        )

        def residue_payload(residue_index: int, atom_index: int) -> dict[str, object]:
            return {
                "residue_index": residue_index,
                "residue_id": str(res_ids[residue_index]),
                "atom_index": atom_index,
                "atom_name": str(atom_names[atom_index]).strip(),
                "atom_holo_valid": bool(holo_valid[atom_index]),
                "frame_input_valid": bool(frame_input[residue_index]),
                "frame_action_valid": bool(frame_action[residue_index]),
                "frame_target_valid": bool(frame_target[residue_index]),
                "frame_loss_active": bool(frame_loss[residue_index] > 0),
                "target_frame_translation_norm_a": float(
                    torch.linalg.vector_norm(target_delta[residue_index])
                ),
                "dynamic_endpoint_translation_norm_a": float(
                    torch.linalg.vector_norm(endpoint_delta[residue_index])
                ),
                "is_modified": _as_bool(optional["prot_res_is_modified"], residue_index),
                "is_disulfide": _as_bool(optional["prot_res_is_disulfide"], residue_index),
                "has_covalent_crosslink": _as_bool(
                    optional["prot_res_has_covalent_crosslink"], residue_index
                ),
                "observed_segment_id": _as_int(
                    optional["prot_observed_segment_id"], residue_index
                ),
                "chain_break_after": _as_bool(
                    optional["prot_chain_break_after"], residue_index
                ),
            }

        row = {
            "edge_index": edge_index,
            "left": residue_payload(res_left, atom_left),
            "right": residue_payload(res_right, atom_right),
            "apo_length_a": apo_length,
            "direct_holo_pair_valid": direct_valid,
            "direct_holo_length_a": direct_length,
            "dynamic_reachable_endpoint_length_a": endpoint_length,
            "dynamic_endpoint_vs_apo_abs_a": abs(endpoint_length - apo_length),
            "direct_holo_vs_apo_abs_a": (
                abs(direct_length - apo_length) if direct_length is not None else None
            ),
            "dynamic_endpoint_vs_direct_holo_abs_a": (
                abs(endpoint_length - direct_length) if direct_length is not None else None
            ),
        }
        row["classification"] = _classify_edge(row, threshold_a)
        rows.append(row)
    return rows


def diagnose_covalent_summary(inputs, targets, endpoint, *, threshold_a: float):
    """Audit every authoritative inter-residue bond, including crosslinks."""

    import torch
    from multiflowdock.dynamic_v2.state import _frame_constraint_atom_pairs

    pairs = _frame_constraint_atom_pairs(inputs)
    peptide = inputs["prot_peptide_atom_pair_index"].long()
    atom_n = int(inputs["prot_atom_res_index"].numel())

    def canonical_keys(value):
        if not value.numel():
            return set()
        ordered = torch.sort(value, dim=0).values
        return set((ordered[0] * atom_n + ordered[1]).detach().cpu().tolist())

    peptide_keys = canonical_keys(peptide)
    pair_keys = canonical_keys(pairs)
    apo = inputs["prot_atom_pos_apo"].float()
    reachable = endpoint.prot_atom_pos.float()
    holo = targets["target_prot_atom_pos_holo_aligned"].float()
    holo_atom_valid = targets["target_prot_atom_valid"].bool()
    if not pairs.shape[1]:
        return {
            "covalent_pair_n": 0,
            "nonpeptide_covalent_pair_n": 0,
            "direct_holo_pair_valid_n": 0,
            "reachable_vs_input_mae_a": None,
            "reachable_vs_input_max_a": None,
            "reachable_vs_input_gt_threshold_n": 0,
            "reachable_vs_direct_holo_mae_a": None,
            "reachable_vs_direct_holo_max_a": None,
            "reachable_vs_direct_holo_gt_threshold_n": 0,
        }
    apo_length = torch.linalg.vector_norm(
        apo[pairs[1]] - apo[pairs[0]], dim=-1
    )
    reachable_length = torch.linalg.vector_norm(
        reachable[pairs[1]] - reachable[pairs[0]], dim=-1
    )
    input_error = (reachable_length - apo_length).abs()
    direct_valid = holo_atom_valid[pairs[0]] & holo_atom_valid[pairs[1]]
    direct_error = torch.empty(0, device=apo.device, dtype=apo.dtype)
    if bool(direct_valid.any()):
        direct_length = torch.linalg.vector_norm(
            holo[pairs[1, direct_valid]] - holo[pairs[0, direct_valid]], dim=-1
        )
        direct_error = (reachable_length[direct_valid] - direct_length).abs()
    return {
        "covalent_pair_n": int(pairs.shape[1]),
        "nonpeptide_covalent_pair_n": len(pair_keys - peptide_keys),
        "direct_holo_pair_valid_n": int(direct_valid.sum()),
        "reachable_vs_input_mae_a": float(input_error.mean()),
        "reachable_vs_input_max_a": float(input_error.max()),
        "reachable_vs_input_gt_threshold_n": int((input_error > threshold_a).sum()),
        "reachable_vs_direct_holo_mae_a": (
            float(direct_error.mean()) if direct_error.numel() else None
        ),
        "reachable_vs_direct_holo_max_a": (
            float(direct_error.max()) if direct_error.numel() else None
        ),
        "reachable_vs_direct_holo_gt_threshold_n": (
            int((direct_error > threshold_a).sum()) if direct_error.numel() else 0
        ),
    }


def _find_requested_indices(loader, root: Path, requested: set[str]):
    root_manifest = json.loads((root / "root_manifest.json").read_text(encoding="utf-8"))
    samples = root_manifest.get("samples")
    if not isinstance(samples, list) or len(samples) != len(loader):
        raise RuntimeError("DYNAMIC_V2_ENDPOINT_DIAG_ROOT_INDEX_INVALID")
    found = []
    for index, row in enumerate(samples):
        raw_sample_id = str(row.get("raw_sample_id", ""))
        if raw_sample_id in requested:
            found.append((index, raw_sample_id))
    return found


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only PT direct-holo versus Dynamic reachable-endpoint peptide "
            "and authoritative inter-residue covalent audit."
        )
    )
    parser.add_argument("--pt-root", action="append", required=True)
    parser.add_argument("--sample-id", action="append")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threshold-a", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260908)
    args = parser.parse_args()
    if not math.isfinite(args.threshold_a) or args.threshold_a <= 0 or args.top_k <= 0:
        raise ValueError("DYNAMIC_V2_ENDPOINT_DIAG_BOUNDS_INVALID")

    import torch
    from multiflowdock.data_v2.collate import collate_strict_pt_v2
    from multiflowdock.data_v2.contracts import BuildProfile
    from multiflowdock.data_v2.loader import StrictPTV2Loader
    from multiflowdock.dynamic_v2.state import (
        build_fm_training_state,
        build_true_pocket_training_mask,
    )
    from multiflowdock.dynamic_v2.contracts import DYNAMIC_V2_PROTEIN_STATE_PROTOCOL

    device_name = (
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto"
        else args.device
    )
    device = torch.device(device_name)
    output = Path(args.output_dir).expanduser().resolve()
    outputs_root = OUTPUTS_ROOT.resolve()
    if (
        not output.is_relative_to(outputs_root)
        or output == outputs_root
        or output.is_relative_to(outputs_root / "ckpt")
    ):
        raise ValueError("DYNAMIC_V2_ENDPOINT_DIAG_OUTPUT_SCOPE_INVALID")
    output.mkdir(parents=True, exist_ok=False)

    requested = tuple(dict.fromkeys(args.sample_id or DEFAULT_SAMPLE_IDS))
    unresolved = set(requested)
    selected = []
    for root_value in args.pt_root:
        if not unresolved:
            break
        root = Path(root_value).expanduser().resolve()
        print(f"[DYNAMIC_V2_ENDPOINT_DIAG_ROOT_INDEX_START] root={root}", flush=True)
        loader = StrictPTV2Loader(root, profile=BuildProfile.GENERATOR_TRAINING)
        print(
            f"[DYNAMIC_V2_ENDPOINT_DIAG_ROOT_INDEX_READY] root={root} samples={len(loader)}",
            flush=True,
        )
        for index, raw_sample_id in _find_requested_indices(loader, root, unresolved):
            selected.append((loader, root, index, raw_sample_id))
            unresolved.remove(raw_sample_id)
    if unresolved:
        raise ValueError(
            "DYNAMIC_V2_ENDPOINT_DIAG_SAMPLE_NOT_FOUND:" + ",".join(sorted(unresolved))
        )

    all_edges = []
    sample_rows = []
    for sample_order, (loader, root, index, raw_sample_id) in enumerate(selected):
        print(
            f"[DYNAMIC_V2_ENDPOINT_DIAG_SAMPLE_START] sample={raw_sample_id} "
            f"root={root} index={index}",
            flush=True,
        )
        sample = loader.load_index(index)
        packed = collate_strict_pt_v2([sample])
        if packed.targets is None:
            raise RuntimeError("DYNAMIC_V2_ENDPOINT_DIAG_TARGETS_MISSING")
        inputs = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in packed.inputs.items()
        }
        # These residue annotations are not consumed by Dynamic, but distinguish
        # action-locked covalent boundaries in this read-only audit.
        for key in (
            "prot_res_is_modified",
            "prot_res_is_disulfide",
            "prot_res_has_covalent_crosslink",
            "prot_observed_segment_id",
        ):
            if key in sample.inputs:
                value = sample.inputs[key]
                inputs[key] = value.to(device) if torch.is_tensor(value) else value
        targets = {
            key: value.to(device) if torch.is_tensor(value) else value
            for key, value in packed.targets.items()
        }
        pocket = build_true_pocket_training_mask(inputs, targets)
        endpoint, _ = build_fm_training_state(
            inputs,
            targets,
            pocket,
            generator=torch.Generator(device=device).manual_seed(args.seed + 1009 * sample_order),
            time=1.0,
        )
        edges = diagnose_packed_sample(
            inputs, targets, endpoint, threshold_a=args.threshold_a
        )
        covalent = diagnose_covalent_summary(
            inputs, targets, endpoint, threshold_a=args.threshold_a
        )
        for row in edges:
            row.update(
                {
                    "complex_id": raw_sample_id,
                    "sample_uid": str(sample.meta["sample_uid"]),
                    "pt_root": str(root),
                }
            )
        all_edges.extend(edges)
        direct = [
            row for row in edges if row["dynamic_endpoint_vs_direct_holo_abs_a"] is not None
        ]
        suspicious = [
            row
            for row in direct
            if row["dynamic_endpoint_vs_direct_holo_abs_a"] > args.threshold_a
        ]
        sample_rows.append(
            {
                "complex_id": raw_sample_id,
                "sample_uid": str(sample.meta["sample_uid"]),
                "pt_root": str(root),
                "peptide_pair_n": len(edges),
                "direct_holo_pair_valid_n": len(direct),
                "suspicious_pair_n": len(suspicious),
                "max_dynamic_endpoint_vs_direct_holo_abs_a": max(
                    (row["dynamic_endpoint_vs_direct_holo_abs_a"] for row in direct),
                    default=None,
                ),
                "max_direct_holo_vs_apo_abs_a": max(
                    (row["direct_holo_vs_apo_abs_a"] for row in direct), default=None
                ),
                "classification_counts": {
                    name: sum(row["classification"] == name for row in edges)
                    for name in sorted({row["classification"] for row in edges})
                },
                "authoritative_covalent_summary": covalent,
                "top_suspicious_edges": sorted(
                    suspicious,
                    key=lambda row: row["dynamic_endpoint_vs_direct_holo_abs_a"],
                    reverse=True,
                )[: args.top_k],
            }
        )
        print(
            f"[DYNAMIC_V2_ENDPOINT_DIAG] sample={raw_sample_id} "
            f"pairs={len(edges)} suspicious={len(suspicious)}",
            flush=True,
        )

    with (output / "per_edge.jsonl").open("w", encoding="utf-8") as handle:
        for row in all_edges:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    with (output / "per_sample.jsonl").open("w", encoding="utf-8") as handle:
        for row in sample_rows:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    summary = {
        "status": "COMPLETED",
        "interpretation": (
            "Read-only localization evidence. Candidate classifications are not final "
            "scientific dispositions."
        ),
        "coordinate_semantics": {
            "apo": "Published PT apo protein coordinates.",
            "direct_holo": "Published PT aligned measured-holo atom target where both atoms are valid.",
            "dynamic_reachable_endpoint": (
                "Endpoint produced by the current Dynamic state constructor and decoder; "
                "it is not assumed identical to direct measured holo."
            ),
        },
        "protein_state_protocol": DYNAMIC_V2_PROTEIN_STATE_PROTOCOL,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "threshold_a": args.threshold_a,
        "requested_sample_ids": list(requested),
        "sample_n": len(sample_rows),
        "peptide_pair_n": len(all_edges),
        "suspicious_pair_n": sum(row["suspicious_pair_n"] for row in sample_rows),
        "samples": sample_rows,
    }
    _write_json(output / "summary.json", summary)
    _write_json(output / "run_config.json", vars(args))
    print(f"[DYNAMIC_V2_ENDPOINT_DIAG_DONE] output={output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
