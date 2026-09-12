#!/usr/bin/env python3
"""Fixed-subset PT V2 ligand endpoint target A/B audit.

This is a read-only pre-training gate.  It never edits PT, checkpoints, model
weights, loss definitions, or the selected FM endpoint semantics.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np
import torch

from multiflowdock.chemistry.torsion_v2.reachability import bounded_symmetry_rmsd
from multiflowdock.data_v2.collate import collate_strict_pt_v2
from multiflowdock.data_v2.contracts import BuildProfile, safe_raw_sample_component
from multiflowdock.data_v2.loader import StrictPTV2Loader
from multiflowdock.dynamic_v2.endpoint_target_audit import audit_ligand_endpoint_targets


OUTPUTS_ROOT = Path("/home/dataset-local/data_local/wuzheyu/outputs")


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _parse_indices(value: str) -> tuple[int, ...]:
    if not value.strip():
        return ()
    result = tuple(int(item) for item in value.split(",") if item.strip())
    if any(item < 0 for item in result) or len(result) != len(set(result)):
        raise ValueError("DYNAMIC_V3_ENDPOINT_AUDIT_SAMPLE_INDICES_INVALID")
    return result


def _validate_output_dir(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    try:
        resolved.relative_to(OUTPUTS_ROOT)
    except ValueError as exc:
        raise ValueError(
            f"DYNAMIC_V3_ENDPOINT_AUDIT_OUTPUT_OUTSIDE_PROJECT_OUTPUTS:{resolved}"
        ) from exc
    if resolved == OUTPUTS_ROOT or resolved.exists():
        raise FileExistsError(f"DYNAMIC_V3_ENDPOINT_AUDIT_OUTPUT_MUST_BE_NEW:{resolved}")
    resolved.mkdir(parents=True)
    return resolved


def _validate_root_binding(pt_root: Path, aidocking_root: Path) -> None:
    pt = json.loads((pt_root / "root_manifest.json").read_text(encoding="utf-8"))
    source = json.loads(
        (aidocking_root / "root_manifest.json").read_text(encoding="utf-8")
    )
    if str(pt.get("aidocking_root_build_uid", "")) != str(
        source.get("root_build_uid", "")
    ):
        raise ValueError("DYNAMIC_V3_ENDPOINT_AUDIT_AIDOCKING_ROOT_BINDING_MISMATCH")


def _load_bound_canonical_ligand(sample, aidocking_root: Path):
    from multiflowdock.chemistry.torsion_v2.topology import build_torsion_v2_topology
    from multiflowdock.data_v2.aidocking import read_admitted_ligand_identity
    from multiflowdock.data_v2_candidate.identity import sha256_file

    sample_dir = aidocking_root / "samples" / safe_raw_sample_component(sample.complex_id)
    manifest = json.loads(
        (sample_dir / "artifact_manifest.json").read_text(encoding="utf-8")
    )
    for key in ("sample_uid", "source_snapshot_uid"):
        if str(manifest.get(key, "")) != str(sample.meta.get(key, "")):
            raise ValueError(f"DYNAMIC_V3_ENDPOINT_AUDIT_SOURCE_{key.upper()}_MISMATCH")
    for key, input_key in (
        ("ligand_identity_uid", "ligand_identity_uid"),
        ("ligand_atom_order_uid", "aidocking_ligand_artifact_atom_order_uid"),
    ):
        if str(manifest.get(key, "")) != str(sample.inputs.get(input_key, "")):
            raise ValueError(f"DYNAMIC_V3_ENDPOINT_AUDIT_SOURCE_{key.upper()}_MISMATCH")
    entries = [
        item for item in manifest.get("artifacts", [])
        if str(item.get("relative_path", "")) == "input/ligand_identity.sdf"
    ]
    if len(entries) != 1:
        raise ValueError("DYNAMIC_V3_ENDPOINT_AUDIT_IDENTITY_ARTIFACT_MISSING")
    identity_path = sample_dir / "input" / "ligand_identity.sdf"
    if sha256_file(identity_path) != str(entries[0].get("content_sha256", "")):
        raise ValueError("DYNAMIC_V3_ENDPOINT_AUDIT_IDENTITY_ARTIFACT_HASH_MISMATCH")
    identity_mol, identity_meta = read_admitted_ligand_identity(identity_path)
    if identity_meta.artifact_atom_order_uid != str(manifest["ligand_atom_order_uid"]):
        raise ValueError("DYNAMIC_V3_ENDPOINT_AUDIT_ARTIFACT_ORDER_MISMATCH")
    canonical_mol, topology = build_torsion_v2_topology(identity_mol)
    if (
        topology.identity.identity_uid != str(sample.inputs["ligand_identity_uid"])
        or topology.identity.atom_order_uid != str(sample.inputs["ligand_atom_order_uid"])
    ):
        raise ValueError("DYNAMIC_V3_ENDPOINT_AUDIT_CANONICAL_IDENTITY_MISMATCH")
    return canonical_mol


def _distribution(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    return {
        "n": len(values),
        "mean": float(statistics.fmean(values)),
        "median": float(statistics.median(values)),
        "min": float(min(values)),
        "max": float(max(values)),
    }


def _append_result(rows, failures, row, identity):
    """Reject non-JSON/finite results while the sample identity is available."""
    try:
        json.dumps(row, allow_nan=False)
    except (ValueError, TypeError) as exc:
        failures.append({**identity, "error": f"INVALID_AUDIT_RESULT:{exc}"})
        return False
    rows.append(row)
    return True


def _chosen_summary(rows, material_threshold):
    chosen, improvements = [], []
    for row in rows:
        candidate = row["decision_support_candidate"]
        if candidate == "inconclusive":
            continue
        a = row["measured_canonical_rmsd_a"]
        b = row["optimized_canonical_rmsd_a"]
        # Aggregate the authoritative selector's choice, not a second min rule.
        value = b if candidate == "optimized" else a
        chosen.append(value)
        improvements.append(a - value)
    return {
        "chosen_canonical_rmsd_a": _distribution(chosen),
        "chosen_improvement_a": _distribution(improvements),
        "chosen_materially_better_n": sum(v > 0 and v >= material_threshold for v in improvements),
        "chosen_tail_gt2a_n": sum(v > 2 for v in chosen),
        "chosen_unresolved_n": len(rows) - len(chosen),
        "raw_optimized_materially_better_n": sum(
            r["measured_minus_optimized_improvement_a"] > 0
            and r["measured_minus_optimized_improvement_a"] >= material_threshold
            for r in rows
        ),
        "optimized_materially_better_n": sum(
            r["optimized_eligible"]
            and r["measured_minus_optimized_improvement_a"] > 0
            and r["measured_minus_optimized_improvement_a"] >= material_threshold
            for r in rows
        ),
    }


def _selection(loaders: list[StrictPTV2Loader], indices: tuple[int, ...], limit: int):
    total = sum(len(loader) for loader in loaders)
    chosen = indices or tuple(range(min(limit, total)))
    if not chosen or any(index >= total for index in chosen):
        raise ValueError(
            f"DYNAMIC_V3_ENDPOINT_AUDIT_SELECTION_INVALID:total={total}:indices={chosen}"
        )
    offsets = []
    cursor = 0
    for loader in loaders:
        offsets.append(cursor)
        cursor += len(loader)
    result = []
    for global_index in chosen:
        for root_index in range(len(loaders) - 1, -1, -1):
            if global_index >= offsets[root_index]:
                result.append((global_index, root_index, global_index - offsets[root_index]))
                break
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only measured-vs-optimized ligand endpoint audit."
    )
    parser.add_argument("--pt-root", action="append", required=True)
    parser.add_argument("--aidocking-root", action="append", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--sample-limit", type=int, default=16)
    parser.add_argument("--sample-indices", default="")
    parser.add_argument("--symmetry-max-matches", type=int, default=256)
    parser.add_argument("--parity-tolerance-a", type=float, default=1e-4)
    parser.add_argument("--no-worse-tolerance-a", type=float, default=1e-4)
    parser.add_argument("--material-improvement-a", type=float, default=0.05)
    args = parser.parse_args()

    if len(args.pt_root) != len(args.aidocking_root):
        raise ValueError("DYNAMIC_V3_ENDPOINT_AUDIT_ROOT_PAIR_COUNT_MISMATCH")
    if args.sample_limit < 1 or args.symmetry_max_matches < 1:
        raise ValueError("DYNAMIC_V3_ENDPOINT_AUDIT_INVALID_LIMIT")
    for value in (
        args.parity_tolerance_a,
        args.no_worse_tolerance_a,
        args.material_improvement_a,
    ):
        if not math.isfinite(value) or value < 0:
            raise ValueError("DYNAMIC_V3_ENDPOINT_AUDIT_INVALID_TOLERANCE")

    output = _validate_output_dir(Path(args.output_dir))
    pt_roots = [Path(value).expanduser().resolve() for value in args.pt_root]
    source_roots = [Path(value).expanduser().resolve() for value in args.aidocking_root]
    for pt_root, source_root in zip(pt_roots, source_roots):
        _validate_root_binding(pt_root, source_root)
    loaders = [
        StrictPTV2Loader(root, profile=BuildProfile.GENERATOR_TRAINING)
        for root in pt_roots
    ]
    selected = _selection(
        loaders, _parse_indices(args.sample_indices), int(args.sample_limit)
    )

    rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    for ordinal, (global_index, root_index, local_index) in enumerate(selected, 1):
        try:
            sample = loaders[root_index].load_index(local_index)
            if sample.targets is None:
                raise ValueError("DYNAMIC_V3_ENDPOINT_AUDIT_TARGETS_HIDDEN")
            target_graph = sample.artifacts.get("target_graph")
            if not isinstance(target_graph, dict):
                raise ValueError("DYNAMIC_V3_ENDPOINT_AUDIT_TARGET_GRAPH_MISSING")
            reachability = target_graph.get("torsion_v2_reachability")
            if not isinstance(reachability, dict):
                raise ValueError("DYNAMIC_V3_ENDPOINT_AUDIT_REACHABILITY_MISSING")
            packed = collate_strict_pt_v2([sample])
            if packed.targets is None:
                raise ValueError("DYNAMIC_V3_ENDPOINT_AUDIT_PACKED_TARGETS_HIDDEN")
            audit = audit_ligand_endpoint_targets(
                packed.inputs,
                packed.targets,
                reachability,
                target_graph["target_lig_atom_pos_reachable_projection"],
                parity_tolerance_a=float(args.parity_tolerance_a),
                no_worse_tolerance_a=float(args.no_worse_tolerance_a),
            )
            molecule = _load_bound_canonical_ligand(sample, source_roots[root_index])
            target_np = torch.as_tensor(
                packed.targets["target_lig_atom_pos_holo_apo"]
            ).detach().cpu().numpy()
            measured_internal = audit["measured"]["internal_atom_pos"].detach().cpu().numpy()
            optimized_internal = audit["optimized"]["internal_atom_pos"].detach().cpu().numpy()
            measured_sym = bounded_symmetry_rmsd(
                molecule, measured_internal, target_np,
                max_matches=int(args.symmetry_max_matches),
            )
            optimized_sym = bounded_symmetry_rmsd(
                molecule, optimized_internal, target_np,
                max_matches=int(args.symmetry_max_matches),
            )
            row = {
                "ordinal": ordinal,
                "global_index": global_index,
                "root_index": root_index,
                "local_index": local_index,
                "complex_id": sample.complex_id,
                "sample_uid": str(sample.meta["sample_uid"]),
                "torsion_n": audit["torsion_n"],
                "valid_torsion_n": audit["valid_torsion_n"],
                "measured_canonical_rmsd_a": audit["measured_canonical_rmsd_a"],
                "optimized_canonical_rmsd_a": audit["optimized_canonical_rmsd_a"],
                "measured_minus_optimized_improvement_a": audit[
                    "measured_minus_optimized_improvement_a"
                ],
                "measured_reachability_symmetry_kabsch_rmsd_a": float(measured_sym.rmsd),
                "optimized_reachability_symmetry_kabsch_rmsd_a": float(optimized_sym.rmsd),
                "optimized_replay_vs_stored_projection_rmsd_a": audit[
                    "optimized_replay_vs_stored_projection_rmsd_a"
                ],
                "optimized_is_no_worse": audit["optimized_is_no_worse"],
                "finite_ok": audit["finite_ok"],
                "chirality_ok": audit["chirality_ok"],
                "bond_length_invariance_ok": audit["bond_length_invariance_ok"],
                "bond_angle_invariance_ok": audit["bond_angle_invariance_ok"],
                "bond_invariance_ok": audit["bond_invariance_ok"],
                "measured_rotation_identifiable": audit[
                    "measured_rotation_identifiable"
                ],
                "optimized_rotation_identifiable": audit[
                    "optimized_rotation_identifiable"
                ],
                "rotation_identifiable": audit["rotation_identifiable"],
                "parity_ok": audit["parity_ok"],
                "optimized_legal": audit["optimized_legal"],
                "optimized_eligible": audit["optimized_eligible"],
                "measured_eligible": audit["measured_eligible"],
                "fatal_failure_codes": audit["fatal_failure_codes"],
                "decision_support_candidate": audit["decision_support_candidate"],
                "decision_support_reason": audit["decision_support_reason"],
                "stored_target_theta_replay_rmsd_a": float(
                    reachability["target_theta_replay_rmsd"]
                ),
                "stored_optimized_reachable_rmsd_a": float(
                    reachability["optimized_reachable_rmsd"]
                ),
                "stored_target_theta_replay_symmetry_rmsd_a": float(
                    reachability["target_theta_replay_symmetry_rmsd"]
                ),
                "stored_optimized_reachable_symmetry_rmsd_a": float(
                    reachability["optimized_reachable_symmetry_rmsd"]
                ),
                "optimizer_converged": bool(reachability.get("optimizer_converged", False)),
                "optimizer_nfev": int(reachability.get("optimizer_nfev", 0)),
                "reachability_failure_codes": list(reachability.get("failure_codes", ())),
                "symmetry_match_count_measured": int(measured_sym.match_count_evaluated),
                "symmetry_match_count_optimized": int(optimized_sym.match_count_evaluated),
                "symmetry_truncated": bool(measured_sym.truncated or optimized_sym.truncated),
            }
            if not _append_result(rows, failures, row, {
                "ordinal": ordinal, "global_index": global_index,
                "root_index": root_index, "local_index": local_index,
                "complex_id": sample.complex_id,
            }):
                print(f"[ENDPOINT_AUDIT_FAIL] {failures[-1]}", flush=True)
                continue
            print(
                f"[ENDPOINT_AUDIT_PROGRESS] {ordinal}/{len(selected)} "
                f"sample={sample.complex_id} measured={row['measured_canonical_rmsd_a']:.4f} "
                f"optimized={row['optimized_canonical_rmsd_a']:.4f} "
                f"parity={row['optimized_replay_vs_stored_projection_rmsd_a']:.6g}",
                flush=True,
            )
        except Exception as exc:
            failure = {
                "ordinal": ordinal,
                "global_index": global_index,
                "root_index": root_index,
                "local_index": local_index,
                "error": f"{type(exc).__name__}:{exc}",
            }
            failures.append(failure)
            print(f"[ENDPOINT_AUDIT_FAIL] {failure}", flush=True)

    parity_failures = [row for row in rows if not row["parity_ok"]]
    unidentifiable = [row for row in rows if not row["rotation_identifiable"]]
    inconclusive = [
        row for row in rows
        if row["decision_support_candidate"] == "inconclusive"
    ]
    improvements = [row["measured_minus_optimized_improvement_a"] for row in rows]
    measured = [row["measured_canonical_rmsd_a"] for row in rows]
    optimized = [row["optimized_canonical_rmsd_a"] for row in rows]
    measured_sym = [
        row["measured_reachability_symmetry_kabsch_rmsd_a"] for row in rows
    ]
    optimized_sym = [
        row["optimized_reachability_symmetry_kabsch_rmsd_a"] for row in rows
    ]
    execution_status = (
        "PASS" if len(rows) == len(selected) and not failures else "FAIL"
    )
    if execution_status != "PASS" or parity_failures or unidentifiable or inconclusive:
        target_decision = "INCONCLUSIVE"
    elif any(row["optimized_eligible"] for row in rows):
        target_decision = "OPTIMIZED_ELIGIBLE"
    else:
        target_decision = "KEEP_MEASURED"
    summary = {
        "execution_status": execution_status,
        "target_decision": target_decision,
        "semantics": {
            "measured": "PT V2 measured holo-minus-seed canonical torsion delta, replayed by the current Dynamic Torch decoder then rigid-fitted to measured holo.",
            "optimized": "PT V2 stored bounded numerical same-DOF reachability witness, replayed by the same Dynamic Torch decoder then rigid-fitted to measured holo.",
            "warning": "Optimized is a bounded numerical witness, not a proof of the global best reachable endpoint. This audit does not change the FM target.",
        },
        "selected_n": len(selected),
        "completed_n": len(rows),
        "failure_n": len(failures),
        "parity_failure_n": len(parity_failures),
        "rotation_unidentifiable_n": len(unidentifiable),
        "candidate_inconclusive_n": len(inconclusive),
        "thresholds": {
            "parity_tolerance_a": float(args.parity_tolerance_a),
            "no_worse_tolerance_a": float(args.no_worse_tolerance_a),
            "material_improvement_a": float(args.material_improvement_a),
        },
        "measured_canonical_rmsd_a": _distribution(measured),
        "optimized_canonical_rmsd_a": _distribution(optimized),
        "measured_reachability_symmetry_kabsch_rmsd_a": _distribution(measured_sym),
        "optimized_reachability_symmetry_kabsch_rmsd_a": _distribution(optimized_sym),
        "measured_minus_optimized_improvement_a": _distribution(improvements),
        "optimized_no_worse_n": sum(row["optimized_is_no_worse"] for row in rows),
        "optimized_legal_n": sum(row["optimized_legal"] for row in rows),
        "optimized_eligible_n": sum(row["optimized_eligible"] for row in rows),
        "per_row_candidate_counts": {
            name: sum(row["decision_support_candidate"] == name for row in rows)
            for name in ("measured", "optimized", "inconclusive")
        },
        **_chosen_summary(rows, float(args.material_improvement_a)),
        "measured_tail_gt2a_n": sum(value > 2.0 for value in measured),
        "optimized_tail_gt2a_n": sum(value > 2.0 for value in optimized),
        "max_optimized_replay_vs_stored_projection_rmsd_a": (
            max(
                row["optimized_replay_vs_stored_projection_rmsd_a"]
                for row in rows
            ) if rows else None
        ),
        "decision_boundary": (
            "OPTIMIZED_ELIGIBLE means at least one row has a legal, parity-clean, "
            "identifiable and no-worse optimized candidate. A later target migration "
            "must select the best legal candidate per row, retain measured where B is "
            "worse or ineligible, and require material aggregate benefit."
        ),
    }
    with (output / "per_sample.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    with (output / "failures.jsonl").open("w", encoding="utf-8") as handle:
        for row in failures:
            handle.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    _write_json(output / "summary.json", summary)
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    print(
        f"[ENDPOINT_TARGET_AUDIT_EXECUTION_{execution_status}] "
        f"target_decision={target_decision} output={output}"
    )
    return 0 if execution_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
