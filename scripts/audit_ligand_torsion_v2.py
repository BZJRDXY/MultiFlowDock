#!/usr/bin/env python3
"""Deterministic read-only audit for ligand torsion V2 feasibility.

The script reads identity SDF, optional legacy graph/torsion/canonical sidecars,
and holo target. It never mutates those inputs. Reports are written only below
``--output-dir``.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import argparse
from collections import Counter
import hashlib
import json
import platform
from typing import Any, Mapping

import numpy as np
import torch
from rdkit import Chem, rdBase

from multiflowdock.chemistry.torsion_v2.conformer import compare_canonical_conformer_hydrogen_modes
from multiflowdock.chemistry.torsion_v2.enumeration import comparison_payload, classify_bond_chemistry
from multiflowdock.chemistry.torsion_v2.identity import canonical_heavy_identity
from multiflowdock.chemistry.torsion_v2.reachability import ReachabilityProtocol, measure_reachability
from multiflowdock.chemistry.torsion_v2.topology import build_torsion_v2_topology
from multiflowdock.chemistry.torsion_v2.validator import validate_conformer_geometry, validate_torsion_topology_strict


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _input_snapshot(paths: list[Path]) -> dict[str, dict[str, Any]]:
    result = {}
    for path in sorted(set(paths)):
        st = path.stat()
        result[str(path)] = {
            "size": int(st.st_size),
            "mtime_ns": int(st.st_mtime_ns),
            "sha256": _sha256_file(path),
        }
    return result


def _read_sdf(path: Path) -> Chem.Mol:
    supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
    for mol in supplier:
        if mol is not None:
            return mol
    raise ValueError(f"no valid molecule in {path}")


def _resolve(row: Mapping[str, Any], key: str, base: Path) -> Path | None:
    value = row.get(key)
    if not value:
        return None
    path = Path(str(value))
    return path if path.is_absolute() else (base / path).resolve()


def _load_mapping(path: Path | None) -> Mapping[str, Any] | None:
    if path is None:
        return None
    value = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(value, Mapping):
        return value
    return {"__type__": type(value).__name__, "__repr__": repr(value)[:1000]}


def _to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _decode_legacy_atomic_numbers(graph: Mapping[str, Any] | None) -> tuple[np.ndarray | None, str]:
    """Decode atomic numbers only from schemas present in current MultiFlowDock.

    ``chemistry/ligand.py::atom_features`` stores 20 atomic-number bins followed
    by scalar ``min(Z,100)/100`` at feature column 20.  This decoder validates
    that scalar before accepting it; unknown schemas remain explicitly unknown.
    """
    if graph is None:
        return None, "GRAPH_ABSENT"
    for key in ("lig_atom_z", "atomic_numbers", "lig_atomic_numbers"):
        if key in graph:
            arr = _to_numpy(graph[key]).reshape(-1).astype(np.int64, copy=False)
            return arr, f"EXPLICIT_VECTOR:{key}"
    feat = graph.get("lig_atom_feat")
    if feat is None:
        return None, "ATOMIC_NUMBER_FIELD_ABSENT"
    arr = _to_numpy(feat)
    if arr.ndim != 2 or arr.shape[1] <= 20:
        return None, f"UNKNOWN_LIG_ATOM_FEAT_SHAPE:{list(arr.shape)}"
    z_float = np.asarray(arr[:, 20], dtype=np.float64) * 100.0
    z_round = np.rint(z_float).astype(np.int64)
    if np.any(z_round < 1) or np.any(z_round > 100) or not np.allclose(z_float, z_round, atol=1e-3, rtol=0.0):
        return None, "LIG_ATOM_FEAT_Z_SCALAR_VALIDATION_FAILED"
    return z_round, "CURRENT_ATOM_FEATURES_COLUMN_20"


def _extract_graph_explicit_h(graph: Mapping[str, Any] | None) -> tuple[int | None, int | None, str]:
    atomic_numbers, source = _decode_legacy_atomic_numbers(graph)
    if atomic_numbers is None:
        feat = None if graph is None else graph.get("lig_atom_feat")
        atom_count = None
        if feat is not None:
            arr = _to_numpy(feat)
            atom_count = int(arr.shape[0]) if arr.ndim else None
        return None, atom_count, source
    return int(np.sum(atomic_numbers == 1)), int(len(atomic_numbers)), source


def _normalize_group(value: Any) -> list[int]:
    if isinstance(value, Mapping):
        value = value.get("group", [])
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().reshape(-1).tolist()
    elif isinstance(value, np.ndarray):
        value = value.reshape(-1).tolist()
    return [int(x) for x in value] if isinstance(value, (list, tuple)) else []


def _extract_old_rotor(graph: Mapping[str, Any] | None, raw_identity: Chem.Mol) -> dict[str, Any]:
    if graph is None:
        return {"present": False}
    bonds = graph.get("rotatable_bonds", [])
    quads = graph.get("torsion_dihedral_quads", [])
    groups_raw = graph.get("torsion_groups", [])
    meta = graph.get("torsion_groups_meta", [])
    b = _to_numpy(bonds).astype(np.int64, copy=False).reshape(-1, 2) if _to_numpy(bonds).size else np.zeros((0, 2), dtype=np.int64)
    q = _to_numpy(quads).astype(np.int64, copy=False).reshape(-1, 4) if _to_numpy(quads).size else np.zeros((0, 4), dtype=np.int64)
    groups = [_normalize_group(x) for x in groups_raw] if isinstance(groups_raw, (list, tuple)) else []
    full_meta_count = 0
    for item in meta if isinstance(meta, (list, tuple)) else []:
        if isinstance(item, Mapping) and all(k in item for k in ("bond", "group", "root_atom")):
            full_meta_count += 1

    atomic_numbers, z_source = _decode_legacy_atomic_numbers(graph)
    source_z = np.asarray([a.GetAtomicNum() for a in raw_identity.GetAtoms()], dtype=np.int64)
    atom_order_compatible = bool(
        atomic_numbers is not None
        and len(atomic_numbers) == len(source_z)
        and np.array_equal(atomic_numbers, source_z)
    )
    action_rows: list[dict[str, Any]] = []
    for idx, pair in enumerate(b.tolist()):
        group = groups[idx] if idx < len(groups) else []
        quad = q[idx].tolist() if idx < len(q) else [-1, -1, -1, -1]
        row: dict[str, Any] = {"index": idx, "bond": pair, "group": group, "quad": quad}
        if atom_order_compatible:
            a, axis_b = map(int, pair)
            row["chemistry_class"] = list(classify_bond_chemistry(raw_identity, pair))
            row["quad_contains_h"] = bool(any(0 <= x < len(source_z) and source_z[x] == 1 for x in quad if x >= 0))
            # Axis endpoint b is stationary under an ideal axis rotation.  If
            # every other group atom is H, this action changes no off-axis
            # heavy atom and is classified as H-only at topology level.
            non_axis_group = [x for x in group if x != axis_b and 0 <= x < len(source_z)]
            row["h_only_moving_group"] = bool(non_axis_group and all(source_z[x] == 1 for x in non_axis_group))
            row["group_contains_h"] = bool(any(0 <= x < len(source_z) and source_z[x] == 1 for x in group))
        else:
            row.update({
                "chemistry_class": ["ATOM_ORDER_UNVERIFIED"],
                "quad_contains_h": None,
                "h_only_moving_group": None,
                "group_contains_h": None,
            })
        action_rows.append(row)

    restricted_labels = {"AMIDE_LIKE_C_N", "ESTER_ACID_LIKE_C_O"}
    return {
        "present": True,
        "rotor_count": int(len(b)),
        "bonds": b.tolist(),
        "quad_count": int(len(q)),
        "quads": q.tolist(),
        "group_count": int(len(groups)) if isinstance(groups, list) else None,
        "complete_group_root_meta_count": int(full_meta_count),
        "rotatable_bond_smarts": str(graph.get("rotatable_bond_smarts", "")),
        "atomic_number_decode_source": z_source,
        "raw_identity_atom_order_compatible": atom_order_compatible,
        "h_only_rotor_count": sum(int(x.get("h_only_moving_group") is True) for x in action_rows),
        "restricted_rotor_count": sum(int(bool(restricted_labels & set(x.get("chemistry_class", [])))) for x in action_rows),
        "quad_contains_h_count": sum(int(x.get("quad_contains_h") is True) for x in action_rows),
        "actions": action_rows,
    }

def _sidecar_identity_coverage(sidecar: Mapping[str, Any] | None) -> dict[str, Any]:
    if sidecar is None:
        return {"present": False}
    keys = set(sidecar.keys())
    required = {
        "oriented_bond",
        "rotating_group",
        "root_atom",
        "fragment_id",
        "quad",
        "axis_sign",
        "apply_order",
        "protocol_version",
        "action_uid",
    }
    # Legacy sidecars are often vector fields; this check intentionally asks
    # whether complete action identity is represented, not only bond+quad.
    complete = required <= keys
    return {
        "present": True,
        "keys": sorted(str(x) for x in keys),
        "complete_action_identity_present": bool(complete),
        "missing_action_identity_fields": sorted(required - keys),
    }


def _canonical_xyz(sidecar: Mapping[str, Any] | None) -> np.ndarray | None:
    if sidecar is None:
        return None
    for key in ("canonical_seed_xyz", "canonical_xyz", "lig_atom_pos_rdkit", "xyz"):
        if key in sidecar:
            arr = np.asarray(sidecar[key], dtype=np.float64)
            if arr.ndim == 2 and arr.shape[1] == 3:
                return arr
    return None


def audit_row(row: Mapping[str, Any], base: Path, args: argparse.Namespace) -> tuple[dict[str, Any], list[Path]]:
    sample_id = str(row.get("sample_id", "UNNAMED"))
    identity_path = _resolve(row, "identity_sdf", base)
    holo_path = _resolve(row, "holo_sdf", base)
    graph_path = _resolve(row, "graph_pt", base)
    torsion_path = _resolve(row, "torsion_sidecar", base)
    canonical_path = _resolve(row, "canonical_sidecar", base)
    multiframe_path = _resolve(row, "multiframe_npz", base)
    input_paths = [p for p in (identity_path, holo_path, graph_path, torsion_path, canonical_path, multiframe_path) if p is not None]
    if identity_path is None:
        raise ValueError(f"{sample_id}: identity_sdf is required")

    raw_identity = _read_sdf(identity_path)
    heavy, topology = build_torsion_v2_topology(raw_identity)
    topology_validation = validate_torsion_topology_strict(heavy, topology)
    raw_enum = comparison_payload(raw_identity)
    heavy_enum = comparison_payload(heavy)
    graph = _load_mapping(graph_path)
    torsion_sidecar = _load_mapping(torsion_path)
    canonical_sidecar = _load_mapping(canonical_path)
    graph_h_count, graph_atom_count, graph_z_source = _extract_graph_explicit_h(graph)
    old_rotor = _extract_old_rotor(graph, raw_identity)

    result: dict[str, Any] = {
        "sample_id": sample_id,
        "input_paths": {k: str(v) if v is not None else None for k, v in {
            "identity_sdf": identity_path, "holo_sdf": holo_path, "graph_pt": graph_path,
            "torsion_sidecar": torsion_path, "canonical_sidecar": canonical_path,
            "multiframe_npz": multiframe_path,
        }.items()},
        "runtime": {
            "python": platform.python_version(),
            "rdkit": str(rdBase.rdkitVersion),
            "torch": str(torch.__version__),
            "numpy": str(np.__version__),
        },
        "identity": topology.identity.payload(),
        "explicit_h": {
            "identity_sdf_explicit_h_count": int(topology.identity.explicit_h_count),
            "legacy_graph_explicit_h_count": graph_h_count,
            "legacy_graph_atom_count": graph_atom_count,
            "legacy_graph_atomic_number_decode_source": graph_z_source,
            "v2_action_topology_heavy_only": bool(all(heavy.GetAtomWithIdx(i).GetAtomicNum() != 1 for a in topology.actions for i in a.rotating_group)),
        },
        "enumeration_on_raw_representation": raw_enum,
        "enumeration_on_canonical_heavy_identity": heavy_enum,
        "legacy_graph": old_rotor,
        "legacy_torsion_sidecar_contract": _sidecar_identity_coverage(torsion_sidecar),
        "v2_topology": topology.payload(),
        "v2_topology_validation": topology_validation.payload(),
    }

    if not args.skip_seed_protocol_compare:
        result["canonical_seed_protocol_compare"] = compare_canonical_conformer_hydrogen_modes(
            heavy, seed=int(args.seed), num_confs=int(args.seed_num_confs)
        )

    seed_xyz = _canonical_xyz(canonical_sidecar)
    if seed_xyz is None and not args.skip_seed_protocol_compare:
        add_h = result["canonical_seed_protocol_compare"]["temporary_add_hs"]
        if add_h["success"]:
            # Rebuild once with the same deterministic protocol to obtain xyz;
            # the comparison payload intentionally does not store coordinates.
            from multiflowdock.chemistry.torsion_v2.conformer import CanonicalConformerProtocol, build_canonical_conformer_candidate
            seed_result = build_canonical_conformer_candidate(
                heavy,
                protocol=CanonicalConformerProtocol(
                    hydrogen_mode="temporary_add_hs", random_seed=int(args.seed),
                    num_confs=int(args.seed_num_confs), rdkit_internal_threads=1,
                ),
            )
            seed_xyz = seed_result.xyz if seed_result.success else None
    if seed_xyz is not None:
        result["canonical_seed_geometry_validation"] = validate_conformer_geometry(seed_xyz, topology).payload()

    if holo_path is not None and seed_xyz is not None:
        raw_holo = _read_sdf(holo_path)
        holo_heavy, holo_identity = canonical_heavy_identity(raw_holo)
        mapping_ok = bool(
            holo_identity.identity_uid == topology.identity.identity_uid
            and holo_identity.atom_order_uid == topology.identity.atom_order_uid
            and holo_heavy.GetNumConformers() > 0
        )
        result["identity_holo_mapping"] = {
            "valid": mapping_ok,
            "identity_uid_match": holo_identity.identity_uid == topology.identity.identity_uid,
            "atom_order_uid_match": holo_identity.atom_order_uid == topology.identity.atom_order_uid,
            "holo_mapping_uid": holo_identity.mapping_uid,
        }
        if mapping_ok:
            target_xyz = np.asarray(holo_heavy.GetConformer(0).GetPositions(), dtype=np.float64)
            reach = measure_reachability(
                heavy,
                topology,
                seed_xyz,
                target_xyz,
                protocol=ReachabilityProtocol(
                    optimizer_method="Powell",
                    optimizer_n_starts=int(args.optimizer_n_starts),
                    optimizer_maxiter=int(args.optimizer_maxiter),
                    optimizer_seed=int(args.seed),
                    symmetry_max_matches=int(args.symmetry_max_matches),
                    centroid_policy=str(args.centroid_policy),
                ),
            )
            result["reachability"] = reach.payload()
        else:
            result["reachability"] = {"failure_codes": ["ATOM_MAPPING_FAILURE"]}

    if multiframe_path is not None:
        with np.load(multiframe_path, allow_pickle=False) as handle:
            frames = np.asarray(handle["xyz"], dtype=np.float64)
        frame_valid = [validate_conformer_geometry(frame, topology).payload() for frame in frames]
        result["multiframe_geometry_validation"] = {
            "frame_count": int(len(frames)),
            "frames": frame_valid,
        }

    failures: list[str] = []
    if not topology_validation.valid:
        failures.append("TORSION_TOPOLOGY_INVALID")
    if not result["explicit_h"]["v2_action_topology_heavy_only"]:
        failures.append("V2_ACTION_NOT_HEAVY_ONLY")
    if result.get("identity_holo_mapping", {}).get("valid") is False:
        failures.append("ATOM_MAPPING_FAILURE")
    failures.extend(result.get("reachability", {}).get("failure_codes", []))
    result["failure_codes"] = sorted(set(failures))
    result["decision"] = "PASS_CANDIDATE_AUDIT" if not result["failure_codes"] else "REVIEW_REQUIRED"
    return result, input_paths


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    failures = Counter(code for row in rows for code in row.get("failure_codes", []))
    explicit_identity = sum(int(row["explicit_h"]["identity_sdf_explicit_h_count"] > 0) for row in rows)
    graph_known = [row["explicit_h"]["legacy_graph_explicit_h_count"] for row in rows if row["explicit_h"]["legacy_graph_explicit_h_count"] is not None]
    graph_explicit = sum(int(x > 0) for x in graph_known)
    legacy_disagreements = sum(len(row["enumeration_on_canonical_heavy_identity"]["bond_level_disagreements"]) for row in rows)
    old_h_only = sum(int(row.get("legacy_graph", {}).get("h_only_rotor_count", 0)) for row in rows)
    old_restricted = sum(int(row.get("legacy_graph", {}).get("restricted_rotor_count", 0)) for row in rows)
    old_quad_h = sum(int(row.get("legacy_graph", {}).get("quad_contains_h_count", 0)) for row in rows)
    release_fix_removed = sum(len(row["enumeration_on_raw_representation"]["official_9096_bond_level_removed"]) for row in rows)
    reach_rows = [row["reachability"] for row in rows if "reachability" in row and "rigid_only_rmsd" in row["reachability"]]
    return {
        "sample_count": len(rows),
        "pass_count": sum(int(row["decision"] == "PASS_CANDIDATE_AUDIT") for row in rows),
        "review_count": sum(int(row["decision"] != "PASS_CANDIDATE_AUDIT") for row in rows),
        "identity_explicit_h_sample_count": explicit_identity,
        "legacy_graph_explicit_h_known_count": len(graph_known),
        "legacy_graph_explicit_h_sample_count": graph_explicit,
        "heavy_identity_legacy_vs_v2_bond_disagreement_count": legacy_disagreements,
        "legacy_graph_h_only_rotor_count": old_h_only,
        "legacy_graph_restricted_rotor_count": old_restricted,
        "legacy_graph_quad_contains_h_count": old_quad_h,
        "raw_representation_pr9096_removed_bond_count": release_fix_removed,
        "failure_counts": dict(sorted(failures.items())),
        "reachability": {
            "count": len(reach_rows),
            "rigid_only_rmsd": [float(x["rigid_only_rmsd"]) for x in reach_rows],
            "target_theta_replay_rmsd": [float(x["target_theta_replay_rmsd"]) for x in reach_rows],
            "optimized_reachable_rmsd": [float(x["optimized_reachable_rmsd"]) for x in reach_rows],
            "forward_reverse_error": [float(x["forward_reverse_error"]) for x in reach_rows],
            "torsion_order_error": [float(x["torsion_order_error"]) for x in reach_rows],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", "--outdir", dest="output_dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--seed-num-confs", type=int, default=8)
    parser.add_argument("--optimizer-n-starts", type=int, default=3)
    parser.add_argument("--optimizer-maxiter", type=int, default=150)
    parser.add_argument("--symmetry-max-matches", type=int, default=256)
    parser.add_argument("--centroid-policy", choices=("none", "preserve_heavy_centroid"), default="none")
    parser.add_argument("--skip-seed-protocol-compare", action="store_true")
    parser.add_argument("--assert-read-only", action="store_true")
    args = parser.parse_args()

    manifest = args.manifest.resolve()
    base = manifest.parent
    rows_in = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    all_inputs = [manifest]
    for row in rows_in:
        for key in ("identity_sdf", "holo_sdf", "graph_pt", "torsion_sidecar", "canonical_sidecar", "multiframe_npz"):
            path = _resolve(row, key, base)
            if path is not None:
                all_inputs.append(path)
    before = _input_snapshot(all_inputs)
    outputs = []
    for row in rows_in:
        result, _ = audit_row(row, base, args)
        outputs.append(result)
    after = _input_snapshot(all_inputs)
    read_only_ok = before == after
    if args.assert_read_only and not read_only_ok:
        raise RuntimeError("one or more audit input files changed")

    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "audit_samples.jsonl").write_text(
        "".join(json.dumps(x, sort_keys=True, separators=(",", ":")) + "\n" for x in outputs), encoding="utf-8"
    )
    summary = _summary(outputs)
    summary["runtime"] = {"python": platform.python_version(), "rdkit": str(rdBase.rdkitVersion), "torch": str(torch.__version__)}
    summary["manifest_sha256"] = _sha256_file(manifest)
    summary["read_only_input_snapshot_equal"] = read_only_ok
    (out / "audit_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    md = [
        "# Ligand Torsion V2 Read-only Audit Summary", "",
        f"- Samples: {summary['sample_count']}",
        f"- Candidate pass/review: {summary['pass_count']} / {summary['review_count']}",
        f"- RDKit: `{summary['runtime']['rdkit']}`",
        f"- Input snapshot unchanged: `{read_only_ok}`",
        f"- Heavy-identity legacy↔V2 bond disagreements: {summary['heavy_identity_legacy_vs_v2_bond_disagreement_count']}",
        f"- PR #9096 bonds removed on raw representations: {summary['raw_representation_pr9096_removed_bond_count']}",
        "", "## Failure counts", "",
    ]
    md.extend([f"- `{k}`: {v}" for k, v in summary["failure_counts"].items()] or ["- None"])
    md += ["", "This report is evidence from the supplied fixed manifest only; it is not a claim about the absent full production cache roots.", ""]
    (out / "audit_summary.md").write_text("\n".join(md), encoding="utf-8")
    (out / "input_snapshot_before.json").write_text(json.dumps(before, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out / "input_snapshot_after.json").write_text(json.dumps(after, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(out / "audit_summary.json")


if __name__ == "__main__":
    main()

