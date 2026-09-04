#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiflowdock.chemistry.rdkit_seed_contract import (
    graph_ligand_atomic_numbers,
    graph_ligand_bond_topology,
    validate_rdkit_seed_pair,
)


def check_one(
    d: Path,
    *,
    canonical_name: str,
    torsion_name: str,
) -> tuple[bool, str, bool, str, str, str]:
    cp = d / canonical_name
    if not cp.exists():
        return False, "missing canonical PT", False, torsion_name, "", ""
    try:
        can = torch.load(cp, map_location="cpu", weights_only=False)
    except Exception as exc:
        return False, f"canonical_load:{type(exc).__name__}: {exc}", False, torsion_name, "", ""
    resolved_torsion_name = str(
        torsion_name
        or can.get("source_torsion_sidecar_name", "")
        or "rdkit_torsion_sidecar.pt"
    )
    tp = d / resolved_torsion_name
    if not tp.exists() or not cp.exists():
        return False, f"missing sibling PT: {resolved_torsion_name}", False, resolved_torsion_name, "", ""
    try:
        tor = torch.load(tp, map_location="cpu", weights_only=False)
        graph = torch.load(d / "graph.pt", map_location="cpu", weights_only=False)
        atomic_numbers = graph_ligand_atomic_numbers(graph)
        bond_topology = graph_ligand_bond_topology(graph)
        rotatable_bonds = graph.get("rotatable_bonds")
        torsion_quads = graph.get("torsion_dihedral_quads")
        valid = bool(can.get("canonical_seed_valid", False))
        validate_rdkit_seed_pair(
            tor,
            can,
            require_valid=False,
            expected_atom_count=len(atomic_numbers),
            expected_complex_id=d.name,
            expected_atomic_numbers=atomic_numbers,
            expected_bond_topology=bond_topology,
            expected_rotatable_bonds=rotatable_bonds,
            expected_torsion_quads=torsion_quads,
        )
        protocol = can.get("protocol", {})
        if not isinstance(protocol, dict):
            raise ValueError("canonical protocol is not a dictionary")
        protocol_signature = str(protocol.get("protocol_signature", "") or "")
        rdkit_version = str(protocol.get("rdkit_version", "") or "")
        if not protocol_signature or not rdkit_version:
            raise ValueError("canonical protocol signature/RDKit version is incomplete")
        if not valid:
            return (
                True,
                str(can.get("canonical_invalid_reason", "canonical invalid")),
                False,
                resolved_torsion_name,
                protocol_signature,
                rdkit_version,
            )
        return True, "ok", True, resolved_torsion_name, protocol_signature, rdkit_version
    except Exception as e:
        return False, f"{type(e).__name__}: {e}", False, resolved_torsion_name, "", ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_root", required=True)
    ap.add_argument("--out_json", default="")
    ap.add_argument("--invalid_ids_out", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--canonical_name", default="ligand_rdkit_min_energy_sidecar.pt")
    ap.add_argument(
        "--torsion_name",
        default="",
        help="Optional companion override; otherwise read source_torsion_sidecar_name from the canonical PT",
    )
    ap.add_argument(
        "--allow_canonical_invalid",
        action="store_true",
        help="Report invalid canonical seeds without failing; formal Static audits should leave this disabled.",
    )
    args = ap.parse_args()

    root = Path(args.cache_root)
    dirs = [d for d in sorted(root.iterdir()) if d.is_dir() and (d / "graph.pt").exists()]
    if args.limit > 0:
        dirs = dirs[: args.limit]
    bad = []
    canonical_invalid = []
    n_ok = 0
    n_valid = 0
    torsion_name_counts: dict[str, int] = {}
    protocol_signature_counts: dict[str, int] = {}
    rdkit_version_counts: dict[str, int] = {}
    for d in dirs:
        ok, msg, valid, resolved_torsion_name, protocol_signature, rdkit_version = check_one(
            d,
            canonical_name=str(args.canonical_name),
            torsion_name=str(args.torsion_name),
        )
        torsion_name_counts[resolved_torsion_name] = torsion_name_counts.get(resolved_torsion_name, 0) + 1
        if protocol_signature:
            protocol_signature_counts[protocol_signature] = protocol_signature_counts.get(protocol_signature, 0) + 1
        if rdkit_version:
            rdkit_version_counts[rdkit_version] = rdkit_version_counts.get(rdkit_version, 0) + 1
        if ok:
            n_ok += 1
        else:
            bad.append({"complex_id": d.name, "error": msg})
        if valid:
            n_valid += 1
        else:
            canonical_invalid.append(d.name)
    payload: dict[str, Any] = {
        "cache_root": str(root),
        "n": len(dirs),
        "contract_ok": n_ok,
        "contract_bad": len(bad),
        "canonical_valid": n_valid,
        "canonical_invalid": len(canonical_invalid),
        "canonical_name": str(args.canonical_name),
        "torsion_name_counts": torsion_name_counts,
        "protocol_signature_counts": protocol_signature_counts,
        "rdkit_version_counts": rdkit_version_counts,
        "uniform_protocol": len(protocol_signature_counts) == 1,
        "uniform_rdkit_version": len(rdkit_version_counts) == 1,
        "graph_identity_checked": True,
        "bad_examples": bad[:50],
    }
    out_json = Path(args.out_json) if args.out_json else root / "rdkit_min_energy_seed_audit.json"
    invalid_out = Path(args.invalid_ids_out) if args.invalid_ids_out else root / "rdkit_min_energy_seed_invalid_ids.txt"
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    invalid_out.write_text("".join(x + "\n" for x in canonical_invalid), encoding="utf-8")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    if bad or len(protocol_signature_counts) != 1 or len(rdkit_version_counts) != 1:
        raise SystemExit(2)
    if canonical_invalid and not args.allow_canonical_invalid:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
