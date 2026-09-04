#!/usr/bin/env python3
from __future__ import annotations

"""Audit Static Trunk endpoint/frame/coverage contracts before long training.

The script reads only graph/meta/QC plus CoFlow endpoint/alignment sidecars. It
produces per-complex CSV and aggregate JSON reports and applies the same default
eligibility thresholds as the training loss. No model is instantiated.
"""

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multiflowdock.data.static_endpoint_contract import (  # noqa: E402
    select_static_ligand_endpoint,
    select_static_residue_endpoint,
)


SIDECARS = (
    "coflow_flex_endpoint_sidecar.pt",
    "coflow_alignment_sidecar.pt",
    "coflow_bridge_sidecar.pt",
    "coflow_decoy_template.pt",
)


def _json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def _merge_sidecars(graph: dict[str, Any], complex_dir: Path) -> dict[str, Any]:
    merged = dict(graph)
    for filename in SIDECARS:
        path = complex_dir / filename
        if not path.exists():
            continue
        try:
            sidecar = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            continue
        if not isinstance(sidecar, dict):
            continue
        for key, value in sidecar.items():
            merged.setdefault(f"sidecar_{key}", value)
    return merged


def _count_first_dim(value: Any) -> int:
    try:
        tensor = torch.as_tensor(value)
    except Exception:
        return 0
    return int(tensor.shape[0]) if tensor.ndim > 0 else 0


def _audit_one(
    root: Path,
    complex_dir: Path,
    *,
    require_complete_ligand: bool,
    min_res_frac: float,
    min_res_n: int,
    min_pair_n: int,
) -> dict[str, Any]:
    graph_path = complex_dir / "graph.pt"
    meta = _json(complex_dir / "meta.json")
    qc = _json(complex_dir / "qc.json")
    try:
        graph_raw = torch.load(graph_path, map_location="cpu", weights_only=False)
        graph = graph_raw if isinstance(graph_raw, dict) else {}
    except Exception as exc:
        return {
            "cache_root": str(root),
            "complex_id": complex_dir.name,
            "qc_ok": int(bool(qc.get("ok", False))),
            "eligible": 0,
            "failure": f"graph_load:{type(exc).__name__}",
        }
    graph = _merge_sidecars(graph, complex_dir)
    n_atom = _count_first_dim(graph.get("lig_atom_feat", None))
    n_res = _count_first_dim(graph.get("prot_res_feat", graph.get("prot_res_pos", None)))
    lig = select_static_ligand_endpoint(graph, meta, n_atom=n_atom)
    res = select_static_residue_endpoint(graph, n_res=n_res)
    valid_lig_n = int(lig.atom_valid.sum().item())
    valid_res_n = int(res.residue_valid.sum().item())
    res_frac = float(valid_res_n / max(n_res, 1))
    valid_pair_n = int(valid_lig_n * valid_res_n)
    complete_lig = bool(n_atom > 0 and valid_lig_n == n_atom)
    same_frame = bool(lig.frame_contract_valid and res.frame_contract_valid)
    reasons: list[str] = []
    if not lig.complex_valid:
        reasons.append("invalid_ligand_endpoint")
    if not res.complex_valid:
        reasons.append("invalid_residue_endpoint")
    if not same_frame:
        reasons.append("invalid_same_frame_contract")
    if require_complete_ligand and not complete_lig:
        reasons.append("incomplete_ligand_endpoint")
    if res_frac < min_res_frac:
        reasons.append("low_residue_fraction")
    if valid_res_n < min_res_n:
        reasons.append("low_residue_count")
    if valid_pair_n < min_pair_n:
        reasons.append("low_pair_count")
    eligible = not reasons
    return {
        "cache_root": str(root),
        "complex_id": complex_dir.name,
        "qc_ok": int(bool(qc.get("ok", False))),
        "n_atom": n_atom,
        "valid_ligand_atom_n": valid_lig_n,
        "ligand_complete": int(complete_lig),
        "n_res": n_res,
        "valid_holo_res_n": valid_res_n,
        "valid_holo_res_frac": res_frac,
        "valid_pair_n": valid_pair_n,
        "ligand_source": lig.source,
        "ligand_schema": lig.schema,
        "ligand_reason": lig.reason,
        "residue_source": res.source,
        "residue_schema": res.schema,
        "residue_reason": res.reason,
        "same_frame_contract": int(same_frame),
        "eligible": int(eligible),
        "failure": ";".join(reasons),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache_root", action="append", required=True, help="Repeat for every cache root.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--limit_per_root", type=int, default=0)
    parser.add_argument("--require_complete_ligand_endpoint", type=int, default=1, choices=[0, 1])
    parser.add_argument("--min_holo_res_valid_frac", type=float, default=0.50)
    parser.add_argument("--min_holo_res_valid_n", type=int, default=16)
    parser.add_argument("--min_valid_pair_n", type=int, default=128)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for root_text in args.cache_root:
        root = Path(root_text)
        complex_dirs = sorted(
            path for path in root.iterdir()
            if path.is_dir() and (path / "graph.pt").exists()
        )
        if args.limit_per_root > 0:
            complex_dirs = complex_dirs[: args.limit_per_root]
        for complex_dir in complex_dirs:
            rows.append(
                _audit_one(
                    root,
                    complex_dir,
                    require_complete_ligand=bool(args.require_complete_ligand_endpoint),
                    min_res_frac=float(args.min_holo_res_valid_frac),
                    min_res_n=int(args.min_holo_res_valid_n),
                    min_pair_n=int(args.min_valid_pair_n),
                )
            )

    csv_path = output_dir / "static_endpoint_contract_per_complex.csv"
    fieldnames = sorted({key for row in rows for key in row})
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    by_root: dict[str, dict[str, Any]] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("cache_root", ""))].append(row)
    for root, root_rows in grouped.items():
        failures = Counter()
        for row in root_rows:
            for reason in str(row.get("failure", "") or "").split(";"):
                if reason:
                    failures[reason] += 1
        fractions = sorted(float(row.get("valid_holo_res_frac", 0.0) or 0.0) for row in root_rows)
        def q(frac: float) -> float:
            if not fractions:
                return 0.0
            index = min(len(fractions) - 1, max(0, int(round(frac * (len(fractions) - 1)))))
            return fractions[index]
        by_root[root] = {
            "total": len(root_rows),
            "eligible": sum(int(row.get("eligible", 0) or 0) for row in root_rows),
            "eligible_fraction": sum(int(row.get("eligible", 0) or 0) for row in root_rows) / max(len(root_rows), 1),
            "residue_valid_frac_p10": q(0.10),
            "residue_valid_frac_p50": q(0.50),
            "residue_valid_frac_p90": q(0.90),
            "failure_counts": dict(failures),
        }
    summary = {
        "schema": "static_endpoint_contract_audit_v1",
        "thresholds": {
            "require_complete_ligand_endpoint": bool(args.require_complete_ligand_endpoint),
            "min_holo_res_valid_frac": float(args.min_holo_res_valid_frac),
            "min_holo_res_valid_n": int(args.min_holo_res_valid_n),
            "min_valid_pair_n": int(args.min_valid_pair_n),
        },
        "total": len(rows),
        "eligible": sum(int(row.get("eligible", 0) or 0) for row in rows),
        "by_root": by_root,
        "per_complex_csv": str(csv_path),
    }
    json_path = output_dir / "static_endpoint_contract_summary.json"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
