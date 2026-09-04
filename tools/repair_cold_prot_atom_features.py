#!/usr/bin/env python
"""Add same-order atom chemistry fields to CoFlow cold protein atom sidecars.

This repairs existing caches so terminal affinity can use the holo-aligned cold
protein atom list with its own features instead of reusing
``protein_atom_static.pt`` by index.  It updates only ``coflow_bridge_sidecar.pt``
and optionally writes a CSV report.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiflowdock.chemistry.protein_atom_features import (  # noqa: E402
    is_backbone_atom,
    norm_element,
    protein_atom_feature,
)


def _load_pt(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    obj = torch.load(path, map_location="cpu", weights_only=False)
    return obj if isinstance(obj, dict) else {}


def _as_np(x: Any, dtype: Any | None = None) -> np.ndarray:
    if torch.is_tensor(x):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    return arr.astype(dtype) if dtype is not None else arr


def _as_list(x: Any) -> List[Any]:
    if x is None:
        return []
    if torch.is_tensor(x):
        return x.detach().cpu().tolist()
    if isinstance(x, np.ndarray):
        return x.tolist()
    return list(x)


def _infer_element(atom_name: str) -> str:
    s = str(atom_name or "").strip().upper()
    s = s[1:] if s and s[0].isdigit() else s
    if len(s) >= 2 and s[:2] in {"CL", "BR", "SE", "ZN", "MG", "CA", "NA", "FE", "MN", "CU"}:
        return norm_element(s[:2])
    return norm_element(s[:1] or "X")


def _atom_name_from_key(key: Any) -> str:
    parts = str(key).split(":")
    return parts[-1].strip() if parts else ""


def _graph_resnames(graph: Dict[str, Any]) -> List[str]:
    vals = _as_list(graph.get("prot_res_resname", []))
    return [str(x).upper() for x in vals]


def _build_fields(graph: Dict[str, Any], align: Dict[str, Any], bridge: Dict[str, Any]) -> Dict[str, Any]:
    cold_pos = _as_np(bridge.get("cold_protein_atom_pos_apo", np.zeros((0, 3))), np.float32).reshape(-1, 3)
    n = int(cold_pos.shape[0])
    if n <= 0:
        raise ValueError("no cold_protein_atom_pos_apo rows")

    keys = list(bridge.get("cold_protein_atom_keys", []) or align.get("protein_atom_keys", []) or [])
    if len(keys) != n:
        keys = ["" for _ in range(n)]

    res_idx = _as_np(
        bridge.get("cold_protein_atom_res_index", align.get("protein_atom_res_index", np.full((n,), -1))),
        np.int64,
    ).reshape(-1)
    if int(res_idx.shape[0]) != n:
        raise ValueError(f"cold_protein_atom_res_index length mismatch: {res_idx.shape[0]} vs {n}")

    align_bb = _as_np(align.get("protein_atom_is_backbone", np.zeros((0,))), np.uint8).reshape(-1)
    bridge_bb = _as_np(bridge.get("cold_protein_atom_is_backbone", np.zeros((0,))), np.uint8).reshape(-1)
    resnames = _graph_resnames(graph)

    feat_rows = []
    is_bb_rows = []
    is_sc_rows = []
    donor_rows = []
    acceptor_rows = []
    charge_rows = []
    vdw_r_rows = []
    vdw_eps_rows = []
    for i in range(n):
        atom_name = _atom_name_from_key(keys[i])
        if bridge_bb.shape[0] == n:
            is_bb = bool(int(bridge_bb[i]))
        elif align_bb.shape[0] == n:
            is_bb = bool(int(align_bb[i]))
        else:
            is_bb = bool(is_backbone_atom(atom_name))
        is_sc = not is_bb
        ri = int(res_idx[i])
        resname = resnames[ri] if 0 <= ri < len(resnames) else "UNK"
        element = _infer_element(atom_name)
        feat, donor, acceptor, charge, vdw_r, vdw_eps = protein_atom_feature(
            resname,
            atom_name,
            element,
            is_bb,
            is_sc,
        )
        feat_rows.append(feat)
        is_bb_rows.append(1 if is_bb else 0)
        is_sc_rows.append(1 if is_sc else 0)
        donor_rows.append(int(donor))
        acceptor_rows.append(int(acceptor))
        charge_rows.append(float(charge))
        vdw_r_rows.append(float(vdw_r))
        vdw_eps_rows.append(float(vdw_eps))

    return {
        "cold_protein_atom_keys": keys,
        "cold_protein_atom_feat": np.stack(feat_rows, axis=0).astype(np.float32),
        "cold_protein_atom_is_backbone": np.asarray(is_bb_rows, dtype=np.uint8),
        "cold_protein_atom_is_sidechain": np.asarray(is_sc_rows, dtype=np.uint8),
        "cold_protein_atom_is_donor": np.asarray(donor_rows, dtype=np.uint8),
        "cold_protein_atom_is_acceptor": np.asarray(acceptor_rows, dtype=np.uint8),
        "cold_protein_atom_charge": np.asarray(charge_rows, dtype=np.float32),
        "cold_protein_atom_vdw_r": np.asarray(vdw_r_rows, dtype=np.float32),
        "cold_protein_atom_vdw_eps": np.asarray(vdw_eps_rows, dtype=np.float32),
        "cold_protein_atom_feat_valid": np.ones((n,), dtype=np.uint8),
        "cold_protein_atom_feature_schema": "protein_atom_static_v0.1_compatible_from_cold_atom_keys",
    }


def _iter_complex_dirs(cache_roots: List[str], limit_per_root: int) -> List[Path]:
    out: List[Path] = []
    for root_s in cache_roots:
        root = Path(root_s)
        dirs = [p for p in sorted(root.iterdir()) if p.is_dir() and (p / "graph.pt").exists()]
        if int(limit_per_root) > 0:
            dirs = dirs[: int(limit_per_root)]
        out.extend(dirs)
    return out


def _repair_one_complex(d: Path, *, write: bool, overwrite: bool) -> Dict[str, Any]:
    row: Dict[str, Any] = {"root": str(d.parent), "complex_id": d.name, "status": ""}
    try:
        graph = _load_pt(d / "graph.pt")
        align = _load_pt(d / "coflow_alignment_sidecar.pt")
        bridge_path = d / "coflow_bridge_sidecar.pt"
        bridge = _load_pt(bridge_path)
        if not graph or not bridge:
            row["status"] = "missing_graph_or_bridge"
            return row
        n = int(_as_np(bridge.get("cold_protein_atom_pos_apo", np.zeros((0, 3))), np.float32).reshape(-1, 3).shape[0])
        existing = bridge.get("cold_protein_atom_feat", None)
        if (
            not overwrite
            and torch.is_tensor(existing)
            and existing.ndim == 2
            and int(existing.shape[0]) == n
        ):
            row.update({"status": "exists", "n_cold": n})
            return row
        fields = _build_fields(graph, align, bridge)
        row.update(
            {
                "status": "ok",
                "n_cold": int(n),
                "feat_dim": int(fields["cold_protein_atom_feat"].shape[-1]),
            }
        )
        if write:
            bridge.update(fields)
            bridge["cold_protein_atom_feature_repaired"] = np.asarray([1], dtype=np.uint8)
            torch.save(bridge, bridge_path)
            row["written"] = 1
        else:
            row["written"] = 0
        return row
    except Exception as e:
        row.update({"status": "failed", "error": f"{type(e).__name__}: {e}"})
        return row


def _status_counts(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    out = {"ok": 0, "written": 0, "skipped": 0, "failed": 0}
    for r in rows:
        status = str(r.get("status", ""))
        if status == "ok":
            out["ok"] += 1
        elif status in {"exists", "missing_graph_or_bridge"}:
            out["skipped"] += 1
        elif status == "failed":
            out["failed"] += 1
        if int(r.get("written", 0) or 0):
            out["written"] += 1
    return out


def _print_progress(rows: List[Dict[str, Any]], *, total: int, start: float, force: bool = False) -> None:
    done = len(rows)
    if total <= 0:
        return
    elapsed = max(1e-6, time.time() - start)
    rate = done / elapsed
    counts = _status_counts(rows)
    pct = 100.0 * float(done) / float(total)
    print(
        "[COLD_PROT_ATOM_REPAIR][progress] "
        f"{done}/{total} ({pct:.1f}%) rate={rate:.1f}/s "
        f"ok={counts['ok']} written={counts['written']} "
        f"skipped={counts['skipped']} failed={counts['failed']}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache_roots", nargs="+", required=True)
    ap.add_argument("--limit_per_root", type=int, default=0)
    ap.add_argument("--write", type=int, default=0, choices=[0, 1])
    ap.add_argument("--overwrite", type=int, default=1, choices=[0, 1])
    ap.add_argument("--workers", type=int, default=1, help="Number of parallel file workers. Use 32-64 on large servers.")
    ap.add_argument("--backend", choices=["thread", "process"], default="process", help="Parallel backend. process avoids Python GIL for torch.load/feature building.")
    ap.add_argument("--progress_every", type=int, default=500, help="Print progress every N complexes; 0 disables periodic progress.")
    ap.add_argument("--report_csv", default="")
    args = ap.parse_args()

    dirs = _iter_complex_dirs(args.cache_roots, int(args.limit_per_root))
    rows: List[Dict[str, Any]] = []
    total = len(dirs)
    workers = max(1, int(args.workers))
    progress_every = max(0, int(args.progress_every))
    start = time.time()
    print(
        f"[COLD_PROT_ATOM_REPAIR][start] total={total} workers={workers} "
        f"backend={args.backend} write={int(args.write)} overwrite={int(args.overwrite)}",
        flush=True,
    )
    if workers <= 1:
        for d in dirs:
            rows.append(_repair_one_complex(d, write=bool(args.write), overwrite=bool(args.overwrite)))
            if progress_every and len(rows) % progress_every == 0:
                _print_progress(rows, total=total, start=start)
    else:
        executor_cls = ProcessPoolExecutor if str(args.backend) == "process" else ThreadPoolExecutor
        with executor_cls(max_workers=workers) as ex:
            futs = [
                ex.submit(_repair_one_complex, d, write=bool(args.write), overwrite=bool(args.overwrite))
                for d in dirs
            ]
            for fut in as_completed(futs):
                rows.append(fut.result())
                if progress_every and len(rows) % progress_every == 0:
                    _print_progress(rows, total=total, start=start)

    rows.sort(key=lambda r: (str(r.get("root", "")), str(r.get("complex_id", ""))))
    counts = _status_counts(rows)
    _print_progress(rows, total=total, start=start, force=True)
    print(
        f"[COLD_PROT_ATOM_REPAIR] scanned={len(rows)} ok={counts['ok']} "
        f"written={counts['written']} skipped={counts['skipped']} "
        f"failed={counts['failed']} write={int(args.write)}"
    )
    if args.report_csv:
        out = Path(args.report_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted({k for r in rows for k in r.keys()})
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"[WROTE] {out}")


if __name__ == "__main__":
    main()
