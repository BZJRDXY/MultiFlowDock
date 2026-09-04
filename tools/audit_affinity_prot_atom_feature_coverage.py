#!/usr/bin/env python
"""Audit protein atom feature usability for terminal affinity training.

The terminal affinity scorer should use holo-aligned cold protein atom
coordinates together with same-order ``cold_protein_atom_feat`` fields repaired
or generated in ``coflow_bridge_sidecar.pt``.  Reusing
``protein_atom_static.pt`` by index is a legacy fallback only when explicitly
trusted.  This tool therefore reports both the new cold self-feature coverage
and the legacy static-vs-cold count compatibility, plus simulated batch-level
views for diagnosing old runs.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiflowdock.data.cache_dataset import (  # noqa: E402
    CacheGraphDataset,
    _infer_pdb_id_from_complex_id,
    _parse_pdbbind_affinity_index,
    list_complex_ids,
)


DEFAULT_SIDECARS = [
    "protein_esm_sidecar.pt",
    "protein_atom_static.pt",
    "energy_sidecar.pt",
    "rdkit_torsion_sidecar.pt",
    "protein_flex_topology_sidecar.pt",
    "interaction_sidecar.pt",
]

DEFAULT_OPTIONAL_SIDECARS = [
    "coflow_alignment_sidecar.pt",
    "coflow_bridge_sidecar.pt",
    "coflow_flex_endpoint_sidecar.pt",
    "coflow_region_mechanism_sidecar.pt",
    "coflow_path_probe_sidecar.pt",
]


def _n_first(x: Any, *, last_dim: int | None = None) -> int:
    if not torch.is_tensor(x):
        return 0
    if x.ndim < 1:
        return 0
    if last_dim is not None and (x.ndim < 2 or int(x.shape[-1]) != int(last_dim)):
        return 0
    return int(x.shape[0])


def _valid_any(x: Any) -> bool:
    if not torch.is_tensor(x) or x.numel() == 0:
        return False
    try:
        return bool(x.bool().any().item())
    except Exception:
        return False


def _ok_json(path: Path) -> bool:
    try:
        return bool(json.loads(path.read_text()).get("ok", False))
    except Exception:
        return False


def _filtered_ids(
    root: Path,
    labels: Dict[str, Any],
    *,
    require_ok: bool,
    dedup_pdb: bool,
    seen_pdb: set[str],
    limit: int,
) -> List[str]:
    out: List[str] = []
    for cid in list_complex_ids(root):
        pdb = _infer_pdb_id_from_complex_id(cid)
        if not pdb or pdb not in labels:
            continue
        if dedup_pdb and pdb in seen_pdb:
            continue
        if require_ok and not _ok_json(root / cid / "qc.json"):
            continue
        out.append(cid)
        seen_pdb.add(pdb)
        if limit > 0 and len(out) >= limit:
            break
    return out


def _row(root: Path, item: Any) -> Dict[str, Any]:
    g = item.graph
    cid = str(item.complex_id)

    n_static_pos = _n_first(g.get("sidecar_prot_atom_pos"), last_dim=3)
    n_feat = _n_first(g.get("sidecar_prot_atom_feat"))
    feat_dim = int(g["sidecar_prot_atom_feat"].shape[-1]) if torch.is_tensor(g.get("sidecar_prot_atom_feat")) and g["sidecar_prot_atom_feat"].ndim == 2 else 0
    n_side = int(g["sidecar_prot_atom_is_sidechain"].numel()) if torch.is_tensor(g.get("sidecar_prot_atom_is_sidechain")) else 0
    n_back = int(g["sidecar_prot_atom_is_backbone"].numel()) if torch.is_tensor(g.get("sidecar_prot_atom_is_backbone")) else 0
    n_cold_feat = _n_first(g.get("sidecar_cold_protein_atom_feat"))
    cold_feat_dim = int(g["sidecar_cold_protein_atom_feat"].shape[-1]) if torch.is_tensor(g.get("sidecar_cold_protein_atom_feat")) and g["sidecar_cold_protein_atom_feat"].ndim == 2 else 0
    n_cold_side = int(g["sidecar_cold_protein_atom_is_sidechain"].numel()) if torch.is_tensor(g.get("sidecar_cold_protein_atom_is_sidechain")) else 0
    n_cold_back = int(g["sidecar_cold_protein_atom_is_backbone"].numel()) if torch.is_tensor(g.get("sidecar_cold_protein_atom_is_backbone")) else 0
    n_cold_feat_valid = int(g["sidecar_cold_protein_atom_feat_valid"].numel()) if torch.is_tensor(g.get("sidecar_cold_protein_atom_feat_valid")) else 0

    n_cold_apo = _n_first(g.get("sidecar_cold_protein_atom_pos_apo"), last_dim=3)
    n_cold_holo = _n_first(g.get("sidecar_cold_protein_atom_pos_holo_aligned"), last_dim=3)
    n_cold_res = int(g["sidecar_cold_protein_atom_res_index"].numel()) if torch.is_tensor(g.get("sidecar_cold_protein_atom_res_index")) else 0
    n_cold_valid = int(g["sidecar_cold_protein_atom_valid"].numel()) if torch.is_tensor(g.get("sidecar_cold_protein_atom_valid")) else 0
    cold_valid_any = _valid_any(g.get("sidecar_cold_protein_atom_valid"))

    cold_shape_ok = n_cold_apo > 0 and n_cold_holo == n_cold_apo and n_cold_res == n_cold_apo
    cold_usable = cold_shape_ok and (n_cold_valid == 0 or cold_valid_any)
    static_feat_ok = n_static_pos > 0 and n_feat == n_static_pos and feat_dim > 0
    cold_self_feat_ok = cold_usable and n_cold_feat == n_cold_apo and cold_feat_dim > 0
    cold_self_side_ok = cold_usable and n_cold_side == n_cold_apo
    cold_self_back_ok = cold_usable and n_cold_back == n_cold_apo
    cold_self_all_ok = cold_self_feat_ok and cold_self_side_ok and cold_self_back_ok
    cold_feat_count_match = cold_usable and n_feat == n_cold_apo and feat_dim > 0
    cold_side_count_match = cold_usable and n_side == n_cold_apo
    cold_back_count_match = cold_usable and n_back == n_cold_apo
    cold_all_count_match = cold_feat_count_match and cold_side_count_match and cold_back_count_match

    reasons: List[str] = []
    if not cold_usable:
        reasons.append("cold_not_usable")
    if cold_self_all_ok:
        reasons.append("cold_self_feature_ok")
    elif n_cold_feat > 0 or n_cold_side > 0 or n_cold_back > 0:
        reasons.append("cold_self_feature_partial_or_mismatch")
    if feat_dim <= 0 or n_feat <= 0:
        reasons.append("missing_prot_atom_feat")
    elif n_feat != n_cold_apo:
        reasons.append("feat_count_mismatch")
    if n_side != n_cold_apo:
        reasons.append("sidechain_count_mismatch")
    if n_back != n_cold_apo:
        reasons.append("backbone_count_mismatch")
    if n_static_pos != n_cold_apo:
        reasons.append("static_pos_count_mismatch")
    if not reasons:
        reasons.append("count_compatible_order_unverified")

    return {
        "root": str(root),
        "root_name": root.name,
        "complex_id": cid,
        "pdb_id": _infer_pdb_id_from_complex_id(cid),
        "n_static_pos": n_static_pos,
        "n_feat": n_feat,
        "feat_dim": feat_dim,
        "n_sidechain": n_side,
        "n_backbone": n_back,
        "n_cold_feat": n_cold_feat,
        "cold_feat_dim": cold_feat_dim,
        "n_cold_sidechain": n_cold_side,
        "n_cold_backbone": n_cold_back,
        "n_cold_feat_valid": n_cold_feat_valid,
        "n_cold_apo": n_cold_apo,
        "n_cold_holo": n_cold_holo,
        "n_cold_res": n_cold_res,
        "n_cold_valid": n_cold_valid,
        "cold_valid_any": int(cold_valid_any),
        "cold_usable": int(cold_usable),
        "static_feat_ok": int(static_feat_ok),
        "cold_self_feat_ok": int(cold_self_feat_ok),
        "cold_self_side_ok": int(cold_self_side_ok),
        "cold_self_back_ok": int(cold_self_back_ok),
        "cold_self_all_ok": int(cold_self_all_ok),
        "cold_feat_count_match": int(cold_feat_count_match),
        "cold_side_count_match": int(cold_side_count_match),
        "cold_back_count_match": int(cold_back_count_match),
        "cold_all_count_match": int(cold_all_count_match),
        "delta_static_minus_cold": int(n_static_pos - n_cold_apo),
        "delta_feat_minus_cold": int(n_feat - n_cold_apo),
        "delta_cold_feat_minus_cold": int(n_cold_feat - n_cold_apo),
        "reason": "|".join(reasons),
    }


def _audit_dataset_index(root: Path, ds: CacheGraphDataset, idx: int) -> Dict[str, Any]:
    try:
        return _row(root, ds[idx])
    except Exception as e:
        cid = ""
        try:
            cid = str(ds.ids[idx])
        except Exception:
            cid = str(idx)
        return {
            "root": str(root),
            "root_name": root.name,
            "complex_id": cid,
            "pdb_id": _infer_pdb_id_from_complex_id(cid),
            "n_static_pos": 0,
            "n_feat": 0,
            "feat_dim": 0,
            "n_sidechain": 0,
            "n_backbone": 0,
            "n_cold_feat": 0,
            "cold_feat_dim": 0,
            "n_cold_sidechain": 0,
            "n_cold_backbone": 0,
            "n_cold_feat_valid": 0,
            "n_cold_apo": 0,
            "n_cold_holo": 0,
            "n_cold_res": 0,
            "n_cold_valid": 0,
            "cold_valid_any": 0,
            "cold_usable": 0,
            "static_feat_ok": 0,
            "cold_self_feat_ok": 0,
            "cold_self_side_ok": 0,
            "cold_self_back_ok": 0,
            "cold_self_all_ok": 0,
            "cold_feat_count_match": 0,
            "cold_side_count_match": 0,
            "cold_back_count_match": 0,
            "cold_all_count_match": 0,
            "delta_static_minus_cold": 0,
            "delta_feat_minus_cold": 0,
            "delta_cold_feat_minus_cold": 0,
            "reason": f"load_failed:{type(e).__name__}",
            "error": str(e),
        }


def _frac(num: float, den: float) -> float:
    return float(num) / float(den) if den else 0.0


def _progress(rows: Sequence[Dict[str, Any]], *, total: int, start: float, prefix: str) -> None:
    done = len(rows)
    elapsed = max(1e-6, time.time() - start)
    rate = done / elapsed
    cold_self = sum(int(r.get("cold_self_all_ok", 0) or 0) for r in rows)
    legacy = sum(int(r.get("cold_all_count_match", 0) or 0) for r in rows)
    failed = sum(1 for r in rows if str(r.get("reason", "")).startswith("load_failed"))
    pct = 100.0 * float(done) / float(total) if total else 0.0
    print(
        f"{prefix} {done}/{total} ({pct:.1f}%) rate={rate:.1f}/s "
        f"cold_self_all_ok={_frac(cold_self, done):.4f} "
        f"legacy_count_match={_frac(legacy, done):.4f} failed={failed}",
        flush=True,
    )


def _print_summary(rows: Sequence[Dict[str, Any]], *, batch_size: int, seed: int, max_examples: int) -> None:
    n = len(rows)
    print(f"[AFF_PROT_ATOM_AUDIT] samples={n}")
    for key in [
        "cold_usable",
        "static_feat_ok",
        "cold_self_feat_ok",
        "cold_self_side_ok",
        "cold_self_back_ok",
        "cold_self_all_ok",
        "cold_feat_count_match",
        "cold_side_count_match",
        "cold_back_count_match",
        "cold_all_count_match",
    ]:
        s = sum(int(r[key]) for r in rows)
        print(f"  {key}: {s}/{n} = {_frac(s, n):.4f}")

    by_root: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_root[str(r["root_name"])].append(r)
    print("\n[BY_ROOT]")
    for root, rr in sorted(by_root.items()):
        den = len(rr)
        legacy_all_ok = sum(int(r["cold_all_count_match"]) for r in rr)
        cold_self_all_ok = sum(int(r["cold_self_all_ok"]) for r in rr)
        cold = sum(int(r["cold_usable"]) for r in rr)
        feat = sum(int(r["static_feat_ok"]) for r in rr)
        print(
            f"  {root}: n={den} cold_usable={_frac(cold, den):.4f} "
            f"static_feat_ok={_frac(feat, den):.4f} "
            f"cold_self_all_ok={_frac(cold_self_all_ok, den):.4f} "
            f"legacy_static_count_match={_frac(legacy_all_ok, den):.4f}"
        )

    reason_counts = Counter()
    for r in rows:
        for x in str(r["reason"]).split("|"):
            if x and x not in {"count_compatible_order_unverified", "cold_self_feature_ok"}:
                reason_counts[x] += 1
    print("\n[REASONS]")
    for k, v in reason_counts.most_common():
        print(f"  {k}: {v}/{n} = {_frac(v, n):.4f}")

    deltas = Counter(int(r["delta_static_minus_cold"]) for r in rows if int(r["delta_static_minus_cold"]) != 0)
    print("\n[STATIC_MINUS_COLD_COUNT_DELTAS top20]")
    for k, v in deltas.most_common(20):
        print(f"  {k:+d}: {v}")

    rng = random.Random(int(seed))
    shuffled = list(rows)
    rng.shuffle(shuffled)
    batches = [shuffled[i : i + int(batch_size)] for i in range(0, len(shuffled), int(batch_size))] if batch_size > 0 else []
    legacy_pass_batches = 0
    legacy_strict_pass_batches = 0
    legacy_unsafe_pass_batches = 0
    cold_self_batch_passes = 0
    cold_self_strict_passes = 0
    for b in batches:
        cold_total = sum(int(r["n_cold_apo"]) for r in b)
        feat_total = sum(int(r["n_feat"]) for r in b)
        side_total = sum(int(r["n_sidechain"]) for r in b)
        back_total = sum(int(r["n_backbone"]) for r in b)
        cold_feat_total = sum(int(r["n_cold_feat"]) for r in b)
        cold_side_total = sum(int(r["n_cold_sidechain"]) for r in b)
        cold_back_total = sum(int(r["n_cold_backbone"]) for r in b)
        legacy_batch_pass = (
            cold_total > 0 and feat_total == cold_total and side_total == cold_total and back_total == cold_total
        )
        legacy_strict_pass = legacy_batch_pass and all(int(r["cold_all_count_match"]) for r in b)
        cold_self_batch_pass = (
            cold_total > 0
            and cold_feat_total == cold_total
            and cold_side_total == cold_total
            and cold_back_total == cold_total
        )
        cold_self_strict_pass = cold_self_batch_pass and all(int(r["cold_self_all_ok"]) for r in b)
        if legacy_batch_pass:
            legacy_pass_batches += 1
        if legacy_strict_pass:
            legacy_strict_pass_batches += 1
        if legacy_batch_pass and not legacy_strict_pass:
            legacy_unsafe_pass_batches += 1
        if cold_self_batch_pass:
            cold_self_batch_passes += 1
        if cold_self_strict_pass:
            cold_self_strict_passes += 1
    print("\n[BATCH_SIMULATION]")
    print(f"  batch_size={batch_size} seed={seed} n_batches={len(batches)}")
    print(
        "  cold_self_batch_level_pass="
        f"{cold_self_batch_passes}/{len(batches)} = {_frac(cold_self_batch_passes, len(batches)):.4f}"
    )
    print(
        "  cold_self_strict_all_samples_pass="
        f"{cold_self_strict_passes}/{len(batches)} = {_frac(cold_self_strict_passes, len(batches)):.4f}"
    )
    print(
        "  legacy_static_batch_level_count_pass="
        f"{legacy_pass_batches}/{len(batches)} = {_frac(legacy_pass_batches, len(batches)):.4f}"
    )
    print(
        "  legacy_static_strict_all_samples_count_pass="
        f"{legacy_strict_pass_batches}/{len(batches)} = {_frac(legacy_strict_pass_batches, len(batches)):.4f}"
    )
    print(
        "  legacy_static_unsafe_total_count_collision_pass="
        f"{legacy_unsafe_pass_batches}/{len(batches)} = {_frac(legacy_unsafe_pass_batches, len(batches)):.4f}"
    )

    print("\n[EXAMPLES missing cold self features]")
    shown = 0
    for r in rows:
        if int(r["cold_self_all_ok"]):
            continue
        print(
            "  "
            f"{r['root_name']}/{r['complex_id']} "
            f"cold_feat={r['n_cold_feat']} cold_side={r['n_cold_sidechain']} "
            f"cold_back={r['n_cold_backbone']} cold={r['n_cold_apo']} "
            f"legacy_static={r['n_static_pos']} legacy_feat={r['n_feat']} reason={r['reason']}"
        )
        shown += 1
        if shown >= max_examples:
            break


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache_roots", nargs="+", required=True)
    ap.add_argument("--affinity_index_path", required=True)
    ap.add_argument("--sidecar_names", nargs="*", default=DEFAULT_SIDECARS)
    ap.add_argument("--optional_sidecar_names", nargs="*", default=DEFAULT_OPTIONAL_SIDECARS)
    ap.add_argument("--dedup_pdb", type=int, default=1, choices=[0, 1])
    ap.add_argument("--require_ok", type=int, default=1, choices=[0, 1])
    ap.add_argument("--limit_per_root", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_examples", type=int, default=20)
    ap.add_argument("--workers", type=int, default=1, help="Number of parallel sample-loading workers.")
    ap.add_argument("--backend", choices=["thread", "process"], default="process", help="Parallel backend. process avoids Python GIL for torch.load/sample parsing.")
    ap.add_argument("--progress_every", type=int, default=500, help="Print progress every N samples; 0 disables periodic progress.")
    ap.add_argument("--out_csv", default="")
    args = ap.parse_args()

    labels = _parse_pdbbind_affinity_index(args.affinity_index_path)
    if not labels:
        raise RuntimeError(f"No affinity labels parsed from {args.affinity_index_path}")

    seen_pdb: set[str] = set()
    datasets: List[Tuple[Path, CacheGraphDataset]] = []
    tasks: List[Tuple[Path, CacheGraphDataset, int]] = []
    rows: List[Dict[str, Any]] = []
    for root_s in args.cache_roots:
        root = Path(root_s)
        ids = _filtered_ids(
            root,
            labels,
            require_ok=bool(args.require_ok),
            dedup_pdb=bool(args.dedup_pdb),
            seen_pdb=seen_pdb,
            limit=int(args.limit_per_root),
        )
        if not ids:
            print(f"[WARN] no labeled ids selected from {root}", flush=True)
            continue
        ds = CacheGraphDataset(
            root,
            ids=ids,
            require_ok=False,
            sidecar_names=args.sidecar_names,
            optional_sidecar_names=args.optional_sidecar_names,
            strict_sidecars=False,
            enable_affinity_labels=True,
            affinity_index_path=args.affinity_index_path,
        )
        datasets.append((root, ds))
        for i in range(len(ds)):
            tasks.append((root, ds, i))

    total = len(tasks)
    workers = max(1, int(args.workers))
    progress_every = max(0, int(args.progress_every))
    start = time.time()
    print(f"[AFF_PROT_ATOM_AUDIT][start] total={total} workers={workers} backend={args.backend}", flush=True)
    if workers <= 1:
        for root, ds, i in tasks:
            rows.append(_audit_dataset_index(root, ds, i))
            if progress_every and len(rows) % progress_every == 0:
                _progress(rows, total=total, start=start, prefix="[AFF_PROT_ATOM_AUDIT][progress]")
    else:
        executor_cls = ProcessPoolExecutor if str(args.backend) == "process" else ThreadPoolExecutor
        with executor_cls(max_workers=workers) as ex:
            futs = [ex.submit(_audit_dataset_index, root, ds, i) for root, ds, i in tasks]
            for fut in as_completed(futs):
                rows.append(fut.result())
                if progress_every and len(rows) % progress_every == 0:
                    _progress(rows, total=total, start=start, prefix="[AFF_PROT_ATOM_AUDIT][progress]")

    if not rows:
        raise RuntimeError("No rows audited.")

    rows.sort(key=lambda r: (str(r.get("root", "")), str(r.get("complex_id", ""))))
    _progress(rows, total=total, start=start, prefix="[AFF_PROT_ATOM_AUDIT][done]")
    _print_summary(rows, batch_size=int(args.batch_size), seed=int(args.seed), max_examples=int(args.max_examples))

    if str(args.out_csv).strip():
        out = Path(args.out_csv)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n[WROTE] {out}")


if __name__ == "__main__":
    main()
