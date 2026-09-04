#!/usr/bin/env python3
"""
Audit why full_lig_res Terminal-NCI still reports positive_pair_candidate_recall < 1.0.

This script does NOT train and does NOT build the scorer/static trunk. It checks the
full ligand-atom × residue candidate semantics directly from the packed batch:

  full edge exists  <=>  label_lig_atom_index and label_res_index are both in-bounds
                         and belong to the same complex in the collated batch.

It also diagnoses a very common full-mode metric issue:
  duplicate sidecar rows with the same (lig_atom, residue) pair.
The current scorer has one edge per pair, so duplicate label rows must be merged
(type masks unioned) before computing recall/loss; otherwise the current metric can
look like 0.97 even though the full edge set really covers every unique pair.

Place this file at:
  /home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock/tools/audit_full_ligres_missing_positive.py

Run from project root, for example:
  python tools/audit_full_ligres_missing_positive.py \
    --cache_roots "$CACHE_A" "$CACHE_B" "$CACHE_A_REC" "$CACHE_B_REC" \
    --outdir /home/dataset-local/data_local/wuzheyu/outputs/full_ligres_missing_audit_300 \
    --max_batches 300 --batch_size 1 --num_workers 4
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiflowdock.data import CacheGraphDataset, MultiCacheGraphDataset, collate_packed, list_complex_ids

# Reuse the exact sidecar defaults and terminal-positive valid-mask logic used by training.
from scripts.train_terminal_nci_interaction_scorer import (  # noqa: E402
    DEFAULT_OPTIONAL_SIDECARS,
    DEFAULT_SIDECARS,
    _has_positive_interaction_sidecar,
    _terminal_positive_holo_res_mask,
)


def _ids_by_root(cache_roots: Iterable[str], require_positive: bool = True) -> Dict[str, List[str]]:
    out: Dict[str, List[str]] = {}
    for root in cache_roots:
        r = Path(root)
        ids: List[str] = []
        for cid in list_complex_ids(r):
            sidecar = r / cid / "interaction_sidecar.pt"
            if not sidecar.exists():
                continue
            if require_positive and not _has_positive_interaction_sidecar(sidecar):
                continue
            ids.append(cid)
        out[str(r)] = ids
    return out


def _make_dataset(args: argparse.Namespace):
    roots = [str(Path(x)) for x in args.cache_roots if str(x).strip()]
    if not roots:
        raise SystemExit("--cache_roots is required")
    ids_by_root = _ids_by_root(roots, require_positive=bool(args.filter_empty_interaction_sidecars)) if bool(args.use_only_interaction_labeled_samples) else None
    if len(roots) == 1:
        ds = CacheGraphDataset(
            roots[0],
            sidecar_names=args.sidecar_names,
            optional_sidecar_names=args.optional_sidecar_names,
            strict_sidecars=bool(args.strict_sidecars),
            ids=(ids_by_root or {}).get(str(Path(roots[0])), None),
        )
    else:
        ds = MultiCacheGraphDataset(
            roots,
            sidecar_names=args.sidecar_names,
            optional_sidecar_names=args.optional_sidecar_names,
            strict_sidecars=bool(args.strict_sidecars),
            ids_by_root=ids_by_root,
        )
    if int(args.overfit) > 0:
        ds = ds.subset_first(int(args.overfit))
    return ds, ids_by_root


def _safe_float(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _type_ids(mask_row: torch.Tensor) -> List[int]:
    if not torch.is_tensor(mask_row) or mask_row.numel() == 0:
        return []
    idx = torch.nonzero(mask_row.detach().to(torch.float32).view(-1) > 0.5, as_tuple=False).view(-1)
    return [int(x) for x in idx.cpu().tolist()]


def _problem_kind(lig_ok: bool, res_ok: bool, same_batch: bool) -> str:
    if not lig_ok and not res_ok:
        return "lig_and_res_oob"
    if not lig_ok:
        return "lig_oob"
    if not res_ok:
        return "res_oob"
    if not same_batch:
        return "cross_batch"
    return "unknown_missing"


def audit_batch(batch: Any, *, epoch_step: int, global_offset: int, max_detail_rows: int) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    li = getattr(batch, "inter_pair_lig_atom_index", None)
    ri = getattr(batch, "inter_pair_res_index", None)
    tm = getattr(batch, "inter_pair_type_mask", None)
    atom_batch = getattr(batch, "atom_batch", None)
    res_batch = getattr(batch, "res_batch", None)
    inter_pair_batch = getattr(batch, "inter_pair_batch", None)
    if not (torch.is_tensor(li) and torch.is_tensor(ri) and torch.is_tensor(tm) and torch.is_tensor(atom_batch) and torch.is_tensor(res_batch)):
        return {"batch_missing_required_tensors": 1.0}, []

    li = li.detach().cpu().long().view(-1)
    ri = ri.detach().cpu().long().view(-1)
    tm = tm.detach().cpu().to(torch.float32)
    atom_batch = atom_batch.detach().cpu().long().view(-1)
    res_batch = res_batch.detach().cpu().long().view(-1)
    if torch.is_tensor(inter_pair_batch):
        inter_pair_batch = inter_pair_batch.detach().cpu().long().view(-1)
    else:
        inter_pair_batch = torch.full((int(li.numel()),), -1, dtype=torch.long)

    raw_n = int(li.numel())
    if tm.ndim != 2 or int(tm.shape[0]) != raw_n:
        return {
            "raw_pair_n": float(raw_n),
            "bad_type_mask_shape": 1.0,
        }, []

    active = tm.sum(dim=-1) > 0.0
    pair_valid_mask, pos_stats = _terminal_positive_holo_res_mask(batch)
    if torch.is_tensor(pair_valid_mask) and int(pair_valid_mask.numel()) == raw_n:
        terminal_valid = pair_valid_mask.detach().cpu().bool().view(-1)
    else:
        terminal_valid = torch.ones((raw_n,), dtype=torch.bool)

    train_active = active & terminal_valid
    n_atom = int(atom_batch.numel())
    n_res = int(res_batch.numel())
    lig_in_bounds = (li >= 0) & (li < n_atom)
    res_in_bounds = (ri >= 0) & (ri < n_res)
    lig_b = torch.full((raw_n,), -1, dtype=torch.long)
    res_b = torch.full((raw_n,), -1, dtype=torch.long)
    if n_atom > 0:
        lig_b[lig_in_bounds] = atom_batch[li[lig_in_bounds]]
    if n_res > 0:
        res_b[res_in_bounds] = res_batch[ri[res_in_bounds]]
    same_batch = lig_in_bounds & res_in_bounds & (lig_b == res_b)

    # Full-lig-res unique edge set can represent each valid same-batch (lig, res) pair once.
    representable = train_active & same_batch
    not_representable = train_active & (~same_batch)

    # Group active, terminal-valid labels by global pair key.
    groups: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx in torch.nonzero(train_active, as_tuple=False).view(-1).tolist():
        groups[(int(li[idx]), int(ri[idx]))].append(int(idx))

    duplicate_group_n = 0
    duplicate_extra_label_n = 0
    duplicate_type_extra_n = 0.0
    duplicate_groups_with_conflicting_types = 0
    unique_representable_pair_n = 0
    unique_nonrepresentable_pair_n = 0

    details: List[Dict[str, Any]] = []
    complex_ids = list(getattr(batch, "complex_id", []) or [])
    root_names = list(getattr(batch, "source_root_name", []) or [])
    cache_roots = list(getattr(batch, "source_cache_root", []) or [])

    for (lig_idx, res_idx), rows in groups.items():
        first = rows[0]
        pair_repr = bool(same_batch[first].item())
        if pair_repr:
            unique_representable_pair_n += 1
        else:
            unique_nonrepresentable_pair_n += 1
            if len(details) < max_detail_rows:
                b_guess = int(inter_pair_batch[first].item()) if first < int(inter_pair_batch.numel()) else -1
                details.append({
                    "problem": _problem_kind(bool(lig_in_bounds[first].item()), bool(res_in_bounds[first].item()), bool(same_batch[first].item())),
                    "epoch_step": int(epoch_step),
                    "global_label_row": int(global_offset + first),
                    "local_label_row": int(first),
                    "label_batch": b_guess,
                    "complex_id": complex_ids[b_guess] if 0 <= b_guess < len(complex_ids) else "",
                    "source_root_name": root_names[b_guess] if 0 <= b_guess < len(root_names) else "",
                    "source_cache_root": cache_roots[b_guess] if 0 <= b_guess < len(cache_roots) else "",
                    "label_lig_atom_index": int(lig_idx),
                    "label_res_index": int(res_idx),
                    "label_type_ids": _type_ids(tm[first]),
                    "lig_in_bounds": bool(lig_in_bounds[first].item()),
                    "res_in_bounds": bool(res_in_bounds[first].item()),
                    "lig_batch": int(lig_b[first].item()),
                    "res_batch": int(res_b[first].item()),
                    "inter_pair_batch": b_guess,
                    "terminal_valid": bool(terminal_valid[first].item()),
                    "active": bool(active[first].item()),
                    "n_atom_total": n_atom,
                    "n_res_total": n_res,
                })

        if len(rows) > 1:
            duplicate_group_n += 1
            duplicate_extra_label_n += len(rows) - 1
            union_types = set()
            summed_type_pos = 0
            for r in rows:
                ids = _type_ids(tm[r])
                union_types.update(ids)
                summed_type_pos += len(ids)
            duplicate_type_extra_n += max(0, summed_type_pos - len(union_types))
            if summed_type_pos != len(union_types):
                duplicate_groups_with_conflicting_types += 1
            if len(details) < max_detail_rows:
                b_guess = int(inter_pair_batch[first].item()) if first < int(inter_pair_batch.numel()) else -1
                details.append({
                    "problem": "duplicate_label_pair_requires_type_union",
                    "epoch_step": int(epoch_step),
                    "label_rows": [int(global_offset + r) for r in rows],
                    "local_label_rows": [int(r) for r in rows],
                    "label_batch": b_guess,
                    "complex_id": complex_ids[b_guess] if 0 <= b_guess < len(complex_ids) else "",
                    "source_root_name": root_names[b_guess] if 0 <= b_guess < len(root_names) else "",
                    "source_cache_root": cache_roots[b_guess] if 0 <= b_guess < len(cache_roots) else "",
                    "label_lig_atom_index": int(lig_idx),
                    "label_res_index": int(res_idx),
                    "row_type_ids": [_type_ids(tm[r]) for r in rows],
                    "union_type_ids": sorted(int(x) for x in union_types),
                    "full_edge_representable": bool(pair_repr),
                    "n_rows": int(len(rows)),
                })

    # This mimics the current loss metric if every full edge exists once and duplicate label rows are not merged.
    current_like_missing_n = int(train_active.sum().item()) - int(unique_representable_pair_n)
    real_missing_n = int(not_representable.sum().item())
    label_type_pos_n = float(tm[train_active].sum().item()) if bool(train_active.any()) else 0.0

    stats: Dict[str, float] = {
        "raw_pair_n": float(raw_n),
        "active_pair_n": float(active.sum().item()),
        "terminal_valid_pair_n": float(terminal_valid.sum().item()),
        "terminal_valid_active_pair_n": float(train_active.sum().item()),
        "invalid_holo_or_terminal_active_n": float((active & (~terminal_valid)).sum().item()),
        "full_representable_label_row_n": float(representable.sum().item()),
        "full_not_representable_label_row_n": float(real_missing_n),
        "unique_representable_pair_n": float(unique_representable_pair_n),
        "unique_nonrepresentable_pair_n": float(unique_nonrepresentable_pair_n),
        "duplicate_pair_group_n": float(duplicate_group_n),
        "duplicate_extra_label_n": float(duplicate_extra_label_n),
        "duplicate_type_extra_n": float(duplicate_type_extra_n),
        "duplicate_groups_with_conflicting_types": float(duplicate_groups_with_conflicting_types),
        "current_like_missing_n": float(max(current_like_missing_n, 0)),
        "current_like_pair_recall": float(unique_representable_pair_n / max(int(train_active.sum().item()), 1)),
        "unique_pair_recall_after_merging_duplicates": float(unique_representable_pair_n / max(unique_representable_pair_n + unique_nonrepresentable_pair_n, 1)),
        "label_type_pos_n": float(label_type_pos_n),
        "n_atom_total": float(n_atom),
        "n_res_total": float(n_res),
        "batch_size": float(len(complex_ids)),
        "terminal_positive_holo_res_label_n": _safe_float(pos_stats.get("terminal_positive_holo_res_label_n", 0.0)),
        "terminal_positive_holo_res_valid_n": _safe_float(pos_stats.get("terminal_positive_holo_res_valid_n", 0.0)),
        "terminal_positive_holo_res_invalid_n": _safe_float(pos_stats.get("terminal_positive_holo_res_invalid_n", 0.0)),
        "terminal_positive_holo_res_valid_frac": _safe_float(pos_stats.get("terminal_positive_holo_res_valid_frac", 0.0)),
    }
    return stats, details


def _sum_stats(dst: Dict[str, float], src: Dict[str, float]) -> None:
    for k, v in src.items():
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            dst[k] = dst.get(k, 0.0) + float(v)


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit full_lig_res missing positive pairs without training.")
    ap.add_argument("--cache_roots", nargs="+", required=True)
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--max_batches", type=int, default=300)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shuffle", type=int, default=0, choices=[0, 1])
    ap.add_argument("--overfit", type=int, default=0)
    ap.add_argument("--use_only_interaction_labeled_samples", type=int, default=1, choices=[0, 1])
    ap.add_argument("--filter_empty_interaction_sidecars", type=int, default=1, choices=[0, 1])
    ap.add_argument("--strict_sidecars", type=int, default=0, choices=[0, 1])
    ap.add_argument("--sidecar_names", nargs="*", default=DEFAULT_SIDECARS)
    ap.add_argument("--optional_sidecar_names", nargs="*", default=DEFAULT_OPTIONAL_SIDECARS)
    ap.add_argument("--max_detail_rows", type=int, default=2000)
    args = ap.parse_args()

    random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    detail_path = outdir / "full_ligres_missing_positive_details.jsonl"
    batch_path = outdir / "full_ligres_missing_positive_batches.jsonl"
    summary_path = outdir / "full_ligres_missing_positive_summary.json"

    ds, ids_by_root = _make_dataset(args)
    dl = DataLoader(
        ds,
        batch_size=int(args.batch_size),
        shuffle=bool(args.shuffle),
        num_workers=int(args.num_workers),
        pin_memory=False,
        collate_fn=collate_packed,
        drop_last=False,
    )

    totals: Dict[str, float] = {}
    n_batches = 0
    detail_written = 0
    global_label_offset = 0

    with detail_path.open("w", encoding="utf-8") as f_detail, batch_path.open("w", encoding="utf-8") as f_batch:
        for step, batch in enumerate(dl, start=1):
            if int(args.max_batches) > 0 and step > int(args.max_batches):
                break
            stats, details = audit_batch(
                batch,
                epoch_step=step,
                global_offset=global_label_offset,
                max_detail_rows=max(0, int(args.max_detail_rows) - detail_written),
            )
            raw_pair_n = int(stats.get("raw_pair_n", 0.0))
            global_label_offset += raw_pair_n
            n_batches += 1
            _sum_stats(totals, stats)
            row = {"event": "batch", "step": int(step), **stats, "complex_id": list(getattr(batch, "complex_id", []) or [])}
            f_batch.write(json.dumps(row, ensure_ascii=False) + "\n")
            for d in details:
                if detail_written >= int(args.max_detail_rows):
                    break
                f_detail.write(json.dumps(d, ensure_ascii=False) + "\n")
                detail_written += 1
            if step % 25 == 0:
                cur_valid = totals.get("terminal_valid_active_pair_n", 0.0)
                cur_unique = totals.get("unique_representable_pair_n", 0.0)
                cur_recall = cur_unique / max(cur_valid, 1.0)
                print(
                    f"[AUDIT] step={step} current_like_recall={cur_recall:.6f} "
                    f"current_missing={totals.get('current_like_missing_n', 0.0):.1f} "
                    f"duplicate_extra={totals.get('duplicate_extra_label_n', 0.0):.1f} "
                    f"real_missing={totals.get('full_not_representable_label_row_n', 0.0):.1f}",
                    flush=True,
                )

    valid_active = totals.get("terminal_valid_active_pair_n", 0.0)
    unique_repr = totals.get("unique_representable_pair_n", 0.0)
    unique_nonrepr = totals.get("unique_nonrepresentable_pair_n", 0.0)
    summary = {
        "event": "summary",
        "n_dataset_samples": int(len(ds)),
        "n_batches_audited": int(n_batches),
        "ids_by_root_counts": {str(k): int(len(v)) for k, v in (ids_by_root or {}).items()},
        "details_path": str(detail_path),
        "batches_path": str(batch_path),
        **totals,
        "current_like_pair_recall_total": float(unique_repr / max(valid_active, 1.0)),
        "current_like_missing_total": float(max(valid_active - unique_repr, 0.0)),
        "unique_pair_recall_after_merging_duplicates_total": float(unique_repr / max(unique_repr + unique_nonrepr, 1.0)),
        "diagnosis_hint": (
            "If current_like_missing_total is approximately duplicate_extra_label_n and "
            "unique_pair_recall_after_merging_duplicates_total is 1.0, then the 0.97 recall is a duplicate-label metric/loss issue: merge duplicate (lig,res) labels by unioning type masks before matching. "
            "If full_not_representable_label_row_n > 0, inspect details JSONL for lig_oob/res_oob/cross_batch cases."
        ),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("\n[AUDIT_DONE]")
    print(f"  dataset samples: {len(ds)}")
    print(f"  batches audited: {n_batches}")
    print(f"  terminal_valid_active_pair_n: {valid_active:.1f}")
    print(f"  unique_representable_pair_n: {unique_repr:.1f}")
    print(f"  current_like_pair_recall_total: {summary['current_like_pair_recall_total']:.6f}")
    print(f"  current_like_missing_total: {summary['current_like_missing_total']:.1f}")
    print(f"  duplicate_extra_label_n: {totals.get('duplicate_extra_label_n', 0.0):.1f}")
    print(f"  full_not_representable_label_row_n: {totals.get('full_not_representable_label_row_n', 0.0):.1f}")
    print(f"  unique_pair_recall_after_merging_duplicates_total: {summary['unique_pair_recall_after_merging_duplicates_total']:.6f}")
    print(f"  summary: {summary_path}")
    print(f"  details: {detail_path}")
    print(f"  batches: {batch_path}")


if __name__ == "__main__":
    main()
