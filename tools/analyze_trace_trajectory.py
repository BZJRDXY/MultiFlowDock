#!/usr/bin/env python3
"""Analyze trace-audit inference trajectories.

This script is intentionally lightweight: it streams step_trace.jsonl and writes
candidate-, step-, and complex-level summaries without loading the whole trace
into memory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


def _f(x: Any, default: float = float("nan")) -> float:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except Exception:
        return default


def _finite(x: Any) -> bool:
    try:
        return math.isfinite(float(x))
    except Exception:
        return False


def _mean(xs: Iterable[Any]) -> float:
    vals = [_f(x) for x in xs]
    vals = [x for x in vals if math.isfinite(x)]
    return sum(vals) / len(vals) if vals else float("nan")


def _quantile(xs: Iterable[Any], q: float) -> float:
    vals = sorted(x for x in (_f(v) for v in xs) if math.isfinite(x))
    if not vals:
        return float("nan")
    idx = int(round((len(vals) - 1) * float(q)))
    return vals[max(0, min(len(vals) - 1, idx))]


class Stat:
    def __init__(self) -> None:
        self.n = 0
        self.s = 0.0
        self.mn = float("inf")
        self.mx = float("-inf")

    def add(self, x: Any) -> None:
        v = _f(x)
        if not math.isfinite(v):
            return
        self.n += 1
        self.s += v
        self.mn = min(self.mn, v)
        self.mx = max(self.mx, v)

    def mean(self) -> float:
        return self.s / self.n if self.n else float("nan")

    def min(self) -> float:
        return self.mn if self.n else float("nan")

    def max(self) -> float:
        return self.mx if self.n else float("nan")


def _new_candidate(row: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "complex_id": str(row.get("complex_id", "")),
        "stage": str(row.get("stage", "")),
        "candidate_id": str(row.get("candidate_id", "")),
        "sample_idx": row.get("sample_idx", ""),
        "n_rows": 0,
        "first_step": None,
        "last_step": None,
        "initial_true_rmsd": float("nan"),
        "final_true_rmsd": float("nan"),
        "best_true_rmsd": float("inf"),
        "initial_pocket_center_dist": float("nan"),
        "final_pocket_center_dist": float("nan"),
        "best_pocket_center_dist": float("inf"),
        "final_internal_conf_rmsd": float("nan"),
        "best_internal_conf_rmsd": float("inf"),
        "final_rotation_angle_deg": float("nan"),
        "final_torsion_mae_deg": float("nan"),
        "sum_improvement_true_rmsd": 0.0,
        "n_improvement": 0,
        "n_improve_positive": 0,
        "n_improve_negative": 0,
        "worst_step_improvement_true_rmsd": float("inf"),
        "best_step_improvement_true_rmsd": float("-inf"),
        "path_len_coord_rms": 0.0,
        "path_len_center": 0.0,
        "mean_coord_delta_rms": Stat(),
        "max_coord_delta_rms": 0.0,
        "last_coord_delta_rms": float("nan"),
        "mean_center_delta_norm": Stat(),
        "last_center_delta_norm": float("nan"),
        "mean_pred_v_trans_abs": Stat(),
        "mean_pred_omega_abs": Stat(),
        "mean_pred_theta_dot_abs": Stat(),
        "mean_pred_chi_dot_abs": Stat(),
        "path_len_flex_atom_rms": 0.0,
        "sum_chi_delta_deg": 0.0,
        "max_chi_delta_deg": 0.0,
        "mean_n_active_chi": Stat(),
        "mean_n_chi_enable": Stat(),
    }


def _update_candidate(c: Dict[str, Any], row: Dict[str, Any]) -> None:
    c["n_rows"] += 1
    step = int(_f(row.get("step_1based", row.get("step", 0)), 0))
    if c["first_step"] is None:
        c["first_step"] = step
        c["initial_true_rmsd"] = _f(row.get("true_rmsd_before", row.get("true_rmsd_after")))
        c["initial_pocket_center_dist"] = _f(row.get("pocket_center_dist_before", row.get("pocket_center_dist_after")))
    c["last_step"] = step

    final_rmsd = _f(row.get("true_rmsd_after"))
    if math.isfinite(final_rmsd):
        c["final_true_rmsd"] = final_rmsd
        c["best_true_rmsd"] = min(c["best_true_rmsd"], final_rmsd)
    final_pocket = _f(row.get("pocket_center_dist_after"))
    if math.isfinite(final_pocket):
        c["final_pocket_center_dist"] = final_pocket
        c["best_pocket_center_dist"] = min(c["best_pocket_center_dist"], final_pocket)
    final_internal = _f(row.get("internal_conf_rmsd_after"))
    if math.isfinite(final_internal):
        c["final_internal_conf_rmsd"] = final_internal
        c["best_internal_conf_rmsd"] = min(c["best_internal_conf_rmsd"], final_internal)
    for key in ("rotation_angle_deg_after", "torsion_mae_deg_after"):
        v = _f(row.get(key))
        if math.isfinite(v):
            c["final_" + key[:-6]] = v

    imp = _f(row.get("improvement_true_rmsd"))
    if math.isfinite(imp):
        c["sum_improvement_true_rmsd"] += imp
        c["n_improvement"] += 1
        c["n_improve_positive"] += int(imp > 0.0)
        c["n_improve_negative"] += int(imp < 0.0)
        c["worst_step_improvement_true_rmsd"] = min(c["worst_step_improvement_true_rmsd"], imp)
        c["best_step_improvement_true_rmsd"] = max(c["best_step_improvement_true_rmsd"], imp)

    coord = _f(row.get("coord_delta_rms"))
    if math.isfinite(coord):
        c["path_len_coord_rms"] += coord
        c["max_coord_delta_rms"] = max(c["max_coord_delta_rms"], coord)
        c["last_coord_delta_rms"] = coord
        c["mean_coord_delta_rms"].add(coord)
    center = _f(row.get("center_delta_norm"))
    if math.isfinite(center):
        c["path_len_center"] += center
        c["last_center_delta_norm"] = center
        c["mean_center_delta_norm"].add(center)

    for src, dst in (
        ("pred_v_trans_abs_mean", "mean_pred_v_trans_abs"),
        ("pred_omega_abs_mean", "mean_pred_omega_abs"),
        ("pred_theta_dot_abs_mean", "mean_pred_theta_dot_abs"),
        ("pred_chi_dot_abs_mean", "mean_pred_chi_dot_abs"),
    ):
        c[dst].add(row.get(src))

    flex = _f(row.get("flex_atom_coord_delta_rms"))
    if math.isfinite(flex):
        c["path_len_flex_atom_rms"] += flex
    chi = _f(row.get("applied_chi_delta_deg_mean"))
    if math.isfinite(chi):
        c["sum_chi_delta_deg"] += chi
        c["max_chi_delta_deg"] = max(c["max_chi_delta_deg"], chi)
    c["mean_n_active_chi"].add(row.get("n_active_chi"))
    c["mean_n_chi_enable"].add(row.get("n_chi_enable"))


def _flat_candidate(c: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in c.items():
        if isinstance(v, Stat):
            out[k] = v.mean()
        elif isinstance(v, float) and (v == float("inf") or v == float("-inf")):
            out[k] = float("nan")
        else:
            out[k] = v
    n_imp = int(c.get("n_improvement", 0) or 0)
    out["improve_rate"] = (float(c["n_improve_positive"]) / n_imp) if n_imp else float("nan")
    out["mean_step_improvement_true_rmsd"] = (float(c["sum_improvement_true_rmsd"]) / n_imp) if n_imp else float("nan")
    init = _f(c.get("initial_true_rmsd"))
    final = _f(c.get("final_true_rmsd"))
    out["trajectory_delta_true_rmsd"] = (final - init) if math.isfinite(init) and math.isfinite(final) else float("nan")
    mean_coord = out.get("mean_coord_delta_rms", float("nan"))
    last_coord = out.get("last_coord_delta_rms", float("nan"))
    out["late_motion_ratio"] = (last_coord / mean_coord) if _finite(mean_coord) and float(mean_coord) != 0 and _finite(last_coord) else float("nan")
    return out


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                keys.append(k)
                seen.add(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def analyze(out_dir: Path, max_step_rows: int = 0) -> None:
    trace = out_dir / "step_trace.jsonl"
    if not trace.exists():
        raise FileNotFoundError(trace)

    candidates: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    step_stats: Dict[Tuple[str, int], Dict[str, Stat]] = defaultdict(lambda: defaultdict(Stat))
    stage_counts = Counter()
    n_rows = 0

    with trace.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            if max_step_rows > 0 and n_rows >= max_step_rows:
                break
            n_rows += 1
            row = json.loads(line)
            key = (str(row.get("complex_id", "")), str(row.get("stage", "")), str(row.get("candidate_id", "")))
            if key not in candidates:
                candidates[key] = _new_candidate(row)
            _update_candidate(candidates[key], row)

            stage = key[1]
            step = int(_f(row.get("step_1based", row.get("step", 0)), 0))
            stage_counts[stage] += 1
            ss = step_stats[(stage, step)]
            for src in (
                "true_rmsd_after",
                "pocket_center_dist_after",
                "internal_conf_rmsd_after",
                "rotation_angle_deg_after",
                "torsion_mae_deg_after",
                "improvement_true_rmsd",
                "coord_delta_rms",
                "center_delta_norm",
                "pred_v_trans_abs_mean",
                "pred_omega_abs_mean",
                "pred_theta_dot_abs_mean",
                "pred_chi_dot_abs_mean",
                "flex_atom_coord_delta_rms",
                "applied_chi_delta_deg_mean",
                "n_active_chi",
                "n_chi_enable",
            ):
                ss[src].add(row.get(src))

    cand_rows = [_flat_candidate(c) for c in candidates.values()]
    cand_rows.sort(key=lambda r: (str(r.get("complex_id", "")), str(r.get("stage", "")), str(r.get("candidate_id", ""))))
    _write_csv(out_dir / "trajectory_candidate_summary.csv", cand_rows)

    step_rows: List[Dict[str, Any]] = []
    for (stage, step), stats in sorted(step_stats.items(), key=lambda x: (x[0][0], x[0][1])):
        row: Dict[str, Any] = {"stage": stage, "step_1based": step}
        any_stat = next(iter(stats.values()))
        row["n"] = any_stat.n
        for k, st in stats.items():
            row["mean_" + k] = st.mean()
            row["min_" + k] = st.min()
            row["max_" + k] = st.max()
        step_rows.append(row)
    _write_csv(out_dir / "trajectory_step_profile.csv", step_rows)

    by_complex_stage: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in cand_rows:
        by_complex_stage[(str(r.get("complex_id", "")), str(r.get("stage", "")))].append(r)

    per_summary = {str(r.get("complex_id", "")): r for r in _read_csv(out_dir / "per_complex_summary.csv")}
    complex_ids = sorted({k[0] for k in by_complex_stage.keys()})
    complex_rows: List[Dict[str, Any]] = []
    for cid in complex_ids:
        out: Dict[str, Any] = {"complex_id": cid}
        for stage in ("search", "refine"):
            rows = by_complex_stage.get((cid, stage), [])
            rows = [r for r in rows if _finite(r.get("final_true_rmsd"))]
            best = min(rows, key=lambda r: _f(r.get("final_true_rmsd")), default=None)
            if best:
                out[f"{stage}_best_candidate_id"] = best.get("candidate_id", "")
                out[f"{stage}_best_final_true_rmsd"] = best.get("final_true_rmsd", float("nan"))
                out[f"{stage}_best_initial_true_rmsd"] = best.get("initial_true_rmsd", float("nan"))
                out[f"{stage}_best_path_len_center"] = best.get("path_len_center", float("nan"))
                out[f"{stage}_best_mean_step_improvement"] = best.get("mean_step_improvement_true_rmsd", float("nan"))
                out[f"{stage}_runaway_candidates"] = sum(1 for r in rows if _f(r.get("trajectory_delta_true_rmsd")) > 5.0)
                out[f"{stage}_good_final_candidates_le2A"] = sum(1 for r in rows if _f(r.get("final_true_rmsd")) <= 2.0)
                out[f"{stage}_good_final_candidates_le5A"] = sum(1 for r in rows if _f(r.get("final_true_rmsd")) <= 5.0)
        if _finite(out.get("search_best_final_true_rmsd")) and _finite(out.get("refine_best_final_true_rmsd")):
            out["refine_minus_search_best_final_rmsd"] = _f(out["refine_best_final_true_rmsd"]) - _f(out["search_best_final_true_rmsd"])
        if cid in per_summary:
            ps = per_summary[cid]
            for k in ("row_index", "top1_diagnostic_failure_type", "upperbound_best_true_rmsd", "top1_pocket_center_dist", "top1_internal_conf_rmsd", "top1_torsion_mae_deg"):
                if k in ps:
                    out[k] = ps[k]
        complex_rows.append(out)
    _write_csv(out_dir / "trajectory_complex_stage_best.csv", complex_rows)

    report: List[str] = []
    def w(s: str = "") -> None:
        print(s)
        report.append(str(s))

    w("=== TRAJECTORY DEEP REPORT ===")
    w(f"out_dir: {out_dir}")
    w(f"step_trace_rows: {n_rows}")
    w(f"candidate_trajectories: {len(cand_rows)}")
    w(f"stage_trace_rows: {dict(stage_counts)}")
    w("")

    for stage in ("search", "refine"):
        rows = [r for r in cand_rows if r.get("stage") == stage]
        w(f"=== {stage.upper()} CANDIDATE TRAJECTORIES ===")
        w(f"n_candidates: {len(rows)}")
        w(f"initial_rmsd mean/median: {_mean(r.get('initial_true_rmsd') for r in rows):.4f} / {_quantile((r.get('initial_true_rmsd') for r in rows), 0.5):.4f}")
        w(f"final_rmsd mean/median: {_mean(r.get('final_true_rmsd') for r in rows):.4f} / {_quantile((r.get('final_true_rmsd') for r in rows), 0.5):.4f}")
        w(f"trajectory_delta mean: {_mean(r.get('trajectory_delta_true_rmsd') for r in rows):.4f}  negative means better")
        w(f"final <=2A / <=5A: {sum(_f(r.get('final_true_rmsd')) <= 2.0 for r in rows)}/{len(rows)} / {sum(_f(r.get('final_true_rmsd')) <= 5.0 for r in rows)}/{len(rows)}")
        w(f"runaway delta>5A: {sum(_f(r.get('trajectory_delta_true_rmsd')) > 5.0 for r in rows)}")
        w(f"mean path_len_center: {_mean(r.get('path_len_center') for r in rows):.4f}")
        w(f"mean late_motion_ratio: {_mean(r.get('late_motion_ratio') for r in rows):.4f}")
        w(f"mean pred theta_dot/chid_dot abs: {_mean(r.get('mean_pred_theta_dot_abs') for r in rows):.6f} / {_mean(r.get('mean_pred_chi_dot_abs') for r in rows):.6f}")
        w(f"mean flex path / chi sum deg: {_mean(r.get('path_len_flex_atom_rms') for r in rows):.6f} / {_mean(r.get('sum_chi_delta_deg') for r in rows):.6f}")
        w("")

    if complex_rows:
        deltas = [_f(r.get("refine_minus_search_best_final_rmsd")) for r in complex_rows]
        deltas = [x for x in deltas if math.isfinite(x)]
        w("=== COMPLEX-LEVEL SEARCH VS REFINE TRAJECTORIES ===")
        w(f"n_complex_with_both: {len(deltas)}")
        w(f"mean refine-search best final RMSD: {_mean(deltas):.4f}")
        w(f"refine better rate: {sum(x < -1e-6 for x in deltas) / len(deltas) if deltas else float('nan'):.4f}")
        w(f"refine catastrophic regression >5A: {sum(x > 5.0 for x in deltas)}")
        w("")
        worst = sorted(complex_rows, key=lambda r: _f(r.get("refine_minus_search_best_final_rmsd")), reverse=True)[:20]
        w("=== WORST REFINE REGRESSIONS BY TRAJECTORY ===")
        for r in worst:
            w(
                f"{r.get('complex_id')} delta={_f(r.get('refine_minus_search_best_final_rmsd')):.3f} "
                f"search={_f(r.get('search_best_final_true_rmsd')):.3f} refine={_f(r.get('refine_best_final_true_rmsd')):.3f} "
                f"failure={r.get('top1_diagnostic_failure_type', '')}"
            )
        w("")

    w("outputs:")
    w(str(out_dir / "trajectory_candidate_summary.csv"))
    w(str(out_dir / "trajectory_step_profile.csv"))
    w(str(out_dir / "trajectory_complex_stage_best.csv"))
    w(str(out_dir / "TRAJECTORY_DEEP_REPORT.txt"))
    (out_dir / "TRAJECTORY_DEEP_REPORT.txt").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyze USFM-Dock trace-audit trajectories.")
    ap.add_argument("--outdir", "--output-root", dest="outdir", required=True, type=Path)
    ap.add_argument(
        "--max-step-rows",
        type=int,
        default=0,
        help="Maximum number of step_trace.jsonl rows to read; 0 means unlimited.",
    )
    args = ap.parse_args()
    analyze(args.outdir, max_step_rows=max(0, int(args.max_step_rows)))


if __name__ == "__main__":
    main()
