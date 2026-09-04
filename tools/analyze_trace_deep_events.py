#!/usr/bin/env python3
"""Deep post-hoc trajectory analysis for trace-audit inference outputs.

This analyzer reads step_trace.jsonl and field_activity.jsonl after inference.
It is intentionally post-hoc only: reference-derived RMSD/DCC metrics are used
for diagnosis and oracle accounting, never for generation, ranking, early stop,
or dynamic parameter choices.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


STAGE_ORDER = {"search": 0, "refine": 1, "one_stage": 2, "onestage": 2, "infer": 3}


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
    i = int(round((len(vals) - 1) * float(q)))
    return vals[max(0, min(len(vals) - 1, i))]


def _rate(xs: Iterable[Any]) -> float:
    vals = list(xs)
    return (sum(1 for x in vals if bool(x)) / len(vals)) if vals else float("nan")


def _fmt(x: Any, nd: int = 4) -> str:
    v = _f(x)
    return f"{v:.{nd}f}" if math.isfinite(v) else "nan"


def _read_csv(path: Path) -> List[Dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)


def _stage_order(stage: str) -> int:
    return int(STAGE_ORDER.get(str(stage), 9))


def _candidate_chain_key(row: Dict[str, Any]) -> Tuple[str, str]:
    return (str(row.get("complex_id", "")), str(row.get("sample_idx", row.get("candidate_id", ""))))


def _candidate_stage_key(row: Dict[str, Any]) -> Tuple[str, str, str]:
    return (
        str(row.get("complex_id", "")),
        str(row.get("stage", "")),
        str(row.get("candidate_id", row.get("sample_idx", ""))),
    )


def _initial_bin(dcc: Any, near: float, far: float) -> str:
    v = _f(dcc)
    if not math.isfinite(v):
        return "unknown"
    if v < near:
        return f"near_initial_dcc_lt_{near:g}A"
    if v < far:
        return f"mid_initial_dcc_{near:g}_to_{far:g}A"
    return f"far_initial_dcc_ge_{far:g}A"


def _delta_abs(row: Dict[str, Any], delta_key: str, improve_key: str) -> float:
    v = _f(row.get(delta_key))
    if math.isfinite(v):
        return abs(v)
    imp = _f(row.get(improve_key))
    return abs(imp) if math.isfinite(imp) else float("nan")


def _first_convergence_step(
    rows: List[Dict[str, Any]],
    *,
    window: int,
    rmsd_eps: float,
    dcc_eps: float,
) -> Tuple[float, str]:
    if window <= 0 or len(rows) < window:
        return float("nan"), ""
    for i in range(0, len(rows) - window + 1):
        ok = True
        for r in rows[i : i + window]:
            dr = _delta_abs(r, "delta_true_rmsd", "improvement_true_rmsd")
            dd = _delta_abs(r, "delta_pocket_center_dist", "improvement_pocket_center_dist")
            if not (math.isfinite(dr) and math.isfinite(dd) and dr <= rmsd_eps and dd <= dcc_eps):
                ok = False
                break
        if ok:
            return float(i + 1), f"{rows[i].get('stage', '')}:{rows[i].get('step_1based', rows[i].get('step', ''))}"
    return float("nan"), ""


def _event_summary(
    rows_in: List[Dict[str, Any]],
    *,
    dcc_thr: float,
    stable_steps: int,
    conv_window: int,
    conv_rmsd_eps: float,
    conv_dcc_eps: float,
    near_init_thr: float,
    far_init_thr: float,
    success_rmsd_thr: float,
) -> Dict[str, Any]:
    rows = sorted(
        rows_in,
        key=lambda r: (_stage_order(str(r.get("stage", ""))), int(_f(r.get("step_1based", r.get("step", 0)), 0))),
    )
    out: Dict[str, Any] = {}
    if not rows:
        return out

    first = rows[0]
    last = rows[-1]
    out["complex_id"] = str(first.get("complex_id", ""))
    out["sample_idx"] = str(first.get("sample_idx", ""))
    out["first_stage"] = str(first.get("stage", ""))
    out["last_stage"] = str(last.get("stage", ""))
    out["n_trace_steps"] = len(rows)

    init_rmsd = _f(first.get("true_rmsd_before", first.get("true_rmsd_after")))
    init_dcc = _f(first.get("pocket_center_dist_before", first.get("pocket_center_dist_after")))
    init_internal = _f(first.get("internal_conf_rmsd_before", first.get("internal_conf_rmsd_after")))
    final_rmsd = _f(last.get("true_rmsd_after"))
    final_dcc = _f(last.get("pocket_center_dist_after"))
    final_internal = _f(last.get("internal_conf_rmsd_after"))
    final_rot = _f(last.get("rotation_angle_deg_after"))
    final_torsion = _f(last.get("torsion_mae_deg_after"))

    out.update({
        "initial_true_rmsd": init_rmsd,
        "final_true_rmsd": final_rmsd,
        "delta_true_rmsd_final_minus_initial": final_rmsd - init_rmsd if math.isfinite(init_rmsd) and math.isfinite(final_rmsd) else float("nan"),
        "initial_dcc": init_dcc,
        "final_dcc": final_dcc,
        "delta_dcc_final_minus_initial": final_dcc - init_dcc if math.isfinite(init_dcc) and math.isfinite(final_dcc) else float("nan"),
        "initial_internal_conf_rmsd": init_internal,
        "final_internal_conf_rmsd": final_internal,
        "final_rotation_angle_deg": final_rot,
        "final_torsion_mae_deg": final_torsion,
        "initialization_bin": _initial_bin(init_dcc, near_init_thr, far_init_thr),
    })

    hit_idx: Optional[int] = None
    hit_stage = ""
    hit_stage_step = float("nan")
    if math.isfinite(init_dcc) and init_dcc < dcc_thr:
        hit_idx = -1
        hit_stage = "initial"
        hit_stage_step = 0.0
    else:
        for i, r in enumerate(rows):
            dcc_after = _f(r.get("pocket_center_dist_after"))
            if math.isfinite(dcc_after) and dcc_after < dcc_thr:
                hit_idx = i
                hit_stage = str(r.get("stage", ""))
                hit_stage_step = _f(r.get("step_1based", r.get("step", 0)), 0)
                break
    out["hit_pocket"] = hit_idx is not None
    out["first_hit_global_step"] = 0 if hit_idx == -1 else ((hit_idx + 1) if hit_idx is not None else float("nan"))
    out["first_hit_stage"] = hit_stage
    out["first_hit_stage_step"] = hit_stage_step

    post_rows = rows if hit_idx == -1 else (rows[hit_idx + 1 :] if hit_idx is not None else [])
    out["hit_then_escape"] = bool(hit_idx is not None and any(_f(r.get("pocket_center_dist_after")) >= dcc_thr for r in post_rows))
    if hit_idx is None:
        out["stable_pocket_hit"] = False
    else:
        after_hit = rows if hit_idx == -1 else rows[hit_idx:]
        out["stable_pocket_hit"] = bool(after_hit and all(_f(r.get("pocket_center_dist_after")) < dcc_thr for r in after_hit))

    best_run = 0
    cur = 0
    for r in rows:
        if _f(r.get("pocket_center_dist_after")) < dcc_thr:
            cur += 1
            best_run = max(best_run, cur)
        else:
            cur = 0
    out["max_consecutive_pocket_steps"] = best_run
    out["stable_pocket_hit_window"] = bool(best_run >= stable_steps)

    best_dcc = init_dcc
    best_dcc_step = 0
    best_dcc_stage = "initial"
    best_rmsd = init_rmsd
    best_rmsd_step = 0
    best_rmsd_stage = "initial"
    for i, r in enumerate(rows, start=1):
        dcc_after = _f(r.get("pocket_center_dist_after"))
        if math.isfinite(dcc_after) and (not math.isfinite(best_dcc) or dcc_after < best_dcc):
            best_dcc = dcc_after
            best_dcc_step = i
            best_dcc_stage = str(r.get("stage", ""))
            out["best_dcc_stage_step"] = _f(r.get("step_1based", r.get("step", 0)), 0)
        rmsd_after = _f(r.get("true_rmsd_after"))
        if math.isfinite(rmsd_after) and (not math.isfinite(best_rmsd) or rmsd_after < best_rmsd):
            best_rmsd = rmsd_after
            best_rmsd_step = i
            best_rmsd_stage = str(r.get("stage", ""))
            out["best_rmsd_stage_step"] = _f(r.get("step_1based", r.get("step", 0)), 0)
    out["best_dcc"] = best_dcc
    out["best_dcc_global_step"] = best_dcc_step
    out["best_dcc_stage"] = best_dcc_stage
    out.setdefault("best_dcc_stage_step", 0)
    out["best_true_rmsd"] = best_rmsd
    out["best_rmsd_global_step"] = best_rmsd_step
    out["best_rmsd_stage"] = best_rmsd_stage
    out.setdefault("best_rmsd_stage_step", 0)
    out["final_is_best_dcc"] = bool(math.isfinite(final_dcc) and math.isfinite(best_dcc) and abs(final_dcc - best_dcc) <= 1e-6)
    out["final_is_best_rmsd"] = bool(math.isfinite(final_rmsd) and math.isfinite(best_rmsd) and abs(final_rmsd - best_rmsd) <= 1e-6)

    conv_step, conv_label = _first_convergence_step(
        rows,
        window=conv_window,
        rmsd_eps=conv_rmsd_eps,
        dcc_eps=conv_dcc_eps,
    )
    out["convergence_global_step"] = conv_step
    out["convergence_step_label"] = conv_label

    out["n_negative_rmsd_steps"] = sum(_f(r.get("improvement_true_rmsd")) < 0.0 for r in rows)
    out["n_negative_dcc_steps"] = sum(_f(r.get("improvement_pocket_center_dist")) < 0.0 for r in rows)
    out["max_single_step_rmsd_worsening"] = max([max(0.0, -_f(r.get("improvement_true_rmsd"))) for r in rows] or [float("nan")])
    out["max_single_step_dcc_worsening"] = max([max(0.0, -_f(r.get("improvement_pocket_center_dist"))) for r in rows] or [float("nan")])

    out["path_len_center"] = sum(_f(r.get("center_delta_norm"), 0.0) for r in rows if math.isfinite(_f(r.get("center_delta_norm"))))
    out["path_len_coord_rms"] = sum(_f(r.get("coord_delta_rms"), 0.0) for r in rows if math.isfinite(_f(r.get("coord_delta_rms"))))
    out["mean_center_delta_norm"] = _mean(r.get("center_delta_norm") for r in rows)
    out["mean_coord_delta_rms"] = _mean(r.get("coord_delta_rms") for r in rows)
    out["mean_applied_rot_delta_deg"] = _mean(r.get("applied_rot_delta_deg_mean") for r in rows)
    out["mean_applied_torsion_deg"] = _mean(r.get("applied_torsion_deg_mean") for r in rows)
    out["max_applied_torsion_deg"] = max([_f(r.get("applied_torsion_deg_max")) for r in rows if _finite(r.get("applied_torsion_deg_max"))] or [float("nan")])
    out["mean_applied_chi_delta_deg"] = _mean(r.get("applied_chi_delta_deg_mean") for r in rows)
    out["max_applied_chi_delta_deg"] = max([_f(r.get("applied_chi_delta_deg_max")) for r in rows if _finite(r.get("applied_chi_delta_deg_max"))] or [float("nan")])
    out["mean_pred_v_trans_abs"] = _mean(r.get("pred_v_trans_abs_mean") for r in rows)
    out["mean_pred_omega_abs"] = _mean(r.get("pred_omega_abs_mean") for r in rows)
    out["mean_pred_theta_dot_abs"] = _mean(r.get("pred_theta_dot_abs_mean") for r in rows)
    out["mean_pred_chi_dot_abs"] = _mean(r.get("pred_chi_dot_abs_mean") for r in rows)
    out["mean_n_active_chi"] = _mean(r.get("n_active_chi") for r in rows)
    out["mean_n_chi_enable"] = _mean(r.get("n_chi_enable") for r in rows)

    final_success = bool(math.isfinite(final_dcc) and final_dcc < dcc_thr and math.isfinite(final_rmsd) and final_rmsd < success_rmsd_thr)
    final_near = bool(math.isfinite(final_dcc) and final_dcc < dcc_thr)
    ever_near = bool(out["hit_pocket"])
    out["success"] = final_success
    out["pocket_failure_flag"] = not ever_near
    out["late_pocket_failure_flag"] = bool(ever_near and not final_near)
    out["pose_failure_flag"] = bool(final_near and not final_success)
    out["torsion_failure_flag"] = bool(final_near and not final_success and ((_finite(final_torsion) and final_torsion > 30.0) or (_finite(final_internal) and final_internal > 1.5)))
    out["rotation_failure_flag"] = bool(final_near and not final_success and _finite(final_rot) and final_rot > 90.0)
    out["flex_inactive_flag"] = bool(_mean(r.get("pred_chi_dot_abs_mean") for r in rows) < 1e-8 and _mean(r.get("n_active_chi") for r in rows) > 0)
    out["geometry_failure_flag"] = False

    if final_success:
        primary = "success"
    elif not ever_near:
        primary = "pocket_failure"
    elif ever_near and not final_near:
        primary = "late_pocket_failure"
    elif out["torsion_failure_flag"]:
        primary = "torsion_failure"
    elif out["rotation_failure_flag"]:
        primary = "rotation_failure"
    elif final_near:
        primary = "pose_failure"
    else:
        primary = "unknown_failure"
    out["primary_failure_type"] = primary
    return out


def _summarize_rows(rows: List[Dict[str, Any]], prefix: str = "") -> Dict[str, Any]:
    p = prefix
    return {
        p + "n": len(rows),
        p + "mean_initial_rmsd": _mean(r.get("initial_true_rmsd") for r in rows),
        p + "mean_final_rmsd": _mean(r.get("final_true_rmsd") for r in rows),
        p + "mean_rmsd_gain": _mean(-_f(r.get("delta_true_rmsd_final_minus_initial")) for r in rows),
        p + "mean_initial_dcc": _mean(r.get("initial_dcc") for r in rows),
        p + "mean_final_dcc": _mean(r.get("final_dcc") for r in rows),
        p + "mean_dcc_gain": _mean(-_f(r.get("delta_dcc_final_minus_initial")) for r in rows),
        p + "final_dcc_lt4_rate": _rate(_f(r.get("final_dcc")) < 4.0 for r in rows),
        p + "best_dcc_lt4_rate": _rate(_f(r.get("best_dcc")) < 4.0 for r in rows),
        p + "final_rmsd_lt2_rate": _rate(_f(r.get("final_true_rmsd")) < 2.0 for r in rows),
        p + "best_rmsd_lt2_rate": _rate(_f(r.get("best_true_rmsd")) < 2.0 for r in rows),
        p + "mean_first_hit_global_step": _mean(r.get("first_hit_global_step") for r in rows if bool(r.get("hit_pocket"))),
        p + "median_first_hit_global_step": _quantile((r.get("first_hit_global_step") for r in rows if bool(r.get("hit_pocket"))), 0.5),
        p + "mean_convergence_global_step": _mean(r.get("convergence_global_step") for r in rows),
        p + "final_is_best_rmsd_rate": _rate(bool(r.get("final_is_best_rmsd")) for r in rows),
        p + "hit_then_escape_rate": _rate(bool(r.get("hit_then_escape")) for r in rows if bool(r.get("hit_pocket"))),
    }


def _field_summary(out_dir: Path, field_name: str) -> List[Dict[str, Any]]:
    path = out_dir / field_name
    if not path.exists():
        return []
    by_stage: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            by_stage[str(row.get("stage", ""))].append(row)
    rows: List[Dict[str, Any]] = []
    for stage, vals in sorted(by_stage.items()):
        rows.append({
            "stage": stage,
            "n_forward_rows": len(vals),
            "has_esm_rate": _rate(bool(v.get("has_esm")) or bool(v.get("kw_has_esm")) for v in vals),
            "has_prot_atom_static_rate": _rate(bool(v.get("has_prot_atom_static")) or bool(v.get("kw_has_prot_atom_pos")) for v in vals),
            "has_energy_sidecar_rate": _rate(bool(v.get("has_energy_sidecar")) or bool(v.get("kw_has_energy_lig_vdw")) for v in vals),
            "mean_n_rotatable_bonds": _mean(v.get("n_rotatable_bonds") for v in vals),
            "mean_n_local_res": _mean(v.get("n_local_res") for v in vals),
            "mean_n_candidate_pairs": _mean(v.get("n_candidate_pairs") for v in vals),
            "mean_n_active_chi": _mean(v.get("n_active_chi") for v in vals),
            "mean_n_chi_enable": _mean(v.get("n_chi_enable") for v in vals),
            "mean_pred_v_trans_abs": _mean(v.get("pred_v_trans_abs_mean") for v in vals),
            "mean_pred_omega_abs": _mean(v.get("pred_omega_abs_mean") for v in vals),
            "mean_pred_theta_dot_abs": _mean(v.get("pred_theta_dot_abs_mean") for v in vals),
            "mean_pred_chi_dot_abs": _mean(v.get("pred_chi_dot_abs_mean") for v in vals),
            "field_suppression_error_rows": sum(1 for v in vals if v.get("field_suppression_errors")),
            "field_suppression_warning_rows": sum(1 for v in vals if v.get("field_suppression_warnings")),
        })
    return rows


def analyze(args: argparse.Namespace) -> None:
    out_dir = Path(args.outdir)
    trace_path = out_dir / args.step_trace_jsonl
    if not trace_path.exists():
        raise FileNotFoundError(trace_path)

    chain: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    stage_chain: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    n_rows = 0
    with trace_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            if args.max_step_rows > 0 and n_rows >= args.max_step_rows:
                break
            n_rows += 1
            try:
                row = json.loads(line)
            except Exception:
                continue
            chain[_candidate_chain_key(row)].append(row)
            stage_chain[_candidate_stage_key(row)].append(row)

    common = dict(
        dcc_thr=float(args.dcc_threshold),
        stable_steps=int(args.stable_steps),
        conv_window=int(args.convergence_window),
        conv_rmsd_eps=float(args.convergence_rmsd_eps),
        conv_dcc_eps=float(args.convergence_dcc_eps),
        near_init_thr=float(args.near_init_dcc),
        far_init_thr=float(args.far_init_dcc),
        success_rmsd_thr=float(args.success_rmsd),
    )
    candidate_rows = [_event_summary(v, **common) for v in chain.values()]
    candidate_rows = [r for r in candidate_rows if r]
    candidate_rows.sort(key=lambda r: (str(r.get("complex_id", "")), str(r.get("sample_idx", ""))))
    stage_rows = [_event_summary(v, **common) for v in stage_chain.values()]
    for r, key in zip(stage_rows, stage_chain.keys()):
        r["stage_event_key"] = "|".join(key)
    stage_rows.sort(key=lambda r: (str(r.get("complex_id", "")), _stage_order(str(r.get("first_stage", ""))), str(r.get("sample_idx", ""))))

    _write_csv(out_dir / "deep_trace_candidate_events.csv", candidate_rows)
    _write_csv(out_dir / "deep_trace_stage_events.csv", stage_rows)

    overall = _summarize_rows(candidate_rows)
    overall["step_trace_rows_read"] = n_rows
    overall["n_candidate_chains"] = len(candidate_rows)
    overall_rows = [overall]
    _write_csv(out_dir / "deep_trace_overall_summary.csv", overall_rows)

    init_rows: List[Dict[str, Any]] = []
    final_success = [r for r in candidate_rows if _f(r.get("final_dcc")) < args.dcc_threshold]
    best_success = [r for r in candidate_rows if _f(r.get("best_dcc")) < args.dcc_threshold]
    for label, rows in (("final_dcc_success", final_success), ("best_dcc_success", best_success), ("all_candidates", candidate_rows)):
        total = len(rows)
        counts = Counter(str(r.get("initialization_bin", "unknown")) for r in rows)
        for k in sorted(counts):
            init_rows.append({
                "success_scope": label,
                "initialization_bin": k,
                "n": counts[k],
                "fraction": float(counts[k]) / total if total else float("nan"),
                "total_scope_n": total,
            })
    _write_csv(out_dir / "deep_trace_initialization_source.csv", init_rows)

    stage_contrib: List[Dict[str, Any]] = []
    for stage in sorted({str(r.get("first_stage", "")) for r in stage_rows}, key=_stage_order):
        rows = [r for r in stage_rows if str(r.get("first_stage", "")) == stage]
        d = _summarize_rows(rows)
        d["stage"] = stage
        stage_contrib.append(d)
    _write_csv(out_dir / "deep_trace_stage_contribution.csv", stage_contrib)

    fail_counts = Counter(str(r.get("primary_failure_type", "unknown")) for r in candidate_rows)
    fail_rows: List[Dict[str, Any]] = []
    for k, v in sorted(fail_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        examples = [str(r.get("complex_id", "")) + ":" + str(r.get("sample_idx", "")) for r in candidate_rows if r.get("primary_failure_type") == k][:10]
        fail_rows.append({"failure_type": k, "n": v, "fraction": float(v) / len(candidate_rows) if candidate_rows else float("nan"), "examples": ";".join(examples)})
    for flag in ("pocket_failure_flag", "late_pocket_failure_flag", "pose_failure_flag", "torsion_failure_flag", "rotation_failure_flag", "flex_inactive_flag", "success"):
        v = sum(1 for r in candidate_rows if bool(r.get(flag)))
        fail_rows.append({"failure_type": "flag_" + flag, "n": v, "fraction": float(v) / len(candidate_rows) if candidate_rows else float("nan"), "examples": ""})
    _write_csv(out_dir / "deep_trace_failure_types.csv", fail_rows)

    field_rows = _field_summary(out_dir, args.field_activity_jsonl)
    _write_csv(out_dir / "deep_trace_field_activity_summary.csv", field_rows)

    report: List[str] = []
    def w(s: str = "") -> None:
        print(s)
        report.append(str(s))

    w("=== DEEP TRACE EVENT REPORT ===")
    w(f"out_dir: {out_dir}")
    w("post_hoc_only: reference metrics are diagnostic only, not generation/ranking/early-stop inputs")
    w(f"step_trace_rows_read: {n_rows}")
    w(f"candidate_chains: {len(candidate_rows)}")
    w("")
    w("=== OVERALL ===")
    for k in (
        "mean_initial_rmsd", "mean_final_rmsd", "mean_rmsd_gain",
        "mean_initial_dcc", "mean_final_dcc", "mean_dcc_gain",
        "final_dcc_lt4_rate", "best_dcc_lt4_rate",
        "final_rmsd_lt2_rate", "best_rmsd_lt2_rate",
        "mean_first_hit_global_step", "median_first_hit_global_step",
        "mean_convergence_global_step", "final_is_best_rmsd_rate",
        "hit_then_escape_rate",
    ):
        w(f"{k}: {_fmt(overall.get(k))}")
    w("")
    w("=== STAGE CONTRIBUTION ===")
    for r in stage_contrib:
        w(
            f"{r.get('stage')}: n={r.get('n')} "
            f"rmsd {_fmt(r.get('mean_initial_rmsd'))}->{_fmt(r.get('mean_final_rmsd'))} gain={_fmt(r.get('mean_rmsd_gain'))}; "
            f"dcc {_fmt(r.get('mean_initial_dcc'))}->{_fmt(r.get('mean_final_dcc'))} gain={_fmt(r.get('mean_dcc_gain'))}; "
            f"final_dcc<{args.dcc_threshold:g}={_fmt(r.get('final_dcc_lt4_rate'))}"
        )
    w("")
    w("=== INITIALIZATION SOURCE FOR FINAL DCC SUCCESS ===")
    for r in init_rows:
        if r.get("success_scope") == "final_dcc_success":
            w(f"{r.get('initialization_bin')}: n={r.get('n')} fraction={_fmt(r.get('fraction'))}")
    w("")
    w("=== FAILURE TYPES ===")
    for r in fail_rows:
        if not str(r.get("failure_type", "")).startswith("flag_"):
            w(f"{r.get('failure_type')}: n={r.get('n')} fraction={_fmt(r.get('fraction'))} examples={r.get('examples')}")
    w("")
    if field_rows:
        w("=== FIELD ACTIVITY ===")
        for r in field_rows:
            w(
                f"{r.get('stage')}: has_esm={_fmt(r.get('has_esm_rate'))} "
                f"has_prot_atom={_fmt(r.get('has_prot_atom_static_rate'))} "
                f"has_energy={_fmt(r.get('has_energy_sidecar_rate'))} "
                f"n_active_chi={_fmt(r.get('mean_n_active_chi'))} "
                f"theta_dot={_fmt(r.get('mean_pred_theta_dot_abs'), 6)} "
                f"chi_dot={_fmt(r.get('mean_pred_chi_dot_abs'), 6)}"
            )
        w("")
    w("outputs:")
    for name in (
        "deep_trace_candidate_events.csv",
        "deep_trace_stage_events.csv",
        "deep_trace_overall_summary.csv",
        "deep_trace_initialization_source.csv",
        "deep_trace_stage_contribution.csv",
        "deep_trace_failure_types.csv",
        "deep_trace_field_activity_summary.csv",
        "DEEP_TRACE_EVENT_REPORT.txt",
    ):
        w(str(out_dir / name))
    (out_dir / "DEEP_TRACE_EVENT_REPORT.txt").write_text("\n".join(report), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Deep post-hoc event analysis for USFM-Dock trace-audit logs.")
    ap.add_argument("--outdir", "--output-root", dest="outdir", required=True, type=Path)
    ap.add_argument("--step-trace-jsonl", default="step_trace.jsonl")
    ap.add_argument("--field-activity-jsonl", default="field_activity.jsonl")
    ap.add_argument("--max-step-rows", type=int, default=0, help="0 means unlimited.")
    ap.add_argument("--dcc-threshold", type=float, default=4.0)
    ap.add_argument("--success-rmsd", type=float, default=2.0)
    ap.add_argument("--near-init-dcc", type=float, default=4.0)
    ap.add_argument("--far-init-dcc", type=float, default=8.0)
    ap.add_argument("--stable-steps", type=int, default=3)
    ap.add_argument("--convergence-window", type=int, default=3)
    ap.add_argument("--convergence-rmsd-eps", type=float, default=0.05)
    ap.add_argument("--convergence-dcc-eps", type=float, default=0.05)
    args = ap.parse_args()
    if args.max_step_rows < 0:
        args.max_step_rows = 0
    analyze(args)


if __name__ == "__main__":
    main()
