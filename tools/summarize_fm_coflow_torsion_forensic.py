from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median
from typing import Any


def _num(v: Any) -> float | None:
    try:
        if v is None:
            return None
        x = float(v)
        return x if math.isfinite(x) else None
    except Exception:
        return None


def _mean(vals: list[float]) -> float | None:
    xs = [float(v) for v in vals if math.isfinite(float(v))]
    return float(sum(xs) / len(xs)) if xs else None


def _p95(vals: list[float]) -> float | None:
    xs = sorted(float(v) for v in vals if math.isfinite(float(v)))
    if not xs:
        return None
    return float(xs[min(len(xs) - 1, int(math.ceil(0.95 * len(xs))) - 1)])


def _ratio(num: int, den: int) -> float | None:
    return float(num) / float(den) if den > 0 else None


def _fmt(v: Any, nd: int = 6) -> str:
    x = _num(v)
    if x is None:
        return "nan"
    return f"{x:.{nd}f}"


def _bucket_stats(records: list[dict[str, Any]], key: str) -> dict[str, dict[str, float | int | None]]:
    out: dict[str, dict[str, float | int | None]] = {}
    tmp: dict[str, list[int]] = defaultdict(list)
    for r in records:
        k = str(r.get(key, "unknown"))
        flag = int(bool(r.get("conflict_flag", 0)))
        tmp[k].append(flag)
    for k, vals in sorted(tmp.items()):
        out[k] = {"n": len(vals), "conflict_frac": _mean([float(v) for v in vals])}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Summarize FM-vs-CoFlow torsion forensic JSONL.")
    ap.add_argument("jsonl", type=Path, help="Path to fm_coflow_torsion_forensic.jsonl")
    ap.add_argument("--self-ok-rad", type=float, default=0.25, help="Abs target-vs-current velocity delta threshold for self-consistency.")
    args = ap.parse_args()

    records: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    with args.jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("event") == "fm_coflow_torsion_forensic":
                records.append(obj)
            elif obj.get("event") == "step_summary":
                summaries.append(obj)

    if not records:
        print(f"records=0 summaries={len(summaries)}")
        return 0

    fm = [_num(r.get("fm_theta_dot")) for r in records]
    cf = [_num(r.get("coflow_theta_target")) for r in records]
    pairs = [(a, b) for a, b in zip(fm, cf) if a is not None and b is not None and abs(a) > 1e-8 and abs(b) > 1e-8]
    sign_agree = [1.0 if a * b > 0 else 0.0 for a, b in pairs]
    conflicts = [1.0 - x for x in sign_agree]
    ratios = [min(100.0, abs(b) / max(abs(a), 1e-8)) for a, b in pairs]
    dot = sum(a * b for a, b in pairs)
    denom = math.sqrt(sum(a * a for a, _b in pairs)) * math.sqrt(sum(b * b for _a, b in pairs))
    cos = dot / denom if denom > 1e-8 else None

    fm_cur_delta = [abs(x) for x in (_num(r.get("fm_theta_dot_vs_current_delta")) for r in records) if x is not None]
    cf_cur_delta = [abs(x) for x in (_num(r.get("coflow_theta_target_vs_current_delta")) for r in records) if x is not None]
    fm_cur_sign = [float(x) for x in (_num(r.get("fm_theta_dot_vs_current_sign_agree")) for r in records) if x is not None]
    cf_cur_sign = [float(x) for x in (_num(r.get("coflow_theta_target_vs_current_sign_agree")) for r in records) if x is not None]

    fm_self_ok = [
        r for r in records
        if (_num(r.get("fm_theta_dot_vs_current_delta")) is not None)
        and abs(float(r["fm_theta_dot_vs_current_delta"])) <= float(args.self_ok_rad)
        and int(r.get("fm_theta_dot_vs_current_sign_agree") or 0) == 1
    ]
    cf_self_ok = [
        r for r in records
        if (_num(r.get("coflow_theta_target_vs_current_delta")) is not None)
        and abs(float(r["coflow_theta_target_vs_current_delta"])) <= float(args.self_ok_rad)
        and int(r.get("coflow_theta_target_vs_current_sign_agree") or 0) == 1
    ]

    orient = Counter(str(r.get("orientation_sign", "none")) for r in records)
    rev = Counter(str(r.get("reversed_quad_flag", "none")) for r in records)

    print(f"records={len(records)} summaries={len(summaries)}")
    print(f"target_cos_fm_cf={_fmt(cos)} target_sign_agree={_fmt(_mean(sign_agree))} target_conflict_frac={_fmt(_mean(conflicts))}")
    print(f"target_abs_ratio mean={_fmt(_mean(ratios))} median={_fmt(median(ratios) if ratios else None)} p95={_fmt(_p95(ratios))}")
    print(f"current_angle_n fm={sum(1 for r in records if r.get('current_theta_fm') is not None)} coflow={sum(1 for r in records if r.get('current_theta_coflow') is not None)} holo={sum(1 for r in records if r.get('holo_theta_from_coords') is not None)}")
    print(f"fm_self abs_delta_mean={_fmt(_mean(fm_cur_delta))} abs_delta_p95={_fmt(_p95(fm_cur_delta))} sign_agree={_fmt(_mean(fm_cur_sign))} ok_frac={_fmt(_ratio(len(fm_self_ok), len(records)))}")
    print(f"cf_self abs_delta_mean={_fmt(_mean(cf_cur_delta))} abs_delta_p95={_fmt(_p95(cf_cur_delta))} sign_agree={_fmt(_mean(cf_cur_sign))} ok_frac={_fmt(_ratio(len(cf_self_ok), len(records)))}")
    print(f"orientation_counts={dict(orient)} reversed_quad_counts={dict(rev)}")
    print(f"conflict_by_orientation={json.dumps(_bucket_stats(records, 'orientation_sign'), ensure_ascii=False, sort_keys=True)}")
    print(f"conflict_by_reversed_quad={json.dumps(_bucket_stats(records, 'reversed_quad_flag'), ensure_ascii=False, sort_keys=True)}")

    fm_ok_frac = _ratio(len(fm_self_ok), len(records)) or 0.0
    cf_ok_frac = _ratio(len(cf_self_ok), len(records)) or 0.0
    conflict_frac = _mean(conflicts) or 0.0
    if fm_ok_frac >= 0.8 and cf_ok_frac < 0.5:
        conclusion = "coflow_target_state_mismatch_likely"
    elif fm_ok_frac >= 0.8 and cf_ok_frac >= 0.8 and conflict_frac >= 0.5:
        conclusion = "two_self_consistent_teachers_but_conflicting_targets"
    elif fm_ok_frac < 0.5 and cf_ok_frac < 0.5:
        conclusion = "schema_or_angle_extraction_issue_possible"
    else:
        conclusion = "mixed_issue"
    print(f"FORENSIC_CONCLUSION={conclusion}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
