#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multiflowdock.models.static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk
from static_trunk_v5_audit_utils import (
    V4_ARCHITECTURE_ID,
    V5_ARCHITECTURE_ID,
    additive_summary,
    autocast_context,
    build_fixed_manifest,
    checkpoint_architecture,
    checkpoint_static_state,
    evaluate_output,
    load_manifest,
    load_excluded_ids,
    manifest_items,
    materialize_and_load,
    prepare_batch,
    static_kwargs,
    validate_manifest,
    write_json,
)


V5_PREFIXES = (
    "global_recycle_pair_adapter.",
    "global_recycle_distance_adapter.",
    "global_recycle_route_adapter.",
    "global_recycle_pair_scale",
    "global_recycle_distance_scale",
    "global_recycle_route_scale",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Matched V4/V5 and V5 internal-pass Static audit.")
    parser.add_argument("--v4_checkpoint", required=True)
    parser.add_argument("--v5_checkpoint", required=True)
    parser.add_argument("--cache_root", action="append", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--create_manifest_if_missing", type=int, default=0)
    parser.add_argument("--manifest_size", type=int, default=256)
    parser.add_argument("--manifest_strategy", choices=["random", "cost_stratified", "high_cost"], default="cost_stratified")
    parser.add_argument("--exclude_id_file", action="append", default=[])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--progress_every", type=int, default=16)
    parser.add_argument("--max_final_vs_pass0_ce_rel", type=float, default=0.01)
    parser.add_argument("--max_final_vs_pass0_dcc_rel", type=float, default=0.05)
    parser.add_argument("--max_v5_vs_v4_ce_rel", type=float, default=0.01)
    parser.add_argument("--max_v5_vs_v4_dcc_rel", type=float, default=0.03)
    parser.add_argument("--max_v5_vs_v4_top1_drop", type=float, default=0.02)
    return parser.parse_args()


def _required(summary: dict[str, float], key: str, failures: list[str]) -> float:
    value = summary.get(key)
    if value is None or not math.isfinite(float(value)):
        failures.append(f"missing/non-finite metric: {key}")
        return math.nan
    return float(value)


def _relative_upper_ok(candidate: float, baseline: float, allowance: float) -> bool:
    if not math.isfinite(candidate) or not math.isfinite(baseline):
        return False
    return candidate <= baseline * (1.0 + max(0.0, float(allowance))) + 1e-12


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = Path(args.manifest)
    if not manifest.exists():
        if not args.create_manifest_if_missing:
            raise FileNotFoundError(manifest)
        build_fixed_manifest(
            args.cache_root,
            manifest,
            total=args.manifest_size,
            strategy=args.manifest_strategy,
            excluded_ids=load_excluded_ids(args.exclude_id_file),
        )
    rows = load_manifest(manifest)
    validate_manifest(
        rows,
        args.cache_root,
        expected_size=args.manifest_size,
        expected_strategy=args.manifest_strategy,
    )

    v4_checkpoint, v4_state = checkpoint_static_state(args.v4_checkpoint)
    v5_checkpoint, v5_state = checkpoint_static_state(args.v5_checkpoint)
    if checkpoint_architecture(v4_checkpoint) != V4_ARCHITECTURE_ID:
        raise RuntimeError("The baseline checkpoint is not Static Trunk V4.")
    if checkpoint_architecture(v5_checkpoint) != V5_ARCHITECTURE_ID:
        raise RuntimeError("The candidate checkpoint is not Static Trunk V5.")

    first_item = next(iter(manifest_items(rows[:1])))
    first_batch = prepare_batch(first_item, device)
    v4 = StaticApoLigandPriorTrunk(global_recycle_steps=1).to(device)
    v5 = StaticApoLigandPriorTrunk(global_recycle_steps=3).to(device)
    v4_load = materialize_and_load(v4, v4_state, first_batch, device, allowed_missing_prefixes=V5_PREFIXES)
    v5_load = materialize_and_load(v5, v5_state, first_batch, device)
    v4.eval()
    v5.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    v4_rows: list[dict[str, float]] = []
    v5_rows: list[dict[str, float]] = []
    per_complex_path = output_dir / "fixed_matched_per_complex.jsonl"
    with per_complex_path.open("w", encoding="utf-8") as handle, torch.no_grad():
        for index, item in enumerate(manifest_items(rows), start=1):
            batch = prepare_batch(item, device)
            kwargs = static_kwargs(batch, device)
            with autocast_context(device):
                out_v4 = v4(**kwargs, return_recycle_diagnostics=True)
                out_v5 = v5(**kwargs, return_recycle_diagnostics=True)
            stats_v4 = evaluate_output(out_v4, batch)
            stats_v5 = evaluate_output(out_v5, batch)
            v4_rows.append(stats_v4)
            v5_rows.append(stats_v5)
            record = {
                "cache_root": str(item.meta.get("source_cache_root", "")),
                "complex_id": item.complex_id,
                "v4": stats_v4,
                "v5": stats_v5,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if args.progress_every > 0 and index % args.progress_every == 0:
                print(f"[STATIC_V5_FIXED_AUDIT] {index}/{len(rows)}")

    summary_v4 = additive_summary(v4_rows)
    summary_v5 = additive_summary(v5_rows)
    headline_keys = (
        "pass0_top1_dcc", "pass1_top1_dcc", "pass2_top1_dcc",
        "pass0_top1_hit", "pass1_top1_hit", "pass2_top1_hit",
        "pass0_top3_hit", "pass1_top3_hit", "pass2_top3_hit",
        "pass0_top5_hit", "pass1_top5_hit", "pass2_top5_hit",
        "pass0_top10_hit", "pass1_top10_hit", "pass2_top10_hit",
        "pass0_recall20", "pass1_recall20", "pass2_recall20",
        "rescue_rate", "harm_rate", "strict_rescue_rate", "strict_harm_rate", "improved_rate",
        "static_recycle_pass0_distance_ce", "static_recycle_pass1_distance_ce", "static_recycle_pass2_distance_ce",
        "static_recycle_pass0_distance_mae", "static_recycle_pass1_distance_mae", "static_recycle_pass2_distance_mae",
    )
    failures: list[str] = []
    v5_pass0_ce = _required(summary_v5, "static_recycle_pass0_distance_ce", failures)
    v5_final_ce = _required(summary_v5, "static_recycle_pass2_distance_ce", failures)
    v4_final_ce = _required(summary_v4, "static_recycle_pass0_distance_ce", failures)
    v5_pass0_dcc = _required(summary_v5, "pass0_top1_dcc", failures)
    v5_final_dcc = _required(summary_v5, "pass2_top1_dcc", failures)
    v4_final_dcc = _required(summary_v4, "pass0_top1_dcc", failures)
    v5_final_top1 = _required(summary_v5, "pass2_top1_hit", failures)
    v4_final_top1 = _required(summary_v4, "pass0_top1_hit", failures)
    if not _relative_upper_ok(v5_final_ce, v5_pass0_ce, args.max_final_vs_pass0_ce_rel):
        failures.append(
            f"V5 final CE {v5_final_ce:.6g} exceeds pass0 {v5_pass0_ce:.6g} "
            f"by more than {100.0 * args.max_final_vs_pass0_ce_rel:.2f}%"
        )
    if not _relative_upper_ok(v5_final_dcc, v5_pass0_dcc, args.max_final_vs_pass0_dcc_rel):
        failures.append(
            f"V5 final DCC {v5_final_dcc:.6g} exceeds pass0 {v5_pass0_dcc:.6g} "
            f"by more than {100.0 * args.max_final_vs_pass0_dcc_rel:.2f}%"
        )
    if not _relative_upper_ok(v5_final_ce, v4_final_ce, args.max_v5_vs_v4_ce_rel):
        failures.append(
            f"V5 final CE {v5_final_ce:.6g} exceeds V4 {v4_final_ce:.6g} "
            f"by more than {100.0 * args.max_v5_vs_v4_ce_rel:.2f}%"
        )
    if not _relative_upper_ok(v5_final_dcc, v4_final_dcc, args.max_v5_vs_v4_dcc_rel):
        failures.append(
            f"V5 final DCC {v5_final_dcc:.6g} exceeds V4 {v4_final_dcc:.6g} "
            f"by more than {100.0 * args.max_v5_vs_v4_dcc_rel:.2f}%"
        )
    if math.isfinite(v5_final_top1) and math.isfinite(v4_final_top1) and (
        v5_final_top1 + float(args.max_v5_vs_v4_top1_drop) + 1e-12 < v4_final_top1
    ):
        failures.append(
            f"V5 final top1<6 {v5_final_top1:.6g} is more than "
            f"{100.0 * args.max_v5_vs_v4_top1_drop:.2f} percentage points below V4 {v4_final_top1:.6g}"
        )
    rescue_eligible = float(summary_v5.get("static_recycle_rescue_eligible_count", 0.0))
    harm_eligible = float(summary_v5.get("static_recycle_harm_eligible_count", 0.0))
    rescue_rate = float(summary_v5.get("rescue_rate", 0.0))
    harm_rate = float(summary_v5.get("harm_rate", 0.0))
    if rescue_eligible > 0.0 and harm_eligible > 0.0 and rescue_rate + 1e-12 < harm_rate:
        failures.append(
            f"conditional rescue rate {rescue_rate:.6g} is below conditional harm rate {harm_rate:.6g}"
        )

    report = {
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "promotion_thresholds": {
            "max_final_vs_pass0_ce_rel": float(args.max_final_vs_pass0_ce_rel),
            "max_final_vs_pass0_dcc_rel": float(args.max_final_vs_pass0_dcc_rel),
            "max_v5_vs_v4_ce_rel": float(args.max_v5_vs_v4_ce_rel),
            "max_v5_vs_v4_dcc_rel": float(args.max_v5_vs_v4_dcc_rel),
            "max_v5_vs_v4_top1_drop": float(args.max_v5_vs_v4_top1_drop),
            "require_conditional_rescue_ge_harm_when_both_defined": True,
        },
        "manifest": str(manifest),
        "manifest_strategy": str(args.manifest_strategy),
        "sample_n": len(rows),
        "peak_alloc_mb": (
            float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
            if device.type == "cuda" else 0.0
        ),
        "v4_checkpoint": str(args.v4_checkpoint),
        "v5_checkpoint": str(args.v5_checkpoint),
        "v4_load": v4_load,
        "v5_load": v5_load,
        "v4": summary_v4,
        "v5": summary_v5,
        "headline": {
            key: {"v4": summary_v4.get(key), "v5": summary_v5.get(key)}
            for key in headline_keys
            if key in summary_v4 or key in summary_v5
        },
    }
    write_json(output_dir / "fixed_matched_summary.json", report)
    print(json.dumps(report["headline"], indent=2, ensure_ascii=False))
    print(json.dumps({"status": report["status"], "failures": failures}, indent=2, ensure_ascii=False))
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
