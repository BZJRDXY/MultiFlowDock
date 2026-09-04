#!/usr/bin/env python3
from __future__ import annotations

"""Fixed-manifest, checkpoint-to-checkpoint Static V6b selector audit.

This is deliberately an external, read-only evaluator.  Training-time
cost-balanced sampling is useful for throughput but is not a stable scientific
comparison population, so selector/Sparse promotion claims must be made on one
frozen manifest.  The script has no optimizer, no backward pass, and never
writes into a checkpoint, cache, or training run directory.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from static_trunk_v5_audit_utils import (
    V6_ARCHITECTURE_ID,
    autocast_context,
    build_fixed_manifest,
    checkpoint_architecture,
    checkpoint_static_state,
    evaluate_output,
    load_excluded_ids,
    load_manifest,
    manifest_items,
    materialize_and_load,
    pooled_static_summary,
    prepare_batch,
    static_kwargs,
    static_trunk_from_checkpoint_cfg,
    validate_manifest,
    write_json,
)


HEADLINE_KEYS = (
    "static_global_distance_ce_unbalanced_pooled",
    "static_global_distance_expected_mae_pooled",
    "static_pairformer_distance_ce_unbalanced_pooled",
    "static_pairformer_distance_expected_mae_pooled",
    "static_sparse_distance_ce_unbalanced_pooled",
    "static_sparse_distance_expected_mae_pooled",
    "static_pf_selector_rank_loss_pooled",
    "static_pf_selector_rank_violation_frac",
    "static_pf_selector_rank_gap_mean",
    "static_sparse_ca_near_6A_res_recall_micro",
    "static_sparse_heavy_only_res_recall_micro",
    "static_sparse_union_res_recall_micro",
    "static_sparse_union_res_precision_all_selected_micro",
    "static_sparse_true_far_res_frac_micro",
    "static_sparse_true_far_pair_frac_micro",
    "static_sparse_atomwise_only_ca_near_6A_res_recall_micro",
    "static_sparse_atomwise_only_heavy_only_res_recall_micro",
    "static_sparse_atomwise_only_union_recovery_contribution_micro",
    "static_sparse_atomwise_only_true_far_res_frac_micro",
    "static_sparse_atomwise_only_true_far_pair_frac_micro",
    "static_sparse_route_quota_only_ca_near_6A_res_recall_micro",
    "static_sparse_route_quota_only_heavy_only_res_recall_micro",
    "static_sparse_route_quota_only_union_recovery_contribution_micro",
    "static_sparse_route_quota_only_true_far_res_frac_micro",
    "static_sparse_route_quota_only_true_far_pair_frac_micro",
    "static_sparse_both_ca_near_6A_res_recall_micro",
    "static_sparse_both_heavy_only_res_recall_micro",
    "static_sparse_both_union_recovery_contribution_micro",
    "static_sparse_both_true_far_res_frac_micro",
    "static_sparse_both_true_far_pair_frac_micro",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare two Static V6b checkpoints on one frozen manifest."
    )
    parser.add_argument("--reference-checkpoint", required=True)
    parser.add_argument("--candidate-checkpoint", required=True)
    parser.add_argument("--cache-root", action="append", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--create-manifest-if-missing", type=int, default=0)
    parser.add_argument("--manifest-size", type=int, default=256)
    parser.add_argument(
        "--manifest-strategy",
        choices=("random", "cost_stratified", "high_cost"),
        default="cost_stratified",
    )
    parser.add_argument("--exclude-id-file", action="append", default=[])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--progress-every", type=int, default=16)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _checkpoint_metadata(checkpoint: dict[str, Any], path: Path) -> dict[str, Any]:
    raw_cfg = checkpoint.get("cfg", {})
    cfg = raw_cfg if isinstance(raw_cfg, dict) else {}
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "static_architecture_id": checkpoint_architecture(checkpoint),
        "static_training_objective_id": str(
            cfg.get("static_training_objective_id", "")
        ),
        "epoch": int(checkpoint.get("epoch", -1)),
        "optimizer_step": int(checkpoint.get("optimizer_step", -1)),
        "static_arch_update_step": int(
            checkpoint.get("static_arch_update_step", -1)
        ),
    }


def _headline_delta(
    reference: dict[str, float], candidate: dict[str, float]
) -> dict[str, dict[str, float | None]]:
    result: dict[str, dict[str, float | None]] = {}
    for key in HEADLINE_KEYS:
        left = reference.get(key)
        right = candidate.get(key)
        result[key] = {
            "reference": None if left is None else float(left),
            "candidate": None if right is None else float(right),
            "candidate_minus_reference": (
                None if left is None or right is None else float(right - left)
            ),
        }
    return result


def main() -> int:
    args = _parse_args()
    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"OUTPUT_DIR_NOT_EMPTY:{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA_REQUESTED_BUT_UNAVAILABLE")

    manifest = Path(args.manifest).expanduser().resolve()
    cache_roots = [str(Path(root).expanduser().resolve()) for root in args.cache_root]
    if not manifest.exists():
        if not bool(args.create_manifest_if_missing):
            raise FileNotFoundError(manifest)
        build_fixed_manifest(
            cache_roots,
            manifest,
            total=int(args.manifest_size),
            strategy=str(args.manifest_strategy),
            excluded_ids=load_excluded_ids(args.exclude_id_file),
        )
    rows = load_manifest(manifest)
    validate_manifest(
        rows,
        cache_roots,
        expected_size=int(args.manifest_size),
        expected_strategy=str(args.manifest_strategy),
    )

    reference_path = Path(args.reference_checkpoint).expanduser().resolve()
    candidate_path = Path(args.candidate_checkpoint).expanduser().resolve()
    reference_checkpoint, reference_state = checkpoint_static_state(reference_path)
    candidate_checkpoint, candidate_state = checkpoint_static_state(candidate_path)
    for label, checkpoint in (
        ("reference", reference_checkpoint),
        ("candidate", candidate_checkpoint),
    ):
        architecture = checkpoint_architecture(checkpoint)
        if architecture != V6_ARCHITECTURE_ID:
            raise RuntimeError(
                f"{label.upper()}_ARCHITECTURE_MISMATCH:{architecture}"
            )

    first_item = next(iter(manifest_items(rows[:1])))
    first_batch = prepare_batch(first_item, device)
    reference_model = static_trunk_from_checkpoint_cfg(reference_checkpoint).to(device)
    candidate_model = static_trunk_from_checkpoint_cfg(candidate_checkpoint).to(device)
    reference_load = materialize_and_load(
        reference_model, reference_state, first_batch, device
    )
    candidate_load = materialize_and_load(
        candidate_model, candidate_state, first_batch, device
    )
    reference_model.eval()
    candidate_model.eval()

    reference_rows: list[dict[str, float]] = []
    candidate_rows: list[dict[str, float]] = []
    per_complex = output_dir / "fixed_selector_per_complex.jsonl"
    with per_complex.open("w", encoding="utf-8") as handle, torch.no_grad():
        for index, item in enumerate(manifest_items(rows), start=1):
            batch = prepare_batch(item, device)
            kwargs = static_kwargs(batch, device)
            with autocast_context(device):
                reference_output = reference_model(**kwargs)
                candidate_output = candidate_model(**kwargs)
            reference_stats = evaluate_output(
                reference_output,
                batch,
                checkpoint=reference_checkpoint,
                selector_diagnostics=True,
            )
            candidate_stats = evaluate_output(
                candidate_output,
                batch,
                checkpoint=candidate_checkpoint,
                selector_diagnostics=True,
            )
            reference_rows.append(reference_stats)
            candidate_rows.append(candidate_stats)
            handle.write(
                json.dumps(
                    {
                        "cache_root": str(item.meta.get("source_cache_root", "")),
                        "complex_id": str(item.complex_id),
                        "reference": reference_stats,
                        "candidate": candidate_stats,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if int(args.progress_every) > 0 and index % int(args.progress_every) == 0:
                print(f"[STATIC_V6B_FIXED_SELECTOR] {index}/{len(rows)}", flush=True)

    reference_summary = pooled_static_summary(reference_rows)
    candidate_summary = pooled_static_summary(candidate_rows)
    report = {
        "status": "EVALUATED_NOT_AUTO_PROMOTED",
        "evaluation_contract": (
            "fixed_manifest_eval_v1_raw_sum_then_derive; "
            "no_online_sampler_trend_claim"
        ),
        "manifest": str(manifest),
        "manifest_sha256": _sha256(manifest),
        "manifest_size": len(rows),
        "manifest_strategy": str(args.manifest_strategy),
        "reference_checkpoint": _checkpoint_metadata(
            reference_checkpoint, reference_path
        ),
        "candidate_checkpoint": _checkpoint_metadata(
            candidate_checkpoint, candidate_path
        ),
        "reference_load": reference_load,
        "candidate_load": candidate_load,
        "reference": reference_summary,
        "candidate": candidate_summary,
        "headline_delta": _headline_delta(reference_summary, candidate_summary),
        "interpretation": {
            "positive_selector_signal": (
                "candidate should improve or preserve final union/heavy-only "
                "recovery while reducing or preserving true-far pollution; "
                "atomwise_only fields identify the directly trained selector "
                "path."
            ),
            "not_proven_by_this_evaluator": (
                "training update magnitude, generalization outside this frozen "
                "manifest, or Dynamic docking quality."
            ),
        },
    }
    write_json(output_dir / "fixed_selector_summary.json", report)
    print(json.dumps(report["headline_delta"], ensure_ascii=False, indent=2))
    print(
        json.dumps(
            {
                "status": report["status"],
                "manifest_size": len(rows),
                "summary": str(output_dir / "fixed_selector_summary.json"),
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
