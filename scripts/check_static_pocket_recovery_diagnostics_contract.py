#!/usr/bin/env python3
from __future__ import annotations

"""CPU checks for Anchor-free pocket-recovery metric semantics."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from multiflowdock.train.static_pocket_recovery_diagnostics import (
    _average_precision,
    derive_static_pocket_recovery_rates,
)


def _assert_close(actual: float, expected: float, tolerance: float = 1e-6) -> None:
    if abs(float(actual) - float(expected)) > tolerance:
        raise AssertionError(f"expected {expected}, got {actual}")


def check_tie_aware_average_precision() -> None:
    scores = torch.zeros((4,), dtype=torch.float32)
    target = torch.tensor([True, True, False, False])
    ap = _average_precision(scores, target)
    assert ap is not None
    _assert_close(ap, 0.5)
    permutation = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    permuted = _average_precision(scores[permutation], target[permutation])
    assert permuted is not None
    _assert_close(permuted, ap)
    assert _average_precision(torch.tensor([float("nan")]), torch.tensor([True])) is None
    assert (
        _average_precision(
            torch.tensor([1.0, float("nan")]),
            torch.tensor([True, False]),
        )
        is None
    )
    assert (
        _average_precision(
            torch.tensor([1.0, float("inf")]),
            torch.tensor([True, False]),
        )
        is None
    )


def check_fixed_budget_rates() -> None:
    stats = {
        "static_pocket_batch_complex_n": 2.0,
        "static_pocket_tensor_contract_n": 2.0,
        "static_pocket_evaluable_n": 2.0,
        "static_pocket_endpoint_res_n": 200.0,
        "static_pocket_mapped_res_n": 180.0,
        "static_pocket_route_eval_n": 2.0,
        "static_pocket_route_ap_sum": 1.0,
        "static_pocket_route_strict_eval_n": 2.0,
        "static_pocket_route_strict_ap_sum": 1.4,
        "static_pocket_final_eval_n": 2.0,
        "static_pocket_final_ap_sum": 1.5,
        "static_pocket_final_strict_eval_n": 2.0,
        "static_pocket_final_strict_ap_sum": 1.6,
        "static_pocket_local_exact_eval_n": 2.0,
        "static_pocket_local_exact_ap_sum": 1.2,
        "static_pocket_local_strict_eval_n": 2.0,
        "static_pocket_local_strict_ap_sum": 1.3,
        "static_pocket_best_positive_far_gap_n": 2.0,
        "static_pocket_best_positive_far_gap_sum": 1.0,
        "static_pocket_best_positive_beats_far_n": 2.0,
        "static_pocket_worst_positive_far_gap_n": 2.0,
        "static_pocket_worst_positive_far_gap_sum": -0.5,
        "static_pocket_worst_positive_beats_far_n": 1.0,
        "static_pocket_positive_p10_far_gap_n": 2.0,
        "static_pocket_positive_p10_far_gap_sum": -0.2,
        "static_pocket_positive_p10_beats_far_n": 1.0,
        "static_pocket_broad_eval_n": 2.0,
        "static_pocket_broad_gt_n": 40.0,
        "static_pocket_broad_hit_n": 38.0,
        "static_pocket_broad_recall_sum": 1.9,
        "static_pocket_broad_res_n": 220.0,
        "static_pocket_top24_eval_n": 2.0,
        "static_pocket_top24_pred_n": 48.0,
        "static_pocket_top24_gt_n": 40.0,
        "static_pocket_top24_hit_n": 30.0,
        "static_pocket_top24_precision_sum": 1.25,
        "static_pocket_top24_recall_sum": 1.5,
        "static_pocket_top24_f1_sum": 4.0 / 3.0,
        "static_pocket_top24_core_n": 20.0,
        "static_pocket_top24_core_hit_n": 16.0,
        "static_pocket_top24_far_pred_n": 6.0,
        "static_pocket_top24_strict_eval_n": 2.0,
        "static_pocket_top24_strict_pred_n": 48.0,
        "static_pocket_top24_strict_gt_n": 40.0,
        "static_pocket_top24_strict_hit_n": 32.0,
        "static_pocket_top24_strict_precision_sum": 4.0 / 3.0,
        "static_pocket_top24_strict_recall_sum": 1.6,
        "static_pocket_top24_strict_f1_sum": 16.0 / 11.0,
        "static_pocket_top24_strict_far_pred_n": 16.0,
    }
    derive_static_pocket_recovery_rates(stats)
    _assert_close(stats["static_pocket_mapping_coverage"], 0.9)
    _assert_close(stats["static_pocket_route_ap"], 0.5)
    _assert_close(stats["static_pocket_route_ap_exact"], 0.5)
    _assert_close(stats["static_pocket_route_ap_strict"], 0.7)
    _assert_close(stats["static_pocket_final_ap"], 0.75)
    _assert_close(stats["static_pocket_final_ap_exact"], 0.75)
    _assert_close(stats["static_pocket_final_ap_strict"], 0.8)
    _assert_close(stats["static_pocket_local_ap_exact"], 0.6)
    _assert_close(stats["static_pocket_local_ap_strict"], 0.65)
    _assert_close(stats["static_pocket_best_positive_far_gap_mean"], 0.5)
    _assert_close(stats["static_pocket_best_positive_beats_far_frac"], 1.0)
    _assert_close(stats["static_pocket_worst_positive_far_gap_mean"], -0.25)
    _assert_close(stats["static_pocket_worst_positive_beats_far_frac"], 0.5)
    _assert_close(stats["static_pocket_positive_p10_far_gap_mean"], -0.1)
    _assert_close(stats["static_pocket_broad_recall_macro"], 0.95)
    _assert_close(stats["static_pocket_broad_res_mean"], 110.0)
    _assert_close(stats["static_pocket_top24_precision_micro"], 0.625)
    _assert_close(stats["static_pocket_top24_recall_micro"], 0.75)
    _assert_close(stats["static_pocket_top24_core_recall"], 0.8)
    _assert_close(stats["static_pocket_top24_far_pred_frac"], 0.125)
    _assert_close(stats["static_pocket_top24_strict_precision_micro"], 2.0 / 3.0)
    _assert_close(stats["static_pocket_top24_strict_recall_micro"], 0.8)
    _assert_close(stats["static_pocket_top24_strict_far_pred_frac"], 1.0 / 3.0)


def main() -> int:
    check_tie_aware_average_precision()
    check_fixed_budget_rates()
    print("[PASS] Anchor-free Static pocket-recovery diagnostic contracts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
