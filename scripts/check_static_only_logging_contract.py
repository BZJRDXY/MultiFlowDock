#!/usr/bin/env python3
from pathlib import Path

root = Path(__file__).resolve().parents[1]
trainer = root / "multiflowdock" / "train" / "trainer_se3torsion_fm.py"
text = trainer.read_text(encoding="utf-8")

obsolete_direct_keys = [
    "static_anchor_route",
    "static_center",
    "static_top1_rank",
    "static_retrieval_good_anchor",
    "static_pocket_recovery_k3_full",
    "_static_loss_values['static_pocket']",
    "_static_loss_values['static_broad']",
    "_static_loss_values['static_refined']",
    "_static_loss_values['static_uncertainty']",
    "_static_loss_values['static_nci']",
    "_static_loss_values['static_torsion_relevance']",
    "_static_loss_values['static_chi_relevance']",
    "_static_loss_values['static_resframe_relevance']",
]
found = [k for k in obsolete_direct_keys if k in text]
if found:
    raise SystemExit(f"[FAIL] obsolete Static-only loss log keys remain: {found}")

required = [
    'static_global_distance_pair_n',
    'static_sparse_distance_pair_n',
    'static_pocket_retrieval',
    'static_pocket_local_rank',
    'static_pocket_calibration',
    'static_pf_selector_rank',
    '[STATIC_TRAINING_OBJECTIVE]',
    'static_pf_selector_rank_ramp_scale',
    'static_pf_selector_rank_violation_frac',
    'static_pf_selector_rank_gap_mean',
    'static_pf_selector_rank_weakest_positive_score_mean',
    'static_pf_selector_rank_strongest_negative_score_mean',
    'static_pocket_evaluable_frac',
    'static_pocket_nonfinite_score_frac',
    'static_pocket_mapping_coverage',
    'static_pocket_route_ap_exact',
    'static_pocket_route_ap_strict',
    'static_pocket_final_ap_exact',
    'static_pocket_final_ap_strict',
    'static_pocket_local_ap_exact',
    'static_pocket_local_ap_strict',
    'static_pocket_worst_positive_far_gap_mean',
    'static_pocket_positive_p10_far_gap_mean',
    'static_pocket_broad_recall_macro',
    'static_pocket_top24_precision_macro',
    'static_pocket_top24_recall_macro',
    'static_pocket_top24_f1_macro',
    'static_pocket_top24_strict_precision_macro',
    'static_pocket_top24_strict_recall_macro',
    'static_sparse_pair_mean',
    'static_sparse_unique_res_mean',
    'static_sparse_unique_pocket_res_mean',
    'static_sparse_pocket_res_precision',
    'static_sparse_pocket_res_recall',
    'static_sparse_pair_pocket_res_frac',
    'static_sparse_res_mapping_coverage',
    'static_sparse_pair_mapping_coverage',
    'static_sparse_ca_near_6A_res_recall_macro',
    'static_sparse_ca_near_6A_res_recall_micro',
    'static_pf_to_sparse_ca_near_retention_4p5_macro',
    'static_pf_to_sparse_ca_near_retention_4p5_micro',
    'static_pf_to_sparse_ca_near_retention_6A_macro',
    'static_pf_to_sparse_ca_near_retention_6A_micro',
    'static_sparse_heavy_only_res_recall_macro',
    'static_sparse_union_res_precision_evaluable_macro',
    'static_sparse_union_res_precision_all_selected_macro',
    'static_sparse_unknown_res_frac_macro',
    'static_sparse_unknown_pair_frac_macro',
    'static_sparse_true_far_res_frac_mapped_macro',
    'static_sparse_true_far_pair_frac_mapped_macro',
    'valid_pair_n=float(static_stats.get("static_global_distance_pair_n", 0.0)',
]
missing = [x for x in required if x not in text]
if missing:
    raise SystemExit(f"[FAIL] current Static logging contract missing markers: {missing}")

print("[PASS] Static-only logging uses the Anchor-free residue-pocket schema")
