#!/usr/bin/env python3
from __future__ import annotations

"""Audit the single-arm fixed64 Workspace8 capacity upper-bound Head C."""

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

from scripts.audit_static_v6c_workspace8_fixed64_ab import (
    _effective_static_feature_dropouts,
)

HEAD_PREFIX = "static_trunk.workspace8_pair_head."
TARGET_OBJECTIVE = "v6c_workspace8_fixed64_headc_capacity_probe_v1_global_ddp"
PF_JOINT_OBJECTIVE = "v6c_workspace8_fixed64_headc_pairformer_joint_probe_v1_global_ddp"
TARGET_VARIANT = "capacity_upper_bound_v1"
TARGET_HEAD_PARAMETERS = 247_105


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _latest_trunk(root: Path) -> Path:
    preferred = root / "trunk__trunk-only__ckpt_latest.pt"
    if preferred.is_file():
        return preferred
    candidates = sorted(
        root.glob("trunk__trunk-only__ckpt_epoch*.pt"),
        key=lambda path: path.stat().st_mtime_ns,
    )
    if not candidates:
        raise FileNotFoundError(f"HEAD_C_TRUNK_CHECKPOINT_MISSING:{root}")
    return candidates[-1]


def _threshold_variant(summary: dict[str, Any]) -> dict[str, Any]:
    return summary.get("all64_variants", {}).get("threshold_v1|cap=1024", {})


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", required=True)
    args = parser.parse_args()

    root = Path(args.experiment_root).expanduser().resolve()
    contract_path = root / "experiment_contract.json"
    if not contract_path.is_file():
        raise FileNotFoundError("HEAD_C_CONTRACT_MISSING")
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    probe_mode = str(contract.get("probe_mode", "frozen_head"))
    if probe_mode not in {"frozen_head", "pairformer_joint"}:
        raise RuntimeError(f"HEAD_C_UNSUPPORTED_PROBE_MODE:{probe_mode}")
    arm_name = str(contract.get("arm_name", "C_head_capacity"))
    summary_path = root / arm_name / "fixed64_post_replay" / "routing_replay_summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("HEAD_C_REPLAY_SUMMARY_MISSING")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    source_path = Path(contract["source_trunk_checkpoint"])
    if _sha256(source_path) != str(contract["source_trunk_checkpoint_sha256"]):
        raise RuntimeError("HEAD_C_SOURCE_SHA256_CHANGED")
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    source_state = source.get("model", {})

    checkpoint_path = _latest_trunk(root / arm_name)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if checkpoint.get("component") != "static_trunk" or checkpoint.get("checkpoint_scope") != "trunk-only":
        raise RuntimeError("HEAD_C_CHECKPOINT_NOT_TRUNK_ONLY")
    state = checkpoint.get("model", {})
    mutable_prefixes = [HEAD_PREFIX]
    if probe_mode == "pairformer_joint":
        mutable_prefixes.extend(
            [
                "static_trunk.local_pairformer.",
                "static_trunk.local_pairformer_bridge_scale",
            ]
        )
    is_mutable = lambda key: any(str(key).startswith(prefix) for prefix in mutable_prefixes)
    source_nonhead = {key for key in source_state if not is_mutable(key)}
    current_nonhead = {key for key in state if not is_mutable(key)}
    if source_nonhead != current_nonhead:
        raise RuntimeError(
            "HEAD_C_NONHEAD_KEYSET_CHANGED:"
            f"missing={sorted(source_nonhead-current_nonhead)[:10]}:"
            f"unexpected={sorted(current_nonhead-source_nonhead)[:10]}"
        )
    changed_nonhead = [
        key for key in sorted(source_nonhead)
        if not torch.equal(source_state[key], state[key])
    ]
    if changed_nonhead:
        raise RuntimeError(f"HEAD_C_NONHEAD_TENSOR_CHANGED:{changed_nonhead[:20]}")
    changed_pairformer = [
        key
        for key in sorted(state)
        if (
            str(key).startswith("static_trunk.local_pairformer.")
            or str(key).startswith("static_trunk.local_pairformer_bridge_scale")
        )
        and key in source_state
        and torch.is_tensor(state[key])
        and torch.is_tensor(source_state[key])
        and not torch.equal(state[key], source_state[key])
    ]
    if probe_mode == "pairformer_joint" and not changed_pairformer:
        raise RuntimeError("HEAD_C_PAIRFORMER_JOINT_DID_NOT_UPDATE_PAIRFORMER")
    if probe_mode == "frozen_head" and changed_pairformer:
        raise RuntimeError("HEAD_C_FROZEN_PROBE_CHANGED_PAIRFORMER")
    head_state = {
        key: value for key, value in state.items() if str(key).startswith(HEAD_PREFIX)
    }
    comparable_head_keys = sorted(
        key for key in head_state
        if key in source_state and tuple(head_state[key].shape) == tuple(source_state[key].shape)
    )
    changed_comparable_head_keys = [
        key for key in comparable_head_keys
        if not torch.equal(head_state[key], source_state[key])
    ]
    if not changed_comparable_head_keys:
        raise RuntimeError("HEAD_C_REUSED_LAYERNORM_DID_NOT_UPDATE")
    head_parameter_n = sum(int(value.numel()) for value in head_state.values())
    if head_parameter_n != TARGET_HEAD_PARAMETERS:
        raise RuntimeError(
            f"HEAD_C_PARAMETER_COUNT_MISMATCH:expected={TARGET_HEAD_PARAMETERS}:"
            f"actual={head_parameter_n}"
        )

    cfg = checkpoint.get("cfg", {}) if isinstance(checkpoint.get("cfg"), dict) else {}
    actual = {
        "objective": str(cfg.get("static_training_objective_id", "")),
        "variant": str(cfg.get("static_workspace8_head_variant", "")),
        "stage": str(cfg.get("static_workspace8_stage", "")),
        "rank_weight": float(cfg.get("w_static_workspace8_rank", -1.0)),
        "optimizer_step": int(checkpoint.get("optimizer_step", -1)),
    }
    expected_steps = int(contract["optimizer_steps"])
    expected = {
        "objective": PF_JOINT_OBJECTIVE if probe_mode == "pairformer_joint" else TARGET_OBJECTIVE,
        "variant": TARGET_VARIANT,
        "stage": "FRONT" if probe_mode == "pairformer_joint" else "A1",
        "rank_weight": 0.0,
        "optimizer_step": expected_steps,
    }
    mismatch = {
        key: {"expected": value, "actual": actual[key]}
        for key, value in expected.items()
        if actual[key] != value
    }
    if mismatch:
        raise RuntimeError("HEAD_C_CHECKPOINT_CONTRACT_MISMATCH:" + json.dumps(mismatch, sort_keys=True))
    dropout, dropout_sources = _effective_static_feature_dropouts(
        root / arm_name, cfg
    )
    if any(abs(value) > 1e-12 for value in dropout.values()):
        raise RuntimeError(f"HEAD_C_STATIC_FEATURE_DROPOUT_ACTIVE:{dropout}")

    status_counts = summary.get("status_counts", {})
    variant = _threshold_variant(summary)
    ranking = summary.get("score_ranking_diagnostics", {})
    strict_pass = bool(
        int(status_counts.get("OK", 0)) == 64
        and float(variant.get("sparse_given_broad_pair_recall") or 0.0) >= 0.95
        and float(variant.get("sparse_given_broad_residue_recall") or 0.0) >= 0.98
        and float(variant.get("pair_ge8_pollution") or 1.0) <= 0.10
        and float(variant.get("pair_ge10_pollution") or 1.0) <= 0.05
    )

    ab_root = Path(contract["ab_experiment_root"])
    a_summary_path = ab_root / "A_bce" / "fixed64_post_replay" / "routing_replay_summary.json"
    if not a_summary_path.is_file():
        raise FileNotFoundError(f"HEAD_C_MATCHED_A_SUMMARY_MISSING:{a_summary_path}")
    a_summary = json.loads(a_summary_path.read_text(encoding="utf-8"))
    a_variant = _threshold_variant(a_summary)
    a_ranking = a_summary.get("score_ranking_diagnostics", {})

    report = {
        "contract": "static-v6c-workspace8-fixed64-headc-audit-v1",
        "status": "PASS",
        "experiment_root": str(root),
        "source_checkpoint": str(source_path),
        "source_checkpoint_sha256": _sha256(source_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "optimizer_step": actual["optimizer_step"],
        "probe_mode": probe_mode,
        "arm_name": arm_name,
        "head_variant": actual["variant"],
        "head_parameter_n": head_parameter_n,
        "comparable_head_keys": comparable_head_keys,
        "changed_comparable_head_keys": changed_comparable_head_keys,
        "nonhead_tensor_count": len(current_nonhead),
        "nonhead_tensors_bitwise_unchanged": True,
        "changed_pairformer_tensor_count": len(changed_pairformer),
        "static_feature_dropouts": dropout,
        "static_feature_dropout_sources": dropout_sources,
        "threshold_v1_cap1024": variant,
        "threshold_free_ranking": ranking,
        "matched_A_bce": {
            "summary": str(a_summary_path),
            "summary_sha256": _sha256(a_summary_path),
            "threshold_v1_cap1024": a_variant,
            "threshold_free_ranking": a_ranking,
        },
        "strict_memorization_pass": strict_pass,
        "interpretation_boundary": (
            "PASS supports frozen-pf_z pointwise-readout sufficiency. Failure after "
            "healthy optimization is strong evidence against the frozen-pf_z plus "
            "pointwise-MLP readout, but does not prove pf_z contains no useful information."
        ),
        "disposition": (
            "HEAD_C_STRONG_CAPACITY_PASS_REEVALUATE_PRODUCTION_HEAD"
            if strict_pass
            else "HEAD_C_STRICT_FAIL_REVIEW_SCORE_RANKING_AND_OPTIMIZATION_BEFORE_JOINT_PFZ_TRAINING"
        ),
    }
    output = root / "fixed64_headc_audit.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)
    print(f"[FIXED64_HEAD_C_AUDIT] {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
