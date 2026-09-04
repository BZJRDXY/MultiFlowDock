#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multiflowdock.models.static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk
from static_trunk_v5_audit_utils import (
    V4_ARCHITECTURE_ID,
    autocast_context,
    build_fixed_manifest,
    checkpoint_architecture,
    checkpoint_static_state,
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
    parser = argparse.ArgumentParser(
        description=(
            "Verify internal V5 one-pass versus three-pass zero-feedback equivalence "
            "after loading a V4 checkpoint. This is not a golden-output comparison "
            "against a separately preserved V4 implementation."
        )
    )
    parser.add_argument("--v4_checkpoint", required=True)
    parser.add_argument("--cache_root", action="append", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--create_manifest_if_missing", type=int, default=0)
    parser.add_argument("--manifest_size", type=int, default=32)
    parser.add_argument("--manifest_strategy", choices=["random", "cost_stratified", "high_cost"], default="cost_stratified")
    parser.add_argument("--exclude_id_file", action="append", default=[])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--atol", type=float, default=3e-3)
    parser.add_argument("--rtol", type=float, default=3e-3)
    parser.add_argument("--deterministic", type=int, choices=[0, 1], default=1)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.deterministic:
        # CUDA index_add/index_copy are used by the global mixer and route
        # assembly. Their default atomic reductions can differ between two
        # mathematically identical forwards and get amplified by broad-pocket
        # Top-K plus Pairformer. Determinism is audit-only; training keeps the
        # normal high-throughput kernels.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
    device = torch.device(args.device)
    checkpoint, state = checkpoint_static_state(args.v4_checkpoint)
    architecture = checkpoint_architecture(checkpoint)
    if architecture != V4_ARCHITECTURE_ID:
        raise RuntimeError(f"Expected V4 source {V4_ARCHITECTURE_ID}, got {architecture!r}")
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
    first_item = next(iter(manifest_items(rows[:1])))
    first_batch = prepare_batch(first_item, device)
    model = StaticApoLigandPriorTrunk(global_recycle_steps=3).to(device)
    load_report = materialize_and_load(
        model, state, first_batch, device, allowed_missing_prefixes=V5_PREFIXES
    )
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for parameter in (
        model.global_recycle_pair_scale,
        model.global_recycle_distance_scale,
        model.global_recycle_route_scale,
    ):
        parameter.data.zero_()

    fields = (
        "s_lig", "s_res", "s_anchor", "z_lr", "global_distance_logits",
        "route_logits_res", "route_logits_anchor", "pairformer_distance_logits",
        "selected_global_distance_logits",
    )
    max_abs = {field: 0.0 for field in fields}
    checked = 0
    with torch.no_grad():
        for item in manifest_items(rows):
            batch = prepare_batch(item, device)
            kwargs = static_kwargs(batch, device)
            model.global_recycle_steps = 1
            with autocast_context(device):
                v4 = model(**kwargs)
            model.global_recycle_steps = 3
            with autocast_context(device):
                v5 = model(**kwargs)
            for field in fields:
                left = getattr(v4, field)
                right = getattr(v5, field)
                try:
                    torch.testing.assert_close(left, right, atol=args.atol, rtol=args.rtol)
                except AssertionError as exc:
                    field_max_abs = (
                        float((left.to(torch.float32) - right.to(torch.float32)).abs().max().item())
                        if left.numel() and left.shape == right.shape
                        else float("inf")
                    )
                    raise AssertionError(
                        "V5 zero-feedback equivalence failed: "
                        f"sample={item.complex_id} field={field} "
                        f"left_shape={tuple(left.shape)} right_shape={tuple(right.shape)} "
                        f"max_abs={field_max_abs:.8g}"
                    ) from exc
                if left.numel():
                    max_abs[field] = max(
                        max_abs[field], float((left.to(torch.float32) - right.to(torch.float32)).abs().max().item())
                    )
            for index_field in (
                "edge_lig_index", "edge_res_index", "pairformer_edge_lig_index", "pairformer_edge_res_index"
            ):
                if not torch.equal(getattr(v4, index_field), getattr(v5, index_field)):
                    raise AssertionError(f"Broad/sparse edge mismatch: {index_field} sample={item.complex_id}")
            checked += 1
    report = {
        "status": "PASS",
        "source_checkpoint": str(args.v4_checkpoint),
        "source_architecture": architecture,
        "sample_n": checked,
        "peak_alloc_mb": (
            float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
            if device.type == "cuda" else 0.0
        ),
        "manifest_strategy": str(args.manifest_strategy),
        "deterministic_algorithms": bool(args.deterministic),
        "atol": args.atol,
        "rtol": args.rtol,
        "max_abs_by_field": max_abs,
        "load_report": load_report,
        "contract": "current V5 implementation: one-pass and three-pass zero-feedback canonical outputs/edges match",
        "scope": "internal_v5_zero_feedback_equivalence_not_external_v4_golden",
    }
    write_json(args.output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
