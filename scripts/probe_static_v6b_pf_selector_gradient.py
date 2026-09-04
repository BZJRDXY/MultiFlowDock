#!/usr/bin/env python3
from __future__ import annotations

"""Read-only fixed-manifest gradient probe for the PF selector objective.

The trainer intentionally does not compute per-loss gradients at every update:
that would substantially increase the cost of Static training.  This script
isolates ``loss_pf_selector_rank`` on a small frozen subset and records where
that loss can actually send gradients.  It never creates an optimizer or
modifies checkpoint/cache/training state.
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

from multiflowdock.train.static_trunk_losses import (
    compute_static_trunk_losses,
    resolve_static_pf_selector_rank_scale,
    resolve_static_pocket_loss_scale,
)
from static_trunk_v5_audit_utils import (
    V6_ARCHITECTURE_ID,
    autocast_context,
    checkpoint_architecture,
    checkpoint_static_state,
    load_manifest,
    loss_config,
    manifest_items,
    materialize_and_load,
    prepare_batch,
    static_kwargs,
    static_trunk_from_checkpoint_cfg,
    validate_manifest,
    write_json,
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute isolated PF-selector gradients on a frozen Static manifest."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cache-root", action="append", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--manifest-size", type=int, default=256)
    parser.add_argument(
        "--manifest-strategy",
        choices=("random", "cost_stratified", "high_cost"),
        default="cost_stratified",
    )
    parser.add_argument("--max-samples", type=int, default=32)
    parser.add_argument(
        "--static-arch-update-step",
        type=int,
        default=-1,
        help=(
            "Schedule step used to measure the configured effective losses. "
            "Default: the checkpoint static_arch_update_step."
        ),
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--progress-every", type=int, default=8)
    return parser.parse_args()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parameter_group(name: str) -> str:
    if name.startswith("local_pairformer.") or name.startswith(
        "local_pairformer_bridge_scale"
    ):
        return "pairformer"
    if name.startswith(("cross_blocks.", "sparse_", "cross_init.")):
        return "sparse_refinement"
    if name.startswith(("global_", "global_pair_mixer.")):
        return "global_distogram"
    return "token_and_other_static"


def _grad_norms(
    named_parameters: list[tuple[str, torch.nn.Parameter]],
    gradients: tuple[torch.Tensor | None, ...],
) -> dict[str, float]:
    squares: dict[str, float] = {
        "all_static": 0.0,
        "pairformer": 0.0,
        "sparse_refinement": 0.0,
        "global_distogram": 0.0,
        "token_and_other_static": 0.0,
    }
    for (name, _parameter), gradient in zip(named_parameters, gradients):
        if gradient is None:
            continue
        norm_sq = float(gradient.detach().to(torch.float32).square().sum().item())
        group = _parameter_group(name)
        squares[group] += norm_sq
        squares["all_static"] += norm_sq
    return {key: value ** 0.5 for key, value in squares.items()}


def _gradients(
    loss: torch.Tensor,
    parameters: list[torch.nn.Parameter],
    *,
    retain_graph: bool,
) -> tuple[torch.Tensor | None, ...]:
    """Return zero-free gradients without treating an inactive loss as a fault."""

    if not bool(loss.requires_grad):
        return tuple(None for _ in parameters)
    return torch.autograd.grad(
        loss,
        parameters,
        allow_unused=True,
        retain_graph=retain_graph,
        create_graph=False,
    )


def _gradient_l2(gradients: tuple[torch.Tensor | None, ...]) -> float:
    return float(
        sum(
            float(gradient.detach().to(torch.float32).square().sum().item())
            for gradient in gradients
            if gradient is not None
        )
        ** 0.5
    )


def _gradient_alignment(
    left: tuple[torch.Tensor | None, ...],
    right: tuple[torch.Tensor | None, ...],
) -> dict[str, float | None]:
    """Calculate L2 ratio and cosine without materialising a flat vector."""

    if len(left) != len(right):
        raise ValueError("Gradient tuples are not parameter-aligned.")
    dot = 0.0
    left_sq = 0.0
    right_sq = 0.0
    for left_gradient, right_gradient in zip(left, right):
        if left_gradient is not None:
            left_sq += float(
                left_gradient.detach().to(torch.float32).square().sum().item()
            )
        if right_gradient is not None:
            right_sq += float(
                right_gradient.detach().to(torch.float32).square().sum().item()
            )
        if left_gradient is not None and right_gradient is not None:
            dot += float(
                (
                    left_gradient.detach().to(torch.float32)
                    * right_gradient.detach().to(torch.float32)
                ).sum().item()
            )
    left_l2 = left_sq ** 0.5
    right_l2 = right_sq ** 0.5
    return {
        "left_l2": left_l2,
        "right_l2": right_l2,
        "left_over_right": None if right_l2 <= 0.0 else left_l2 / right_l2,
        "cosine": None if left_l2 <= 0.0 or right_l2 <= 0.0 else dot / (left_l2 * right_l2),
    }


def _mean_present(records: list[dict[str, Any]], key: str) -> float | None:
    values = [float(record[key]) for record in records if record.get(key) is not None]
    return None if not values else float(sum(values) / len(values))


def main() -> int:
    args = _parse_args()
    if int(args.max_samples) <= 0:
        raise ValueError("--max-samples must be positive")
    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"OUTPUT_DIR_NOT_EMPTY:{output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA_REQUESTED_BUT_UNAVAILABLE")

    cache_roots = [str(Path(root).expanduser().resolve()) for root in args.cache_root]
    manifest = Path(args.manifest).expanduser().resolve()
    rows = load_manifest(manifest)
    validate_manifest(
        rows,
        cache_roots,
        expected_size=int(args.manifest_size),
        expected_strategy=str(args.manifest_strategy),
    )
    selected_rows = rows[: min(len(rows), int(args.max_samples))]

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    checkpoint, state = checkpoint_static_state(checkpoint_path)
    if checkpoint_architecture(checkpoint) != V6_ARCHITECTURE_ID:
        raise RuntimeError(
            "CHECKPOINT_ARCHITECTURE_MISMATCH:"
            f"{checkpoint_architecture(checkpoint)}"
        )
    first_item = next(iter(manifest_items(selected_rows[:1])))
    first_batch = prepare_batch(first_item, device)
    model = static_trunk_from_checkpoint_cfg(checkpoint).to(device)
    load_report = materialize_and_load(model, state, first_batch, device)
    model.eval()
    named_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if not named_parameters:
        raise RuntimeError("STATIC_TRUNK_HAS_NO_TRAINABLE_PARAMETERS")
    cfg = loss_config(checkpoint, selector_diagnostics=True)
    # ``loss_config`` intentionally sets optimization weights to zero for
    # inference-style evaluators.  This probe instead needs the exact weights
    # and schedules stored by the checkpoint so its selector graph is
    # differentiable and its comparison uses the real configured objective.
    checkpoint_cfg = checkpoint.get("cfg", {})
    checkpoint_cfg = checkpoint_cfg if isinstance(checkpoint_cfg, dict) else {}

    def _cfg_float(name: str, default: float) -> float:
        return float(checkpoint_cfg.get(name, default))

    def _cfg_int(name: str, default: int) -> int:
        return int(checkpoint_cfg.get(name, default))

    cfg.w_static_distance = _cfg_float("w_static_distance", 0.50)
    cfg.w_static_pocket_retrieval = _cfg_float("w_static_pocket_retrieval", 0.02)
    cfg.w_static_pocket_local_rank = _cfg_float("w_static_pocket_local_rank", 0.04)
    cfg.w_static_pocket_calibration = _cfg_float("w_static_pocket_calibration", 0.02)
    cfg.w_static_pf_selector_rank = _cfg_float("w_static_pf_selector_rank", 0.01)
    cfg.static_pocket_loss_warmup_updates = _cfg_int(
        "static_pocket_loss_warmup_updates", 500
    )
    cfg.static_pf_selector_rank_ramp_updates = _cfg_int(
        "static_pf_selector_rank_ramp_updates", 1000
    )
    cfg.static_pf_selector_rank_start_update = _cfg_int(
        "static_pf_selector_rank_start_update", -1
    )
    checkpoint_step = int(checkpoint.get("static_arch_update_step", 0) or 0)
    probe_step = (
        checkpoint_step
        if int(args.static_arch_update_step) < 0
        else int(args.static_arch_update_step)
    )
    selector_scale = resolve_static_pf_selector_rank_scale(cfg, probe_step)
    pocket_scale = resolve_static_pocket_loss_scale(cfg, probe_step)
    pairformer_named_parameters = [
        (name, parameter)
        for name, parameter in named_parameters
        if _parameter_group(name) == "pairformer"
    ]
    pairformer_parameters = [parameter for _, parameter in pairformer_named_parameters]
    if not pairformer_parameters:
        raise RuntimeError("STATIC_TRUNK_HAS_NO_PAIRFORMER_PARAMETERS")

    records: list[dict[str, Any]] = []
    output_jsonl = output_dir / "selector_gradient_per_complex.jsonl"
    with output_jsonl.open("w", encoding="utf-8") as handle:
        for index, item in enumerate(manifest_items(selected_rows), start=1):
            model.zero_grad(set_to_none=True)
            batch = prepare_batch(item, device)
            with autocast_context(device):
                output = model(**static_kwargs(batch, device))
            loss_out = compute_static_trunk_losses(
                static=output,
                batch=batch,
                cfg=cfg,
                optimizer_step=probe_step,
                static_arch_update_step=probe_step,
            )
            selector_loss = loss_out["loss_pf_selector_rank"]
            # First answer the broad reachability question for the unweighted
            # selector loss.  The three following gradients are restricted to
            # the actual PF shared parameters and use the scalar weights active
            # at ``probe_step``; this is the meaningful action comparison.
            selector_raw_gradients = _gradients(
                selector_loss,
                [parameter for _, parameter in named_parameters],
                retain_graph=True,
            )
            stats = dict(loss_out.get("stats", {}) or {})
            selector_effective_weight = selector_scale * float(
                getattr(cfg, "w_static_pf_selector_rank", 0.0)
            )
            selector_effective = selector_effective_weight * selector_loss
            pf_distance_effective_weight = float(
                getattr(cfg, "w_static_distance", 0.0)
            ) * float(loss_out.get("distance_pairformer_refine_weight", 0.0))
            pf_distance_effective = (
                pf_distance_effective_weight * loss_out["loss_pairformer_distance"]
            )
            heavy_pocket_effective = pocket_scale * (
                float(getattr(cfg, "w_static_pocket_retrieval", 0.0))
                * loss_out["loss_pocket_retrieval"]
                + float(getattr(cfg, "w_static_pocket_local_rank", 0.0))
                * loss_out["loss_pocket_local_rank"]
                + float(getattr(cfg, "w_static_pocket_calibration", 0.0))
                * loss_out["loss_pocket_calibration"]
            )
            selector_effective_gradients = _gradients(
                selector_effective,
                pairformer_parameters,
                retain_graph=True,
            )
            pf_distance_gradients = _gradients(
                pf_distance_effective,
                pairformer_parameters,
                retain_graph=True,
            )
            heavy_pocket_gradients = _gradients(
                heavy_pocket_effective,
                pairformer_parameters,
                retain_graph=False,
            )
            record = {
                "cache_root": str(item.meta.get("source_cache_root", "")),
                "complex_id": str(item.complex_id),
                "selector_loss": float(selector_loss.detach().item()),
                "probe_static_arch_update_step": probe_step,
                "selector_ramp_scale": selector_scale,
                "selector_effective_weight": selector_effective_weight,
                "pf_distance_effective_weight": pf_distance_effective_weight,
                "pocket_loss_warmup_scale": pocket_scale,
                "selector_weight_sum": float(
                    stats.get("static_pf_selector_rank_weight_sum", 0.0) or 0.0
                ),
                "selector_valid_complex_n": float(
                    stats.get("static_pf_selector_rank_valid_complex_n", 0.0) or 0.0
                ),
                "selector_valid_atom_n": float(
                    stats.get("static_pf_selector_rank_valid_atom_n", 0.0) or 0.0
                ),
                "selector_raw_gradient_l2": _grad_norms(
                    named_parameters, selector_raw_gradients
                ),
                "pairformer_effective_gradient_l2": {
                    "selector": _gradient_l2(selector_effective_gradients),
                    "pf_distance": _gradient_l2(pf_distance_gradients),
                    "heavy_pocket": _gradient_l2(heavy_pocket_gradients),
                },
                "pairformer_effective_gradient_alignment": {
                    "selector_vs_pf_distance": _gradient_alignment(
                        selector_effective_gradients, pf_distance_gradients
                    ),
                    "selector_vs_heavy_pocket": _gradient_alignment(
                        selector_effective_gradients, heavy_pocket_gradients
                    ),
                },
            }
            records.append(record)
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            if int(args.progress_every) > 0 and index % int(args.progress_every) == 0:
                print(
                    f"[STATIC_V6B_SELECTOR_GRAD] {index}/{len(selected_rows)}",
                    flush=True,
                )

    group_names = (
        "all_static",
        "pairformer",
        "sparse_refinement",
        "global_distogram",
        "token_and_other_static",
    )
    active = [
        record
        for record in records
        if float(record["selector_weight_sum"]) > 0.0
    ]
    summary = {
        "status": "PASS",
        "contract": "isolated_pf_selector_loss_gradient_fixed_manifest_v2",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": _sha256(checkpoint_path),
        "static_training_objective_id": str(
            (checkpoint.get("cfg", {}) or {}).get("static_training_objective_id", "")
            if isinstance(checkpoint.get("cfg", {}), dict)
            else ""
        ),
        "manifest": str(manifest),
        "manifest_sha256": _sha256(manifest),
        "manifest_size": len(rows),
        "probe_static_arch_update_step": probe_step,
        "selector_ramp_scale": selector_scale,
        "pocket_loss_warmup_scale": pocket_scale,
        "probed_samples": len(records),
        "active_selector_samples": len(active),
        "selector_active_fraction": float(len(active)) / float(max(len(records), 1)),
        "selector_loss_mean_active": (
            float(sum(float(record["selector_loss"]) for record in active))
            / float(len(active))
            if active
            else 0.0
        ),
        "selector_raw_gradient_l2_mean_active": {
            group: (
                float(
                    sum(
                        float(record["selector_raw_gradient_l2"][group])
                        for record in active
                    )
                )
                / float(len(active))
                if active
                else 0.0
            )
            for group in group_names
        },
        "selector_raw_gradient_nonzero_fraction_active": {
            group: (
                float(
                    sum(
                        float(record["selector_raw_gradient_l2"][group]) > 0.0
                        for record in active
                    )
                )
                / float(len(active))
                if active
                else 0.0
            )
            for group in group_names
        },
        "pairformer_effective_gradient_l2_mean_active": {
            name: (
                float(
                    sum(
                        float(record["pairformer_effective_gradient_l2"][name])
                        for record in active
                    )
                )
                / float(len(active))
                if active
                else 0.0
            )
            for name in ("selector", "pf_distance", "heavy_pocket")
        },
        "pairformer_selector_vs_pf_distance_mean_active": {
            field: _mean_present(
                [
                    dict(
                        value=record["pairformer_effective_gradient_alignment"]
                        ["selector_vs_pf_distance"].get(field)
                    )
                    for record in active
                ],
                "value",
            )
            for field in ("left_over_right", "cosine")
        },
        "pairformer_selector_vs_heavy_pocket_mean_active": {
            field: _mean_present(
                [
                    dict(
                        value=record["pairformer_effective_gradient_alignment"]
                        ["selector_vs_heavy_pocket"].get(field)
                    )
                    for record in active
                ],
                "value",
            )
            for field in ("left_over_right", "cosine")
        },
        "load_report": load_report,
        "interpretation": (
            "This is a single-process, isolated fixed-manifest gradient "
            "diagnostic. It reports selector reachability across Static and "
            "the configured weighted selector/PF-distance/heavy-pocket "
            "gradient ratio and cosine on PF shared parameters. It is not a "
            "DDP update measurement or an AdamW update-ratio measurement."
        ),
    }
    write_json(output_dir / "selector_gradient_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
