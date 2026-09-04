#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实时绘制 MultiFlowDock Static Trunk V5 训练曲线。"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import os
import re
import signal
import sys
import threading
import time
from collections import deque
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

STOP = False
PARSER_SCHEMA_VERSION = 4

FIELDS = {
    "time": "time",
    "epoch": "epoch",
    "global_step": "global_step",
    "optimizer_step": "optimizer_step",
    "step_loss": "step_loss",
    "recent_avg_loss": "recent_avg_loss",
    "distance_total_loss": "loss.static_distance",
    "global_ce_unbalanced": "static_global_distance_ce_unbalanced",
    "pairformer_loss": "static_pairformer_distance_loss_raw",
    "sparse_loss": "static_sparse_distance_loss_raw",
    "pairformer_weight": "static_pairformer_distance_refine_weight",
    "sparse_weight": "static_sparse_distance_refine_weight",
    "route_loss": "loss.static_anchor_route",
    "center_loss": "loss.static_center",
    "rank_loss": "loss.static_rank",
    "weighted_distance": "weighted.static_distance",
    "weighted_route": "weighted.static_anchor_route",
    "weighted_center": "weighted.static_center",
    "weighted_rank": "weighted.static_rank",
    "top1": "static_anchor_top1_hit",
    "top3": "static_anchor_top3_hit",
    "top5": "static_anchor_top5_hit",
    "top10": "static_anchor_top10_hit",
    "top1_dcc": "static_anchor_top1_dcc_mean",
    "usable": "static_anchor_top1_usable_frac",
    "bad": "static_anchor_top1_bad_frac",
    "margin": "static_anchor_top1_score_margin",
    "recall20": "static_route_pocket_res_recall20",
    "sparse_recall6": "static_sparse_near_recall_6A",
    "contact_recall45": "static_sparse_contact_recall_4p5",
    "retrieval_oracle_good": "static_retrieval_anchor_oracle_good_frac",
    "retrieval_good_rank": "static_retrieval_good_anchor_rank_mean",
    "retrieval_good_mrr": "static_retrieval_good_anchor_mrr",
    "retrieval_rank_fail_top5": "static_retrieval_ranking_failure_top5_given_top1_miss_frac",
    "retrieval_rank_fail_top10": "static_retrieval_ranking_failure_top10_given_top1_miss_frac",
    "retrieval_top10_miss_oracle": "static_retrieval_top10_miss_given_oracle_frac",
    "broad_pocket_res_recall": "static_retrieval_broad_gt_pocket_res_recall_macro",
    "broad_respoint_recall45": "static_retrieval_broad_gt_respoint_near_4p5_recall_macro",
    "pf_respoint_pair_recall45": "static_retrieval_pairformer_gt_respoint_pair_recall_4p5",
    "pf_respoint_pair_recall6": "static_retrieval_pairformer_gt_respoint_pair_recall_6A",
    "preclip": "optimizer.grad_norm.preclip",
    "postclip": "optimizer.grad_norm.total",
    "clip_fraction": "optimizer.update.grad_clip_fraction_epoch",
    "clip_applied": "optimizer.update.grad_clip_applied",
    "grad_accum_index": "optimizer.update.grad_accum_index",
    "lr": "optimizer.lr",
    "mem_alloc": "memory.peak_alloc_mb",
    "mem_reserved": "memory.peak_reserved_mb",
    "mixer_delta_ce": "static_global_pair_mixer_delta_ce",
    "mixer_scale": "static_global_pair_mixer_residual_scale",
    "recycle_pair_delta": "static_global_recycle_pair_delta_norm",
    "recycle_logit_delta": "static_global_recycle_logit_delta_norm",
    "recycle_route_jsd": "static_global_recycle_route_jsd",
    "recycle_pair_scale": "static_global_recycle_pair_scale",
    "recycle_distance_scale": "static_global_recycle_distance_scale",
    "recycle_route_scale": "static_global_recycle_route_scale",
    "epoch_progress": "epoch_progress.progress_frac",
}


def args_parser() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Static Trunk V5 实时训练曲线监控")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--source", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--interval", type=float, default=30.0)
    p.add_argument(
        "--smooth",
        type=int,
        default=250,
        help="主趋势的训练行滚动窗口；默认250，避免稀疏困难批次误导判断",
    )
    p.add_argument(
        "--recent-window",
        type=int,
        default=500,
        help="dashboard摘要的最近训练行窗口",
    )
    p.add_argument("--max-points", type=int, default=5000,
                   help="最多绘制多少条训练记录；0 表示全部")
    p.add_argument("--clip-threshold", type=float, default=None,
                   help="覆盖训练 grad_clip；默认从 run config 读取，找不到时使用 1.0")
    p.add_argument(
        "--fixed-audit-summary",
        type=Path,
        action="append",
        default=[],
        help=(
            "可重复指定fixed_matched_summary.json或包含该文件的目录；"
            "只有这些固定manifest结果用于判定模型效果"
        ),
    )
    p.add_argument("--dpi", type=int, default=150)
    p.add_argument("--once", action="store_true")
    p.add_argument("--force-render", action="store_true")
    p.add_argument("--serve", action="store_true")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    return p.parse_args()


def nested_get(obj: dict[str, Any], path: str) -> Any:
    # Diagnostic packs sometimes flatten dotted metric paths. Prefer an exact
    # key before traversing the normal nested metrics_detail schema.
    if path in obj:
        return obj[path]
    cur: Any = obj
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return None
        cur = cur[key]
    return cur


def numeric(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    value = float(value)
    return value if math.isfinite(value) else None


def extract(obj: dict[str, Any]) -> dict[str, Any] | None:
    event = obj.get("event")
    if event not in {"train_log", "periodic_step_detail", "hard_step_detail"}:
        return None
    if numeric(obj.get("global_step")) is None:
        return None
    out: dict[str, Any] = {}
    out["source_event"] = str(event)
    for target, source in FIELDS.items():
        value = numeric(nested_get(obj, source))
        if target in {"epoch", "global_step", "optimizer_step", "grad_accum_index"}:
            out[target] = int(value) if value is not None else None
        else:
            out[target] = value
    did_step = nested_get(obj, "optimizer.update.did_step")
    if isinstance(did_step, bool):
        out["did_step"] = did_step
    else:
        did_step_numeric = numeric(did_step)
        out["did_step"] = bool(did_step_numeric) if did_step_numeric is not None else None

    # loss.static_distance is the actual balanced hierarchical objective:
    # global + w_pf * pairformer + w_sparse * sparse. Derive the comparable
    # global balanced term instead of plotting unbalanced Global CE against
    # balanced local losses.
    distance_total = out.get("distance_total_loss")
    pairformer_loss = out.get("pairformer_loss")
    sparse_loss = out.get("sparse_loss")
    pairformer_weight = out.get("pairformer_weight")
    sparse_weight = out.get("sparse_weight")
    if all(isinstance(v, (int, float)) for v in (
        distance_total, pairformer_loss, sparse_loss, pairformer_weight, sparse_weight
    )):
        out["global_balanced_loss"] = float(
            distance_total
            - pairformer_weight * pairformer_loss
            - sparse_weight * sparse_loss
        )
    else:
        out["global_balanced_loss"] = None
    ids = obj.get("complex_ids_all")
    out["complex_ids_all"] = [str(x) for x in ids] if isinstance(ids, list) else []
    return out


def atomic_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def load_state(path: Path) -> dict[str, Any]:
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def resolve_clip_threshold(run_dir: Path, override: float | None) -> tuple[float, str]:
    if override is not None:
        return float(override), "cli"
    for path in (run_dir / "run_config_detailed.json", run_dir / "args.json"):
        if not path.is_file():
            continue
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        candidates = [obj]
        if isinstance(obj, dict):
            candidates.extend([
                obj.get("train_config_effective"),
                obj.get("train_config_full"),
            ])
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            value = numeric(candidate.get("grad_clip"))
            if value is not None and value > 0.0:
                return float(value), str(path)
    return 1.0, "fallback"


def reset(cache: Path, state_path: Path) -> None:
    cache.unlink(missing_ok=True)
    state_path.unlink(missing_ok=True)


def ingest(source: Path, cache: Path, state_path: Path) -> tuple[int, int]:
    if not source.is_file():
        raise FileNotFoundError(f"找不到 {source}")
    st = source.stat()
    state = load_state(state_path)
    same = (
        state.get("parser_schema_version") == PARSER_SCHEMA_VERSION
        and state.get("inode") == st.st_ino
        and state.get("device") == st.st_dev
    )
    offset = int(state.get("offset", 0) or 0)
    if not same or st.st_size < offset:
        reset(cache, state_path)
        offset = 0

    rows: list[dict[str, Any]] = []
    bad = 0
    new_offset = offset
    with source.open("rb") as f:
        f.seek(offset)
        while True:
            start = f.tell()
            line = f.readline()
            if not line:
                new_offset = f.tell()
                break
            if not line.endswith(b"\n"):
                new_offset = start
                break
            new_offset = f.tell()
            try:
                obj = json.loads(line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                bad += 1
                continue
            if isinstance(obj, dict):
                row = extract(obj)
                if row is not None:
                    rows.append(row)

    if rows:
        with cache.open("a", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    atomic_text(state_path, json.dumps({
        "parser_schema_version": PARSER_SCHEMA_VERSION,
        "inode": st.st_ino,
        "device": st.st_dev,
        "offset": new_offset,
        "source_size": st.st_size,
        "updated_at": time.time(),
    }, ensure_ascii=False, indent=2))
    return len(rows), bad


def load_records(cache: Path) -> list[dict[str, Any]]:
    by_step: dict[int, dict[str, Any]] = {}
    if not cache.is_file():
        return []
    with cache.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            step = row.get("global_step") if isinstance(row, dict) else None
            if isinstance(step, int):
                by_step[step] = row  # OOM 重跑时保留同一步最后一次记录
    return [by_step[k] for k in sorted(by_step)]


def optimizer_update_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return only rows that represent an optimizer update.

    Modern V5 logs expose did_step explicitly. Older logs may not, so fall
    back to one last row per optimizer_step rather than repeating a carried
    preclip value across multiple microsteps.
    """
    if any(row.get("did_step") is not None for row in records):
        return [row for row in records if row.get("did_step") is True]
    by_optimizer_step: dict[int, dict[str, Any]] = {}
    for row in records:
        optimizer_step = row.get("optimizer_step")
        if isinstance(optimizer_step, int):
            by_optimizer_step[optimizer_step] = row
    return [by_optimizer_step[k] for k in sorted(by_optimizer_step)]


def arr(records: list[dict[str, Any]], key: str) -> np.ndarray:
    result = []
    for row in records:
        value = row.get(key)
        result.append(float(value) if isinstance(value, (int, float)) and math.isfinite(float(value)) else np.nan)
    return np.asarray(result, dtype=float)


def clip_scale_arr(records: list[dict[str, Any]], threshold: float) -> np.ndarray:
    preclip = arr(records, "preclip")
    result = np.full(preclip.shape, np.nan)
    valid = np.isfinite(preclip) & (preclip >= 0.0)
    positive = valid & (preclip > 0.0)
    result[valid & ~positive] = 1.0
    result[positive] = np.minimum(1.0, float(threshold) / preclip[positive])
    return result


def rolling(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.copy()
    out = np.full(values.shape, np.nan)
    q: deque[float] = deque()
    total = 0.0
    count = 0
    for i, value in enumerate(values):
        q.append(float(value))
        if np.isfinite(value):
            total += float(value)
            count += 1
        if len(q) > window:
            old = q.popleft()
            if np.isfinite(old):
                total -= float(old)
                count -= 1
        # Do not draw a short, unstable prefix that has a different effective
        # window from the rest of the curve.
        if len(q) == window and count:
            out[i] = total / count
    return out


def rolling_median(values: np.ndarray, window: int) -> np.ndarray:
    """Robust companion to the rolling mean for noisy per-batch losses."""
    if window <= 1:
        return values.copy()
    out = np.full(values.shape, np.nan)
    for i in range(values.size):
        start = max(0, i - window + 1)
        chunk = values[start:i + 1]
        finite = chunk[np.isfinite(chunk)]
        if i + 1 >= window and finite.size:
            out[i] = float(np.median(finite))
    return out


def _checkpoint_step(path: Any) -> int | None:
    text = str(path or "")
    for pattern in (r"ckpt_step(\d+)", r"[_-]S(\d+)(?:\D|$)"):
        match = re.search(pattern, text)
        if match:
            return int(match.group(1))
    return None


def load_fixed_audit_records(paths: list[Path]) -> list[dict[str, Any]]:
    """Load fail-fast fixed-manifest summaries as the effect time series."""
    files: list[Path] = []
    for raw_path in paths:
        path = raw_path.expanduser().resolve()
        if path.is_dir():
            files.extend(path.rglob("fixed_matched_summary.json"))
        elif path.is_file():
            files.append(path)
    by_step: dict[int, dict[str, Any]] = {}
    for path in sorted(set(files)):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(report, dict):
            continue
        metrics = report.get("v5")
        step = _checkpoint_step(report.get("v5_checkpoint"))
        if not isinstance(metrics, dict) or step is None:
            continue
        by_step[step] = {
            "global_step": step,
            "status": str(report.get("status", "UNKNOWN")),
            "sample_n": numeric(report.get("sample_n")),
            "checkpoint": str(report.get("v5_checkpoint", "")),
            "summary_path": str(path),
            "top1": numeric(metrics.get("pass2_top1_hit")),
            "top5": numeric(metrics.get("pass2_top5_hit")),
            "recall20": numeric(metrics.get("pass2_recall20")),
            "top1_dcc": numeric(metrics.get("pass2_top1_dcc")),
            "distance_ce": numeric(metrics.get("static_recycle_pass2_distance_ce")),
            "distance_mae": numeric(metrics.get("static_recycle_pass2_distance_mae")),
            "rescue_rate": numeric(metrics.get("rescue_rate")),
            "harm_rate": numeric(metrics.get("harm_rate")),
        }
    return [by_step[step] for step in sorted(by_step)]


def boundaries(records: list[dict[str, Any]]) -> list[tuple[int, int]]:
    out = []
    last = None
    for row in records:
        epoch, step = row.get("epoch"), row.get("global_step")
        if isinstance(epoch, int) and isinstance(step, int) and epoch != last:
            out.append((step, epoch))
            last = epoch
    return out


def axes(title: str, ylabel: str, records: list[dict[str, Any]], dpi: int):
    fig, ax = plt.subplots(figsize=(11.5, 5.8), dpi=dpi)
    ax.set_title(title)
    ax.set_xlabel("Global step")
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25)
    for step, epoch in boundaries(records):
        ax.axvline(step, linestyle="--", linewidth=0.8, alpha=0.35)
        ax.text(step, 0.98, f"E{epoch}", transform=ax.get_xaxis_transform(),
                rotation=90, va="top", ha="right", fontsize=8, alpha=0.65)
    return fig, ax


def add(ax, x: np.ndarray, y: np.ndarray, label: str, smooth: int, raw: bool = True) -> bool:
    valid = np.isfinite(x) & np.isfinite(y)
    if not valid.any():
        return False
    if raw:
        ax.plot(x[valid], y[valid], linewidth=0.7, alpha=0.22)
    sm = rolling(y, smooth)
    valid_sm = np.isfinite(x) & np.isfinite(sm)
    ax.plot(x[valid_sm], sm[valid_sm], linewidth=1.8, label=label)
    return True


def finish_legend(ax) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if handles and labels:
        ax.legend()


def save(fig, path: Path) -> None:
    fig.tight_layout()
    tmp = path.with_name(path.stem + ".tmp" + path.suffix)
    fig.savefig(tmp)
    plt.close(fig)
    os.replace(tmp, path)


def charts(
    records: list[dict[str, Any]],
    outdir: Path,
    smooth: int,
    dpi: int,
    clip_threshold: float,
) -> list[str]:
    if not records:
        return []
    x = arr(records, "global_step")
    made: list[str] = []

    # Loss/localization trends must come from the dense train_log stream. Raw
    # batches remain visible, but only the long-window statistics are presented
    # as trends. This avoids making a few sparsely logged hard batches look like
    # optimization regression.
    fig, ax = axes(
        "Total training loss (training batches, not validation)",
        "Loss",
        records,
        dpi,
    )
    step_loss = arr(records, "step_loss")
    valid = np.isfinite(x) & np.isfinite(step_loss)
    if valid.any():
        ax.scatter(
            x[valid],
            step_loss[valid],
            s=4,
            alpha=0.055,
            linewidths=0,
            color="tab:blue",
            label="Per-batch loss (background)",
        )
        mean_loss = rolling(step_loss, smooth)
        median_loss = rolling_median(step_loss, smooth)
        valid_mean = np.isfinite(x) & np.isfinite(mean_loss)
        valid_median = np.isfinite(x) & np.isfinite(median_loss)
        ax.plot(
            x[valid_mean],
            mean_loss[valid_mean],
            linewidth=2.2,
            color="tab:orange",
            label=f"Rolling mean ({smooth} train rows)",
        )
        ax.plot(
            x[valid_median],
            median_loss[valid_median],
            linewidth=1.5,
            linestyle="--",
            color="tab:green",
            label=f"Rolling median ({smooth} train rows)",
        )
    finish_legend(ax)
    filename = "01_total_loss.png"
    save(fig, outdir / filename)
    made.append(filename)

    specs = [
        ("02_distance_hierarchy.png", "Balanced distance hierarchy", "Balanced raw loss", [
            ("global_balanced_loss", "Global balanced (derived)", True),
            ("pairformer_loss", "Pairformer balanced raw", True),
            ("sparse_loss", "Sparse balanced raw", True),
        ], None),
        ("03_global_distance_diagnostic.png", "Global distance diagnostic", "CE / loss", [
            ("global_balanced_loss", "Global balanced (derived)", True),
            ("global_ce_unbalanced", "Global unbalanced CE", True),
        ], None),
        ("04_weighted_objectives.png", "Weighted objective contributions", "Contribution to total loss", [
            ("weighted_distance", "Distance hierarchy", True),
            ("weighted_route", "Anchor route", True),
            ("weighted_center", "Center", True),
            ("weighted_rank", "Rank", True),
        ], None),
        ("05_localization_losses.png", "Explicit localization losses", "Raw loss", [
            ("route_loss", "Anchor route", True),
            ("center_loss", "Center", True),
            ("rank_loss", "Rank", True),
        ], None),
        ("06_topk_hits.png", "Training-row pocket localization Top-K", "Rolling hit rate", [
            ("top1", "Top-1", False), ("top3", "Top-3", False),
            ("top5", "Top-5", False), ("top10", "Top-10", False),
        ], (0.0, 1.0)),
        ("07_top1_dcc.png", "Training-row Top-1 pocket-center DCC", "Å", [
            ("top1_dcc", "Top-1 DCC", True),
        ], None),
        ("08_pocket_quality.png", "Training-row pocket quality", "Rolling fraction", [
            ("usable", "Usable fraction", False),
            ("bad", "Bad fraction", False),
        ], (0.0, 1.0)),
        ("09_route_margin.png", "Training-row anchor score margin", "Score margin", [
            ("margin", "Top-1 score margin", True),
        ], None),
        ("10_route_interface_recall.png", "Training-row route and interface recovery", "Rolling metric", [
            ("recall20", "Route recall@20", False),
            ("sparse_recall6", "Sparse near recall 6Å", False),
            ("contact_recall45", "Contact recall 4.5Å", False),
        ], (0.0, 1.0)),
        ("10b_retrieval_support.png", "GT residue-point support surviving into Pairformer", "Rolling recall", [
            ("retrieval_oracle_good", "Oracle good anchor available", False),
            ("broad_pocket_res_recall", "Broad GT pocket-res recall 6Å", False),
            ("broad_respoint_recall45", "Broad GT residue-point recall 4.5Å", False),
            ("pf_respoint_pair_recall6", "PF GT residue-point pair recall 6Å", False),
            ("pf_respoint_pair_recall45", "PF GT residue-point pair recall 4.5Å", False),
        ], (0.0, 1.0)),
        ("10c_retrieval_vs_ranking.png", "Retrieval vs ranking failure diagnostics", "Rolling fraction / score", [
            ("retrieval_rank_fail_top5", "Top-1 miss but good anchor in Top-5", False),
            ("retrieval_rank_fail_top10", "Top-1 miss but good anchor in Top-10", False),
            ("retrieval_top10_miss_oracle", "Oracle exists but good anchor misses Top-10", False),
            ("retrieval_good_mrr", "Good-anchor MRR", False),
        ], (0.0, 1.0)),
        ("12_global_pair_mixer_quality.png", "Global Pair Mixer quality", "Delta CE", [
            ("mixer_delta_ce", "Mixer delta CE", True),
        ], None),
        ("13_global_pair_mixer_scale.png", "Global Pair Mixer residual scale", "Scale", [
            ("mixer_scale", "Residual scale", True),
        ], None),
        ("14_recycle_deltas.png", "Global belief recycle deltas", "Norm", [
            ("recycle_pair_delta", "Pair delta", True),
            ("recycle_logit_delta", "Logit delta", True),
        ], None),
        ("15_recycle_scales.png", "Global belief recycle feedback scales", "Scale", [
            ("recycle_pair_scale", "Pair scale", True),
            ("recycle_distance_scale", "Distance scale", True),
            ("recycle_route_scale", "Route scale", True),
        ], None),
        ("16_cuda_memory.png", "CUDA memory", "MiB", [
            ("mem_alloc", "Peak allocated", True),
            ("mem_reserved", "Peak reserved", True),
        ], None),
    ]

    for filename, title, ylabel, lines, ylim in specs:
        fig, ax = axes(title, ylabel, records, dpi)
        for key, label, raw in lines:
            add(ax, x, arr(records, key), label, smooth, raw)
        if ylim:
            ax.set_ylim(*ylim)
        finish_legend(ax)
        save(fig, outdir / filename)
        made.append(filename)

    update_records = optimizer_update_records(records)
    update_x = arr(update_records, "global_step")
    fig, ax = axes(
        "Optimizer-update gradient norms (not current-microstep attribution)",
        "L2 norm (log scale)",
        update_records,
        dpi,
    )
    add(ax, update_x, arr(update_records, "preclip"), "Pre-clip norm", smooth, True)
    add(ax, update_x, arr(update_records, "postclip"), "Post-clip norm", smooth, False)
    ax.axhline(
        clip_threshold,
        linestyle="--",
        linewidth=1.0,
        label=f"clip threshold = {clip_threshold:g}",
    )
    ax.set_yscale("log")
    finish_legend(ax)
    filename = "11_gradient_norm.png"
    save(fig, outdir / filename)
    made.insert(10, filename)

    fig, ax = axes(
        "Optimizer-update clipping scale",
        "Applied global scale",
        update_records,
        dpi,
    )
    add(
        ax,
        update_x,
        clip_scale_arr(update_records, clip_threshold),
        "min(1, threshold / preclip)",
        smooth,
        True,
    )
    ax.set_ylim(0.0, 1.02)
    finish_legend(ax)
    filename = "11b_gradient_clip_scale.png"
    save(fig, outdir / filename)
    made.insert(11, filename)
    return made


def fixed_audit_charts(
    records: list[dict[str, Any]],
    outdir: Path,
    dpi: int,
) -> list[str]:
    if not records:
        return []
    x = arr(records, "global_step")
    made: list[str] = []

    fig, ax = axes(
        "Fixed-manifest pocket localization (model effect)",
        "Fraction",
        records,
        dpi,
    )
    for key, label in (("top1", "Top-1"), ("top5", "Top-5"), ("recall20", "Recall@20")):
        values = arr(records, key)
        valid = np.isfinite(x) & np.isfinite(values)
        if valid.any():
            ax.plot(x[valid], values[valid], marker="o", linewidth=1.8, label=label)
    ax.set_ylim(0.0, 1.0)
    finish_legend(ax)
    filename = "00_fixed_manifest_pocket.png"
    save(fig, outdir / filename)
    made.append(filename)

    fig, ax = axes(
        "Fixed-manifest geometry and Top-1 DCC (model effect)",
        "Distance CE / MAE",
        records,
        dpi,
    )
    for key, label in (("distance_ce", "Distance CE"), ("distance_mae", "Distance MAE")):
        values = arr(records, key)
        valid = np.isfinite(x) & np.isfinite(values)
        if valid.any():
            ax.plot(x[valid], values[valid], marker="o", linewidth=1.8, label=label)
    dcc_ax = ax.twinx()
    dcc = arr(records, "top1_dcc")
    valid_dcc = np.isfinite(x) & np.isfinite(dcc)
    if valid_dcc.any():
        dcc_ax.plot(
            x[valid_dcc], dcc[valid_dcc], marker="s", linestyle="--",
            linewidth=1.6, color="tab:red", label="Top-1 DCC",
        )
    dcc_ax.set_ylabel("Top-1 DCC (Å; lower is better)")
    handles1, labels1 = ax.get_legend_handles_labels()
    handles2, labels2 = dcc_ax.get_legend_handles_labels()
    if handles1 or handles2:
        ax.legend(handles1 + handles2, labels1 + labels2)
    filename = "00b_fixed_manifest_geometry.png"
    save(fig, outdir / filename)
    made.append(filename)
    return made


def mean(records: list[dict[str, Any]], key: str) -> float | None:
    values = [float(r[key]) for r in records if isinstance(r.get(key), (int, float)) and math.isfinite(float(r[key]))]
    return float(np.mean(values)) if values else None


def fmt(value: Any, digits: int = 4) -> str:
    return "—" if not isinstance(value, (int, float)) or not math.isfinite(float(value)) else f"{float(value):.{digits}f}"


def summary(records: list[dict[str, Any]], window: int, clip_threshold: float) -> dict[str, Any]:
    if not records:
        return {"status": "no_records", "updated_at": time.strftime("%F %T")}
    recent = records[-max(1, window):]
    update_records = optimizer_update_records(records)
    recent_updates = update_records[-max(1, window):]
    keys = [
        "step_loss", "distance_total_loss", "global_balanced_loss",
        "global_ce_unbalanced", "pairformer_loss", "sparse_loss",
        "weighted_distance", "weighted_route", "weighted_center", "weighted_rank",
        "top1", "top5", "top1_dcc", "usable", "bad", "margin", "recall20",
        "sparse_recall6", "retrieval_oracle_good", "retrieval_good_rank",
        "retrieval_good_mrr", "retrieval_rank_fail_top5",
        "retrieval_rank_fail_top10", "retrieval_top10_miss_oracle",
        "broad_pocket_res_recall", "broad_respoint_recall45",
        "pf_respoint_pair_recall45", "pf_respoint_pair_recall6", "mem_alloc",
    ]
    update_keys = ["preclip", "postclip", "clip_fraction", "lr"]
    recent_preclip = arr(recent_updates, "preclip")
    finite_preclip = recent_preclip[np.isfinite(recent_preclip)]
    observed_clip_fraction = (
        float(np.mean(finite_preclip > float(clip_threshold)))
        if finite_preclip.size
        else None
    )
    clip_scale = clip_scale_arr(recent_updates, clip_threshold)
    finite_clip_scale = clip_scale[np.isfinite(clip_scale)]
    return {
        "status": "ok",
        "updated_at": time.strftime("%F %T"),
        "record_count": len(records),
        "optimizer_update_record_count": len(update_records),
        "latest": records[-1],
        "latest_optimizer_update": update_records[-1] if update_records else {},
        "recent_window": len(recent),
        "recent_mean": {k: mean(recent, k) for k in keys},
        "recent_optimizer_update_window": len(recent_updates),
        "recent_optimizer_update_mean": {k: mean(recent_updates, k) for k in update_keys},
        "recent_observed_clip_fraction": observed_clip_fraction,
        "recent_mean_clip_scale": (
            float(np.mean(finite_clip_scale)) if finite_clip_scale.size else None
        ),
        "clip_threshold": float(clip_threshold),
        "scope_note": (
            "Training-row losses/localization describe logged current microsteps. "
            "Gradient metrics use only logged optimizer-update rows and summarize "
            "the full 4-rank x grad-accum update, not the current microstep alone. "
            "These are not fixed-manifest validation metrics."
        ),
    }


def write_summary(outdir: Path, data: dict[str, Any]) -> None:
    atomic_text(outdir / "latest_summary.json", json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    tmp = outdir / "latest_summary.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        for section in (
            "latest",
            "recent_mean",
            "latest_optimizer_update",
            "recent_optimizer_update_mean",
        ):
            block = data.get(section, {})
            if isinstance(block, dict):
                for key, value in block.items():
                    if key != "complex_ids_all":
                        w.writerow([f"{section}.{key}", value])
    os.replace(tmp, outdir / "latest_summary.csv")


def dashboard(source: Path, outdir: Path, data: dict[str, Any], images: list[str]) -> None:
    latest = data.get("latest", {}) if isinstance(data.get("latest"), dict) else {}
    recent = data.get("recent_mean", {}) if isinstance(data.get("recent_mean"), dict) else {}
    update_recent = (
        data.get("recent_optimizer_update_mean", {})
        if isinstance(data.get("recent_optimizer_update_mean"), dict)
        else {}
    )
    fixed = (
        data.get("fixed_manifest_evaluation", {})
        if isinstance(data.get("fixed_manifest_evaluation"), dict)
        else {}
    )
    fixed_latest = fixed.get("latest", {}) if isinstance(fixed.get("latest"), dict) else {}
    items = [
        ("Epoch", latest.get("epoch"), 0), ("Global step", latest.get("global_step"), 0),
        ("Optimizer step", latest.get("optimizer_step"), 0), ("Total loss", recent.get("step_loss"), 4),
        ("Global balanced", recent.get("global_balanced_loss"), 4),
        ("Global CE (unbal.)", recent.get("global_ce_unbalanced"), 4),
        ("PF raw", recent.get("pairformer_loss"), 4),
        ("Sparse raw", recent.get("sparse_loss"), 4), ("Top-1", recent.get("top1"), 3),
        ("Top-5", recent.get("top5"), 3), ("Top-1 DCC", recent.get("top1_dcc"), 3),
        ("Recall@20", recent.get("recall20"), 3),
        ("Broad GT pocket recall", recent.get("broad_pocket_res_recall"), 3),
        ("PF GT respoint-pair recall 6Å", recent.get("pf_respoint_pair_recall6"), 3),
        ("Good-anchor rank", recent.get("retrieval_good_rank"), 2),
        ("Top1 miss→good in Top5", recent.get("retrieval_rank_fail_top5"), 3),
        ("Pre-clip (updates)", update_recent.get("preclip"), 3),
        ("Clip scale", data.get("recent_mean_clip_scale"), 4),
        ("Fixed Top-1", fixed_latest.get("top1"), 3),
        ("Fixed Top-5", fixed_latest.get("top5"), 3),
        ("Fixed DCC", fixed_latest.get("top1_dcc"), 3),
    ]
    cards = "\n".join(
        f'<div class="card"><div class="label">{html.escape(label)}</div><div class="value">{html.escape(fmt(value, digits))}</div></div>'
        for label, value, digits in items
    )
    panels = "\n".join(f'<section class="panel"><img class="chart" src="{html.escape(name)}"></section>' for name in images)
    if fixed_latest:
        effect_note = (
            f'模型效果：fixed-manifest最新step={fixed_latest.get("global_step", "—")} '
            f'status={html.escape(str(fixed_latest.get("status", "UNKNOWN")))} '
            f'sample_n={fixed_latest.get("sample_n", "—")}.'
        )
    else:
        effect_note = (
            '模型效果：未提供fixed-manifest audit，当前页面只能判断训练健康度，'
            '不能判定口袋定位能力是否提高。'
        )
    page = f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta http-equiv="refresh" content="30">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Static Trunk V5 Live</title>
<style>
:root{{color-scheme:light dark;font-family:Arial,"Microsoft YaHei",sans-serif}}body{{margin:0;padding:20px;background:Canvas;color:CanvasText}}
h1{{margin:0 0 6px}}.sub{{opacity:.7;margin-bottom:18px;word-break:break-all}}.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px;margin-bottom:18px}}
.card{{border:1px solid color-mix(in srgb,CanvasText 18%,transparent);border-radius:10px;padding:12px}}.label{{opacity:.65;font-size:13px}}.value{{font-size:24px;font-weight:700;margin-top:5px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,720px),1fr));gap:16px}}.panel{{border:1px solid color-mix(in srgb,CanvasText 16%,transparent);border-radius:12px;overflow:hidden;background:white}}.chart{{display:block;width:100%;height:auto}}.footer{{margin-top:18px;opacity:.65;font-size:13px}}
</style></head><body><h1>Static Trunk V5 实时训练曲线</h1>
<div class="sub">数据源：{html.escape(str(source))}<br>{effect_note}<br>页面每30秒重载；其余定位指标是训练行滚动值。</div><div class="cards">{cards}</div><div class="grid">{panels}</div>
<div class="footer">生成时间：{html.escape(str(data.get("updated_at","—")))} ｜训练记录：{data.get("record_count",0)} ｜可确认 optimizer-update 记录：{data.get("optimizer_update_record_count",0)} ｜ <a href="latest_summary.json">JSON</a> ｜ <a href="latest_summary.csv">CSV</a></div>
<script>setInterval(()=>{{const t=Date.now();document.querySelectorAll("img.chart").forEach(i=>{{i.src=i.src.split("?")[0]+"?t="+t}})}},15000);</script></body></html>'''
    atomic_text(outdir / "dashboard.html", page)


def serve(outdir: Path, host: str, port: int) -> ThreadingHTTPServer:
    handler = partial(SimpleHTTPRequestHandler, directory=str(outdir))
    server = ThreadingHTTPServer((host, port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> int:
    global STOP
    args = args_parser()
    if args.interval <= 0.0:
        raise SystemExit("--interval 必须大于 0")
    if args.smooth <= 0 or args.recent_window <= 0:
        raise SystemExit("--smooth 和 --recent-window 必须大于 0")
    if args.max_points < 0 or args.dpi <= 0:
        raise SystemExit("--max-points 必须非负，--dpi 必须大于 0")
    run_dir = args.run_dir.expanduser().resolve()
    clip_threshold, clip_threshold_source = resolve_clip_threshold(run_dir, args.clip_threshold)
    if not math.isfinite(clip_threshold) or clip_threshold <= 0.0:
        raise SystemExit("--clip-threshold 必须是有限正数")
    if args.source:
        source = args.source.expanduser().resolve()
    else:
        dense_source = run_dir / "metrics.jsonl"
        detail_source = run_dir / "metrics_detail.jsonl"
        source = dense_source if dense_source.is_file() else detail_source
        if source == detail_source:
            print(
                "[WARN] metrics.jsonl不存在，回退到稀疏metrics_detail.jsonl；"
                "损失/定位曲线只可作诊断抽样。",
                file=sys.stderr,
                flush=True,
            )
    outdir = args.output_dir.expanduser().resolve() if args.output_dir else run_dir / "live_curves_v5"
    outdir.mkdir(parents=True, exist_ok=True)
    cache = outdir / "parsed_records.jsonl"
    state = outdir / "reader_state.json"

    def stop_handler(_sig, _frame):
        global STOP
        STOP = True
    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)

    server = None
    print(
        f"grad_clip={clip_threshold:g} source={clip_threshold_source}",
        flush=True,
    )
    if args.serve:
        try:
            server = serve(outdir, args.host, args.port)
        except OSError as exc:
            print(f"HTTP 服务启动失败：{exc}", file=sys.stderr)
            return 2
        print(f"浏览地址：http://127.0.0.1:{args.port}/dashboard.html", flush=True)
        print("远程服务器请在 IDE 中转发该端口。", flush=True)

    try:
        while not STOP:
            start = time.time()
            update_failed = False
            try:
                added, bad_lines = ingest(source, cache, state)
                dashboard_path = outdir / "dashboard.html"
                should_render = bool(
                    added > 0
                    or args.once
                    or args.force_render
                    or not dashboard_path.is_file()
                )
                if should_render:
                    records = load_records(cache)
                    plot_records = records[-args.max_points:] if args.max_points > 0 else records
                    fixed_records = load_fixed_audit_records(args.fixed_audit_summary)
                    images = fixed_audit_charts(fixed_records, outdir, args.dpi)
                    images.extend(charts(
                        plot_records,
                        outdir,
                        max(1, args.smooth),
                        args.dpi,
                        clip_threshold,
                    ))
                    data = summary(records, max(1, args.recent_window), clip_threshold)
                    data["fixed_manifest_evaluation"] = {
                        "status": "available" if fixed_records else "not_provided",
                        "record_count": len(fixed_records),
                        "latest": fixed_records[-1] if fixed_records else {},
                        "scope_note": (
                            "Only fixed-manifest matched audits are interpreted as model effect. "
                            "Training rows describe optimization health and sample difficulty."
                        ),
                    }
                    write_summary(outdir, data)
                    dashboard(source, outdir, data, images)
                    latest = data.get("latest", {}) if isinstance(data.get("latest"), dict) else {}
                    print(
                        f"新增={added} 坏行={bad_lines} 记录={len(records)} "
                        f"optimizer更新记录={data.get('optimizer_update_record_count', 0)} "
                        f"latest_step={latest.get('global_step')} dashboard={dashboard_path}",
                        flush=True,
                    )
                else:
                    print(f"新增=0 坏行={bad_lines}，跳过重复绘图", flush=True)
            except Exception as exc:
                update_failed = True
                print(f"本轮更新失败：{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            if args.once:
                return 2 if update_failed else 0
            delay = max(1.0, args.interval - (time.time() - start))
            end = time.time() + delay
            while not STOP and time.time() < end:
                time.sleep(min(1.0, max(0.0, end - time.time())))
    finally:
        if server:
            server.shutdown()
            server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
