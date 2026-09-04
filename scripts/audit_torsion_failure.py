#!/usr/bin/env python
"""Audit CoFlowDock ligand-torsion targets and sign observability.

The audit deliberately reuses the training dataset, collation, FM target
builder, torsion application, no-leak model kwargs, and shape-safe checkpoint
loader.  It has two modes:

``target_audit``
    Rebuild the exact FM/RDKit target path.  Schema correctness is judged from
    a *single-torsion replay* because a dihedral measured after all torsions are
    applied can contain upstream/downstream torsion coupling.  The full-state
    residual is still reported as a coupling diagnostic.

``sign_probe``
    Starting from the selected endpoint, perturb one torsion by +/- delta and
    compare the checkpoint's prediction with the recovery velocity measured
    from the resulting dihedral.  Correct direction is derived from measured
    geometry, not from an assumed relationship between the requested rotation
    sign and the graph quad orientation.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from multiflowdock.data import MultiCacheGraphDataset, collate_packed
from multiflowdock.fm import SE3TorsionFMConfig, SE3TorsionFlowMatching
from multiflowdock.geometry.torsion_torch import apply_torsions_inplace
from multiflowdock.geometry.torsion_geometry import (
    LEGACY_CRYSTAL_CONVENTION,
    RDKIT_SIGNED_DIHEDRAL_CONVENTION,
    RDKIT_TORSION_SIDECAR_V02,
    convert_theta_convention,
)
from multiflowdock.models.se3torsion_field import SE3TorsionField, SE3TorsionFieldConfig
from multiflowdock.train.trainer_se3torsion_fm import (
    REQUIRED_SIDECAR_NAMES,
    TrainConfig,
    _build_rdkit_torsion_fullpose_delta_v2,
    _model_kwargs_from_batch,
    _safe_dihedral_from_coords,
    _select_lig_pos_gt,
    _shape_safe_load_model_state_dict,
    _torsion_key_from_rows,
)


SOURCE_NAMES = {0: "invalid", 1: "synthetic", 2: "rdkit", 3: "synthetic_rdkit_bias"}


def _jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value):
        return {f.name: _jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if torch.is_tensor(value):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(_jsonable(row), ensure_ascii=False) + "\n")


def _as_mapping(value: Any) -> Dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if dataclasses.is_dataclass(value):
        return {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
    if hasattr(value, "__dict__"):
        return dict(vars(value))
    return {}


def _load_checkpoint(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"checkpoint not found: {p}")
    raw = torch.load(p, map_location="cpu", weights_only=False)
    if isinstance(raw, dict) and "model" in raw:
        return raw
    if isinstance(raw, dict):
        return {"model": raw}
    raise TypeError(f"unsupported checkpoint payload: {type(raw).__name__}")


TARGET_SEMANTICS_CONFIG_KEYS = (
    "train_mode",
    "p_refine",
    "t_search_lo",
    "t_search_hi",
    "t_refine_lo",
    "t_refine_hi",
    "torsion_deg_clip",
    "recenter_after_torsion",
    "hard_refine_enable",
    "hard_refine_prob",
    "rdkit_conf_sample_mode",
    "rdkit_hard_frac",
    "rdkit_hard_topk",
    "rdkit_bias_deg_cap",
    "rdkit_bias_beta_max",
    "rdkit_torsion_align_by_canonical_key",
    "rdkit_torsion_allow_synthetic_fallback",
)


def _normalized_config_value(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_normalized_config_value(x) for x in value]
    if isinstance(value, list):
        return [_normalized_config_value(x) for x in value]
    if isinstance(value, Mapping):
        return {str(k): _normalized_config_value(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    return value


def _train_config_from_sources(
    checkpoint_path: str | Path,
    run_config_path: str | Path,
    cache_roots: Sequence[str],
    *,
    expect_train_mode: str = "",
) -> Tuple[TrainConfig, Dict[str, Any]]:
    run_path = Path(run_config_path)
    if not run_path.exists():
        raise FileNotFoundError(f"reference run config not found: {run_path}")
    payload = json.loads(run_path.read_text(encoding="utf-8"))
    raw = _as_mapping(payload.get("train_config_full", {}))
    missing = [key for key in TARGET_SEMANTICS_CONFIG_KEYS if key not in raw]
    if missing:
        raise RuntimeError(f"reference run config is missing target-semantics fields: {missing}")

    ckpt = _load_checkpoint(checkpoint_path)
    checkpoint_cfg = _as_mapping(ckpt.get("cfg", {}))
    mismatches: Dict[str, Dict[str, Any]] = {}
    for key in sorted(set(raw).intersection(checkpoint_cfg)):
        left = _normalized_config_value(raw[key])
        right = _normalized_config_value(checkpoint_cfg[key])
        if left != right:
            mismatches[key] = {"run_config": left, "checkpoint": right}
    if mismatches:
        raise RuntimeError(
            "checkpoint/run-config mismatch; the audit would not reproduce the saved run: "
            + json.dumps(mismatches, ensure_ascii=False, default=str)
        )

    expected = str(expect_train_mode or "").strip().lower()
    actual = str(raw.get("train_mode", "")).strip().lower()
    if expected and actual != expected:
        raise RuntimeError(f"unexpected train_mode: expected={expected} actual={actual}")

    allowed = {f.name for f in dataclasses.fields(TrainConfig)}
    kwargs = {k: v for k, v in raw.items() if k in allowed}
    kwargs["cache_root"] = str(cache_roots[0])
    kwargs["cache_roots"] = tuple(str(x) for x in cache_roots)
    cfg = TrainConfig(**kwargs)
    report = {
        "config_source": str(run_path),
        "checkpoint": str(checkpoint_path),
        "checkpoint_config_crosscheck": "PASS",
        "checkpoint_cfg_key_n": len(checkpoint_cfg),
        "run_config_field_n": len(raw),
        "target_semantics": {key: _jsonable(raw[key]) for key in TARGET_SEMANTICS_CONFIG_KEYS},
    }
    return cfg, report


def _print_config_report(cfg: TrainConfig, report: Mapping[str, Any]) -> None:
    fields = (
        "train_mode",
        "p_refine",
        "torsion_deg_clip",
        "recenter_after_torsion",
        "hard_refine_enable",
        "hard_refine_prob",
        "rdkit_conf_sample_mode",
        "rdkit_hard_frac",
        "rdkit_hard_topk",
        "rdkit_torsion_allow_synthetic_fallback",
        "static_trunk_enabled",
    )
    values = " ".join(f"{key}={getattr(cfg, key, '<MISSING>')}" for key in fields)
    print(
        f"[TORSION_AUDIT][CONFIG] {values} config_source={report.get('config_source')} "
        f"checkpoint_config_crosscheck={report.get('checkpoint_config_crosscheck')}",
        flush=True,
    )


def _fm_from_train_config(cfg: TrainConfig) -> SE3TorsionFlowMatching:
    kwargs: Dict[str, Any] = {}
    for field in dataclasses.fields(SE3TorsionFMConfig):
        if hasattr(cfg, field.name):
            kwargs[field.name] = getattr(cfg, field.name)
    return SE3TorsionFlowMatching(SE3TorsionFMConfig(**kwargs))


def _feature_dim(batch: Any, name: str) -> int:
    value = getattr(batch, name, None)
    if not torch.is_tensor(value) or value.ndim != 2:
        return 0
    return int(value.shape[-1])


def _field_config_from_train_config(cfg: TrainConfig, batch_cpu: Any) -> SE3TorsionFieldConfig:
    dims = {
        "atom_feat_dim": _feature_dim(batch_cpu, "lig_atom_feat"),
        "anchor_feat_dim": _feature_dim(batch_cpu, "anchor_feat"),
        "prot_atom_feat_dim": _feature_dim(batch_cpu, "prot_atom_feat"),
    }
    res_dim = _feature_dim(batch_cpu, "prot_res_feat")
    esm = getattr(batch_cpu, "sidecar_esm_res_emb", None)
    if bool(getattr(cfg, "use_esm_sidecar", True)) and torch.is_tensor(esm) and esm.ndim == 2:
        if int(esm.shape[0]) == int(batch_cpu.prot_res_feat.shape[0]):
            res_dim += int(esm.shape[-1])
    dims["res_feat_dim"] = res_dim
    if min(dims["atom_feat_dim"], dims["anchor_feat_dim"], dims["res_feat_dim"]) <= 0:
        raise RuntimeError(f"invalid inferred model feature dimensions: {dims}")

    kwargs: Dict[str, Any] = dict(dims)
    for field in dataclasses.fields(SE3TorsionFieldConfig):
        if field.name in kwargs:
            continue
        prefixed = f"field_{field.name}"
        if hasattr(cfg, prefixed):
            kwargs[field.name] = getattr(cfg, prefixed)
        elif hasattr(cfg, field.name):
            kwargs[field.name] = getattr(cfg, field.name)
    return SE3TorsionFieldConfig(**kwargs)


def _normalize_state_dict(state: Mapping[str, Any]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for key, value in state.items():
        if not torch.is_tensor(value):
            continue
        name = str(key)
        if name.startswith("module."):
            name = name[len("module.") :]
        out[name] = value
    return out


def _build_dataset(cache_roots: Sequence[str]) -> MultiCacheGraphDataset:
    return MultiCacheGraphDataset(
        cache_roots,
        sidecar_names=REQUIRED_SIDECAR_NAMES,
        strict_sidecars=True,
    )


def _torsion_count_bin(count: int, bounds: Sequence[int]) -> str:
    lo = 0
    for bound in bounds:
        if count <= int(bound):
            return f"{lo + 1}-{int(bound)}"
        lo = int(bound)
    return f"{lo + 1}+"


def _time_bin(t: float) -> str:
    if t < 0.25:
        return "0.00-0.25"
    if t < 0.50:
        return "0.25-0.50"
    if t < 0.75:
        return "0.50-0.75"
    return "0.75-1.00"


def _stable_seed(seed: int, *parts: Any) -> int:
    text = "|".join([str(seed), *(str(x) for x in parts)])
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**31 - 1)


def _canonical_audit_root_key(cache_root: str | Path) -> str:
    """Keep legacy and migrated cache views on the same deterministic sample plan."""
    name = Path(cache_root).name
    for suffix in ("_torsion_v02",):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return name


def _balanced_items(
    dataset: MultiCacheGraphDataset,
    *,
    max_per_bin: int,
    bounds: Sequence[int],
    seed: int,
) -> Iterator[Tuple[str, Any, str]]:
    for root_idx, root_ds in enumerate(dataset.datasets):
        order = list(range(len(root_ds)))
        root_key = _canonical_audit_root_key(root_ds.cache_root)
        random.Random(_stable_seed(seed, root_idx, root_key)).shuffle(order)
        counts: Dict[str, int] = defaultdict(int)
        wanted = len(bounds) + 1
        for local_idx in order:
            item = root_ds[local_idx]
            count = int(item.graph.get("T", 0) or 0)
            if count <= 0:
                continue
            count_bin = _torsion_count_bin(count, bounds)
            if counts[count_bin] >= max_per_bin:
                continue
            counts[count_bin] += 1
            yield str(root_ds.cache_root), item, count_bin
            if len(counts) >= wanted and all(v >= max_per_bin for v in counts.values()):
                break


def _wrap_scalar(value: float) -> float:
    return math.atan2(math.sin(value), math.cos(value))


def _scatter_mean_positions(pos: torch.Tensor, batch_index: torch.Tensor, batch_size: int) -> torch.Tensor:
    out = torch.zeros((batch_size, 3), device=pos.device, dtype=pos.dtype)
    count = torch.zeros((batch_size, 1), device=pos.device, dtype=pos.dtype)
    out.index_add_(0, batch_index, pos)
    count.index_add_(0, batch_index, torch.ones((int(pos.shape[0]), 1), device=pos.device, dtype=pos.dtype))
    return out / count.clamp_min(1.0)


def _recenter_after_torsion_like_fm(state: torch.Tensor, endpoint: torch.Tensor, atom_batch: torch.Tensor) -> torch.Tensor:
    batch_size = int(atom_batch.max().item()) + 1 if int(atom_batch.numel()) > 0 else 0
    if batch_size <= 0:
        return state
    center_endpoint = _scatter_mean_positions(endpoint, atom_batch, batch_size)
    center_state = _scatter_mean_positions(state, atom_batch, batch_size)
    return state + (center_endpoint - center_state)[atom_batch]


def _sign_agree(a: float, b: float, eps: float = 1e-5) -> int | None:
    if not (math.isfinite(a) and math.isfinite(b)) or abs(a) <= eps or abs(b) <= eps:
        return None
    return int((a > 0.0) == (b > 0.0))


def _delta_distribution(group: Sequence[Mapping[str, Any]], prefix: str) -> Dict[str, Any]:
    values = [float(r[prefix]) for r in group if r.get(prefix) is not None and math.isfinite(float(r[prefix]))]
    if not values:
        return {}
    absolute = sorted(abs(x) for x in values)
    n = len(absolute)
    median = absolute[n // 2] if n % 2 else 0.5 * (absolute[n // 2 - 1] + absolute[n // 2])
    return {
        f"{prefix}_n": n,
        f"{prefix}_abs_mean": sum(absolute) / n,
        f"{prefix}_abs_median": median,
        f"{prefix}_abs_ge60_frac": sum(x >= math.radians(60.0) - 1e-7 for x in absolute) / n,
        f"{prefix}_abs_ge90_frac": sum(x >= math.radians(90.0) - 1e-7 for x in absolute) / n,
        f"{prefix}_abs_ge110_frac": sum(x >= math.radians(110.0) - 1e-7 for x in absolute) / n,
    }


def _make_fm_batch(batch: Any, cfg: TrainConfig, fm: SE3TorsionFlowMatching, seed: int) -> Tuple[Any, torch.Tensor, Dict[str, Any]]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    gt, _, _ = _select_lig_pos_gt(batch, cfg)
    bsz = int(batch.n_atom.numel())
    common = dict(
        lig_pos_gt=gt,
        atom_batch=batch.atom_batch,
        B=bsz,
        rotatable_bonds=batch.rotatable_bonds,
        torsion_batch=batch.torsion_batch,
        torsion_group_tid=batch.torsion_group_tid,
        torsion_group_index=batch.torsion_group_index,
        anchor_pos=batch.anchor_pos,
        anchor_batch=batch.anchor_batch,
        prot_pos_for_bbox=batch.prot_res_pos,
        prot_batch_for_bbox=batch.res_batch,
        chi_init_deg=getattr(batch, "chi_init_deg", None),
        chi_valid=getattr(batch, "chi_valid", None),
        chi_active_mask=getattr(batch, "chi_active_mask", None),
        chi_core_mask=getattr(batch, "chi_core_mask", None),
        chi_outer_mask=getattr(batch, "chi_outer_mask", None),
        chi_batch=getattr(batch, "chi_batch", None),
        flex_atom_pos_gt=getattr(batch, "flex_atom_pos_gt", None),
        chi_axis_bond_index=getattr(batch, "chi_axis_bond_index", None),
        chi_atom_index=getattr(batch, "chi_atom_index", None),
        chi_atom_ptr=getattr(batch, "chi_atom_ptr", None),
    )
    first = fm.make_batch(**common)
    stats: Dict[str, Any] = {"fullpose_repair": False}
    mode = str(getattr(cfg, "train_mode", "a_proj")).strip().lower()
    if mode in {"c_rdkit_torsion_fullpose_repair", "c_rdkit_torsion_repair", "c"}:
        override, mask, stats = _build_rdkit_torsion_fullpose_delta_v2(batch, cfg, t=first.t)
        second_common = dict(common)
        second_common.update(
            t_override=first.t,
            refine_mask_override=first.refine_mask,
            torsion_delta_override=override,
            torsion_delta_override_mask=mask,
            torsion_fallback_to_synthetic=bool(getattr(cfg, "rdkit_torsion_allow_synthetic_fallback", True)),
        )
        first = fm.make_batch(**second_common)
    return first, gt, stats


def _summarize_target(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    def one(group: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        valid = [r for r in group if int(r.get("valid_replay", 0)) == 1]
        geometry_valid = [r for r in valid if int(r.get("geometry_response_ok_replay", 0)) == 1]
        sign = [r for r in geometry_valid if r.get("sign_agree_replay") is not None]
        full = [r for r in group if int(r.get("valid_full_state", 0)) == 1]
        crystal = [r for r in group if int(r.get("crystal_theta_evaluable", 0)) == 1]
        migration = [r for r in group if r.get("sidecar_requires_migration") is not None]
        delta_pairs = [
            r for r in group
            if r.get("delta_bad_raw") is not None and r.get("delta_fixed_raw") is not None
            and math.isfinite(float(r["delta_bad_raw"])) and math.isfinite(float(r["delta_fixed_raw"]))
        ]
        delta_sign = [r for r in delta_pairs if _sign_agree(float(r["delta_bad_raw"]), float(r["delta_fixed_raw"])) is not None]
        raw_recon = [r for r in group if r.get("pool_reconstruction_wrapped_abs_error") is not None]
        capped_recon = [r for r in group if r.get("capped_reconstruction_wrapped_abs_error") is not None]
        metrics = {
            "n": len(group),
            "valid_replay_n": len(valid),
            "geometry_response_valid_n": len(geometry_valid),
            "geometry_response_valid_frac": (len(geometry_valid) / len(valid)) if valid else None,
            "sign_evaluable_n": len(sign),
            "sign_evaluable_frac": (len(sign) / len(geometry_valid)) if geometry_valid else None,
            "near_zero_target_n": sum(int(r.get("near_zero_target", 0)) for r in valid),
            "near_zero_geometry_n": sum(int(r.get("near_zero_geometry", 0)) for r in valid),
            "invalid_quad_n": sum(int(r.get("invalid_quad", 0)) for r in group),
            "nonfinite_n": sum(int(r.get("nonfinite", 0)) for r in group),
            "target_sign_agreement_replay": (sum(int(r["sign_agree_replay"]) for r in sign) / len(sign)) if sign else None,
            "target_velocity_mae_replay": (sum(float(r["velocity_abs_error_replay"]) for r in geometry_valid) / len(geometry_valid)) if geometry_valid else None,
            "target_velocity_wrapped_mae_replay": (sum(float(r["velocity_wrapped_abs_error_replay"]) for r in geometry_valid) / len(geometry_valid)) if geometry_valid else None,
            "crystal_theta_evaluable_n": len(crystal),
            "crystal_theta_match_rate": (sum(int(r.get("crystal_theta_match", 0)) for r in crystal) / len(crystal)) if crystal else None,
            "crystal_theta_wrapped_mae": (sum(float(r["crystal_theta_wrapped_abs_error"]) for r in crystal) / len(crystal)) if crystal else None,
            "crystal_theta_raw_match_rate": (sum(int(r.get("crystal_theta_raw_match", 0)) for r in crystal) / len(crystal)) if crystal else None,
            "crystal_theta_raw_wrapped_mae": (sum(float(r["crystal_theta_raw_wrapped_abs_error"]) for r in crystal) / len(crystal)) if crystal else None,
            "sidecar_requires_migration_frac": (
                sum(int(r.get("sidecar_requires_migration", 0)) for r in migration) / len(migration)
            ) if migration else None,
            "bad_fixed_sign_evaluable_n": len(delta_sign),
            "bad_fixed_sign_agreement": (
                sum(int(_sign_agree(float(r["delta_bad_raw"]), float(r["delta_fixed_raw"]))) for r in delta_sign) / len(delta_sign)
            ) if delta_sign else None,
            "bad_fixed_wrapped_mae": (
                sum(abs(_wrap_scalar(float(r["delta_bad_raw"]) - float(r["delta_fixed_raw"]))) for r in delta_pairs) / len(delta_pairs)
            ) if delta_pairs else None,
            "bad_target_cap_frac": (sum(int(r.get("delta_bad_was_capped", 0)) for r in delta_pairs) / len(delta_pairs)) if delta_pairs else None,
            "fixed_target_cap_frac": (sum(int(r.get("delta_fixed_was_capped", 0)) for r in delta_pairs) / len(delta_pairs)) if delta_pairs else None,
            "pool_reconstruction_evaluable_n": len(raw_recon),
            "pool_reconstruction_match_rate": (
                sum(int(r.get("pool_reconstruction_match", 0)) for r in raw_recon) / len(raw_recon)
            ) if raw_recon else None,
            "pool_reconstruction_wrapped_mae": (
                sum(float(r["pool_reconstruction_wrapped_abs_error"]) for r in raw_recon) / len(raw_recon)
            ) if raw_recon else None,
            "capped_reconstruction_match_rate": (
                sum(int(r.get("capped_reconstruction_match", 0)) for r in capped_recon) / len(capped_recon)
            ) if capped_recon else None,
            "capped_reconstruction_wrapped_mae": (
                sum(float(r["capped_reconstruction_wrapped_abs_error"]) for r in capped_recon) / len(capped_recon)
            ) if capped_recon else None,
            "current_to_holo_residual_mae_full_state": (sum(abs(float(r["residual_full_state"])) for r in full) / len(full)) if full else None,
            "target_sign_agreement_full_state_diagnostic": (
                sum(int(r["sign_agree_full_state"]) for r in full if r.get("sign_agree_full_state") is not None)
                / max(1, sum(1 for r in full if r.get("sign_agree_full_state") is not None))
            ) if full else None,
        }
        for prefix in ("delta_bad_raw", "delta_bad_capped", "delta_fixed_raw", "delta_fixed_capped"):
            metrics.update(_delta_distribution(group, prefix))
        return metrics

    output: Dict[str, Any] = {"overall": one(rows), "groups": {}}
    group_specs = [
        ("cache_root",),
        ("target_source",),
        ("torsion_count_bin",),
        ("t_bin",),
        ("angle_clipped",),
        ("cache_root", "target_source", "torsion_count_bin"),
    ]
    for fields in group_specs:
        grouped: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
        for row in rows:
            key = " | ".join(f"{f}={row.get(f)}" for f in fields)
            grouped[key].append(row)
        output["groups"]["+".join(fields)] = {k: one(v) for k, v in sorted(grouped.items())}
    return output


def _flatten_summary(summary: Mapping[str, Any]) -> List[Dict[str, Any]]:
    rows = [{"group_by": "overall", "group": "overall", **dict(summary.get("overall", {}))}]
    for group_by, groups in dict(summary.get("groups", {})).items():
        for group, metrics in dict(groups).items():
            rows.append({"group_by": group_by, "group": group, **dict(metrics)})
    return rows


def _write_tsv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in fields:
                fields.append(str(key))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _crystal_theta_contract(batch: Any) -> Dict[int, Dict[str, Any]]:
    """Independently compare graph-quad crystal angles with sidecar crystal theta."""
    results: Dict[int, Dict[str, Any]] = {}
    side_rot_list = getattr(batch, "sidecar_rdkit_schema_rotatable_bonds", None)
    side_quad_list = getattr(batch, "sidecar_rdkit_schema_torsion_dihedral_quads", None)
    theta_list = getattr(batch, "sidecar_rdkit_theta_crystal", None)
    valid_list = getattr(batch, "sidecar_rdkit_theta_crystal_valid", None)
    if not all(isinstance(x, list) and len(x) == 1 for x in (side_rot_list, side_quad_list, theta_list, valid_list)):
        return results
    side_rot = side_rot_list[0]
    side_quad = side_quad_list[0]
    theta = theta_list[0]
    theta_valid = valid_list[0]
    if not all(torch.is_tensor(x) for x in (side_rot, side_quad, theta, theta_valid)):
        return results
    side_rot = side_rot.view(-1, 2)
    side_quad = side_quad.view(-1, 4)
    theta = theta.view(-1)
    theta_valid = theta_valid.view(-1).bool()
    versions = getattr(batch, "sidecar_rdkit_version", [])
    crystal_conventions = getattr(batch, "sidecar_rdkit_crystal_theta_convention", [])
    version = str(versions[0]) if isinstance(versions, list) and versions else "legacy_unversioned"
    crystal_convention = (
        str(crystal_conventions[0]) if isinstance(crystal_conventions, list) and crystal_conventions else "legacy_unknown"
    )
    is_v02 = version == RDKIT_TORSION_SIDECAR_V02 and crystal_convention == RDKIT_SIGNED_DIHEDRAL_CONVENTION
    side_by_key: Dict[Any, int] = {}
    for sid in range(min(int(side_rot.shape[0]), int(side_quad.shape[0]))):
        key = _torsion_key_from_rows(side_rot[sid], side_quad[sid])
        if key is not None and key not in side_by_key:
            side_by_key[key] = sid

    graph_rot = batch.rotatable_bonds.view(-1, 2)
    graph_quad = batch.torsion_dihedral_quads.view(-1, 4)
    crystal_pos = batch.lig_atom_pos_crystal
    for tid in range(min(int(graph_rot.shape[0]), int(graph_quad.shape[0]))):
        key = _torsion_key_from_rows(graph_rot[tid], graph_quad[tid])
        sid = side_by_key.get(key) if key is not None else None
        phi = _safe_dihedral_from_coords(crystal_pos, [int(x) for x in graph_quad[tid].detach().cpu().tolist()])
        evaluable = int(
            sid is not None
            and sid < int(theta.numel())
            and sid < int(theta_valid.numel())
            and bool(theta_valid[sid].item())
            and phi is not None
            and math.isfinite(float(theta[sid].detach().cpu().item()))
        )
        result: Dict[str, Any] = {
            "crystal_theta_evaluable": evaluable,
            "crystal_theta_sidecar_index": int(sid) if sid is not None else -1,
            "sidecar_version": version,
            "crystal_theta_convention": crystal_convention,
            "sidecar_requires_migration": int(not is_v02),
        }
        if evaluable:
            side_value = float(theta[sid].detach().cpu().item())
            graph_value = side_value if is_v02 else float(
                convert_theta_convention(
                    side_value,
                    source=LEGACY_CRYSTAL_CONVENTION,
                    target=RDKIT_SIGNED_DIHEDRAL_CONVENTION,
                )
            )
            raw_error = abs(_wrap_scalar(float(phi) - side_value))
            error = abs(_wrap_scalar(float(phi) - graph_value))
            result.update(
                crystal_theta_graph=float(phi),
                crystal_theta_sidecar=side_value,
                crystal_theta_sidecar_in_graph_convention=graph_value,
                crystal_theta_raw_wrapped_abs_error=raw_error,
                crystal_theta_raw_match=int(raw_error <= 1e-3),
                crystal_theta_wrapped_abs_error=error,
                crystal_theta_match=int(error <= 1e-3),
            )
        results[tid] = result
    return results


def run_target_audit(args: argparse.Namespace) -> None:
    if not args.reference_checkpoint:
        raise ValueError("target_audit requires --reference_checkpoint so FM/config semantics match the audited run")
    if not args.reference_run_config:
        raise ValueError("target_audit requires --reference_run_config with train_config_full")
    device = torch.device(args.device)
    cfg, config_report = _train_config_from_sources(
        args.reference_checkpoint,
        args.reference_run_config,
        args.cache_roots,
        expect_train_mode=args.expect_train_mode,
    )
    cfg.torsion_audit_allow_legacy_sidecar = True
    cfg.torsion_audit_capture_rdkit_details = True
    _print_config_report(cfg, config_report)
    fm = _fm_from_train_config(cfg)
    dataset = _build_dataset(args.cache_roots)
    outdir = Path(args.outdir)
    rows: List[Dict[str, Any]] = []
    sample_rows: List[Dict[str, Any]] = []
    processed = 0
    clip_rad = math.radians(float(getattr(cfg, "torsion_deg_clip", 0.0) or 0.0))

    for root, item, count_bin in _balanced_items(
        dataset,
        max_per_bin=args.max_complexes_per_bin,
        bounds=args.torsion_count_bins,
        seed=args.seed,
    ):
        batch = collate_packed([item]).to(device)
        sample_seed = _stable_seed(args.seed, _canonical_audit_root_key(root), item.complex_id)
        fm_batch, gt, rdkit_stats = _make_fm_batch(batch, cfg, fm, sample_seed)
        theta = fm_batch.theta_dot.detach().to(torch.float32)
        valid_mask = fm_batch.theta_dot_valid_mask.detach().bool()
        source = fm_batch.theta_dot_source.detach().long()
        crystal_contract = _crystal_theta_contract(batch)
        audit_details = {
            int(x["global_torsion_index"]): dict(x)
            for x in rdkit_stats.get("torsion_audit_details", [])
            if isinstance(x, Mapping) and x.get("global_torsion_index") is not None
        }
        t_value = float(fm_batch.t[0].detach().cpu().item())
        scale = max(1e-6, 1.0 - t_value)
        quads = batch.torsion_dihedral_quads.detach().long()
        full_pos = fm_batch.lig_pos_t.detach()
        torsion_n = int(theta.numel())
        sample_rows.append({
            "cache_root": root,
            "complex_id": item.complex_id,
            "torsion_n": torsion_n,
            "torsion_count_bin": count_bin,
            "t": t_value,
            "rdkit_graph_torsion_n": int(rdkit_stats.get("graph_torsion_n", torsion_n) or 0),
            "rdkit_sidecar_torsion_n": int(rdkit_stats.get("sidecar_torsion_n", 0) or 0),
            "rdkit_valid_torsion_n": int(rdkit_stats.get("rdkit_fullpose_valid_torsion_n", 0) or 0),
            "rdkit_nonzero_torsion_n": int(rdkit_stats.get("rdkit_delta_nonzero_n", 0) or 0),
            "rdkit_fallback_synthetic_n": int(rdkit_stats.get("rdkit_fullpose_fallback_synthetic_n", 0) or 0),
            "rdkit_safe_zero_fallback": int(rdkit_stats.get("rdkit_fullpose_safe_zero_fallback", 0) or 0),
            "rdkit_valid_mask_source": str(rdkit_stats.get("rdkit_valid_mask_source", "")),
        })

        for tid in range(torsion_n):
            quad = [int(x) for x in quads[tid].detach().cpu().tolist()] if tid < int(quads.shape[0]) else [-1] * 4
            phi_gt = _safe_dihedral_from_coords(gt, quad)
            phi_full = _safe_dihedral_from_coords(full_pos, quad)
            target = float(theta[tid].detach().cpu().item())
            applied_angle = -target * scale
            replay = gt.clone()
            angle_vec = torch.zeros_like(theta)
            angle_vec[tid] = float(applied_angle)
            apply_torsions_inplace(
                replay,
                batch.rotatable_bonds,
                batch.torsion_group_tid,
                batch.torsion_group_index,
                angle_vec,
            )
            if bool(getattr(cfg, "recenter_after_torsion", False)):
                replay = _recenter_after_torsion_like_fm(replay, gt, batch.atom_batch)
            phi_replay = _safe_dihedral_from_coords(replay, quad)
            invalid_quad = int(phi_gt is None or phi_replay is None)
            valid_replay = int((not invalid_quad) and bool(valid_mask[tid].item()) and math.isfinite(target))
            record: Dict[str, Any] = {
                "cache_root": root,
                "complex_id": item.complex_id,
                "torsion_index": tid,
                "torsion_n": torsion_n,
                "torsion_count_bin": count_bin,
                "t": t_value,
                "t_bin": _time_bin(t_value),
                "target_source": SOURCE_NAMES.get(int(source[tid].item()), str(int(source[tid].item()))),
                "target_valid": int(valid_mask[tid].item()),
                "target_velocity": target,
                "applied_angle": applied_angle,
                "angle_clipped": int(clip_rad > 0.0 and abs(applied_angle) >= clip_rad - 1e-5),
                "invalid_quad": invalid_quad,
                "nonfinite": int(not math.isfinite(target)),
                "valid_replay": valid_replay,
                "valid_full_state": 0,
                "rdkit_alignment_ok": int(rdkit_stats.get("complex_align_ok", rdkit_stats.get("canonical_alignment_implemented", 0)) or 0),
                "rdkit_graph_torsion_n": int(rdkit_stats.get("graph_torsion_n", torsion_n) or 0),
                "rdkit_sidecar_torsion_n": int(rdkit_stats.get("sidecar_torsion_n", 0) or 0),
                "rdkit_valid_torsion_n": int(rdkit_stats.get("rdkit_fullpose_valid_torsion_n", 0) or 0),
                "rdkit_nonzero_torsion_n": int(rdkit_stats.get("rdkit_delta_nonzero_n", 0) or 0),
                "rdkit_fallback_synthetic_n": int(rdkit_stats.get("rdkit_fullpose_fallback_synthetic_n", 0) or 0),
                "rdkit_safe_zero_fallback": int(rdkit_stats.get("rdkit_fullpose_safe_zero_fallback", 0) or 0),
                "rdkit_valid_mask_source": str(rdkit_stats.get("rdkit_valid_mask_source", "")),
            }
            record.update(crystal_contract.get(tid, {"crystal_theta_evaluable": 0, "crystal_theta_sidecar_index": -1}))
            detail = audit_details.get(tid)
            if detail is not None:
                record.update(detail)
                bad_raw = float(detail["delta_bad_raw"])
                fixed_raw = float(detail["delta_fixed_raw"])
                bad_capped = float(detail["delta_bad_capped"])
                fixed_capped = float(detail["delta_fixed_capped"])
                record["delta_bad_was_capped"] = int(abs(_wrap_scalar(bad_raw - bad_capped)) > 1e-6)
                record["delta_fixed_was_capped"] = int(abs(_wrap_scalar(fixed_raw - fixed_capped)) > 1e-6)
                if phi_gt is not None and int(detail.get("pair_valid", 0)) == 1:
                    pool_graph = float(detail["theta_pool_graph"])
                    crystal_for_reconstruction = batch.lig_atom_pos_crystal.clone()
                    raw_angles = torch.zeros_like(theta)
                    raw_angles[tid] = fixed_raw
                    apply_torsions_inplace(
                        crystal_for_reconstruction,
                        batch.rotatable_bonds,
                        batch.torsion_group_tid,
                        batch.torsion_group_index,
                        raw_angles,
                    )
                    phi_after_raw = _safe_dihedral_from_coords(crystal_for_reconstruction, quad)
                    capped_state = batch.lig_atom_pos_crystal.clone()
                    capped_angles = torch.zeros_like(theta)
                    capped_angles[tid] = fixed_capped
                    apply_torsions_inplace(
                        capped_state,
                        batch.rotatable_bonds,
                        batch.torsion_group_tid,
                        batch.torsion_group_index,
                        capped_angles,
                    )
                    phi_after_capped = _safe_dihedral_from_coords(capped_state, quad)
                    if phi_after_raw is not None:
                        raw_reconstruction_error = abs(_wrap_scalar(float(phi_after_raw) - pool_graph))
                        record.update(
                            phi_after_fixed_raw=float(phi_after_raw),
                            pool_reconstruction_wrapped_abs_error=raw_reconstruction_error,
                            pool_reconstruction_match=int(raw_reconstruction_error <= 1e-3),
                        )
                    if phi_after_capped is not None:
                        expected_capped = _wrap_scalar(float(phi_gt) + fixed_capped)
                        capped_reconstruction_error = abs(_wrap_scalar(float(phi_after_capped) - expected_capped))
                        record.update(
                            phi_after_fixed_capped=float(phi_after_capped),
                            phi_expected_fixed_capped=float(expected_capped),
                            capped_reconstruction_wrapped_abs_error=capped_reconstruction_error,
                            capped_reconstruction_match=int(capped_reconstruction_error <= 1e-3),
                        )
            if valid_replay:
                residual = _wrap_scalar(float(phi_gt) - float(phi_replay))
                velocity = residual / scale
                error = target - velocity
                wrapped_error = _wrap_scalar(error * scale) / scale
                response_error = abs(abs(residual) - abs(applied_angle))
                response_tolerance = max(math.radians(1.0), 0.05 * abs(applied_angle))
                geometry_response_ok = int(response_error <= response_tolerance)
                record.update(
                    phi_endpoint=float(phi_gt),
                    phi_replay=float(phi_replay),
                    residual_replay=residual,
                    velocity_geom_replay=velocity,
                    velocity_abs_error_replay=abs(error),
                    velocity_wrapped_abs_error_replay=abs(wrapped_error),
                    sign_agree_replay=_sign_agree(target, velocity),
                    geometry_response_abs_error_replay=response_error,
                    geometry_response_tolerance_replay=response_tolerance,
                    geometry_response_ok_replay=geometry_response_ok,
                    near_zero_target=int(abs(target) <= 1e-5),
                    near_zero_geometry=int(abs(velocity) <= 1e-5),
                )
            if phi_gt is not None and phi_full is not None and math.isfinite(target):
                residual_full = _wrap_scalar(float(phi_gt) - float(phi_full))
                velocity_full = residual_full / scale
                record.update(
                    valid_full_state=1,
                    phi_full_state=float(phi_full),
                    residual_full_state=residual_full,
                    velocity_geom_full_state=velocity_full,
                    sign_agree_full_state=_sign_agree(target, velocity_full),
                )
            rows.append(record)
        processed += 1
        if processed % max(1, args.progress_every) == 0:
            print(f"[TORSION_AUDIT][target] complexes={processed} torsions={len(rows)}", flush=True)

    summary = _summarize_target(rows)
    source_by_root: Dict[str, Dict[str, Any]] = {}
    for root in sorted({str(row["cache_root"]) for row in sample_rows}):
        group = [row for row in sample_rows if str(row["cache_root"]) == root]
        source_by_root[root] = {
            "complex_n": len(group),
            "graph_torsion_n": sum(int(row["rdkit_graph_torsion_n"]) for row in group),
            "sidecar_torsion_n": sum(int(row["rdkit_sidecar_torsion_n"]) for row in group),
            "rdkit_valid_torsion_n": sum(int(row["rdkit_valid_torsion_n"]) for row in group),
            "rdkit_nonzero_torsion_n": sum(int(row["rdkit_nonzero_torsion_n"]) for row in group),
            "synthetic_fallback_n": sum(int(row["rdkit_fallback_synthetic_n"]) for row in group),
            "safe_zero_fallback_complex_n": sum(int(row["rdkit_safe_zero_fallback"]) for row in group),
        }
    summary["target_source_by_root"] = source_by_root
    overall = summary["overall"]
    summary["sidecar_v02_contract_ok"] = bool(
        overall.get("sidecar_requires_migration_frac") is not None
        and float(overall["sidecar_requires_migration_frac"]) == 0.0
    )
    summary["pool_reconstruction_contract_ok"] = bool(
        overall.get("pool_reconstruction_match_rate") is not None
        and float(overall["pool_reconstruction_match_rate"]) >= 0.995
        and overall.get("capped_reconstruction_match_rate") is not None
        and float(overall["capped_reconstruction_match_rate"]) >= 0.995
    )
    summary["target_application_contract_ok"] = bool(
        overall.get("target_sign_agreement_replay") is not None
        and float(overall["target_sign_agreement_replay"]) >= 0.995
        and overall.get("geometry_response_valid_frac") is not None
        and float(overall["geometry_response_valid_frac"]) >= 0.995
        and overall.get("crystal_theta_match_rate") is not None
        and float(overall["crystal_theta_match_rate"]) >= 0.995
        and bool(summary["sidecar_v02_contract_ok"])
        and bool(summary["pool_reconstruction_contract_ok"])
        and int(overall.get("sign_evaluable_n", 0)) > 0
    )
    summary["meta"] = {
        "mode": "target_audit",
        "reference_checkpoint": str(args.reference_checkpoint),
        "reference_run_config": str(args.reference_run_config),
        "config_report": config_report,
        "cache_roots": list(args.cache_roots),
        "train_mode": str(getattr(cfg, "train_mode", "")),
        "replay_metric_is_schema_decision_metric": True,
        "full_state_metric_is_coupling_diagnostic_only": True,
        "created_unix": time.time(),
    }
    _write_jsonl(outdir / "target_audit_records.jsonl", rows)
    _write_jsonl(outdir / "target_audit_samples.jsonl", sample_rows)
    _write_json(outdir / "target_audit_summary.json", summary)
    _write_tsv(outdir / "target_audit_summary.tsv", _flatten_summary(summary))
    print("[TORSION_AUDIT][target][done] " + json.dumps(summary["overall"], ensure_ascii=False), flush=True)


def _load_model_for_probe(
    checkpoint: str,
    cfg: TrainConfig,
    batch_cpu: Any,
    device: torch.device,
    *,
    allow_partial_checkpoint: bool,
) -> Tuple[SE3TorsionField, Dict[str, Any]]:
    model = SE3TorsionField(_field_config_from_train_config(cfg, batch_cpu)).to(device)
    batch = batch_cpu.to(device)
    gt, _, _ = _select_lig_pos_gt(batch, cfg)
    t = torch.full((int(batch.n_atom.numel()),), 0.5, device=device, dtype=torch.float32)
    kwargs = _model_kwargs_from_batch(
        batch,
        lig_atom_pos_t=gt,
        t=t,
        use_esm_sidecar=bool(getattr(cfg, "use_esm_sidecar", True)),
        fm_batch=None,
        cfg=cfg,
    )
    model.eval()
    with torch.no_grad():
        model(**kwargs)
    ckpt = _load_checkpoint(checkpoint)
    report = _shape_safe_load_model_state_dict(model, _normalize_state_dict(ckpt["model"]), max_report=20)
    if bool(report.get("partial", False)) and not allow_partial_checkpoint:
        raise RuntimeError(
            "sign_probe requires an exact model load; pass --allow_partial_checkpoint 1 only for a deliberate "
            f"architecture migration audit. checkpoint={checkpoint} report={json.dumps(_jsonable(report), ensure_ascii=False)}"
        )
    model.eval()
    return model, report


def _predict_torsion(model: SE3TorsionField, batch: Any, cfg: TrainConfig, pos: torch.Tensor, t_value: float, tid: int) -> Dict[str, float]:
    t = torch.full((int(batch.n_atom.numel()),), float(t_value), device=pos.device, dtype=torch.float32)
    kwargs = _model_kwargs_from_batch(
        batch,
        lig_atom_pos_t=pos,
        t=t,
        use_esm_sidecar=bool(getattr(cfg, "use_esm_sidecar", True)),
        fm_batch=None,
        cfg=cfg,
    )
    with torch.no_grad():
        result = model(**kwargs, return_aux=True)
    if isinstance(result, (tuple, list)) and len(result) == 2:
        output, aux = result
    else:
        output, aux = result, {}
    def value(name: str) -> float:
        tensor = aux.get(name) if isinstance(aux, dict) else None
        if torch.is_tensor(tensor) and int(tensor.numel()) > int(tid):
            return float(tensor.view(-1)[tid].detach().to(torch.float32).cpu().item())
        return float("nan")
    return {
        "theta_dot": float(output.theta_dot[tid].detach().to(torch.float32).cpu().item()),
        "endpoint_phase": value("torsion_endpoint_phase"),
        "endpoint_velocity": value("torsion_endpoint_velocity"),
        "direct_residual": value("torsion_direct_residual"),
        "current_phase": value("torsion_phi_current"),
    }


def _summarize_probe(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    def one(group: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
        valid = [r for r in group if int(r.get("valid", 0)) == 1]
        geometry_valid = [r for r in valid if int(r.get("geometry_response_ok", 0)) == 1]
        return {
            "n": len(group),
            "valid_n": len(valid),
            "geometry_response_valid_n": len(geometry_valid),
            "geometry_invalid_n": len(valid) - len(geometry_valid),
            "geometry_response_valid_frac": (len(geometry_valid) / len(valid)) if valid else None,
            "sign_evaluable_n": len(geometry_valid),
            "sign_evaluable_frac": (len(geometry_valid) / len(valid)) if valid else None,
            "geometry_orientation_ok_rate": (sum(int(r["geometry_orientation_ok"]) for r in geometry_valid) / len(geometry_valid)) if geometry_valid else None,
            "sign_flip_rate": (sum(int(r["prediction_sign_flip"]) for r in geometry_valid) / len(geometry_valid)) if geometry_valid else None,
            "correct_plus_rate": (sum(int(r["correct_plus"]) for r in geometry_valid) / len(geometry_valid)) if geometry_valid else None,
            "correct_minus_rate": (sum(int(r["correct_minus"]) for r in geometry_valid) / len(geometry_valid)) if geometry_valid else None,
            "both_correct_rate": (sum(int(r["both_correct"]) for r in geometry_valid) / len(geometry_valid)) if geometry_valid else None,
            "antisymmetry_relative_error": (sum(float(r["antisymmetry_relative_error"]) for r in geometry_valid) / len(geometry_valid)) if geometry_valid else None,
            "pred_abs_mean": (
                sum(0.5 * (abs(float(r["pred_plus"])) + abs(float(r["pred_minus"]))) for r in geometry_valid) / len(geometry_valid)
            ) if geometry_valid else None,
            "endpoint_phase_change_plus_minus": (
                sum(abs(_wrap_scalar(float(r["endpoint_phase_plus"]) - float(r["endpoint_phase_minus"]))) for r in geometry_valid) / len(geometry_valid)
            ) if geometry_valid and all(math.isfinite(float(r.get("endpoint_phase_plus", math.nan))) and math.isfinite(float(r.get("endpoint_phase_minus", math.nan))) for r in geometry_valid) else None,
            "phase_velocity_sign_flip_rate": (
                sum(int(_sign_agree(float(r["phase_velocity_plus"]), -float(r["phase_velocity_minus"])) == 1) for r in geometry_valid) / len(geometry_valid)
            ) if geometry_valid and all(math.isfinite(float(r.get("phase_velocity_plus", math.nan))) and math.isfinite(float(r.get("phase_velocity_minus", math.nan))) for r in geometry_valid) else None,
            "direct_residual_abs_mean": (
                sum(0.5 * (abs(float(r["direct_residual_plus"])) + abs(float(r["direct_residual_minus"]))) for r in geometry_valid) / len(geometry_valid)
            ) if geometry_valid and all(math.isfinite(float(r.get("direct_residual_plus", math.nan))) and math.isfinite(float(r.get("direct_residual_minus", math.nan))) for r in geometry_valid) else None,
        }

    output: Dict[str, Any] = {"overall": one(rows), "groups": {}}
    specs = [
        ("checkpoint",),
        ("torsion_count_bin",),
        ("delta_deg",),
        ("cache_root",),
        ("checkpoint", "torsion_count_bin", "delta_deg"),
    ]
    for fields in specs:
        grouped: Dict[str, List[Mapping[str, Any]]] = defaultdict(list)
        for row in rows:
            key = " | ".join(f"{f}={row.get(f)}" for f in fields)
            grouped[key].append(row)
        output["groups"]["+".join(fields)] = {k: one(v) for k, v in sorted(grouped.items())}
    return output


def run_sign_probe(args: argparse.Namespace) -> None:
    if not args.checkpoints:
        raise ValueError("sign_probe requires --checkpoints")
    if not args.reference_run_config:
        raise ValueError("sign_probe requires --reference_run_config with train_config_full")
    device = torch.device(args.device)
    dataset = _build_dataset(args.cache_roots)
    selected = list(
        _balanced_items(
            dataset,
            max_per_bin=args.max_complexes_per_bin,
            bounds=args.torsion_count_bins,
            seed=args.seed,
        )
    )
    if not selected:
        raise RuntimeError("no torsion-bearing complexes selected")
    probe_plan: List[Tuple[str, Any, str, List[int]]] = []
    for root, item, count_bin in selected:
        torsion_n = int(item.graph.get("T", 0) or 0)
        choices = list(range(torsion_n))
        random.Random(_stable_seed(args.seed, _canonical_audit_root_key(root), item.complex_id)).shuffle(choices)
        choices = choices[: max(1, int(args.max_torsions_per_complex))]
        probe_plan.append((root, item, count_bin, choices))
    probe_batch_cpu = collate_packed([selected[0][1]])
    outdir = Path(args.outdir)
    rows: List[Dict[str, Any]] = []
    load_reports: Dict[str, Any] = {}

    for checkpoint in args.checkpoints:
        cfg, config_report = _train_config_from_sources(
            checkpoint,
            args.reference_run_config,
            args.cache_roots,
            expect_train_mode=args.expect_train_mode,
        )
        _print_config_report(cfg, config_report)
        model, report = _load_model_for_probe(
            checkpoint,
            cfg,
            probe_batch_cpu,
            device,
            allow_partial_checkpoint=bool(args.allow_partial_checkpoint),
        )
        checkpoint_name = Path(checkpoint).name
        load_reports[checkpoint_name] = report
        load_reports[checkpoint_name]["config_report"] = config_report
        if int(report.get("skipped_shape_count", 0)) > 0:
            print(f"[TORSION_AUDIT][probe][warn] shape-skipped tensors for {checkpoint_name}: {report.get('skipped_shape_count')}", flush=True)
        processed = 0
        for root, item, count_bin, choices in probe_plan:
            batch_cpu = collate_packed([item])
            batch = batch_cpu.to(device)
            gt, _, _ = _select_lig_pos_gt(batch, cfg)
            torsion_n = int(batch.rotatable_bonds.shape[0])
            for tid in choices:
                quad = [int(x) for x in batch.torsion_dihedral_quads[tid].detach().cpu().tolist()]
                phi0 = _safe_dihedral_from_coords(gt, quad)
                for delta_deg in args.delta_deg:
                    full_delta = math.radians(float(delta_deg))
                    path_scale = max(1e-6, 1.0 - float(args.fixed_t))
                    state_angle = path_scale * full_delta
                    states: Dict[str, torch.Tensor] = {}
                    measured: Dict[str, float | None] = {}
                    expected: Dict[str, float | None] = {}
                    predictions: Dict[str, float] = {}
                    prediction_details: Dict[str, Dict[str, float]] = {}
                    for name, signed_delta in (("plus", state_angle), ("minus", -state_angle)):
                        state = gt.clone()
                        angles = torch.zeros((torsion_n,), device=device, dtype=gt.dtype)
                        angles[tid] = float(signed_delta)
                        apply_torsions_inplace(
                            state,
                            batch.rotatable_bonds,
                            batch.torsion_group_tid,
                            batch.torsion_group_index,
                            angles,
                        )
                        if bool(getattr(cfg, "recenter_after_torsion", False)):
                            state = _recenter_after_torsion_like_fm(state, gt, batch.atom_batch)
                        phi_state = _safe_dihedral_from_coords(state, quad)
                        states[name] = state
                        if phi0 is not None and phi_state is not None:
                            measured[name] = _wrap_scalar(float(phi_state) - float(phi0))
                            expected[name] = _wrap_scalar(float(phi0) - float(phi_state)) / path_scale
                        else:
                            measured[name] = None
                            expected[name] = None
                        prediction_details[name] = _predict_torsion(model, batch, cfg, state, args.fixed_t, tid)
                        predictions[name] = prediction_details[name]["theta_dot"]

                    valid = int(all(v is not None and math.isfinite(float(v)) for v in [*measured.values(), *expected.values(), *predictions.values()]))
                    record: Dict[str, Any] = {
                        "checkpoint": checkpoint_name,
                        "checkpoint_path": str(checkpoint),
                        "cache_root": root,
                        "complex_id": item.complex_id,
                        "torsion_index": tid,
                        "torsion_n": torsion_n,
                        "torsion_count_bin": count_bin,
                        "delta_deg": float(delta_deg),
                        "requested_full_delta_deg": float(delta_deg),
                        "requested_state_angle_deg": math.degrees(state_angle),
                        "fixed_t": float(args.fixed_t),
                        "recenter_after_torsion": int(bool(getattr(cfg, "recenter_after_torsion", False))),
                        "valid": valid,
                        "pred_plus": predictions["plus"],
                        "pred_minus": predictions["minus"],
                        "endpoint_phase_plus": prediction_details["plus"]["endpoint_phase"],
                        "endpoint_phase_minus": prediction_details["minus"]["endpoint_phase"],
                        "phase_velocity_plus": prediction_details["plus"]["endpoint_velocity"],
                        "phase_velocity_minus": prediction_details["minus"]["endpoint_velocity"],
                        "direct_residual_plus": prediction_details["plus"]["direct_residual"],
                        "direct_residual_minus": prediction_details["minus"]["direct_residual"],
                        "current_phase_plus": prediction_details["plus"]["current_phase"],
                        "current_phase_minus": prediction_details["minus"]["current_phase"],
                        "measured_delta_plus": measured["plus"],
                        "measured_delta_minus": measured["minus"],
                        "expected_velocity_plus": expected["plus"],
                        "expected_velocity_minus": expected["minus"],
                    }
                    if valid:
                        geom_antisym = abs(float(measured["plus"]) + float(measured["minus"])) / (
                            abs(float(measured["plus"])) + abs(float(measured["minus"])) + 1e-8
                        )
                        response_tolerance = max(math.radians(1.0), 0.05 * abs(state_angle))
                        plus_mag_error = abs(abs(float(measured["plus"])) - abs(state_angle))
                        minus_mag_error = abs(abs(float(measured["minus"])) - abs(state_angle))
                        geometry_response_ok = int(
                            plus_mag_error <= response_tolerance
                            and minus_mag_error <= response_tolerance
                            and geom_antisym < 0.05
                        )
                        pred_antisym = abs(predictions["plus"] + predictions["minus"]) / (
                            abs(predictions["plus"]) + abs(predictions["minus"]) + 1e-8
                        )
                        correct_plus = int(_sign_agree(predictions["plus"], float(expected["plus"])) == 1)
                        correct_minus = int(_sign_agree(predictions["minus"], float(expected["minus"])) == 1)
                        record.update(
                            measured_state_angle_plus_deg=math.degrees(float(measured["plus"])),
                            measured_state_angle_minus_deg=math.degrees(float(measured["minus"])),
                            implied_velocity_plus_deg=math.degrees(float(expected["plus"])),
                            implied_velocity_minus_deg=math.degrees(float(expected["minus"])),
                            geometry_orientation_ok=int(geom_antisym < 0.05),
                            geometry_response_ok=geometry_response_ok,
                            geometry_response_tolerance_deg=math.degrees(response_tolerance),
                            geometry_plus_magnitude_error_deg=math.degrees(plus_mag_error),
                            geometry_minus_magnitude_error_deg=math.degrees(minus_mag_error),
                            geometry_antisymmetry_relative_error=geom_antisym,
                            prediction_sign_flip=int(_sign_agree(predictions["plus"], -predictions["minus"]) == 1),
                            correct_plus=correct_plus,
                            correct_minus=correct_minus,
                            both_correct=int(correct_plus and correct_minus),
                            antisymmetry_relative_error=pred_antisym,
                        )
                    rows.append(record)
            processed += 1
            if processed % max(1, args.progress_every) == 0:
                print(f"[TORSION_AUDIT][probe] checkpoint={checkpoint_name} complexes={processed} records={len(rows)}", flush=True)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    summary = _summarize_probe(rows)
    summary["meta"] = {
        "mode": "sign_probe",
        "checkpoints": list(args.checkpoints),
        "cache_roots": list(args.cache_roots),
        "load_reports": load_reports,
        "correct_direction_uses_measured_dihedral_response": True,
        "created_unix": time.time(),
    }
    _write_jsonl(outdir / "sign_probe_records.jsonl", rows)
    _write_json(outdir / "sign_probe_summary.json", summary)
    _write_tsv(outdir / "sign_probe_summary.tsv", _flatten_summary(summary))
    print("[TORSION_AUDIT][probe][done] " + json.dumps(summary["overall"], ensure_ascii=False), flush=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=["target_audit", "sign_probe"])
    parser.add_argument("--cache_roots", nargs="+", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--reference_checkpoint", default="", help="Checkpoint cross-checked against the full reference run config.")
    parser.add_argument("--reference_run_config", default="", help="run_config_detailed.json containing train_config_full.")
    parser.add_argument("--expect_train_mode", default="", help="Fail unless the recovered full config uses this train_mode.")
    parser.add_argument("--checkpoints", nargs="*", default=[])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20260710)
    parser.add_argument("--torsion_count_bins", nargs="+", type=int, default=[2, 6])
    parser.add_argument("--max_complexes_per_bin", type=int, default=64)
    parser.add_argument("--progress_every", type=int, default=20)
    parser.add_argument(
        "--delta_deg",
        nargs="+",
        type=float,
        default=[20.0, 40.0, 60.0],
        help="Full FM displacement dtheta0 in degrees; the applied state angle is (1-fixed_t)*dtheta0.",
    )
    parser.add_argument("--fixed_t", type=float, default=0.5)
    parser.add_argument("--max_torsions_per_complex", type=int, default=4)
    parser.add_argument("--allow_partial_checkpoint", type=int, choices=[0, 1], default=0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.cache_roots = [str(Path(x)) for x in args.cache_roots]
    args.torsion_count_bins = sorted({int(x) for x in args.torsion_count_bins if int(x) > 0})
    if not args.torsion_count_bins:
        raise ValueError("--torsion_count_bins must contain at least one positive bound")
    if not 0.0 < float(args.fixed_t) < 1.0:
        raise ValueError("--fixed_t must be in (0, 1)")
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    if args.mode == "target_audit":
        run_target_audit(args)
    else:
        run_sign_probe(args)


if __name__ == "__main__":
    main()
