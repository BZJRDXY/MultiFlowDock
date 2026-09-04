#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

"""
CSV + in-memory generation-upper-bound inference for USFM-Dock with step-level trajectory and field-activity audits (model ranking disabled).

This script is intentionally cache-free with respect to training cache files:
  - does NOT write graph.pt / sidecar.pt / meta.json / qc.json;
  - builds training-aligned graph/sidecar fields in memory;
  - preserves the existing inference/search/refine logic and upper-bound outputs;
  - adds field-suppression guards plus step-level trajectory traces for debugging generation upper bound;
  - optionally writes train-ready artifacts (all-candidate bank, replay bank,
    generated-pose repair index) so an expensive inference run can be reused for
    follow-up generated-pose repair training without a separate index-building step.

Supported inputs in the CSV:
  ligand  : existing .sdf/.mol/.mol2 path OR SMILES string
  protein : existing .pdb path OR amino-acid sequence placeholder

Protein sequence -> structure prediction is intentionally a stub.  Implement
`predict_structure_from_sequence()` later to return a PDB path or PDB block.
The current production path is protein PDB input + ligand SDF/SMILES input.
"""

import argparse
import concurrent.futures as futures
import copy
import csv
import hashlib
import inspect
import json
import math
import os
import shutil
import sys
import tempfile
import subprocess
import signal
import time
import traceback
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign


# -----------------------------------------------------------------------------
# Lazy project imports
# -----------------------------------------------------------------------------
_REPO_IMPORTED = False
CacheGraph = None
_to_tensor = None
_canonicalize_torsion = None
collate_packed = None
SE3TorsionField = None
SE3TorsionFieldConfig = None
build_protein_residue_graph = None
build_ligand_graph = None
AnchorConfig = None
build_anchors_from_pdb = None
build_inter_topology = None
build_anchor_res_mapping = None
axis_angle_to_matrix = None
apply_torsions_inplace = None
build_chi_from_sidecar = None
rebuild_flex_atom_pos_from_chi = None
_call_model = None
_model_kwargs_from_batch = None
_clash_energy_softplus_per_complex = None
_build_current_pose_chi_masks = None

# helper builder modules loaded from scripts/*.py
b_energy = None
b_static = None
b_flex = None
b_rdkit = None
b_esm = None


def _import_module_from_path(name: str, path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[attr-defined]
    return mod


def _lazy_repo_imports(repo_root: str) -> None:
    global _REPO_IMPORTED
    global CacheGraph, _to_tensor, _canonicalize_torsion, collate_packed
    global SE3TorsionField, SE3TorsionFieldConfig
    global build_protein_residue_graph, build_ligand_graph
    global AnchorConfig, build_anchors_from_pdb, build_inter_topology, build_anchor_res_mapping
    global axis_angle_to_matrix, apply_torsions_inplace
    global build_chi_from_sidecar, rebuild_flex_atom_pos_from_chi
    global _call_model, _model_kwargs_from_batch, _clash_energy_softplus_per_complex, _build_current_pose_chi_masks
    global b_energy, b_static, b_flex, b_rdkit, b_esm
    if _REPO_IMPORTED:
        return
    repo = Path(repo_root).resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    from multiflowdock.data.cache_dataset import CacheGraph as _CG, _to_tensor as _TT, _canonicalize_torsion as _CT
    from multiflowdock.data.collate import collate_packed as _CP
    from multiflowdock.models.se3torsion_field import SE3TorsionField as _SF, SE3TorsionFieldConfig as _SFC
    from multiflowdock.graphs.protein_graph import build_protein_residue_graph as _BPRG
    from multiflowdock.graphs.ligand_graph import build_ligand_graph as _BLG
    from multiflowdock.anchors import AnchorConfig as _AC, build_anchors_from_pdb as _BAP
    from multiflowdock.graphs.hetero_graph import build_inter_topology as _BIT, build_anchor_res_mapping as _BARM
    from multiflowdock.geometry.so3_torch import axis_angle_to_matrix as _AATM
    from multiflowdock.geometry.torsion_torch import apply_torsions_inplace as _ATI
    from multiflowdock.geometry.protein_chi_torch import (
        build_chi_from_sidecar as _BCFS,
        rebuild_flex_atom_pos_from_chi as _RFPFC,
    )
    from multiflowdock.train.trainer_se3torsion_fm import (
        _call_model as _CM,
        _model_kwargs_from_batch as _MKFB,
        _clash_energy_softplus_per_complex as _CLASH,
        _build_current_pose_chi_masks as _BCPCM,
    )

    CacheGraph = _CG
    _to_tensor = _TT
    _canonicalize_torsion = _CT
    collate_packed = _CP
    SE3TorsionField = _SF
    SE3TorsionFieldConfig = _SFC
    build_protein_residue_graph = _BPRG
    build_ligand_graph = _BLG
    AnchorConfig = _AC
    build_anchors_from_pdb = _BAP
    build_inter_topology = _BIT
    build_anchor_res_mapping = _BARM
    axis_angle_to_matrix = _AATM
    apply_torsions_inplace = _ATI
    build_chi_from_sidecar = _BCFS
    rebuild_flex_atom_pos_from_chi = _RFPFC
    _call_model = _CM
    _model_kwargs_from_batch = _MKFB
    _clash_energy_softplus_per_complex = _CLASH
    _build_current_pose_chi_masks = _BCPCM

    scripts = repo / "scripts"
    b_energy = _import_module_from_path("mfd_build_energy_sidecar_v2", scripts / "build_energy_sidecar_v2.py")
    b_static = _import_module_from_path("mfd_build_protein_atom_static", scripts / "build_protein_atom_static.py")
    b_flex = _import_module_from_path("mfd_build_protein_flex_topology_sidecar", scripts / "build_protein_flex_topology_sidecar.py")
    b_rdkit = _import_module_from_path("mfd_build_rdkit_torsion_sidecar", scripts / "build_rdkit_torsion_sidecar.py")
    b_esm = _import_module_from_path("mfd_build_protein_esmembedding_sidecar_v2", scripts / "build_protein_esmembedding_sidecar_v2.py")
    _REPO_IMPORTED = True


# -----------------------------------------------------------------------------
# Small utilities
# -----------------------------------------------------------------------------

def _patch_rdkit_logging() -> None:
    try:
        RDLogger.DisableLog("rdApp.*")
    except Exception:
        pass


def _stable_int_hash(s: str) -> int:
    return int(hashlib.md5(s.encode("utf-8")).hexdigest()[:8], 16) % 2147483647


def _set_seed(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _cfg_get(cfg: Any, key: str, default: Any) -> Any:
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _autocast(enabled: bool, amp_dtype: str, device: torch.device):
    if (not enabled) or device.type != "cuda":
        return torch.autocast(device_type="cpu", enabled=False)
    dtype = torch.bfloat16 if str(amp_dtype).lower() in ("bf16", "bfloat16") else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _safe_float(x: Any, default: float = float("nan")) -> float:
    try:
        y = float(x)
        return y if math.isfinite(y) else float(default)
    except Exception:
        return float(default)


def _safe_mean(xs: Sequence[float]) -> float:
    ys = []
    for x in xs:
        y = _safe_float(x, float("nan"))
        if math.isfinite(y):
            ys.append(y)
    return float(np.mean(np.asarray(ys, dtype=np.float64))) if ys else float("nan")


def _safe_min(xs: Sequence[float]) -> float:
    ys = []
    for x in xs:
        y = _safe_float(x, float("nan"))
        if math.isfinite(y):
            ys.append(y)
    return float(min(ys)) if ys else float("nan")


def _safe_median(xs: Sequence[float]) -> float:
    ys = []
    for x in xs:
        y = _safe_float(x, float("nan"))
        if math.isfinite(y):
            ys.append(y)
    return float(np.median(np.asarray(ys, dtype=np.float64))) if ys else float("nan")


def _format_duration(seconds: float) -> str:
    try:
        s = int(max(0.0, float(seconds)))
    except Exception:
        return "?"
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h > 0:
        return f"{h:d}h{m:02d}m{sec:02d}s"
    if m > 0:
        return f"{m:d}m{sec:02d}s"
    return f"{sec:d}s"


def _eta_from_progress(start_time: float, done: int, total: int) -> Tuple[str, float]:
    elapsed = max(0.0, time.time() - float(start_time))
    if int(done) <= 0 or int(total) <= 0 or int(done) >= int(total):
        return ("0s" if int(done) >= int(total) and int(total) > 0 else "?", elapsed)
    avg = elapsed / max(1, int(done))
    eta = avg * max(0, int(total) - int(done))
    return _format_duration(eta), elapsed


def _progress_enabled(args: argparse.Namespace) -> bool:
    return bool(getattr(args, "show_progress", True))


def _write_progress_json(output_root: Path, payload: Dict[str, Any], args: Optional[argparse.Namespace] = None) -> None:
    name = str(getattr(args, "progress_json_name", "progress.json") if args is not None else "progress.json")
    try:
        _ensure_dir(output_root)
        tmp = output_root / (name + ".tmp")
        dst = output_root / name
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(dst)
    except Exception:
        pass


def _as_numpy(x: Any, dtype=None) -> np.ndarray:
    if torch.is_tensor(x):
        arr = x.detach().cpu().numpy()
    else:
        arr = np.asarray(x)
    if dtype is not None:
        arr = arr.astype(dtype)
    return arr


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _copy_mol_with_coords(mol: Chem.Mol, coords: np.ndarray) -> Chem.Mol:
    m = Chem.Mol(mol)
    m.RemoveAllConformers()
    conf = Chem.Conformer(int(coords.shape[0]))
    for i in range(int(coords.shape[0])):
        x, y, z = coords[i]
        conf.SetAtomPosition(i, (float(x), float(y), float(z)))
    m.AddConformer(conf, assignId=True)
    return m


def _write_sdf(path: Path, mol_template: Chem.Mol, rows: List[Dict[str, Any]]) -> None:
    _ensure_dir(path.parent)
    writer = Chem.SDWriter(str(path))
    for row in rows:
        mol = _copy_mol_with_coords(mol_template, np.asarray(row["coords"], dtype=np.float32))
        for k, v in row.items():
            if k in {"coords", "flex_atom_pos", "protein_atom_pos", "protein_res_pos", "protein_site_pos"}:
                continue
            mol.SetProp(str(k), str(v))
        writer.write(mol)
    writer.close()


# Large ndarray fields that should never be serialized into human-readable CSVs.
# They are saved in torch banks when train-ready artifact writing is enabled.
_ARRAY_ROW_KEYS = {
    "coords",
    "flex_atom_pos",
    "protein_atom_pos",
    "protein_res_pos",
    "protein_site_pos",
    "refine_start_coords",
    "parent_search_coords",
    "search_final_coords",
}


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    _ensure_dir(path.parent)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys: List[str] = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k in _ARRAY_ROW_KEYS:
                continue
            if k not in seen:
                seen.add(k)
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


def _rmsd_simple(x: np.ndarray, y: np.ndarray) -> float:
    d2 = np.sum((x.astype(np.float64) - y.astype(np.float64)) ** 2, axis=1)
    return float(np.sqrt(np.mean(d2))) if d2.size > 0 else float("nan")


def _sanitize_filename(s: str) -> str:
    return "".join(c if c.isalnum() or c in ("_", "-", ".") else "_" for c in str(s))


def _canonical_stage_name(stage: Any) -> str:
    st = str(stage or "unknown").lower().strip().replace("-", "_")
    if st in ("onestage", "one_stage"):
        return "one_stage"
    return st or "unknown"


def _candidate_trace_fields(complex_id: str, stage: Any, stage_row_index: int) -> Dict[str, Any]:
    st = _canonical_stage_name(stage)
    idx = int(stage_row_index)
    return {
        "stage_row_index": idx,
        "candidate_id": f"{complex_id}|{st}|{idx:04d}",
        "candidate_uid": f"{_sanitize_filename(complex_id)}__{st}__{idx:04d}",
    }


def _jsonable_scalar(x: Any) -> Any:
    if isinstance(x, (str, int, bool)) or x is None:
        return x
    if isinstance(x, float):
        return float(x) if math.isfinite(float(x)) else ""
    if isinstance(x, np.generic):
        return _jsonable_scalar(x.item())
    if torch.is_tensor(x) or isinstance(x, np.ndarray):
        return ""
    try:
        if isinstance(x, (list, tuple)):
            if len(x) <= 8 and all(not isinstance(y, (dict, list, tuple, np.ndarray)) and not torch.is_tensor(y) for y in x):
                return json.dumps([_jsonable_scalar(y) for y in x], ensure_ascii=False)
            return ""
        if isinstance(x, dict):
            return json.dumps({str(k): _jsonable_scalar(v) for k, v in x.items() if k not in _ARRAY_ROW_KEYS}, ensure_ascii=False)
    except Exception:
        return str(x)
    return x


def _row_metadata(row: Dict[str, Any]) -> Dict[str, Any]:
    return {str(k): _jsonable_scalar(v) for k, v in row.items() if k not in _ARRAY_ROW_KEYS}


def _stack_coords_from_rows(rows: Sequence[Dict[str, Any]], key: str = "coords") -> torch.Tensor:
    arrs: List[np.ndarray] = []
    atom_n = 0
    for r in rows:
        if key not in r:
            continue
        a = np.asarray(r[key], dtype=np.float32)
        if a.ndim != 2 or a.shape[1] != 3:
            continue
        if atom_n <= 0:
            atom_n = int(a.shape[0])
        if int(a.shape[0]) != int(atom_n):
            continue
        arrs.append(a)
    if not arrs:
        return torch.zeros((0, 0, 3), dtype=torch.float32)
    return torch.as_tensor(np.stack(arrs, axis=0), dtype=torch.float32)


def _assign_candidate_ids(complex_id: str, rows: List[Dict[str, Any]]) -> None:
    """Attach stable candidate identifiers without altering existing sample_idx semantics."""
    counters: Dict[str, int] = {}
    for r in rows:
        st = _canonical_stage_name(r.get("stage", "unknown"))
        next_idx = int(counters.get(st, 0))
        idx = int(_safe_float(r.get("stage_row_index", next_idx), next_idx))
        counters[st] = max(next_idx + 1, idx + 1)
        r.setdefault("stage_row_index", int(idx))
        r.setdefault("candidate_id", f"{complex_id}|{st}|{idx:04d}")
        r.setdefault("candidate_uid", f"{_sanitize_filename(complex_id)}__{st}__{idx:04d}")


def _repair_filter_value(row: Dict[str, Any], key: str, default: float = float("nan")) -> float:
    return _safe_float(row.get(key, default), default)


def _classify_generated_repair_candidate(row: Dict[str, Any], args: argparse.Namespace) -> Tuple[bool, str, str]:
    """Shared generated-repair classification used by train-ready inference output.

    The actual logic lives in multiflowdock.data.generated_pose_repair_index so
    the inference script and the legacy offline builder cannot drift apart.
    """
    from multiflowdock.data.generated_pose_repair_index import (
        classify_generated_repair_candidate,
        config_from_args,
    )
    return classify_generated_repair_candidate(row, config_from_args(args))


def _generated_repair_priority(row: Dict[str, Any], candidate_type: str = "") -> float:
    from multiflowdock.data.generated_pose_repair_index import compute_repair_priority
    return compute_repair_priority(row, candidate_type)


def _maybe_write_all_candidate_sdfs(art_dir: Path, ligand_mol: Chem.Mol, rows: List[Dict[str, Any]], args: argparse.Namespace) -> None:
    if not bool(getattr(args, "write_all_candidate_sdf", False)):
        return
    sdf_dir = art_dir / "all_candidate_sdf"
    _ensure_dir(sdf_dir)
    max_n = int(getattr(args, "all_candidate_sdf_max", 0) or 0)
    subset = rows if max_n <= 0 else rows[:max_n]
    for i, r in enumerate(subset):
        uid = str(r.get("candidate_uid", f"cand_{i:04d}"))
        _write_sdf(sdf_dir / f"{_sanitize_filename(uid)}.sdf", ligand_mol, [r])


def _write_train_ready_artifacts_for_complex(
    output_root: Path,
    item: Any,
    ligand_mol: Chem.Mol,
    ranked: List[Dict[str, Any]],
    all_generated: Optional[List[Dict[str, Any]]],
    summary: Dict[str, Any],
    args: argparse.Namespace,
) -> None:
    """Write optional training-ready artifacts without changing inference logic."""
    if not (
        bool(getattr(args, "write_train_ready_bundle", False))
        or bool(getattr(args, "write_all_candidate_bank", False))
        or bool(getattr(args, "write_replay_bank", False))
        or bool(getattr(args, "write_generated_repair_index", False))
        or bool(getattr(args, "write_all_candidate_sdf", False))
    ):
        return

    rows = list(all_generated or [])
    if not rows:
        rows = list(ranked or [])
    if not rows:
        return
    _assign_candidate_ids(str(item.complex_id), rows)
    out_dir = output_root / item.complex_id
    art_dir = out_dir / str(getattr(args, "training_artifact_dir_name", "_training_artifacts"))
    _ensure_dir(art_dir)

    meta_rows = [_row_metadata(r) for r in rows]
    ref_seed = np.asarray(item.graph.get("lig_atom_pos_seed", np.zeros((0, 3))), dtype=np.float32)
    ref_proj = np.asarray(item.graph.get("lig_atom_pos_proj", np.zeros((0, 3))), dtype=np.float32)
    ref_xtal = np.asarray(item.graph.get("lig_atom_pos_crystal", np.zeros((0, 3))), dtype=np.float32)
    resolved_complex_id = str(item.complex_id)
    source_row_id = str(summary.get("source_row_id", "") or summary.get("row_id", ""))
    if not source_row_id:
        source_row_id = _row_artifact_id(int(_safe_float(summary.get("row_index", -1), -1)), str(summary.get("ligand_input", "")), str(summary.get("protein_input", "")))
    source_csv_row_i = int(_safe_float(summary.get("source_csv_row_i", summary.get("row_index", -1)), -1))
    source_csv_complex_id = str(summary.get("source_csv_complex_id", resolved_complex_id) or resolved_complex_id)
    manifest: Dict[str, Any] = {
        "version": "mfd_train_ready_artifacts_v1",
        "complex_id": resolved_complex_id,
        "resolved_complex_id": resolved_complex_id,
        "source_row_id": source_row_id,
        "source_csv_row_i": int(source_csv_row_i),
        "source_csv_complex_id": source_csv_complex_id,
        "n_all_candidates": int(len(rows)),
        "n_ranked_candidates": int(len(ranked or [])),
        "infer_mode": str(getattr(args, "infer_mode", "")),
        "ckpt": str(getattr(args, "ckpt", "")),
        "source_output_root": str(output_root.resolve()),
        "complex_output_dir": str(out_dir.resolve()),
        "artifact_dir": str(art_dir.resolve()),
        "ref_ligand_input": str(summary.get("ref_ligand_input", "")),
    }

    if bool(getattr(args, "write_all_candidate_bank", False)) or bool(getattr(args, "write_train_ready_bundle", False)):
        bank = {
            "version": "mfd_all_candidate_bank_v1",
            "complex_id": str(item.complex_id),
            "ckpt": str(getattr(args, "ckpt", "")),
            "infer_args_subset": {
                "infer_mode": str(getattr(args, "infer_mode", "")),
                "upperbound_profile": str(getattr(args, "upperbound_profile", "")),
                "n_search_starts": int(getattr(args, "n_search_starts", 0)),
                "refine_total_starts": int(getattr(args, "refine_total_starts", 0)),
                "topk": int(getattr(args, "topk", 0)),
            },
            "candidate_coords": _stack_coords_from_rows(rows, "coords"),
            "candidate_meta": meta_rows,
            "summary": dict(summary),
            "lig_atom_pos_seed": torch.as_tensor(ref_seed, dtype=torch.float32),
            "lig_atom_pos_proj": torch.as_tensor(ref_proj, dtype=torch.float32),
            "lig_atom_pos_crystal": torch.as_tensor(ref_xtal, dtype=torch.float32),
        }
        all_bank_path = art_dir / "all_candidate_bank.pt"
        torch.save(bank, all_bank_path)
        manifest["all_candidate_bank"] = str(all_bank_path.resolve())

    if bool(getattr(args, "write_replay_bank", False)) or bool(getattr(args, "write_train_ready_bundle", False)):
        search_like = [r for r in rows if str(r.get("stage", "")).lower() in ("search", "one_stage", "onestage")]
        refine = [r for r in rows if str(r.get("stage", "")).lower() == "refine"]
        refine_with_start = [r for r in refine if "refine_start_coords" in r]
        search_by_sample = {int(_safe_float(r.get("sample_idx", -10**9), -10**9)): r for r in search_like}
        parent_map: List[Dict[str, Any]] = []
        for r in refine:
            parent_idx = int(_safe_float(r.get("coarse_sample_idx", r.get("parent_search_sample_idx", -1)), -1))
            parent = search_by_sample.get(parent_idx)
            parent_map.append({
                "refine_candidate_id": str(r.get("candidate_id", "")),
                "refine_stage_row_index": int(_safe_float(r.get("stage_row_index", -1), -1)),
                "parent_search_sample_idx": int(parent_idx),
                "parent_search_candidate_id": str(parent.get("candidate_id", "")) if parent is not None else "",
                "parent_found": bool(parent is not None),
                "refine_source": str(r.get("refine_source", "")),
                "pocket_id": int(_safe_float(r.get("pocket_id", -1), -1)),
                "pocket_rank": int(_safe_float(r.get("pocket_rank", -1), -1)),
            })
        replay = {
            "version": "mfd_replay_bank_v1",
            "complex_id": str(item.complex_id),
            "ckpt": str(getattr(args, "ckpt", "")),
            "search_final_coords": _stack_coords_from_rows(search_like, "coords"),
            "refine_start_coords": _stack_coords_from_rows(refine_with_start, "refine_start_coords"),
            "refine_final_coords": _stack_coords_from_rows(refine, "coords"),
            "search_rows": [_row_metadata(r) for r in search_like],
            "refine_rows": [_row_metadata(r) for r in refine],
            "parent_map": parent_map,
            "summary": dict(summary),
            "lig_atom_pos_seed": torch.as_tensor(ref_seed, dtype=torch.float32),
            "lig_atom_pos_proj": torch.as_tensor(ref_proj, dtype=torch.float32),
            "lig_atom_pos_crystal": torch.as_tensor(ref_xtal, dtype=torch.float32),
            "notes": [
                "search_final_coords and refine_final_coords are model outputs.",
                "refine_start_coords are restart poses before refine denoising; these are essential for replay repair training.",
                "This bank is cache-free; use complex_id/ref_ligand_input/cache mapping externally when needed.",
            ],
        }
        replay_path = art_dir / "replay_bank.pt"
        torch.save(replay, replay_path)
        manifest["replay_bank"] = str(replay_path.resolve())
        manifest["n_search_like"] = int(len(search_like))
        manifest["n_refine"] = int(len(refine))
        manifest["n_refine_with_start"] = int(len(refine_with_start))

    _maybe_write_all_candidate_sdfs(art_dir, ligand_mol, rows, args)

    if bool(getattr(args, "write_generated_repair_index", False)) or bool(getattr(args, "write_train_ready_bundle", False)):
        source = str(getattr(args, "generated_repair_index_source", "all")).lower().strip()
        source_rows = list(rows) if source == "all" else list(ranked or [])
        max_sdf = int(getattr(args, "generated_repair_max_sdf_per_complex", 0) or 0)
        sdf_dir = art_dir / "generated_repair_sdf"
        _ensure_dir(sdf_dir)
        idx_rows: List[Dict[str, Any]] = []
        classified_rows: List[Tuple[float, str, str, Dict[str, Any]]] = []
        for r in source_rows:
            keep, typ, reason = _classify_generated_repair_candidate(r, args)
            if not keep:
                continue
            prio = _generated_repair_priority(r, typ)
            classified_rows.append((float(prio), typ, reason, r))
        classified_rows.sort(key=lambda x: (float(x[0]), str(x[3].get("candidate_sdf_path", "")), str(x[3].get("candidate_id", ""))))
        for i, (prio, typ, reason, r) in enumerate(classified_rows):
            if max_sdf > 0 and len(idx_rows) >= max_sdf:
                break
            uid = str(r.get("candidate_uid", f"cand_{i:04d}"))
            sdf_path = sdf_dir / f"{_sanitize_filename(uid)}.sdf"
            _write_sdf(sdf_path, ligand_mol, [r])
            rel = sdf_path.relative_to(output_root)
            row = _row_metadata(r)
            row.update({
                # This is the training/cache-facing ID.  Do not replace it
                # with source_row_id / row_XXXX artifact names.
                "complex_id": resolved_complex_id,
                "resolved_complex_id": resolved_complex_id,
                "source_row_id": source_row_id,
                "source_csv_row_i": int(source_csv_row_i),
                "source_csv_complex_id": source_csv_complex_id,
                "candidate_id": str(r.get("candidate_id", "")),
                "candidate_uid": uid,
                "candidate_sdf_path": str(sdf_path.resolve()),
                "candidate_sdf_relpath": str(rel),
                "candidate_n_atoms": int(np.asarray(r.get("coords", np.zeros((0, 3))), dtype=np.float32).shape[0]),
                "repair_candidate_type": typ,
                "repair_filter_reason": reason,
                "repair_priority": float(prio),
                "source_output_root": str(output_root.resolve()),
                "source_complex_dir": str(out_dir.resolve()),
                "source_artifact_dir": str(art_dir.resolve()),
                "source_all_candidate_bank": str((art_dir / "all_candidate_bank.pt").resolve()),
                "source_replay_bank": str((art_dir / "replay_bank.pt").resolve()),
                "ref_ligand_input": str(summary.get("ref_ligand_input", "")),
            })
            idx_rows.append(row)
        idx_path = art_dir / "generated_pose_repair_index.csv"
        _write_csv(idx_path, idx_rows)
        manifest["generated_pose_repair_index"] = str(idx_path.resolve())
        manifest["n_generated_repair_rows"] = int(len(idx_rows))

    (art_dir / "training_artifacts_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")


def _parse_cache_roots_arg(value: Any) -> List[Path]:
    out: List[Path] = []
    if value is None:
        return out
    vals: List[str] = []
    if isinstance(value, (list, tuple)):
        for v in value:
            vals.extend(str(v).replace(";", ",").split(","))
    else:
        vals.extend(str(value).replace(";", ",").split(","))
    for v in vals:
        t = str(v).strip()
        if t:
            out.append(Path(t).expanduser())
    return out


def _cache_ids_from_roots(cache_roots: Sequence[Path]) -> set:
    ids = set()
    for root in cache_roots:
        try:
            if not root.exists():
                continue
            for p in root.iterdir():
                if p.is_dir() and not p.name.startswith(".") and p.name != "logs":
                    ids.add(str(p.name).strip())
        except Exception:
            continue
    return ids


def _finalize_train_ready_root(output_root: Path, args: argparse.Namespace, global_summary: Optional[Dict[str, Any]] = None) -> None:
    """Aggregate per-complex generated-repair indexes and write a direct-training manifest."""
    if not (bool(getattr(args, "write_generated_repair_index", False)) or bool(getattr(args, "write_train_ready_bundle", False))):
        return
    idx_rows: List[Dict[str, Any]] = []
    art_name = str(getattr(args, "training_artifact_dir_name", "_training_artifacts"))
    for child in sorted(output_root.iterdir()):
        if not child.is_dir() or child.name.startswith(".") or child.name.startswith("_mfd"):
            continue
        p = child / art_name / "generated_pose_repair_index.csv"
        if not p.exists():
            continue
        for r in _read_csv_dicts(p):
            rel = str(r.get("candidate_sdf_relpath", "")).strip()
            if rel:
                r["candidate_sdf_path"] = str((output_root / rel).resolve())
            else:
                cpath = str(r.get("candidate_sdf_path", "")).strip()
                if cpath:
                    r["candidate_sdf_path"] = str(Path(cpath).resolve())
            r["source_output_root"] = str(output_root.resolve())
            # Rebase per-complex train-ready artifact paths to the root output
            # directory.  This matters after multi-GPU worker outputs are copied
            # into the root output directory.  Training currently uses
            # candidate_sdf_path, but future bank-based training will rely on
            # these paths too.
            complex_id_for_path = str(r.get("complex_id", child.name) or child.name)
            complex_dir = output_root / complex_id_for_path
            art_dir = complex_dir / art_name
            if not art_dir.exists():
                art_dir = child / art_name
            r["source_complex_dir"] = str(complex_dir.resolve()) if complex_dir.exists() else str(child.resolve())
            r["source_artifact_dir"] = str(art_dir.resolve())
            r["source_all_candidate_bank"] = str((art_dir / "all_candidate_bank.pt").resolve())
            r["source_replay_bank"] = str((art_dir / "replay_bank.pt").resolve())
            idx_rows.append(r)
    root_idx = output_root / "generated_pose_repair_index.csv"
    _write_csv(root_idx, idx_rows)
    validation = _validate_train_ready_index_light(
        root_idx,
        sample_per_complex=int(getattr(args, "train_ready_validation_sample_per_complex", 2)),
        csv_path=str(getattr(args, "csv", "")),
        id_col=str(getattr(args, "id_col", "complex_id") or "complex_id"),
        cache_roots=_parse_cache_roots_arg(getattr(args, "train_ready_cache_root", "")),
        forbid_row_complex_id=not bool(getattr(args, "allow_row_id_as_complex_id", False)),
        require_cache_match=bool(getattr(args, "require_train_ready_cache_match", False)),
    )
    if bool(getattr(args, "strict_train_ready_validation", False)):
        if int(validation.get("n_rows", 0)) <= 0:
            raise RuntimeError(f"strict train-ready validation failed: generated repair index is empty: {validation}")
        if int(validation.get("n_bad", 0)) > 0:
            raise RuntimeError(f"strict train-ready validation failed: {validation}")
    manifest = {
        "version": "mfd_train_ready_root_manifest_v1",
        "output_root": str(output_root.resolve()),
        "generated_pose_repair_index": str(root_idx.resolve()),
        "n_generated_pose_repair_rows": int(len(idx_rows)),
        "n_generated_pose_repair_complexes": int(len({str(r.get('complex_id','')) for r in idx_rows if str(r.get('complex_id','')).strip()})),
        "all_candidate_banks_pattern": f"*/{art_name}/all_candidate_bank.pt",
        "replay_banks_pattern": f"*/{art_name}/replay_bank.pt",
        "global_summary": global_summary or {},
        "train_ready_validation": validation,
        "training_hint": {
            "generated_pose_repair_enable": 1,
            "generated_pose_repair_index": str(root_idx.resolve()),
            "note": "No separate build_generated_pose_repair_index.py step is required when this file exists.",
        },
    }
    (output_root / "train_ready_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    md = f"""# TRAINING_READY: generated-pose repair artifacts

This output directory contains train-ready generated-pose repair artifacts generated directly by the inference script.

## Direct training argument

```bash
--generated_pose_repair_enable 1 \\
--generated_pose_repair_index {root_idx.resolve()}
```

## Counts

- generated repair rows: {len(idx_rows)}
- generated repair complexes: {manifest['n_generated_pose_repair_complexes']}
- light validation checked: {validation.get('n_checked', 0)}
- light validation bad: {validation.get('n_bad', 0)}
- complex_id starts with row_: {validation.get('n_row_like_complex_id', 0)}
- index/cache overlap: {validation.get('cache_overlap', 'not_checked')}
- index missing cache: {validation.get('index_missing_cache', 'not_checked')}

No separate `build_generated_pose_repair_index.py` step is required for this output.
Use `tools/validate_generated_pose_repair_index.py` only for strict cache-level audits or legacy outputs.
"""
    (output_root / "TRAINING_READY.md").write_text(md, encoding="utf-8")


def _validate_train_ready_index_light(
    index_path: Path,
    *,
    sample_per_complex: int = 2,
    csv_path: str = "",
    id_col: str = "complex_id",
    cache_roots: Optional[Sequence[Path]] = None,
    forbid_row_complex_id: bool = True,
    require_cache_match: bool = False,
) -> Dict[str, Any]:
    """Lightweight train-ready validation performed by the inference script.

    This intentionally stays cheaper than the legacy cache-level validator, but
    it *does* enforce the most important invariant for direct training:
    generated_pose_repair_index.csv::complex_id must be the real cache/training
    ID, not a transient row_XXXX artifact directory ID.
    """
    rows = _read_csv_dicts(index_path) if index_path.exists() else []
    seen_per_complex: Dict[str, int] = {}
    checked = 0
    bad = 0
    reasons: Dict[str, int] = {}
    examples: List[Dict[str, Any]] = []

    def add_bad(r: Dict[str, Any], reason: str) -> None:
        nonlocal bad
        bad += 1
        reasons[reason] = reasons.get(reason, 0) + 1
        if len(examples) < 20:
            examples.append({
                "complex_id": str(r.get("complex_id", "")),
                "source_row_id": str(r.get("source_row_id", "")),
                "candidate_sdf_path": str(r.get("candidate_sdf_path", "")),
                "reason": reason,
            })

    # Whole-index ID checks, not merely sampled checks.
    complex_ids = [str(r.get("complex_id", "") or "").strip() for r in rows]
    row_like = [cid for cid in complex_ids if _is_transient_row_id(cid)]

    # Optional CSV 0-based row mapping check.
    csv_map_ok = 0
    csv_map_bad = 0
    csv_map_checked = 0
    csv_bad_examples: List[Dict[str, Any]] = []
    src_df = None
    if csv_path and Path(csv_path).exists():
        try:
            import pandas as _pd
            src_df = _pd.read_csv(csv_path, low_memory=False)
        except Exception:
            src_df = None
    if src_df is not None and len(rows) > 0:
        col = str(id_col or "complex_id")
        if col not in src_df.columns and "complex_id" in src_df.columns:
            col = "complex_id"
        if col in src_df.columns:
            seen_pairs = set()
            for r in rows:
                sid = str(r.get("source_row_id", "") or "")
                row_i_raw = r.get("source_csv_row_i", r.get("row_index", ""))
                key = (sid, str(row_i_raw), str(r.get("complex_id", "")))
                if key in seen_pairs:
                    continue
                seen_pairs.add(key)
                row_i = -1
                try:
                    row_i = int(float(row_i_raw))
                except Exception:
                    import re as _re
                    m = _re.match(r"^row_(\d+)_", sid)
                    if m:
                        row_i = int(m.group(1))
                if row_i < 0 or row_i >= len(src_df):
                    csv_map_bad += 1
                    if len(csv_bad_examples) < 20:
                        csv_bad_examples.append({"source_row_id": sid, "complex_id": str(r.get("complex_id", "")), "reason": "row_index_out_of_range"})
                    continue
                csv_id = _normalize_complex_id_value(str(src_df.iloc[row_i][col]), "strip")
                got = str(r.get("complex_id", "") or "").strip()
                csv_map_checked += 1
                if got == csv_id:
                    csv_map_ok += 1
                else:
                    csv_map_bad += 1
                    if len(csv_bad_examples) < 20:
                        csv_bad_examples.append({"source_row_id": sid, "row_i": row_i, "complex_id": got, "csv_complex_id": csv_id})

    # Optional cache match check.
    cache_roots = list(cache_roots or [])
    cache_ids = _cache_ids_from_roots(cache_roots)
    index_ids = {cid for cid in complex_ids if cid}
    cache_overlap = len(index_ids & cache_ids) if cache_ids else None
    index_missing_cache = len(index_ids - cache_ids) if cache_ids else None
    cache_missing_examples = sorted(index_ids - cache_ids)[:30] if cache_ids else []

    for r in rows:
        cid = str(r.get("complex_id", "") or "").strip()
        nprev = int(seen_per_complex.get(cid, 0))
        if int(sample_per_complex) > 0 and nprev >= int(sample_per_complex):
            continue
        seen_per_complex[cid] = nprev + 1
        checked += 1
        if forbid_row_complex_id and _is_transient_row_id(cid):
            add_bad(r, "complex_id_is_transient_row_id")
            continue
        sdf = str(r.get("candidate_sdf_path", "") or "")
        if not sdf or not Path(sdf).exists():
            add_bad(r, "candidate_sdf_missing")
            continue
        n_atoms = int(_safe_float(r.get("candidate_n_atoms", 0), 0))
        if n_atoms <= 0:
            add_bad(r, "candidate_n_atoms_missing")
            continue
        for key in ("source_all_candidate_bank", "source_replay_bank"):
            val = str(r.get(key, "") or "")
            if val and (not Path(val).exists()):
                add_bad(r, f"{key}_missing")
                break

    if forbid_row_complex_id and row_like:
        reasons["complex_id_is_transient_row_id_total"] = len(row_like)
        bad += len(row_like)
    if csv_map_bad > 0:
        reasons["source_csv_mapping_bad"] = int(csv_map_bad)
        bad += int(csv_map_bad)
    if cache_ids and (require_cache_match or cache_overlap is not None):
        if cache_overlap == 0:
            reasons["zero_cache_overlap"] = 1
            bad += 1
        if require_cache_match and index_missing_cache and index_missing_cache > 0:
            reasons["index_complex_id_missing_cache"] = int(index_missing_cache)
            bad += int(index_missing_cache)

    return {
        "n_rows": int(len(rows)),
        "n_unique_complex_id": int(len(index_ids)),
        "n_checked": int(checked),
        "n_bad": int(bad),
        "ok_fraction": float((checked - min(bad, checked)) / checked) if checked > 0 else 1.0,
        "n_row_like_complex_id": int(len(row_like)),
        "row_like_examples": row_like[:20],
        "csv_mapping_checked": int(csv_map_checked),
        "csv_mapping_ok": int(csv_map_ok),
        "csv_mapping_bad": int(csv_map_bad),
        "csv_mapping_bad_examples": csv_bad_examples,
        "cache_roots": [str(x) for x in cache_roots],
        "cache_n_ids": int(len(cache_ids)) if cache_ids else 0,
        "cache_overlap": int(cache_overlap) if cache_overlap is not None else "not_checked",
        "index_missing_cache": int(index_missing_cache) if index_missing_cache is not None else "not_checked",
        "index_missing_cache_examples": cache_missing_examples,
        "bad_reason_counts": reasons,
        "bad_examples": examples,
    }


# -----------------------------------------------------------------------------
# CSV parsing and raw input loading
# -----------------------------------------------------------------------------

@dataclass
class CsvInputRow:
    # complex_id is the train/cache-facing ID.  It must never be a transient
    # row artifact ID when train-ready artifacts are requested.
    complex_id: str
    ligand_input: str
    protein_input: str
    row_index: int
    ref_ligand_input: str = ""
    source_row_id: str = ""
    input_complex_id: str = ""


def _normalize_complex_id_value(cid: str, mode: str = "strip") -> str:
    x = str(cid or "").strip()
    mode = str(mode or "strip").lower().strip()
    if mode == "lower":
        x = x.lower()
    elif mode == "upper":
        x = x.upper()
    elif mode in ("none", "raw"):
        pass
    else:
        # default: strip only
        pass
    # Keep filesystem-safe but do not silently collapse to row ids.
    return "".join(c if c.isalnum() or c in ("_", "-", ".") else "_" for c in x)


def _row_artifact_id(row_index: int, ligand_input: str, protein_input: str) -> str:
    return f"row_{int(row_index):06d}_{_stable_int_hash(str(ligand_input) + '|' + str(protein_input)):08d}"


def _is_transient_row_id(cid: Any) -> bool:
    return str(cid or "").strip().lower().startswith("row_")


def _auto_posebusters_ref_ligand(ligand_input: str) -> str:
    """Infer PoseBusters reference ligand path from *_ligand_start_conf.sdf."""
    p = Path(os.path.expanduser(str(ligand_input).strip()))
    name = p.name
    if name.endswith("_ligand_start_conf.sdf"):
        ref = p.with_name(name.replace("_ligand_start_conf.sdf", "_ligand.sdf"))
        if ref.exists():
            return str(ref.resolve())
    return ""


def _read_csv_rows(csv_path: str, ligand_col: str, protein_col: str, id_col: str = "complex_id", ref_ligand_col: str = "", auto_posebusters_ref: bool = True, normalize_complex_id: str = "strip") -> List[CsvInputRow]:
    rows: List[CsvInputRow] = []
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {csv_path}")
        if ligand_col not in reader.fieldnames or protein_col not in reader.fieldnames:
            raise ValueError(f"CSV must contain columns {ligand_col!r} and {protein_col!r}; got {reader.fieldnames}")
        has_ref_col = bool(ref_ligand_col) and ref_ligand_col in reader.fieldnames
        for i, r in enumerate(reader):
            lig = str(r.get(ligand_col, "")).strip()
            prot = str(r.get(protein_col, "")).strip()
            if not lig or not prot:
                continue
            ref_lig = str(r.get(ref_ligand_col, "")).strip() if has_ref_col else ""
            if (not ref_lig) and bool(auto_posebusters_ref):
                ref_lig = _auto_posebusters_ref_ligand(lig)
            row_artifact_id = _row_artifact_id(i, lig, prot)
            raw_cid = ""
            if id_col and id_col in r and str(r.get(id_col, "")).strip():
                raw_cid = str(r[id_col]).strip()
            elif "complex_id" in r and str(r.get("complex_id", "")).strip():
                raw_cid = str(r.get("complex_id", "")).strip()
            else:
                raw_cid = row_artifact_id
            safe = _normalize_complex_id_value(raw_cid, normalize_complex_id)
            rows.append(CsvInputRow(
                complex_id=safe,
                ligand_input=lig,
                protein_input=prot,
                ref_ligand_input=ref_lig,
                row_index=i,
                source_row_id=row_artifact_id,
                input_complex_id=str(raw_cid).strip(),
            ))
    if not rows:
        raise RuntimeError(f"No usable rows found in CSV: {csv_path}")
    return rows


def _looks_like_sequence(s: str) -> bool:
    seq = "".join(str(s).split()).upper()
    if len(seq) < 10:
        return False
    alphabet = set("ACDEFGHIKLMNPQRSTVWYXBUZO")
    return all(c in alphabet for c in seq)


def _ligand_input_kind(ligand_input: str) -> str:
    """Classify CSV ligand input for conformer-start scheduling.

    structure_file: ligand column points to an existing .sdf/.mol/.mol2 file.
    smiles_string : ligand column is treated as a SMILES string.
    other_file    : existing but unsupported ligand-like path; kept separate for diagnostics.
    """
    try:
        p = Path(os.path.expanduser(str(ligand_input).strip()))
        if p.exists() and p.is_file():
            if p.suffix.lower() in (".sdf", ".sd", ".mol", ".mol2"):
                return "structure_file"
            return "other_file"
    except Exception:
        pass
    return "smiles_string"


def predict_structure_from_sequence(sequence: str, *, backend: str = "esmfold", **kwargs: Any) -> str:
    """Placeholder for sequence-to-structure.

    Must return a PDB file path or a PDB block string when implemented.
    Current inference version intentionally refuses sequence-only proteins to
    avoid silently constructing misaligned protein graph fields.
    """
    raise NotImplementedError(
        "Protein sequence input was detected, but sequence-to-structure prediction is not implemented yet. "
        "Implement predict_structure_from_sequence() to return a PDB path/block, or provide a protein PDB path."
    )


def _resolve_protein_pdb(protein_input: str, args: argparse.Namespace) -> str:
    p = Path(os.path.expanduser(protein_input))
    if p.exists() and p.is_file():
        if p.suffix.lower() != ".pdb":
            raise ValueError(f"Only .pdb protein files are supported in this first version: {p}")
        return str(p.resolve())
    if protein_input.lstrip().startswith(("ATOM", "MODEL", "HEADER")):
        raise NotImplementedError("PDB block string input is recognized but not enabled because no intermediate file writing is allowed.")
    if _looks_like_sequence(protein_input):
        return predict_structure_from_sequence(protein_input, backend=str(args.sequence_structure_backend))
    raise FileNotFoundError(f"Protein input is neither an existing PDB path nor a recognized sequence: {protein_input[:80]}")


def _mol_from_sdf(path: Path, sanitize: bool = True) -> Chem.Mol:
    suppl = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=sanitize)
    for m in suppl:
        if m is not None:
            if m.GetNumConformers() == 0:
                raise ValueError(f"SDF has no conformer: {path}")
            return m
    raise ValueError(f"Failed to read ligand SDF: {path}")


def _mol_from_mol2(path: Path, sanitize: bool = True) -> Chem.Mol:
    m = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=sanitize)
    if m is None:
        raise ValueError(f"Failed to read MOL2: {path}")
    if m.GetNumConformers() == 0:
        raise ValueError(f"MOL2 has no conformer: {path}")
    return m


# -----------------------------------------------------------------------------
# Training-aligned raw-data cleaning helpers
# -----------------------------------------------------------------------------

def _robust_strip_h_keep_coords(mol: Chem.Mol) -> Chem.Mol:
    """Drop explicit hydrogens without requiring sanitization; preserve heavy-atom coordinates."""
    if mol is None:
        raise ValueError("Cannot strip H from None molecule")
    conf_in = mol.GetConformer() if mol.GetNumConformers() else None
    rw = Chem.RWMol()
    old_to_new: Dict[int, int] = {}
    for i, a in enumerate(mol.GetAtoms()):
        if int(a.GetAtomicNum()) == 1:
            continue
        na = Chem.Atom(int(a.GetAtomicNum()))
        try:
            na.SetFormalCharge(int(a.GetFormalCharge()))
        except Exception:
            pass
        try:
            na.SetIsAromatic(bool(a.GetIsAromatic()))
        except Exception:
            pass
        old_to_new[i] = int(rw.AddAtom(na))
    for b in mol.GetBonds():
        i = int(b.GetBeginAtomIdx()); j = int(b.GetEndAtomIdx())
        if i in old_to_new and j in old_to_new:
            rw.AddBond(old_to_new[i], old_to_new[j], b.GetBondType())
            try:
                nb = rw.GetBondBetweenAtoms(old_to_new[i], old_to_new[j])
                if nb is not None:
                    nb.SetIsAromatic(bool(b.GetIsAromatic()))
            except Exception:
                pass
    out = rw.GetMol()
    if conf_in is not None:
        conf = Chem.Conformer(out.GetNumAtoms())
        conf.Set3D(True)
        for i_old, i_new in old_to_new.items():
            conf.SetAtomPosition(int(i_new), conf_in.GetAtomPosition(int(i_old)))
        out.AddConformer(conf, assignId=True)
    return out


def _sanitize_or_raise(mol: Chem.Mol, context: str = "ligand") -> None:
    flag = Chem.SanitizeMol(mol, catchErrors=True)
    if int(flag) != 0:
        raise ValueError(f"{context} sanitize failed: flag={int(flag)}")


def _kekulize_or_raise(mol: Chem.Mol, context: str = "ligand") -> None:
    m2 = Chem.Mol(mol)
    try:
        Chem.Kekulize(m2, clearAromaticFlags=False)
    except Exception as e:
        raise ValueError(f"{context} kekulize failed: {repr(e)}") from e


def _mol_is_3d(mol: Chem.Mol) -> bool:
    if mol is None or mol.GetNumConformers() < 1:
        return False
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        if abs(float(conf.GetAtomPosition(i).z)) > 1e-6:
            return True
    return False


def _finalize_ligand_like_training(mol: Chem.Mol, *, args: argparse.Namespace, context: str) -> Chem.Mol:
    """Apply the same high-level ligand validity policy used before PT construction.

    Robust inference note:
      Some benchmark ligands fail RDKit's kekulization sanitize step after
      hydrogen stripping, especially PoseBusters/CASF-style SDFs with aromatic
      systems.  That should not abort a blind inference run.  We first try the
      normal RDKit RemoveHs+sanitize path.  If RDKit reports sanitize flag=8
      (SANITIZE_KEKULIZE), we retry sanitize with the KEKULIZE operation disabled
      and keep RDKit's aromatic representation.
    """
    if bool(args.expect_no_h):
        try:
            mol0 = Chem.Mol(mol)
            mol0 = Chem.RemoveHs(mol0, sanitize=True)
            _sanitize_or_raise(mol0, context=context + " [RemoveHs]")
            mol = mol0
        except Exception:
            mol = _robust_strip_h_keep_coords(mol)

    try:
        _sanitize_or_raise(mol, context=context)
    except ValueError as e:
        if "flag=8" not in str(e):
            raise
        ops = int(Chem.SanitizeFlags.SANITIZE_ALL) ^ int(Chem.SanitizeFlags.SANITIZE_KEKULIZE)
        flag = Chem.SanitizeMol(mol, sanitizeOps=ops, catchErrors=True)
        if int(flag) != 0:
            raise ValueError(f"{context} sanitize without kekulize also failed: flag={int(flag)}") from e
        try:
            Chem.SetAromaticity(mol)
        except Exception:
            pass

    if not _mol_is_3d(mol):
        raise ValueError(f"{context} is not 3D after loading/cleaning")
    has_h = any(int(a.GetAtomicNum()) == 1 for a in mol.GetAtoms())
    if bool(args.expect_no_h) and has_h:
        raise ValueError(f"{context} still has explicit hydrogens after cleaning")
    if bool(args.require_kekulize):
        try:
            _kekulize_or_raise(mol, context=context)
        except ValueError as e:
            # In strict blind inference, failure to kekulize should not kill the
            # run; the model can still use atom/bond features in aromatic form.
            if bool(getattr(args, "strict_blind_inference", True)):
                print(f"[WARN][LIGAND] {context}: kekulize failed but continuing with aromatic representation: {e}", flush=True)
            else:
                raise
    return mol


def _read_first_sdf_raw(path: Path) -> Chem.Mol:
    suppl = Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False)
    for m in suppl:
        if m is not None:
            return m
    raise ValueError(f"Failed to read any molecule from SDF: {path}")


def _load_ligand_file_like_training(path: Path, *, seed: int, args: argparse.Namespace) -> Chem.Mol:
    """Read ligand file safely for blind inference.

    Default policy is --ligand-file-conformer-policy reembed: use the file only
    for chemistry/atom order and discard any supplied 3D coordinates.  This is
    important for benchmarks such as PoseBusters, where *_ligand.sdf contains
    the crystal ligand pose and must not initialize docking.
    """
    suf = path.suffix.lower()
    if suf in (".sdf", ".sd"):
        mol = _read_first_sdf_raw(path)
    elif suf == ".mol":
        mol = Chem.MolFromMolFile(str(path), removeHs=False, sanitize=False)
        if mol is None:
            raise ValueError(f"Failed to read MOL: {path}")
    elif suf == ".mol2":
        mol = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=False)
        if mol is None:
            raise ValueError(f"Failed to read MOL2: {path}")
    else:
        raise ValueError(f"Unsupported ligand file suffix {suf}; use .sdf/.mol/.mol2 or SMILES")
    policy = str(getattr(args, "ligand_file_conformer_policy", "reembed")).lower().strip()
    if bool(getattr(args, "strict_blind_inference", True)) and policy == "keep":
        raise ValueError(
            f"Strict blind inference refuses to keep 3D coordinates from ligand file: {path}. "
            "Use --ligand-file-conformer-policy reembed, or pass a SMILES string."
        )

    # Benchmark-safe default: file coordinates are treated as reference/metadata only.
    # We derive a SMILES from the file and generate a fresh RDKit conformer.
    if policy in ("reembed", "topology_only", "smiles"):
        smi = Chem.MolToSmiles(Chem.RemoveHs(mol, sanitize=False), isomericSmiles=True)
        mol = _embed_smiles_to_mol(
            smi,
            seed=seed,
            n_confs=int(args.smiles_n_confs),
            max_attempts=int(args.smiles_embed_max_attempts),
            max_ff_iters=int(args.smiles_ff_iters),
            ff_mode=str(args.smiles_ff),
            cpu_workers=max(1, int(getattr(args, "cpu_workers", 1))),
        )
    elif policy == "keep":
        if mol.GetNumConformers() == 0 or (not mol.GetConformer().Is3D()):
            smi = Chem.MolToSmiles(Chem.RemoveHs(mol, sanitize=False), isomericSmiles=True)
            mol = _embed_smiles_to_mol(
                smi,
                seed=seed,
                n_confs=int(args.smiles_n_confs),
                max_attempts=int(args.smiles_embed_max_attempts),
                max_ff_iters=int(args.smiles_ff_iters),
                ff_mode=str(args.smiles_ff),
                cpu_workers=max(1, int(getattr(args, "cpu_workers", 1))),
            )
    else:
        raise ValueError(f"Unknown --ligand-file-conformer-policy: {policy}")

    return _finalize_ligand_like_training(mol, args=args, context=f"ligand {path}")


def _clean_protein_pdb_text_like_training(pdb_text: str, *, allowed_hetres: Sequence[str], strict_atom_only: bool) -> Tuple[str, Dict[str, Any]]:
    """Protein-only cleaning used before graph construction, matching the raw training cleaner.

    Rules: keep ATOM; keep altloc blank/A only; drop water/ions/ligands and other HETATM; optionally keep
    chain-like modified residues (HETATM residues with N, CA and C) and allowed_hetres, converted to ATOM.
    """
    allowed = {str(x).strip() for x in allowed_hetres if str(x).strip()}

    def _altloc(line: str) -> str:
        return line[16:17] if len(line) >= 17 else " "
    def _atomname(line: str) -> str:
        return (line[12:16] if len(line) >= 16 else "").strip()
    def _resname(line: str) -> str:
        return (line[17:20] if len(line) >= 20 else "").strip()
    def _chain(line: str) -> str:
        return line[21:22] if len(line) >= 22 else " "
    def _resseq(line: str) -> str:
        return (line[22:26] if len(line) >= 26 else "").strip()
    def _icode(line: str) -> str:
        return (line[26:27] if len(line) >= 27 else " ").strip()
    def _res_key(line: str) -> Tuple[str, str, str, str]:
        return (_chain(line), _resseq(line), _icode(line), _resname(line))

    lines = pdb_text.splitlines(True)
    het_atomnames: Dict[Tuple[str, str, str, str], set] = {}
    for line in lines:
        if len(line) < 6 or line[:6].strip() != "HETATM" or _altloc(line) not in (" ", "A"):
            continue
        k = _res_key(line)
        het_atomnames.setdefault(k, set()).add(_atomname(line))
    backbone_req = {"N", "CA", "C"}
    chainlike_keys = {k for k, anames in het_atomnames.items() if backbone_req.issubset(anames)}

    out_lines: List[str] = []
    atoms_out = 0
    hetatm_kept = 0
    hetatm_chainlike_kept = 0
    hetatm_forced_kept = 0
    hetatm_dropped = 0
    altloc_dropped = 0
    disallowed_seen = set()
    for line in lines:
        if len(line) < 6:
            continue
        rec = line[:6].strip()
        if rec not in ("ATOM", "HETATM"):
            continue
        if _altloc(line) not in (" ", "A"):
            altloc_dropped += 1
            continue
        if rec == "ATOM":
            out_lines.append(line)
            atoms_out += 1
            continue
        resn = _resname(line)
        k = _res_key(line)
        if strict_atom_only:
            disallowed_seen.add(resn or "UNK")
            hetatm_dropped += 1
            continue
        keep = False
        if resn and resn in allowed:
            keep = True
            hetatm_forced_kept += 1
        elif k in chainlike_keys:
            keep = True
            hetatm_chainlike_kept += 1
        if keep:
            out_lines.append("ATOM  " + line[6:])
            atoms_out += 1
            hetatm_kept += 1
        else:
            if resn:
                disallowed_seen.add(resn)
            hetatm_dropped += 1
    if atoms_out == 0:
        raise ValueError("Protein became empty after protein-only cleaning")
    if not any(x.startswith("END") for x in out_lines[-3:]):
        out_lines.append("END\n")
    metrics = {
        "protein_atoms_out": int(atoms_out),
        "protein_hetatm_kept": int(hetatm_kept),
        "protein_hetatm_chainlike_kept": int(hetatm_chainlike_kept),
        "protein_hetatm_forced_kept": int(hetatm_forced_kept),
        "protein_hetatm_dropped": int(hetatm_dropped),
        "protein_altloc_dropped": int(altloc_dropped),
        "protein_disallowed_hetres": ";".join(sorted(disallowed_seen)),
    }
    return "".join(out_lines), metrics


def _clean_protein_pdb_to_runtime_file(pdb_path: str, complex_id: str, args: argparse.Namespace) -> Tuple[str, Dict[str, Any]]:
    if not bool(args.clean_protein_like_training):
        return str(Path(pdb_path).resolve()), {"protein_cleaned_like_training": False}
    text = Path(pdb_path).read_text(encoding="utf-8", errors="ignore")
    allowed = [x.strip() for x in str(args.allowed_hetres).split(",") if x.strip()]
    cleaned, metrics = _clean_protein_pdb_text_like_training(
        text,
        allowed_hetres=allowed,
        strict_atom_only=bool(args.clean_protein_strict_atom_only),
    )
    tmp_root = Path(getattr(args, "_runtime_tmp_dir", "") or tempfile.gettempdir()) / "cleaned_proteins"
    _ensure_dir(tmp_root)
    safe = "".join(c if c.isalnum() or c in ("_", "-", ".") else "_" for c in str(complex_id))
    out = tmp_root / f"{safe}_protein.cleaned_training_like.pdb"
    out.write_text(cleaned, encoding="utf-8")
    metrics["protein_cleaned_like_training"] = True
    metrics["protein_original_pdb"] = str(Path(pdb_path).resolve())
    metrics["protein_cleaned_runtime_pdb"] = str(out)
    return str(out), metrics


def _embed_smiles_to_mol(smiles: str, *, seed: int, n_confs: int, max_attempts: int, max_ff_iters: int, ff_mode: str, cpu_workers: int = 1) -> Chem.Mol:
    m0 = Chem.MolFromSmiles(smiles)
    if m0 is None:
        raise ValueError(f"RDKit MolFromSmiles failed: {smiles}")
    mol = Chem.AddHs(m0)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    # RDKit version compatibility: some versions do not expose maxAttempts
    # on EmbedParameters. It is safe to ignore here because EmbedMultipleConfs
    # will still use ETKDG parameters and fail explicitly if embedding fails.
    try:
        params.maxAttempts = int(max_attempts)
    except Exception:
        pass
    params.pruneRmsThresh = 0.35
    try:
        params.numThreads = max(1, int(cpu_workers))
    except Exception:
        pass
    n = max(1, int(n_confs))
    if n == 1:
        cid = AllChem.EmbedMolecule(mol, params)
        if int(cid) < 0:
            raise RuntimeError(f"ETKDG failed for SMILES: {smiles}")
        conf_ids = [int(cid)]
    else:
        conf_ids = list(AllChem.EmbedMultipleConfs(mol, numConfs=n, params=params))
        if not conf_ids:
            raise RuntimeError(f"ETKDG multiple conformer generation failed for SMILES: {smiles}")
    best_cid = int(conf_ids[0])
    best_e = float("inf")
    for cid in conf_ids:
        e = float("inf")
        try:
            if str(ff_mode).lower() == "uff":
                ok = AllChem.UFFOptimizeMolecule(mol, confId=int(cid), maxIters=int(max_ff_iters))
                ff = AllChem.UFFGetMoleculeForceField(mol, confId=int(cid))
            else:
                props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
                if props is not None:
                    ok = AllChem.MMFFOptimizeMolecule(mol, mmffVariant="MMFF94s", confId=int(cid), maxIters=int(max_ff_iters))
                    ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=int(cid))
                else:
                    ok = AllChem.UFFOptimizeMolecule(mol, confId=int(cid), maxIters=int(max_ff_iters))
                    ff = AllChem.UFFGetMoleculeForceField(mol, confId=int(cid))
            if ff is not None:
                e = float(ff.CalcEnergy())
        except Exception:
            pass
        if e < best_e:
            best_e = e
            best_cid = int(cid)
    out = Chem.Mol(mol)
    conf = mol.GetConformer(best_cid)
    out.RemoveAllConformers()
    out.AddConformer(conf, assignId=True)
    return out


def _load_ligand(ligand_input: str, *, seed: int, args: argparse.Namespace) -> Chem.Mol:
    p = Path(os.path.expanduser(ligand_input))
    if p.exists() and p.is_file():
        return _load_ligand_file_like_training(p, seed=seed, args=args)
    mol = _embed_smiles_to_mol(
        ligand_input,
        seed=seed,
        n_confs=int(args.smiles_n_confs),
        max_attempts=int(args.smiles_embed_max_attempts),
        max_ff_iters=int(args.smiles_ff_iters),
        ff_mode=str(args.smiles_ff),
        cpu_workers=max(1, int(getattr(args, "cpu_workers", 1))),
    )
    return _finalize_ligand_like_training(mol, args=args, context="ligand SMILES")


def _ligand_coords_from_conf(mol: Chem.Mol, conf_id: Optional[int] = None) -> np.ndarray:
    conf = mol.GetConformer() if conf_id is None else mol.GetConformer(int(conf_id))
    xyz = np.zeros((mol.GetNumAtoms(), 3), dtype=np.float32)
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        xyz[i] = [float(p.x), float(p.y), float(p.z)]
    return xyz


def _ligand_coords(mol: Chem.Mol) -> np.ndarray:
    return _ligand_coords_from_conf(mol)


# -----------------------------------------------------------------------------
# In-memory graph/sidecar construction
# -----------------------------------------------------------------------------

def _build_base_graph_in_memory(complex_id: str, pdb_path: str, ligand_mol: Chem.Mol, args: argparse.Namespace) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    prot = build_protein_residue_graph(str(pdb_path))
    lig = build_ligand_graph(ligand_mol)
    lig_seed = _ligand_coords(ligand_mol).astype(np.float32)

    # Training-aligned field names.  For inference these are not supervision:
    # they are input/compatibility coordinates, all equal to the initial ligand conformer.
    lig["lig_atom_pos_seed"] = lig_seed
    lig["lig_atom_pos_proj"] = lig_seed.copy()
    lig["lig_atom_pos_crystal"] = lig_seed.copy()
    lig["proj_torsion_angles_deg"] = np.zeros((int(np.asarray(lig.get("rotatable_bonds", [])).reshape(-1, 2).shape[0]),), dtype=np.float32)
    lig["proj_rigid_R"] = np.eye(3, dtype=np.float32)
    lig["proj_rigid_t"] = np.zeros((3,), dtype=np.float32)

    anchor_cfg = AnchorConfig(
        grid_spacing=float(args.anchor_grid_spacing),
        anchor_threshold=float(args.anchor_threshold),
        dist_min=float(args.anchor_dist_min),
        dist_max=float(args.anchor_dist_max),
        bbox_margin=float(args.anchor_bbox_margin),
        max_anchors=int(args.anchor_max),
        min_anchors=int(args.anchor_min),
        pool_factor=int(args.anchor_pool_factor),
        local_atom_radius=float(args.anchor_local_atom_radius),
        seed=int(args.seed),
    )
    anchor_pos, anchor_feat, anchor_stats = build_anchors_from_pdb(Path(pdb_path), cfg=anchor_cfg)
    n_atom = int(lig["lig_atom_feat"].shape[0])
    n_res = int(len(prot["prot_res_ids"]))
    n_anchor = int(anchor_pos.shape[0])
    inter = build_inter_topology(n_atom=n_atom, n_res=n_res, n_anchor=n_anchor, mode=str(args.inter_mode))
    ar_map = build_anchor_res_mapping(anchor_pos, prot["prot_res_pos"])

    graph: Dict[str, Any] = {}
    graph.update(prot)
    graph.update(lig)
    graph["anchor_pos"] = anchor_pos.astype(np.float32)
    graph["anchor_feat"] = anchor_feat.astype(np.float32)
    graph.update(inter)
    graph.update(ar_map)
    graph["n_atom"] = n_atom
    graph["n_res"] = n_res
    graph["n_anchor"] = n_anchor

    meta = {
        "complex_id": complex_id,
        "graph_version": "inmemory_infer_v1_training_aligned",
        "input_protein_pdb": str(pdb_path),
        "input_ligand": "csv_row",
        "anchor_method": "pocketanchor",
        "anchor_stats": anchor_stats,
        "source_root_name": "csv_inmemory",
        "source_cache_root": "inmemory_no_cache",
    }
    qc = {
        "ok": True,
        "code": "OK_INMEMORY_INFERENCE",
        "message": "",
        "n_atom": n_atom,
        "n_res": n_res,
        "n_anchor": n_anchor,
        "proj_rmsd": 0.0,
        "rigid_only_rmsd": 0.0,
    }
    return graph, meta, qc


def _prefix_attach(graph: Dict[str, Any], payload: Dict[str, Any], *, prefix: str = "sidecar_") -> None:
    for k, v in payload.items():
        if k in {"complex_id"}:
            continue
        out_k = f"{prefix}{k}"
        if out_k not in graph:
            graph[out_k] = v


def _attach_energy_sidecar_in_memory(graph: Dict[str, Any], pdb_path: str, ligand_mol: Chem.Mol, args: argparse.Namespace) -> None:
    lig = b_energy.ligand_params_from_mol_aligned(ligand_mol, graph)
    prot = b_energy.protein_sites_from_pdb_aligned(str(pdb_path), graph)
    payload = {**lig, **prot}
    _prefix_attach(graph, payload)


def _build_protein_atom_static_in_memory(graph: Dict[str, Any], pdb_path: str, *, keep_h: bool = False) -> Dict[str, Any]:
    prot_res_ids, graph_res_map = b_static._build_graph_residue_maps(graph)
    atoms = b_static._parse_aligned_pdb_atoms(str(pdb_path), graph_res_map=graph_res_map, keep_h=bool(keep_h))
    by_serial, by_res_atom, residue_atom_name_to_idx = b_static._build_atom_index_maps(atoms)
    rd_bonds, rd_order, rd_aromatic, match_rate, rd_ok = b_static._rdkit_bonds_from_pdb(
        pdb_path=str(pdb_path), atoms=atoms, by_serial=by_serial, by_res_atom=by_res_atom, keep_h=bool(keep_h)
    )
    tmpl_bonds = b_static._template_bonds(atoms, residue_atom_name_to_idx)
    bond_index, bond_order, bond_aromatic, n_template_added = b_static._merge_bonds(rd_bonds, rd_order, rd_aromatic, tmpl_bonds)

    pos = np.stack([a.pos for a in atoms], axis=0).astype(np.float32) if atoms else np.zeros((0, 3), dtype=np.float32)
    atom_name = [a.atom_name for a in atoms]
    atom_elem = [a.element for a in atoms]
    atom_serial = np.asarray([a.serial for a in atoms], dtype=np.int32)
    atom_res_index = np.asarray([a.res_index for a in atoms], dtype=np.int32)
    atom_resname = [a.resname for a in atoms]
    atom_chain = [a.chain for a in atoms]
    atom_resseq = np.asarray([a.resseq for a in atoms], dtype=np.int32)
    atom_icode = [a.icode for a in atoms]
    atom_altloc = [a.altloc for a in atoms]
    atom_occ = np.asarray([a.occupancy for a in atoms], dtype=np.float32)
    atom_is_backbone = np.asarray([1 if a.atom_name in b_static.BACKBONE_ATOMS else 0 for a in atoms], dtype=np.uint8)
    atom_is_sidechain = np.asarray([0 if a.atom_name in b_static.BACKBONE_ATOMS else 1 for a in atoms], dtype=np.uint8)
    atom_is_heavy = np.asarray([0 if b_static._norm_element(a.element) == "H" else 1 for a in atoms], dtype=np.uint8)

    feat_rows: List[np.ndarray] = []
    atom_is_donor: List[int] = []
    atom_is_acceptor: List[int] = []
    atom_charge: List[float] = []
    atom_vdw_r: List[float] = []
    atom_vdw_eps: List[float] = []
    for a, bb, sc in zip(atoms, atom_is_backbone, atom_is_sidechain):
        f, d, ac, chg, vr, ve = b_static._build_atom_feat(a.resname, a.atom_name, a.element, bool(bb), bool(sc))
        feat_rows.append(f)
        atom_is_donor.append(int(d))
        atom_is_acceptor.append(int(ac))
        atom_charge.append(float(chg))
        atom_vdw_r.append(float(vr))
        atom_vdw_eps.append(float(ve))
    atom_feat = np.stack(feat_rows, axis=0).astype(np.float32) if feat_rows else np.zeros((0, 18), dtype=np.float32)
    atom_count, atom_ptr, cb_pos, sc_centroid, sc_count = b_static._build_residue_summary(
        atoms=atoms,
        n_res=len(prot_res_ids),
        atom_res_index=atom_res_index,
        atom_is_backbone=atom_is_backbone,
        atom_is_heavy=atom_is_heavy,
    )

    return {
        "protein_atom_static_version": b_static.STATIC_VERSION,
        "prot_res_ids": prot_res_ids,
        "prot_res_ids_sha1": b_static._sha1_str_list(prot_res_ids),
        "prot_atom_pos": pos,
        "prot_atom_feat": atom_feat,
        "prot_atom_name": atom_name,
        "prot_atom_element": atom_elem,
        "prot_atom_serial": atom_serial,
        "prot_atom_chain": atom_chain,
        "prot_atom_resseq": atom_resseq,
        "prot_atom_icode": atom_icode,
        "prot_atom_altloc": atom_altloc,
        "prot_atom_occupancy": atom_occ,
        "prot_atom_resname": atom_resname,
        "prot_atom_res_index": atom_res_index,
        "prot_atom_is_backbone": atom_is_backbone,
        "prot_atom_is_sidechain": atom_is_sidechain,
        "prot_atom_is_heavy": atom_is_heavy,
        "prot_atom_is_donor": np.asarray(atom_is_donor, dtype=np.uint8),
        "prot_atom_is_acceptor": np.asarray(atom_is_acceptor, dtype=np.uint8),
        "prot_atom_charge": np.asarray(atom_charge, dtype=np.float32),
        "prot_atom_vdw_r": np.asarray(atom_vdw_r, dtype=np.float32),
        "prot_atom_vdw_eps": np.asarray(atom_vdw_eps, dtype=np.float32),
        "prot_atom_bond_index": bond_index,
        "prot_atom_bond_order": bond_order.astype(np.float32),
        "prot_atom_bond_is_aromatic": bond_aromatic.astype(np.uint8),
        "prot_res_atom_count": atom_count,
        "prot_res_atom_ptr": atom_ptr,
        "prot_res_cb_pos": cb_pos,
        "prot_res_sc_centroid": sc_centroid,
        "prot_res_sc_heavy_count": sc_count,
        "_rdkit_atom_match_rate": float(match_rate),
        "_rdkit_bond_ok": bool(rd_ok),
        "_n_template_bond_added": int(n_template_added),
    }


def _attach_protein_atom_static_in_memory(graph: Dict[str, Any], pdb_path: str, args: argparse.Namespace) -> Dict[str, Any]:
    static = _build_protein_atom_static_in_memory(graph, pdb_path, keep_h=bool(args.keep_protein_h))
    _prefix_attach(graph, static)
    return static


def _build_inference_flex_sidecar_in_memory(
    graph: Dict[str, Any],
    static: Dict[str, Any],
    ligand_mol: Chem.Mol,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    graph_res_ids = [str(x) for x in b_flex._as_list(graph["prot_res_ids"])]
    static_res_ids = [str(x) for x in b_flex._as_list(static["prot_res_ids"])]
    if graph_res_ids != static_res_ids:
        raise ValueError("protein atom static prot_res_ids mismatch graph prot_res_ids")
    n_res = len(graph_res_ids)
    atom_pos = np.asarray(static["prot_atom_pos"], dtype=np.float32)
    atom_name = [str(x) for x in b_flex._as_list(static["prot_atom_name"])]
    atom_elem = [str(x) for x in b_flex._as_list(static["prot_atom_element"])]
    atom_res_index = np.asarray(static["prot_atom_res_index"], dtype=np.int32)
    atom_is_backbone = np.asarray(static["prot_atom_is_backbone"], dtype=np.uint8)
    atom_is_sidechain = np.asarray(static["prot_atom_is_sidechain"], dtype=np.uint8)
    atom_is_heavy = np.asarray(static["prot_atom_is_heavy"], dtype=np.uint8)
    bond_index = np.asarray(static["prot_atom_bond_index"], dtype=np.int64)
    bond_order = np.asarray(static["prot_atom_bond_order"], dtype=np.float32)
    bond_aromatic = np.asarray(static.get("prot_atom_bond_is_aromatic", np.zeros((bond_order.shape[0],), dtype=np.uint8)), dtype=np.uint8)

    lig_pos_all = _ligand_coords(ligand_mol)
    heavy = np.asarray([a.GetAtomicNum() > 1 for a in ligand_mol.GetAtoms()], dtype=bool)
    lig_heavy_pos = lig_pos_all[heavy] if bool(heavy.any()) else lig_pos_all
    if lig_heavy_pos.shape[0] == 0:
        lig_heavy_pos = np.zeros((1, 3), dtype=np.float32)

    adj = b_flex._build_adjacency(n_atom=int(atom_pos.shape[0]), bond_index=bond_index)
    name_maps, idx_maps = b_flex._residue_atom_maps(static)
    disulfide_mask = b_flex._detect_disulfide(static)

    res_min_sc_dist = np.full((n_res,), float(getattr(b_flex, "FILL_DIST", 1e6)), dtype=np.float32)
    res_has_template_chi = np.zeros((n_res,), dtype=np.uint8)
    res_has_valid_chi = np.zeros((n_res,), dtype=np.uint8)
    res_nchi_template = np.zeros((n_res,), dtype=np.int32)
    res_nchi_valid = np.zeros((n_res,), dtype=np.int32)
    res_excluded_special = np.zeros((n_res,), dtype=np.uint8)
    res_flex_core = np.zeros((n_res,), dtype=np.uint8)
    res_flex_outer = np.zeros((n_res,), dtype=np.uint8)
    per_res_entries: List[List[Any]] = []

    for ri in range(n_res):
        resname = graph_res_ids[ri].split(":")[-1]
        res_nchi_template[ri] = int(len(b_flex.CHI_TEMPLATES.get(resname, [])))
        res_has_template_chi[ri] = 1 if res_nchi_template[ri] > 0 else 0
        atom_idx = idx_maps[ri] if ri < len(idx_maps) else []
        if atom_idx:
            sc_idx = [i for i in atom_idx if bool(atom_is_sidechain[i]) and bool(atom_is_heavy[i])]
            if sc_idx:
                sc_pos = atom_pos[np.asarray(sc_idx, dtype=np.int64)]
                res_min_sc_dist[ri] = float(b_flex._pairwise_min_dist(sc_pos, lig_heavy_pos))
        if res_min_sc_dist[ri] <= float(args.flex_dist_core):
            res_flex_core[ri] = 1
        if res_min_sc_dist[ri] <= float(args.flex_dist_outer):
            res_flex_outer[ri] = 1
        special = False
        if bool(args.flex_exclude_pro) and resname == "PRO":
            special = True
        if bool(args.flex_exclude_disulfide_cys) and resname == "CYS" and bool(disulfide_mask[ri]):
            special = True
        if resname == "UNK":
            special = True
        res_excluded_special[ri] = 1 if special else 0
        entries = b_flex._instantiate_residue_chis(
            res_index_global=ri,
            res_index_local=-1,
            resname=resname,
            name_to_idx=name_maps[ri] if ri < len(name_maps) else {},
            atom_pos=atom_pos,
            adj=adj,
            lig_heavy_pos=lig_heavy_pos,
        )
        n_valid = int(sum(1 for e in entries if e.valid))
        res_nchi_valid[ri] = n_valid
        res_has_valid_chi[ri] = 1 if n_valid > 0 else 0
        per_res_entries.append(entries)

    base_mask = (res_has_valid_chi > 0) & (res_excluded_special == 0)
    mode = str(args.flex_selection_mode).lower().strip()
    if mode == "none":
        selected_mask = np.zeros((n_res,), dtype=bool)
    elif mode == "seed_distance":
        selected_mask = base_mask & (res_flex_outer > 0)
    elif mode == "all_valid":
        selected_mask = base_mask.copy()
    else:
        raise ValueError(f"Unknown --flex-selection-mode: {args.flex_selection_mode}")

    if int(args.flex_top_k) > 0 and int(selected_mask.sum()) > int(args.flex_top_k):
        cand_idx = np.where(selected_mask)[0]
        # If all_valid has no meaningful distances, preserve residue order; otherwise prioritize seed-distance.
        if mode == "all_valid":
            keep = cand_idx[: int(args.flex_top_k)]
        else:
            order = np.argsort(res_min_sc_dist[cand_idx], kind="stable")
            keep = cand_idx[order[: int(args.flex_top_k)]]
        selected_mask[:] = False
        selected_mask[keep] = True

    selected_res_global = np.where(selected_mask)[0].astype(np.int64)
    global_to_local_res = {int(r): i for i, r in enumerate(selected_res_global.tolist())}
    flex_res_resname = [graph_res_ids[int(i)].split(":")[-1] for i in selected_res_global.tolist()]

    # Include all atoms from selected residues, plus any atoms referenced by valid chi
    # axes/quads/groups.  Some builder versions include downstream atoms outside the
    # residue-local atom list; inference should expand the topology closure instead
    # of dropping the whole complex.
    flex_atom_global: List[int] = []
    for ri in selected_res_global.tolist():
        flex_atom_global.extend([int(x) for x in (idx_maps[int(ri)] if int(ri) < len(idx_maps) else [])])
        for e in per_res_entries[int(ri)]:
            if not bool(e.valid):
                continue
            flex_atom_global.extend([int(x) for x in getattr(e, "axis", [])])
            flex_atom_global.extend([int(x) for x in getattr(e, "quad", [])])
            flex_atom_global.extend([int(x) for x in getattr(e, "group", [])])
    flex_atom_global_arr = np.asarray(sorted(set(x for x in flex_atom_global if int(x) >= 0)), dtype=np.int64)
    g2l_atom = {int(g): i for i, g in enumerate(flex_atom_global_arr.tolist())}

    flex_atom_res_index_global = atom_res_index[flex_atom_global_arr].astype(np.int32) if flex_atom_global_arr.size > 0 else np.zeros((0,), dtype=np.int32)
    flex_atom_res_index_local = np.asarray([global_to_local_res.get(int(r), -1) for r in flex_atom_res_index_global.tolist()], dtype=np.int32)
    flex_res_closure_global = np.unique(flex_atom_res_index_global).astype(np.int64) if flex_atom_res_index_global.size > 0 else np.zeros((0,), dtype=np.int64)
    closure_to_local = {int(r): i for i, r in enumerate(flex_res_closure_global.tolist())}
    flex_atom_res_index_closure_local = np.asarray([closure_to_local.get(int(r), -1) for r in flex_atom_res_index_global.tolist()], dtype=np.int32)
    flex_atom_is_support_context = np.asarray([0 if int(r) in global_to_local_res else 1 for r in flex_atom_res_index_global.tolist()], dtype=np.uint8)

    flex_atom_local_bond, flex_atom_global_bond, flex_bond_order, flex_bond_aro = b_flex._induced_bond_subgraph(
        flex_atom_global_arr, bond_index, bond_order, bond_aromatic
    )

    chi_res_index: List[int] = []
    chi_res_local_index: List[int] = []
    chi_order: List[int] = []
    chi_valid: List[int] = []
    chi_quads: List[List[int]] = []
    chi_axes: List[List[int]] = []
    chi_group_size: List[int] = []
    chi_init_deg: List[float] = []
    chi_sym_class: List[str] = []
    chi_min_lig_dist: List[float] = []
    group_index: List[int] = []
    group_cid: List[int] = []
    chi_core_mask: List[int] = []
    chi_outer_mask: List[int] = []

    for ri in selected_res_global.tolist():
        local_ri = global_to_local_res[int(ri)]
        for e in per_res_entries[int(ri)]:
            if not bool(e.valid):
                continue
            cid = len(chi_res_index)
            chi_res_index.append(int(ri))
            chi_res_local_index.append(int(local_ri))
            chi_order.append(int(e.chi_order))
            chi_valid.append(1)
            chi_quads.append([int(x) for x in e.quad])
            chi_axes.append([int(x) for x in e.axis])
            chi_init_deg.append(float(e.init_deg))
            chi_sym_class.append(str(e.symmetry_class))
            chi_min_lig_dist.append(float(e.min_lig_dist))
            is_core = bool(e.valid) and float(e.min_lig_dist) <= float(args.flex_dist_core)
            is_outer = bool(e.valid) and float(e.min_lig_dist) <= float(args.flex_dist_outer)
            chi_core_mask.append(1 if is_core else 0)
            chi_outer_mask.append(1 if is_outer else 0)
            group_atoms = [int(x) for x in e.group]
            chi_group_size.append(len(group_atoms))
            for a in group_atoms:
                group_index.append(int(a))
                group_cid.append(int(cid))

    def _remap_vec(vals: Sequence[int], default: int = -1) -> List[int]:
        return [int(g2l_atom.get(int(x), default)) if int(x) >= 0 else default for x in vals]

    chi_axes_local = [_remap_vec(x) for x in chi_axes]
    chi_quads_local = [_remap_vec(x) for x in chi_quads]
    group_index_local = [int(g2l_atom.get(int(x), -1)) for x in group_index]
    if any(x < 0 for x in group_index_local):
        # Last-resort robustness: remove incomplete chi entries instead of failing
        # the entire complex.  The normal closure expansion above should make this rare.
        bad_chi = set(int(group_cid[i]) for i, x in enumerate(group_index_local) if int(x) < 0)
        keep_chi = [i for i in range(len(chi_res_index)) if i not in bad_chi]
        remap = {old_i: new_i for new_i, old_i in enumerate(keep_chi)}
        chi_res_index = [chi_res_index[i] for i in keep_chi]
        chi_res_local_index = [chi_res_local_index[i] for i in keep_chi]
        chi_order = [chi_order[i] for i in keep_chi]
        chi_valid = [chi_valid[i] for i in keep_chi]
        chi_quads = [chi_quads[i] for i in keep_chi]
        chi_axes = [chi_axes[i] for i in keep_chi]
        chi_group_size = [chi_group_size[i] for i in keep_chi]
        chi_init_deg = [chi_init_deg[i] for i in keep_chi]
        chi_sym_class = [chi_sym_class[i] for i in keep_chi]
        chi_min_lig_dist = [chi_min_lig_dist[i] for i in keep_chi]
        chi_core_mask = [chi_core_mask[i] for i in keep_chi]
        chi_outer_mask = [chi_outer_mask[i] for i in keep_chi]
        new_group_index, new_group_cid, new_group_index_local = [], [], []
        for gi0, cid0, gil0 in zip(group_index, group_cid, group_index_local):
            if int(cid0) in remap and int(gil0) >= 0:
                new_group_index.append(int(gi0))
                new_group_cid.append(int(remap[int(cid0)]))
                new_group_index_local.append(int(gil0))
        group_index, group_cid, group_index_local = new_group_index, new_group_cid, new_group_index_local
        print(f"[WARN][FLEX_TOPOLOGY] skipped {len(bad_chi)} incomplete chi entries with atoms outside closure", flush=True)

    active_mask = np.asarray(chi_valid, dtype=np.uint8)
    if mode == "none":
        active_mask[:] = 0

    return {
        "protein_flex_train_version": "inference_flex_topology_v1_training_schema",
        "prot_res_ids": graph_res_ids,
        "prot_res_ids_sha1": b_flex._sha1_str_list(graph_res_ids),
        "train_res_min_lig_sc_dist": res_min_sc_dist.astype(np.float32),
        "train_res_flex_mask_3p5A": res_flex_core.astype(np.uint8),
        "train_res_flex_mask_5A": res_flex_outer.astype(np.uint8),
        "train_res_flex_mask_final": selected_mask.astype(np.uint8),
        "train_res_has_template_chi": res_has_template_chi.astype(np.uint8),
        "train_res_has_valid_chi": res_has_valid_chi.astype(np.uint8),
        "train_res_nchi_template": res_nchi_template.astype(np.int32),
        "train_res_nchi_valid": res_nchi_valid.astype(np.int32),
        "train_res_excluded_special": res_excluded_special.astype(np.uint8),
        "train_res_is_disulfide_cys": disulfide_mask.astype(np.uint8),
        "flex_res_index_global": selected_res_global.astype(np.int64),
        "flex_res_index_local": np.arange(int(selected_res_global.size), dtype=np.int32),
        "flex_res_resname": flex_res_resname,
        "flex_res_min_lig_sc_dist": res_min_sc_dist[selected_res_global].astype(np.float32) if selected_res_global.size else np.zeros((0,), dtype=np.float32),
        "flex_res_nchi_valid": res_nchi_valid[selected_res_global].astype(np.int32) if selected_res_global.size else np.zeros((0,), dtype=np.int32),
        "flex_res_closure_index_global": flex_res_closure_global.astype(np.int64),
        "flex_res_closure_index_local": np.arange(int(flex_res_closure_global.size), dtype=np.int32),
        "flex_res_closure_is_selected": np.asarray([1 if int(r) in global_to_local_res else 0 for r in flex_res_closure_global.tolist()], dtype=np.uint8),
        "flex_atom_index_global": flex_atom_global_arr.astype(np.int64),
        "flex_atom_index_local": np.arange(int(flex_atom_global_arr.size), dtype=np.int32),
        "flex_atom_pos": atom_pos[flex_atom_global_arr].astype(np.float32) if flex_atom_global_arr.size else np.zeros((0, 3), dtype=np.float32),
        "flex_atom_name": [atom_name[int(i)] for i in flex_atom_global_arr.tolist()],
        "flex_atom_element": [atom_elem[int(i)] for i in flex_atom_global_arr.tolist()],
        "flex_atom_res_index_global": flex_atom_res_index_global.astype(np.int32),
        "flex_atom_res_index_local": flex_atom_res_index_local.astype(np.int32),
        "flex_atom_res_index_closure_local": flex_atom_res_index_closure_local.astype(np.int32),
        "flex_atom_is_support_context": flex_atom_is_support_context.astype(np.uint8),
        "flex_atom_is_backbone": atom_is_backbone[flex_atom_global_arr].astype(np.uint8) if flex_atom_global_arr.size else np.zeros((0,), dtype=np.uint8),
        "flex_atom_is_sidechain": atom_is_sidechain[flex_atom_global_arr].astype(np.uint8) if flex_atom_global_arr.size else np.zeros((0,), dtype=np.uint8),
        "flex_atom_bond_index_local": flex_atom_local_bond.astype(np.int64),
        "flex_atom_bond_index_global": flex_atom_global_bond.astype(np.int64),
        "flex_atom_bond_order": flex_bond_order.astype(np.float32),
        "flex_atom_bond_is_aromatic": flex_bond_aro.astype(np.uint8),
        "prot_chi_res_index": np.asarray(chi_res_index, dtype=np.int32),
        "prot_chi_res_local_index": np.asarray(chi_res_local_index, dtype=np.int32),
        "prot_chi_order": np.asarray(chi_order, dtype=np.int8),
        "prot_chi_valid": np.asarray(chi_valid, dtype=np.uint8),
        "prot_chi_dihedral_quads": np.asarray(chi_quads, dtype=np.int64) if chi_quads else np.zeros((0, 4), dtype=np.int64),
        "prot_chi_axis_bonds": np.asarray(chi_axes, dtype=np.int64) if chi_axes else np.zeros((0, 2), dtype=np.int64),
        "prot_chi_group_index": np.asarray(group_index, dtype=np.int64),
        "prot_chi_group_cid": np.asarray(group_cid, dtype=np.int64),
        "prot_chi_group_size": np.asarray(chi_group_size, dtype=np.int32),
        "prot_chi_dihedral_quads_local": np.asarray(chi_quads_local, dtype=np.int64) if chi_quads_local else np.zeros((0, 4), dtype=np.int64),
        "prot_chi_axis_bonds_local": np.asarray(chi_axes_local, dtype=np.int64) if chi_axes_local else np.zeros((0, 2), dtype=np.int64),
        "prot_chi_group_index_local": np.asarray(group_index_local, dtype=np.int64),
        "prot_chi_init_deg": np.asarray(chi_init_deg, dtype=np.float32),
        "prot_chi_symmetry_class": chi_sym_class,
        "train_chi_min_lig_dist": np.asarray(chi_min_lig_dist, dtype=np.float32),
        "train_chi_active_mask": active_mask.astype(np.uint8),
        "train_chi_core_mask": np.asarray(chi_core_mask, dtype=np.uint8),
        "train_chi_outer_mask": np.asarray(chi_outer_mask, dtype=np.uint8),
    }


def _attach_flex_sidecar_in_memory(graph: Dict[str, Any], static: Dict[str, Any], ligand_mol: Chem.Mol, args: argparse.Namespace) -> Dict[str, Any]:
    flex = _build_inference_flex_sidecar_in_memory(graph, static, ligand_mol, args)
    _prefix_attach(graph, flex)
    return flex


def _generate_rdkit_pool_compat(ligand_mol: Chem.Mol, args: argparse.Namespace):
    """Call scripts/build_rdkit_torsion_sidecar.py::_generate_rdkit_pool across project versions.

    The training project has had two signatures:
      old: returns (pool_mol, conf_ids, energies, sources) and does not accept
           max_attempts / energy_window / include_input;
      new: may accept these newer kwargs and may return (conf_ids, energies, sources).

    This wrapper only passes kwargs supported by the installed builder, and always
    returns (pool_mol, conf_ids, energies, sources).
    """
    fn = b_rdkit._generate_rdkit_pool
    sig = inspect.signature(fn)
    candidate_kwargs = {
        "n_confs": int(args.rdkit_n_confs),
        "seed": int(args.seed),
        "prune_rms_thresh": float(args.rdkit_prune_rms_thresh),
        "max_attempts": int(args.rdkit_max_attempts),
        "ff_mode": str(args.rdkit_ff_mode),
        "max_ff_iters": int(args.rdkit_max_ff_iters),
        "keep_top_k": int(args.rdkit_keep_top_k),
        "energy_window": float(args.rdkit_energy_window),
        "include_input": bool(args.rdkit_include_input),
    }
    kwargs = {k: v for k, v in candidate_kwargs.items() if k in sig.parameters}
    out = fn(ligand_mol, **kwargs)

    if isinstance(out, tuple) and len(out) == 4:
        pool_mol, conf_ids, energies, sources = out
    elif isinstance(out, tuple) and len(out) == 3:
        pool_mol = ligand_mol
        conf_ids, energies, sources = out
    elif isinstance(out, tuple) and len(out) == 2:
        pool_mol = ligand_mol
        conf_ids, energies = out
        sources = ["rdkit"] * len(conf_ids)
    else:
        raise RuntimeError(
            f"Unsupported _generate_rdkit_pool return format: "
            f"type={type(out)} len={len(out) if isinstance(out, tuple) else 'NA'}"
        )

    conf_ids = [int(x) for x in (conf_ids or [])]
    energies = list(energies or [])
    sources = list(sources or [])
    if len(energies) < len(conf_ids):
        energies += [None] * (len(conf_ids) - len(energies))
    if len(sources) < len(conf_ids):
        sources += ["rdkit"] * (len(conf_ids) - len(sources))
    return pool_mol, conf_ids, energies, sources


def _rdkit_pool_coords_array(pool_mol: Chem.Mol, conf_ids: Sequence[int], expected_n_atoms: int) -> Tuple[np.ndarray, List[int], List[int]]:
    coords: List[np.ndarray] = []
    kept_ids: List[int] = []
    kept_source_indices: List[int] = []
    for source_idx, cid in enumerate(conf_ids):
        try:
            arr = _ligand_coords_from_conf(pool_mol, int(cid)).astype(np.float32, copy=False)
        except Exception:
            continue
        if arr.shape != (int(expected_n_atoms), 3):
            continue
        if not np.isfinite(arr).all():
            continue
        coords.append(arr.copy())
        kept_ids.append(int(cid))
        kept_source_indices.append(int(source_idx))
    if not coords:
        return np.zeros((0, int(expected_n_atoms), 3), dtype=np.float32), [], []
    return np.stack(coords, axis=0).astype(np.float32, copy=False), kept_ids, kept_source_indices


def _attach_rdkit_torsion_sidecar_in_memory(graph: Dict[str, Any], ligand_mol: Chem.Mol, args: argparse.Namespace) -> None:
    rot = _as_numpy(graph.get("rotatable_bonds", np.zeros((0, 2), dtype=np.int64)), dtype=np.int64).reshape(-1, 2)
    quads = _as_numpy(graph.get("torsion_dihedral_quads", np.zeros((0, 4), dtype=np.int64)), dtype=np.int64).reshape(-1, 4)
    T = int(rot.shape[0])
    coords_mode = str(getattr(args, "rdkit_start_coords_mode", "auto") or "auto").lower().strip()
    want_full_coords = coords_mode in ("auto", "full_coords")
    pool_mol = ligand_mol
    conf_ids: List[int] = []
    energies: List[Optional[float]] = []
    sources: List[str] = []
    rdkit_pool_error = ""
    if T > 0 or want_full_coords:
        try:
            pool_mol, conf_ids, energies, sources = _generate_rdkit_pool_compat(ligand_mol, args)
        except Exception as e:
            rdkit_pool_error = f"{type(e).__name__}: {e}"
            pool_mol, conf_ids, energies, sources = ligand_mol, [], [], []
    pool_coords, pool_coord_conf_ids, pool_coord_source_indices = (
        _rdkit_pool_coords_array(pool_mol, conf_ids, ligand_mol.GetNumAtoms())
        if want_full_coords else
        (np.zeros((0, ligand_mol.GetNumAtoms(), 3), dtype=np.float32), [], [])
    )
    if conf_ids:
        weights = b_rdkit._make_weights(energies, temperature=float(args.rdkit_weight_temperature))
        conf_energy = np.asarray([float(e) if e is not None and math.isfinite(float(e)) else np.nan for e in energies], dtype=np.float32)
    else:
        weights = np.zeros((0,), dtype=np.float32)
        conf_energy = np.zeros((0,), dtype=np.float32)
        sources = []
    if T == 0:
        # No rotatable bonds: build a version-compatible empty RDKit torsion sidecar
        # directly.  We still keep optional full RDKit conformer coordinates so
        # rigid/ring-heavy ligands are not forced to use only the first seed shape.
        payload = {
            "rdkit_torsion_version": "inmemory_inference_v1_no_rotatable_bonds",
            "rotatable_bonds": rot.astype(np.int64),
            "torsion_dihedral_quads": quads.astype(np.int64),
            # Name kept training-aligned; for inference this is not a crystal label.
            "theta_crystal_rad": np.zeros((0,), dtype=np.float32),
            "theta_crystal_valid": np.zeros((0,), dtype=np.uint8),
            "theta_rdkit_pool_rad": np.zeros((0, 0), dtype=np.float32),
            "theta_valid_mask": np.zeros((0, 0), dtype=np.uint8),
            "conf_weight": weights.astype(np.float32),
            "conf_energy": conf_energy.astype(np.float32),
            "conf_source": [str(x) for x in sources],
            "rdkit_pool_coords": pool_coords.astype(np.float32),
            "rdkit_pool_coord_conf_id": np.asarray(pool_coord_conf_ids, dtype=np.int64),
            "rdkit_pool_coord_source_index": np.asarray(pool_coord_source_indices, dtype=np.int64),
            "rdkit_pool_error": rdkit_pool_error,
            "_fallback_reason": "no_rotatable_bonds",
        }
        _prefix_attach(graph, payload)
        return
    theta_input, valid_input = b_rdkit._compute_theta_single(ligand_mol, quads)
    if conf_ids:
        theta_pool, theta_mask = b_rdkit._compute_theta_matrix(pool_mol, conf_ids, quads)
    else:
        theta_pool = np.zeros((0, T), dtype=np.float32)
        theta_mask = np.zeros((0, T), dtype=np.uint8)
    payload = {
        "rdkit_torsion_version": "inmemory_inference_v1_training_schema",
        "rotatable_bonds": rot.astype(np.int64),
        "torsion_dihedral_quads": quads.astype(np.int64),
        # Name kept training-aligned; content is input conformer torsion, not a crystal supervision target.
        "theta_crystal_rad": theta_input.astype(np.float32),
        "theta_crystal_valid": valid_input.astype(np.uint8),
        "theta_rdkit_pool_rad": theta_pool.astype(np.float32),
        "theta_valid_mask": theta_mask.astype(np.uint8),
        "conf_weight": weights.astype(np.float32),
        "conf_energy": conf_energy.astype(np.float32),
        "conf_source": [str(x) for x in sources],
        "rdkit_pool_coords": pool_coords.astype(np.float32),
        "rdkit_pool_coord_conf_id": np.asarray(pool_coord_conf_ids, dtype=np.int64),
        "rdkit_pool_coord_source_index": np.asarray(pool_coord_source_indices, dtype=np.int64),
        "rdkit_pool_error": rdkit_pool_error,
    }
    _prefix_attach(graph, payload)

def _make_empty_interaction_sidecar(graph: Dict[str, Any], type_dim: int = 16) -> None:
    # PLIP-derived interaction sidecar fields are training-supervision fields.
    # In strict blind inference they MUST remain empty to avoid leaking crystal-pose
    # information. We only preserve checkpoint-compatible tensor schema; the model
    # still constructs online candidate ligand-residue pairs internally from the
    # current generated pose in build_local_flex_selection().
    graph.setdefault("sidecar_pair_index", np.zeros((2, 0), dtype=np.int64))
    graph.setdefault("sidecar_pair_type_bits", np.zeros((0,), dtype=np.int64))
    graph.setdefault("sidecar_pair_type_mask", np.zeros((0, int(type_dim)), dtype=np.uint8))
    graph.setdefault("sidecar_pair_min_dist", np.zeros((0,), dtype=np.float32))
    graph.setdefault("sidecar_pair_conf", np.zeros((0,), dtype=np.float32))
    graph.setdefault("sidecar_inst_type_id", np.zeros((0,), dtype=np.int64))
    graph.setdefault("sidecar_inst_res_index", np.zeros((0,), dtype=np.int64))
    graph.setdefault("sidecar_inst_pair_ids", [])
    graph.setdefault("sidecar_inst_distance", np.zeros((0,), dtype=np.float32))
    graph.setdefault("sidecar_inst_angle", np.zeros((0,), dtype=np.float32))
    graph.setdefault("sidecar_inst_angle2", np.zeros((0,), dtype=np.float32))
    graph.setdefault("sidecar_inst_offset", np.zeros((0,), dtype=np.float32))


def _attach_esm_sidecar_in_memory(graph: Dict[str, Any], embedder: Any, out_dtype: str = "fp16") -> None:
    chain_order, chain_to_idx = b_esm._make_chain_index(graph)
    resnames = b_esm._as_list(graph.get("prot_res_resname", []))
    n_res = int(len(b_esm._as_list(graph.get("prot_res_ids", []))))
    if int(getattr(embedder, "dim", 0) or 0) <= 0:
        test = embedder.embed("A")
        dim = int(test.dim)
    else:
        dim = int(embedder.dim)
    dtype = torch.float16 if str(out_dtype).lower() == "fp16" else torch.float32
    out = torch.zeros((n_res, dim), dtype=dtype)
    for ch in chain_order:
        idxs = chain_to_idx[ch]
        seq = b_esm._build_chain_seq(resnames=resnames, idxs=idxs)
        emb = embedder.embed(seq).emb
        if emb.shape[0] != len(idxs):
            raise RuntimeError(f"ESM output length mismatch for chain={ch}: got={emb.shape[0]} expect={len(idxs)}")
        out[idxs] = emb.to(dtype=dtype)
    graph["sidecar_esm_res_emb"] = out


def _tensorize_and_canonicalize_graph(graph: Dict[str, Any]) -> Dict[str, Any]:
    g: Dict[str, Any] = {}
    for k, v in graph.items():
        if isinstance(v, (str, bytes, dict, list)) and not torch.is_tensor(v):
            g[k] = v
        else:
            g[k] = _to_tensor(v)
    return _canonicalize_torsion(g)


def build_inference_item_in_memory(row: CsvInputRow, args: argparse.Namespace, embedder: Any = None) -> Tuple[Any, Chem.Mol, str, Dict[str, Any]]:
    seed = int(args.seed) + _stable_int_hash(row.complex_id)
    raw_pdb_path = _resolve_protein_pdb(row.protein_input, args)
    pdb_path, protein_clean_metrics = _clean_protein_pdb_to_runtime_file(raw_pdb_path, row.complex_id, args)
    ligand_input_kind = _ligand_input_kind(row.ligand_input)
    ligand_mol = _load_ligand(row.ligand_input, seed=seed, args=args)
    graph, meta, qc = _build_base_graph_in_memory(row.complex_id, pdb_path, ligand_mol, args)
    meta.update({
        "input_protein_pdb_raw": str(raw_pdb_path),
        "input_protein_pdb": str(pdb_path),
        "input_ligand": str(row.ligand_input),
        "ligand_input_kind": str(ligand_input_kind),
        "ref_ligand_input": str(row.ref_ligand_input or ""),
        "source_row_id": str(row.source_row_id or _row_artifact_id(row.row_index, row.ligand_input, row.protein_input)),
        "source_csv_row_i": int(row.row_index),
        "source_csv_complex_id": str(row.input_complex_id or row.complex_id),
        "resolved_complex_id": str(row.complex_id),
    })
    qc.update(protein_clean_metrics)

    if bool(args.use_energy_sidecar):
        _attach_energy_sidecar_in_memory(graph, pdb_path, ligand_mol, args)
    static: Dict[str, Any] = {}
    if bool(args.use_protein_atom_static) or bool(args.use_flex_sidecar):
        static = _attach_protein_atom_static_in_memory(graph, pdb_path, args)
    if bool(args.use_flex_sidecar):
        _attach_flex_sidecar_in_memory(graph, static, ligand_mol, args)
    if bool(args.use_rdkit_torsion_sidecar):
        _attach_rdkit_torsion_sidecar_in_memory(graph, ligand_mol, args)
    if bool(args.use_interaction_sidecar_schema):
        _make_empty_interaction_sidecar(graph, type_dim=int(args.max_interaction_types))
    if bool(args.use_esm_sidecar):
        if embedder is None:
            raise RuntimeError("ESM sidecar requested but embedder is None")
        _attach_esm_sidecar_in_memory(graph, embedder, out_dtype=str(args.esm_out_dtype))

    g = _tensorize_and_canonicalize_graph(graph)
    item = CacheGraph(complex_id=row.complex_id, graph=g, meta=meta, qc=qc)
    aux = {
        "protein_pdb": pdb_path,
        "protein_pdb_raw": raw_pdb_path,
        "ligand_input": row.ligand_input,
        "protein_input": row.protein_input,
        "ref_ligand_input": row.ref_ligand_input or "",
        "row_index": row.row_index,
        "source_row_id": str(row.source_row_id or _row_artifact_id(row.row_index, row.ligand_input, row.protein_input)),
        "source_csv_row_i": int(row.row_index),
        "source_csv_complex_id": str(row.input_complex_id or row.complex_id),
        "resolved_complex_id": str(row.complex_id),
        **protein_clean_metrics,
    }
    return item, ligand_mol, pdb_path, aux


# -----------------------------------------------------------------------------
# Model loading
# -----------------------------------------------------------------------------

def _load_training_cfg(ckpt_path: str, ckpt_cfg: Any) -> Dict[str, Any]:
    merged: Dict[str, Any] = {}
    if isinstance(ckpt_cfg, dict):
        merged.update(ckpt_cfg)
    else:
        try:
            merged.update(vars(ckpt_cfg))
        except Exception:
            pass
    args_json = Path(ckpt_path).resolve().parent / "args.json"
    if args_json.exists():
        try:
            data = json.loads(args_json.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                # args.json wins because this project often records the full CLI there.
                merged.update(data)
        except Exception:
            pass
    return merged




def _infer_max_interaction_types_from_state(state: Dict[str, torch.Tensor]) -> Optional[int]:
    """Infer interaction type vocabulary size from a checkpoint state_dict.

    Older checkpoints in this project used 14 PLIP/interaction classes, while newer
    code paths may default to 16.  This value affects both the model config and the
    empty inference interaction sidecar schema, so it must be checkpoint-driven.
    """
    if not isinstance(state, dict):
        return None
    candidates = [
        "flex_branch.pair_type_head.3.bias",
        "module.flex_branch.pair_type_head.3.bias",
        "flex_branch.inst_type_emb.weight",
        "module.flex_branch.inst_type_emb.weight",
    ]
    vals: List[int] = []
    for k in candidates:
        v = state.get(k)
        if torch.is_tensor(v) and v.ndim >= 1:
            vals.append(int(v.shape[0]))
    vals = [x for x in vals if x > 0]
    if not vals:
        return None
    # Prefer the smallest consistent value if both pair head and embedding exist.
    # In normal checkpoints these are equal.
    return int(min(vals))


def _infer_max_interaction_types_from_ckpt_file(ckpt_path: str) -> Optional[int]:
    try:
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(ckpt_path, map_location="cpu")
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        return _infer_max_interaction_types_from_state(state)
    except Exception as e:
        print(f"[WARN][CKPT] could not infer max_interaction_types from checkpoint: {e}", flush=True)
        return None


def _apply_ckpt_interaction_schema_to_args(args: argparse.Namespace, ckpt_path: str) -> None:
    mit = _infer_max_interaction_types_from_ckpt_file(ckpt_path)
    if mit is None:
        return
    old = int(getattr(args, "max_interaction_types", mit))
    if old != int(mit):
        print(f"[CKPT] overriding --max-interaction-types {old} -> {int(mit)} from checkpoint interaction heads", flush=True)
        args.max_interaction_types = int(mit)


def _ensure_item_interaction_schema_dim(item: Any, type_dim: int) -> None:
    """Mutate an already-built CacheGraph-like item if its empty pair mask dim is stale."""
    g = getattr(item, "graph", None)
    if not isinstance(g, dict):
        return
    m = g.get("sidecar_pair_type_mask", None)
    if m is not None:
        try:
            cur = int(m.shape[1]) if len(m.shape) == 2 else None
        except Exception:
            cur = None
        if cur != int(type_dim):
            g["sidecar_pair_type_mask"] = np.zeros((0, int(type_dim)), dtype=np.uint8)


def _normalize_ckpt_state_keys(state: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Return a CPU state_dict with any DDP 'module.' prefix stripped for schema inference."""
    if not isinstance(state, dict):
        return {}
    out: Dict[str, torch.Tensor] = {}
    for k, v in state.items():
        kk = str(k)
        if kk.startswith("module."):
            kk = kk[7:]
        out[kk] = v
    return out


def _infer_ckpt_arch_schema_from_state(state: Dict[str, torch.Tensor]) -> Dict[str, int]:
    """Infer architecture-critical dimensions directly from checkpoint tensors.

    This is stricter than inferring dimensions from the inference batch. The checkpoint
    decides the model schema; the in-memory graph must then be validated against it.
    """
    st = _normalize_ckpt_state_keys(state)
    schema: Dict[str, int] = {}

    def shape(k: str):
        v = st.get(k)
        return tuple(v.shape) if torch.is_tensor(v) else None

    shp = shape("backbone.atom_embed.0.weight")
    if shp and len(shp) == 2:
        schema["hidden"] = int(shp[0])
        schema["atom_feat_dim"] = int(shp[1])
    shp = shape("backbone.anchor_embed.0.weight")
    if shp and len(shp) == 2:
        schema["anchor_feat_dim"] = int(shp[1])
    shp = shape("backbone.res_embed.weight")
    if shp and len(shp) == 2:
        schema["hidden"] = int(shp[0])
        schema["res_feat_dim"] = int(shp[1])
    shp = shape("backbone.time_proj.0.weight")
    if shp and len(shp) == 2:
        schema["time_dim"] = int(shp[1])
    shp = shape("flex_branch.pair_type_head.3.bias")
    if shp and len(shp) >= 1:
        schema["max_interaction_types"] = int(shp[0])
    shp2 = shape("flex_branch.inst_type_emb.weight")
    if shp2 and len(shp2) >= 1:
        if "max_interaction_types" in schema and int(schema["max_interaction_types"]) != int(shp2[0]):
            raise RuntimeError(
                f"Checkpoint interaction schema conflict: pair_type_head={schema['max_interaction_types']} "
                f"but inst_type_emb={int(shp2[0])}"
            )
        schema["max_interaction_types"] = int(shp2[0])
    shp = shape("flex_branch.prot_atom_proj.weight")
    if shp and len(shp) == 2:
        schema["prot_atom_feat_dim"] = int(shp[1])
    else:
        schema["prot_atom_feat_dim"] = 0
    return schema


def _infer_ckpt_arch_schema_from_file(ckpt_path: str) -> Dict[str, int]:
    try:
        try:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(ckpt_path, map_location="cpu")
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        return _infer_ckpt_arch_schema_from_state(state)
    except Exception as e:
        print(f"[WARN][CKPT] could not infer strict architecture schema from checkpoint: {e}", flush=True)
        return {}


def _apply_ckpt_arch_schema_to_args(args: argparse.Namespace, ckpt_path: str) -> None:
    schema = _infer_ckpt_arch_schema_from_file(ckpt_path)
    setattr(args, "ckpt_arch_schema", schema)
    if not schema:
        return
    if "max_interaction_types" in schema:
        old = int(getattr(args, "max_interaction_types", schema["max_interaction_types"]))
        new = int(schema["max_interaction_types"])
        if old != new:
            print(f"[CKPT] overriding --max-interaction-types {old} -> {new} from checkpoint schema", flush=True)
            args.max_interaction_types = new
    print(f"[CKPT][SCHEMA] {json.dumps(schema, ensure_ascii=False, sort_keys=True)}", flush=True)


def _print_inference_field_policy(args: argparse.Namespace) -> None:
    policy = {
        "model_inputs_static": [
            "lig_atom_feat/bonds/torsion_topology",
            "protein-only prot_res graph",
            "anchor graph",
            "ESM residue embeddings when checkpoint res_feat_dim includes ESM",
            "energy/physchem ligand and protein-site fields",
            "protein atom coordinates/topology if flex branch needs them",
            "protein flex topology and chi init angles",
            "RDKit conformer pool for ligand initialization/diagnostics",
        ],
        "model_inputs_dynamic": [
            "lig_atom_pos_t",
            "time t",
            "flex_atom_pos_t / chi_t / chi_enable_mask when protein update is enabled",
            "dynamic prot_res_pos_t / prot_atom_pos_t / protein-site positions when protein-frame closed loop is enabled",
            "online candidate interaction pairs built internally by build_local_flex_selection",
        ],
        "training_supervision_not_used_in_blind_inference": [
            "crystal ligand pose/projection labels",
            "PLIP interaction positive pairs/types/distances/geometry",
            "crystal-ligand-derived flex masks; inference uses non-leaking topology masks",
        ],
        "strict_interaction_sidecar": "empty schema only unless explicit current-pose dynamic_interaction_prior=%s" % bool(getattr(args, "dynamic_interaction_prior", False)),
        "rdkit_start_policy": {
            "coords_mode": str(getattr(args, "rdkit_start_coords_mode", "auto")),
            "start_conformer_mode": str(getattr(args, "start_conformer_mode", "")),
        },
        "runtime_flex_policy": {
            "mode": str(getattr(args, "flex_runtime_mask_mode", "current_pose")),
            "core_dist": float(getattr(args, "flex_runtime_core_dist", 3.5)),
            "outer_dist": float(getattr(args, "flex_runtime_outer_dist", 6.0)),
            "top_k": int(getattr(args, "flex_runtime_top_k", 48)),
            "min_active": int(getattr(args, "flex_runtime_min_active", 8)),
            "note": "current_pose uses only generated ligand coordinates, not crystal/ref ligand masks",
        },
        "protein_frame_closed_loop": {
            "enabled": bool(getattr(args, "protein_frame_closed_loop", True)),
            "translation_scale": float(getattr(args, "protein_frame_update_scale", 1.0)),
            "rotation_scale": float(getattr(args, "protein_frame_rotation_scale", 1.0)),
            "note": "updates are model-predicted dynamic protein states only; reference/holo coordinates are never used for generation",
        },
    }
    print("[INFER][FIELD_POLICY] " + json.dumps(policy, ensure_ascii=False), flush=True)


def _prepare_batch_for_ckpt_schema(batch: Any, args: argparse.Namespace, *, context: str = "batch") -> Any:
    """Validate and mask feature streams according to checkpoint architecture.

    If the checkpoint was trained with prot_atom_feat_dim=0, protein atom coordinates and
    topology are still passed, but the atom feature matrix is made 0-dimensional so the
    LocalFlexPocketBranch cannot consume a feature stream absent from training.
    """
    schema = getattr(args, "ckpt_arch_schema", {}) or {}
    if not schema:
        return batch

    def _dim(x, default=0):
        return int(x.shape[1]) if torch.is_tensor(x) and x.ndim == 2 else int(default)

    errors: List[str] = []
    if "atom_feat_dim" in schema and _dim(batch.lig_atom_feat) != int(schema["atom_feat_dim"]):
        errors.append(f"lig_atom_feat dim={_dim(batch.lig_atom_feat)} expected={schema['atom_feat_dim']}")
    if "anchor_feat_dim" in schema and _dim(batch.anchor_feat) != int(schema["anchor_feat_dim"]):
        errors.append(f"anchor_feat dim={_dim(batch.anchor_feat)} expected={schema['anchor_feat_dim']}")
    esm_dim = _dim(batch.sidecar_esm_res_emb) if bool(getattr(args, "use_esm_sidecar", True)) else 0
    res_total = _dim(batch.prot_res_feat) + int(esm_dim)
    if "res_feat_dim" in schema and int(res_total) != int(schema["res_feat_dim"]):
        errors.append(
            f"prot_res_feat+esm dim={res_total} (base={_dim(batch.prot_res_feat)}, esm={esm_dim}) "
            f"expected={schema['res_feat_dim']}"
        )
    if hasattr(batch, "inter_pair_type_mask") and torch.is_tensor(batch.inter_pair_type_mask) and batch.inter_pair_type_mask.ndim == 2:
        cur = int(batch.inter_pair_type_mask.shape[1])
        exp = int(schema.get("max_interaction_types", cur))
        # Important: collate_packed infers interaction type_dim only from non-empty
        # sidecar_pair_type_mask. For inference there may be zero PLIP-supervision
        # pairs, so collate can produce shape (0, 0) even when the checkpoint
        # expects 14 types. This is not a semantic field mismatch for forward;
        # LocalFlexPocketBranch pads/creates type masks when no positive pairs exist.
        # For strict checkpoint-schema bookkeeping, repair empty tensors to (0, exp).
        if cur != exp and int(batch.inter_pair_type_mask.shape[0]) == 0:
            batch.inter_pair_type_mask = batch.inter_pair_type_mask.new_zeros((0, exp))
            cur = exp
        if cur != exp:
            errors.append(f"inter_pair_type_mask dim={cur} expected={exp}")
    exp_pa = int(schema.get("prot_atom_feat_dim", 0))
    cur_pa = _dim(batch.prot_atom_feat)
    if exp_pa > 0 and cur_pa != exp_pa:
        errors.append(f"prot_atom_feat dim={cur_pa} expected={exp_pa}")
    if errors:
        raise RuntimeError("[STRICT_CKPT_SCHEMA] " + context + " field dimension mismatch: " + "; ".join(errors))

    if exp_pa == 0 and torch.is_tensor(batch.prot_atom_feat) and batch.prot_atom_feat.ndim == 2 and int(batch.prot_atom_feat.shape[1]) != 0:
        batch.prot_atom_feat = batch.prot_atom_feat.new_zeros((int(batch.prot_atom_feat.shape[0]), 0))
    return batch


def _validate_item_against_ckpt_schema(item: Any, args: argparse.Namespace, *, context: str = "item") -> None:
    b = collate_packed([item])
    _prepare_batch_for_ckpt_schema(b, args, context=context)


def _set_empty_interaction_tensors_inplace(batch: Any, *, max_types: int, device: torch.device | None = None) -> Any:
    """Set an empty but schema-correct interaction sidecar on a PackedBatch.

    This is the correct inference representation when no positive/dynamic pair is
    available. The model forward accepts empty pairs, but the second dimension of
    inter_pair_type_mask must still be checkpoint-consistent for strict checks.
    """
    dev = device if device is not None else (batch.lig_atom_feat.device if torch.is_tensor(batch.lig_atom_feat) else torch.device("cpu"))
    batch.inter_pair_lig_atom_index = torch.zeros((0,), device=dev, dtype=torch.long)
    batch.inter_pair_res_index = torch.zeros((0,), device=dev, dtype=torch.long)
    batch.inter_pair_type_bits = torch.zeros((0,), device=dev, dtype=torch.long)
    batch.inter_pair_type_mask = torch.zeros((0, int(max_types)), device=dev, dtype=torch.uint8)
    batch.inter_pair_min_dist = torch.zeros((0,), device=dev, dtype=torch.float32)
    batch.inter_pair_conf = torch.zeros((0,), device=dev, dtype=torch.float32)
    batch.inter_pair_batch = torch.zeros((0,), device=dev, dtype=torch.long)
    batch.inter_inst_type_id = torch.zeros((0,), device=dev, dtype=torch.long)
    batch.inter_inst_res_index = torch.zeros((0,), device=dev, dtype=torch.long)
    batch.inter_inst_pair_index_flat = torch.zeros((0,), device=dev, dtype=torch.long)
    batch.inter_inst_pair_ptr = torch.zeros((1,), device=dev, dtype=torch.long)
    batch.inter_inst_distance = torch.zeros((0,), device=dev, dtype=torch.float32)
    batch.inter_inst_angle = torch.zeros((0,), device=dev, dtype=torch.float32)
    batch.inter_inst_angle2 = torch.zeros((0,), device=dev, dtype=torch.float32)
    batch.inter_inst_offset = torch.zeros((0,), device=dev, dtype=torch.float32)
    batch.inter_inst_batch = torch.zeros((0,), device=dev, dtype=torch.long)
    return batch


def _update_dynamic_interaction_prior_inplace(
    batch: Any,
    lig_atom_pos_t: torch.Tensor,
    *,
    max_types: int,
    topk_per_lig: int = 6,
    dist_cutoff: float = 7.5,
    max_pairs_total: int = 4096,
) -> Any:
    """Optional experimental interaction prior.

    This is intentionally NOT enabled by default in strict benchmark mode.
    Training interaction_sidecar contains PLIP labels from a crystal complex and is
    supervision. Blind inference should keep inter_pair_* empty and let the model's
    internal candidate-pair head build ligand-residue candidates from the current
    pose. Enabling this function injects heuristic pair/type priors and is only for
    ablation, not for strict reported PoseBusters evaluation.

    This function supplies (2) with a weak, geometry/physchem-derived prior based
    only on the current generated ligand pose and protein-only receptor fields.
    It never uses the reference ligand. Instance-level PLIP geometry labels remain
    empty because they are supervision targets.
    """
    device = lig_atom_pos_t.device
    max_types = int(max(0, max_types))
    if max_types <= 0:
        return _set_empty_interaction_tensors_inplace(batch, max_types=0, device=device)
    if not (torch.is_tensor(getattr(batch, "prot_res_pos", None)) and torch.is_tensor(getattr(batch, "res_batch", None)) and torch.is_tensor(getattr(batch, "atom_batch", None))):
        return _set_empty_interaction_tensors_inplace(batch, max_types=max_types, device=device)
    if batch.prot_res_pos.numel() == 0 or batch.res_batch.numel() == 0 or batch.atom_batch.numel() == 0:
        return _set_empty_interaction_tensors_inplace(batch, max_types=max_types, device=device)

    atom_batch = batch.atom_batch.to(device=device, dtype=torch.long)
    res_batch = batch.res_batch.to(device=device, dtype=torch.long)
    prot_res_pos = batch.prot_res_pos.to(device=device, dtype=torch.float32)
    lig_pos = lig_atom_pos_t.to(device=device, dtype=torch.float32)
    B = int(batch.n_atom.shape[0]) if torch.is_tensor(getattr(batch, "n_atom", None)) else (int(atom_batch.max().item()) + 1 if atom_batch.numel() else 0)

    pair_lig_parts = []
    pair_res_parts = []
    pair_dist_parts = []
    pair_batch_parts = []

    for b in range(B):
        lig_idx = torch.nonzero(atom_batch == b, as_tuple=False).squeeze(-1)
        res_idx = torch.nonzero(res_batch == b, as_tuple=False).squeeze(-1)
        if lig_idx.numel() == 0 or res_idx.numel() == 0:
            continue
        d = torch.cdist(lig_pos[lig_idx], prot_res_pos[res_idx])
        cand_ligs = []
        cand_res = []
        cand_dist = []
        if int(topk_per_lig) > 0:
            k = min(int(topk_per_lig), int(res_idx.numel()))
            top = torch.topk(d, k=k, largest=False).indices
            for ii in range(int(lig_idx.numel())):
                cand_ligs.append(lig_idx[ii].repeat(k))
                cand_res.append(res_idx[top[ii]])
                cand_dist.append(d[ii, top[ii]])
        if float(dist_cutoff) > 0:
            keep = d <= float(dist_cutoff)
            if bool(keep.any()):
                ij = torch.nonzero(keep, as_tuple=False)
                cand_ligs.append(lig_idx[ij[:, 0]])
                cand_res.append(res_idx[ij[:, 1]])
                cand_dist.append(d[ij[:, 0], ij[:, 1]])
        if not cand_ligs:
            continue
        ll = torch.cat(cand_ligs, dim=0).long()
        rr = torch.cat(cand_res, dim=0).long()
        dd = torch.cat(cand_dist, dim=0).float()
        order = torch.argsort(dd, stable=True)
        ll, rr, dd = ll[order], rr[order], dd[order]
        seen = set()
        kept_l = []
        kept_r = []
        kept_d = []
        limit = int(max_pairs_total) if int(max_pairs_total) > 0 else int(ll.numel())
        for li, ri, di in zip(ll.tolist(), rr.tolist(), dd.tolist()):
            key = (int(li), int(ri))
            if key in seen:
                continue
            seen.add(key)
            kept_l.append(key[0]); kept_r.append(key[1]); kept_d.append(float(di))
            if len(kept_l) >= limit:
                break
        if kept_l:
            pair_lig_parts.append(torch.as_tensor(kept_l, device=device, dtype=torch.long))
            pair_res_parts.append(torch.as_tensor(kept_r, device=device, dtype=torch.long))
            pair_dist_parts.append(torch.as_tensor(kept_d, device=device, dtype=torch.float32))
            pair_batch_parts.append(torch.full((len(kept_l),), b, device=device, dtype=torch.long))

    if not pair_lig_parts:
        return _set_empty_interaction_tensors_inplace(batch, max_types=max_types, device=device)

    pair_lig = torch.cat(pair_lig_parts, dim=0)
    pair_res = torch.cat(pair_res_parts, dim=0)
    pair_dist = torch.cat(pair_dist_parts, dim=0)
    pair_batch = torch.cat(pair_batch_parts, dim=0)
    E = int(pair_lig.numel())
    tmask = torch.zeros((E, max_types), device=device, dtype=torch.uint8)

    def _flag(name: str, default: float = 0.0):
        v = getattr(batch, name, None)
        if torch.is_tensor(v) and v.numel() > 0:
            return v.to(device=device).view(-1)
        return torch.full((int(atom_batch.numel()),), float(default), device=device)

    lig_hy = _flag("sidecar_lig_is_hydrophobe") > 0.5
    lig_donor = _flag("sidecar_lig_is_hbond_donor") > 0.5
    lig_acc = _flag("sidecar_lig_is_hbond_acceptor") > 0.5
    lig_aro = _flag("sidecar_lig_is_aromatic") > 0.5
    lig_q = _flag("sidecar_lig_partial_charge")

    # Interaction type order follows multiflowdock.models.flex_select._TYPE_PRIOR_DEFAULT.
    if max_types > 0:
        tmask[:, 0] = lig_hy[pair_lig].to(torch.uint8)
    if max_types > 1:
        tmask[:, 1] = lig_donor[pair_lig].to(torch.uint8)
    if max_types > 2:
        tmask[:, 2] = lig_acc[pair_lig].to(torch.uint8)
    if max_types > 3:
        tmask[:, 3] = (lig_q[pair_lig] > 0.20).to(torch.uint8)
    if max_types > 4:
        tmask[:, 4] = (lig_q[pair_lig] < -0.20).to(torch.uint8)
    if max_types > 5:
        tmask[:, 5] = lig_aro[pair_lig].to(torch.uint8)
    if max_types > 6:
        tmask[:, 6] = lig_aro[pair_lig].to(torch.uint8)
    if max_types > 7:
        tmask[:, 7] = lig_aro[pair_lig].to(torch.uint8)
    # ensure every dynamic prior pair has at least one weak type channel
    empty = tmask.sum(dim=1) == 0
    if bool(empty.any()) and max_types > 0:
        tmask[empty, 0] = 1

    bits = torch.zeros((E,), device=device, dtype=torch.long)
    # Pack first <= 62 types for compatibility with training's bitset field.
    for k in range(min(max_types, 62)):
        bits |= (tmask[:, k].long() & 1) << k

    conf = torch.exp(-pair_dist / max(float(dist_cutoff), 1e-3)).clamp(0.0, 1.0).to(torch.float32)
    batch.inter_pair_lig_atom_index = pair_lig
    batch.inter_pair_res_index = pair_res
    batch.inter_pair_type_bits = bits
    batch.inter_pair_type_mask = tmask
    batch.inter_pair_min_dist = pair_dist.to(torch.float32)
    batch.inter_pair_conf = conf
    batch.inter_pair_batch = pair_batch
    # Instance-level PLIP geometry labels are supervision-only. Keep schema-correct empty tensors.
    batch.inter_inst_type_id = torch.zeros((0,), device=device, dtype=torch.long)
    batch.inter_inst_res_index = torch.zeros((0,), device=device, dtype=torch.long)
    batch.inter_inst_pair_index_flat = torch.zeros((0,), device=device, dtype=torch.long)
    batch.inter_inst_pair_ptr = torch.zeros((1,), device=device, dtype=torch.long)
    batch.inter_inst_distance = torch.zeros((0,), device=device, dtype=torch.float32)
    batch.inter_inst_angle = torch.zeros((0,), device=device, dtype=torch.float32)
    batch.inter_inst_angle2 = torch.zeros((0,), device=device, dtype=torch.float32)
    batch.inter_inst_offset = torch.zeros((0,), device=device, dtype=torch.float32)
    batch.inter_inst_batch = torch.zeros((0,), device=device, dtype=torch.long)
    return batch


def _normalize_state_dict_keys_for_model(state: Dict[str, torch.Tensor], model: torch.nn.Module) -> Dict[str, torch.Tensor]:
    model_keys = set(model.state_dict().keys())
    if not state:
        return state
    state_first = next(iter(state.keys()))
    model_first = next(iter(model_keys)) if model_keys else ""
    if state_first.startswith("module.") and not model_first.startswith("module."):
        return {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
    return state


def _state_has_key_suffix(state: Dict[str, torch.Tensor], suffix: str) -> bool:
    """Return True if raw or DDP-prefixed checkpoint state contains a key ending with suffix."""
    try:
        return any(str(k).endswith(suffix) for k in state.keys())
    except Exception:
        return False


def _model_cfg_from_batch_and_ckpt(batch: Any, cfg: Dict[str, Any], *, use_esm: bool, args: argparse.Namespace):
    # Validate batch against checkpoint-driven schema first. The checkpoint, not the
    # current in-memory sidecar availability, defines the model architecture.
    _prepare_batch_for_ckpt_schema(batch, args, context="model-shape-inference batch")
    schema = getattr(args, "ckpt_arch_schema", {}) or {}
    esm_dim = int(batch.sidecar_esm_res_emb.shape[1]) if (use_esm and torch.is_tensor(batch.sidecar_esm_res_emb)) else 0
    base: Dict[str, Any] = {
        "atom_feat_dim": int(schema.get("atom_feat_dim", int(batch.lig_atom_feat.shape[1]))),
        "anchor_feat_dim": int(schema.get("anchor_feat_dim", int(batch.anchor_feat.shape[1]))),
        "res_feat_dim": int(schema.get("res_feat_dim", int(batch.prot_res_feat.shape[1]) + int(esm_dim))),
        "prot_atom_feat_dim": int(schema.get("prot_atom_feat_dim", 0)),
        "max_interaction_types": int(schema.get("max_interaction_types", int(args.max_interaction_types))),
    }
    if "hidden" in schema:
        base["hidden"] = int(schema["hidden"])
    if "time_dim" in schema:
        base["time_dim"] = int(schema["time_dim"])
    valid_fields = {f.name: f for f in fields(SE3TorsionFieldConfig)}
    kwargs: Dict[str, Any] = {}
    for name, f in valid_fields.items():
        if name in base:
            kwargs[name] = base[name]
            continue
        val = None
        has = False
        for key in (f"field_{name}", name):
            if isinstance(cfg, dict) and key in cfg:
                val = cfg[key]
                has = True
                break
        if has:
            kwargs[name] = val
    return SE3TorsionFieldConfig(**kwargs)


def _make_model_from_ckpt(ckpt_path: str, item0: Any, device: torch.device, args: argparse.Namespace):
    try:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    schema = _infer_ckpt_arch_schema_from_state(state)
    if schema:
        setattr(args, "ckpt_arch_schema", schema)
        if "max_interaction_types" in schema:
            args.max_interaction_types = int(schema["max_interaction_types"])
            _ensure_item_interaction_schema_dim(item0, int(args.max_interaction_types))
    cfg = _load_training_cfg(ckpt_path, ckpt.get("cfg", {}) if isinstance(ckpt, dict) else {})
    b0_cpu = _prepare_batch_for_ckpt_schema(collate_packed([item0]), args, context="first item")
    use_esm = bool(args.use_esm_sidecar)
    model_cfg = _model_cfg_from_batch_and_ckpt(b0_cpu, cfg, use_esm=use_esm, args=args)
    model = SE3TorsionField(model_cfg).to(device)
    state = _normalize_state_dict_keys_for_model(state, model)
    # Do not silently filter shape mismatches; shape mismatch means a field/dimension was built incorrectly.
    missing, unexpected = model.load_state_dict(state, strict=False)
    allowed_missing_prefixes = (
        "coflow_state_conditioner.",
        "unified_recognition_velocity_head.",
        "mechanism_region_anchor_head.",
        "flex_branch.coflow_chi_residual.",
    )
    bad_missing = [k for k in missing if not any(str(k).startswith(p) for p in allowed_missing_prefixes)]
    if bad_missing or unexpected:
        raise RuntimeError(
            f"[STRICT_CKPT_SCHEMA] checkpoint/model key mismatch after schema inference: "
            f"missing={len(bad_missing)} first={bad_missing[:8]}; unexpected={len(unexpected)} first={unexpected[:8]}"
        )
    if missing:
        print(f"[CKPT][SHAPE_SAFE_ADDITIVE] allowed_missing={len(missing)} first={missing[:8]}", flush=True)
    else:
        print("[CKPT][STRICT] state_dict keys and tensor shapes fully matched.", flush=True)
    model.eval()
    return model, cfg


# -----------------------------------------------------------------------------
# Sampling and integration
# -----------------------------------------------------------------------------

def _flat_torsion_membership(torsion_groups: Sequence[Sequence[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
    gids: List[int] = []
    tids: List[int] = []
    for tid, group in enumerate(torsion_groups):
        grp = group.get("group", []) if isinstance(group, dict) else group
        for a in grp:
            gids.append(int(a))
            tids.append(int(tid))
    if not gids:
        return torch.zeros((0,), dtype=torch.long), torch.zeros((0,), dtype=torch.long)
    return torch.as_tensor(gids, dtype=torch.long), torch.as_tensor(tids, dtype=torch.long)



def _wrap_angle_rad_np(x: np.ndarray) -> np.ndarray:
    return ((np.asarray(x, dtype=np.float32) + np.pi) % (2.0 * np.pi) - np.pi).astype(np.float32)


def _make_rdkit_start_pool_from_graph(
    graph: Dict[str, Any],
    seed_coords: np.ndarray,
    rotatable_bonds: np.ndarray,
    torsion_groups: Sequence[Sequence[int]],
    *,
    mode: str = "mixed",
    top_k: int = 0,
    include_seed: bool = True,
    ligand_input_kind: str = "unknown",
    coords_mode: str = "auto",
) -> Tuple[List[np.ndarray], List[Dict[str, Any]], Optional[np.ndarray]]:
    """Create non-leaking base conformers from the in-memory RDKit torsion sidecar.

    Simplified policy for generation probing:
      * structure_file + mixed: keep input_seed and RDKit pool; actual start
        scheduling will use roughly half seed and half RDKit starts.
      * smiles_string + mixed: do not treat the first RDKit embedding as a
        special seed when a RDKit pool is available; use the RDKit pool directly
        and cycle through all retained conformers before repeating.
      * top_k<=0 means: use all conformers kept in the RDKit sidecar. This makes
        --rdkit-keep-top-k the single main knob; --rdkit-start-top-k is now an
        optional cap rather than another required selection stage.
      * coords_mode=auto/full_coords uses full RDKit 3D conformer coordinates
        when available, so ring pucker and rigid local geometry are not lost.
        coords_mode=torsion_delta preserves the older training-sidecar replay.
    """
    mode = str(mode or "seed").lower().strip()
    ligand_input_kind = str(ligand_input_kind or "unknown").lower().strip()
    coords_mode = str(coords_mode or "auto").lower().strip()
    seed_arr = np.asarray(seed_coords, dtype=np.float32)
    bases: List[np.ndarray] = []
    metas: List[Dict[str, Any]] = []
    weights: List[float] = []

    # For SMILES, input_seed is just the first RDKit embedding. In mixed mode it
    # is therefore not privileged unless explicitly requested by include_seed.
    add_seed = False
    if mode == "seed":
        add_seed = True
    elif include_seed:
        add_seed = True
    elif mode == "mixed" and ligand_input_kind in ("structure_file", "other_file"):
        add_seed = True

    if add_seed:
        bases.append(seed_arr.copy())
        metas.append({
            "base_conf_source": "input_seed",
            "base_conf_coord_mode": "seed",
            "base_conf_index": -1,
            "base_conf_weight": 1.0,
            "base_conf_input_kind": ligand_input_kind,
        })
        weights.append(1.0)
    if mode in ("seed", "none", "off"):
        return bases, metas, np.asarray(weights, dtype=np.float32) if weights else None

    full_coords = graph.get("sidecar_rdkit_pool_coords", None)
    added_full_count = 0
    if coords_mode in ("auto", "full_coords") and full_coords is not None:
        try:
            fc = _as_numpy(full_coords, dtype=np.float32)
            if fc.ndim == 3 and fc.shape[1:] == seed_arr.shape:
                cw_full = _as_numpy(graph.get("sidecar_conf_weight", np.ones((fc.shape[0],), dtype=np.float32)), dtype=np.float32).reshape(-1)
                if cw_full.shape[0] < fc.shape[0]:
                    cw_full = np.pad(cw_full, (0, fc.shape[0] - cw_full.shape[0]), constant_values=1.0)
                energy_full = _as_numpy(graph.get("sidecar_conf_energy", np.full((fc.shape[0],), np.nan, dtype=np.float32)), dtype=np.float32).reshape(-1)
                if energy_full.shape[0] < fc.shape[0]:
                    energy_full = np.pad(energy_full, (0, fc.shape[0] - energy_full.shape[0]), constant_values=np.nan)
                conf_ids_full = _as_numpy(graph.get("sidecar_rdkit_pool_coord_conf_id", np.arange(fc.shape[0], dtype=np.int64)), dtype=np.int64).reshape(-1)
                if conf_ids_full.shape[0] < fc.shape[0]:
                    conf_ids_full = np.pad(conf_ids_full, (0, fc.shape[0] - conf_ids_full.shape[0]), constant_values=-1)
                source_idx_full = _as_numpy(graph.get("sidecar_rdkit_pool_coord_source_index", np.arange(fc.shape[0], dtype=np.int64)), dtype=np.int64).reshape(-1)
                if source_idx_full.shape[0] < fc.shape[0]:
                    source_idx_full = np.pad(source_idx_full, (0, fc.shape[0] - source_idx_full.shape[0]), constant_values=-1)
                coord_w = np.ones((fc.shape[0],), dtype=np.float32)
                coord_e = np.full((fc.shape[0],), np.nan, dtype=np.float32)
                for jj in range(int(fc.shape[0])):
                    src = int(source_idx_full[jj])
                    if 0 <= src < int(cw_full.shape[0]):
                        coord_w[jj] = float(cw_full[src]) if math.isfinite(float(cw_full[src])) else 1.0
                    elif jj < int(cw_full.shape[0]):
                        coord_w[jj] = float(cw_full[jj]) if math.isfinite(float(cw_full[jj])) else 1.0
                    if 0 <= src < int(energy_full.shape[0]):
                        coord_e[jj] = float(energy_full[src]) if math.isfinite(float(energy_full[src])) else np.nan
                    elif jj < int(energy_full.shape[0]):
                        coord_e[jj] = float(energy_full[jj]) if math.isfinite(float(energy_full[jj])) else np.nan
                order = np.argsort(-np.nan_to_num(coord_w, nan=0.0), kind="stable")
                if int(top_k) > 0:
                    order = order[: int(top_k)]
                seed_center_np = seed_arr.mean(axis=0, keepdims=True)
                for j in order.tolist():
                    x = np.asarray(fc[int(j)], dtype=np.float32).copy()
                    if x.shape != seed_arr.shape or not np.isfinite(x).all():
                        continue
                    x = x + (seed_center_np - x.mean(axis=0, keepdims=True))
                    w = float(coord_w[int(j)]) if math.isfinite(float(coord_w[int(j)])) else 1.0
                    e = float(coord_e[int(j)]) if math.isfinite(float(coord_e[int(j)])) else float("nan")
                    bases.append(x.astype(np.float32, copy=False))
                    metas.append({
                        "base_conf_source": "rdkit_pool",
                        "base_conf_coord_mode": "full_coords",
                        "base_conf_index": int(j),
                        "base_conf_source_index": int(source_idx_full[int(j)]) if int(j) < int(source_idx_full.shape[0]) else -1,
                        "base_conf_rdkit_conf_id": int(conf_ids_full[int(j)]) if int(j) < int(conf_ids_full.shape[0]) else -1,
                        "base_conf_weight": w,
                        "base_conf_energy": e,
                        "base_conf_input_kind": ligand_input_kind,
                    })
                    weights.append(max(1e-6, w))
                    added_full_count += 1
        except Exception:
            added_full_count = 0
    if added_full_count > 0 or coords_mode == "full_coords":
        if not bases:
            bases.append(seed_arr.copy())
            metas.append({
                "base_conf_source": "input_seed",
                "base_conf_coord_mode": "seed_fallback",
                "base_conf_index": -1,
                "base_conf_weight": 1.0,
                "base_conf_input_kind": ligand_input_kind,
                "base_conf_fallback_reason": "full_rdkit_coord_pool_unavailable",
            })
            weights.append(1.0)
        w_arr = np.asarray(weights, dtype=np.float32)
        if not np.isfinite(w_arr).all() or float(w_arr.sum()) <= 0:
            w_arr = np.ones_like(w_arr, dtype=np.float32)
        w_arr = w_arr / float(w_arr.sum())
        return bases, metas, w_arr

    T = int(rotatable_bonds.shape[0]) if rotatable_bonds is not None else 0
    theta_pool = graph.get("sidecar_theta_rdkit_pool_rad", None)
    theta_seed = graph.get("sidecar_theta_crystal_rad", None)
    theta_mask = graph.get("sidecar_theta_valid_mask", None)
    conf_w = graph.get("sidecar_conf_weight", None)
    if T <= 0 or theta_pool is None or theta_seed is None:
        if not bases:
            bases.append(seed_arr.copy())
            metas.append({
                "base_conf_source": "input_seed",
                "base_conf_coord_mode": "seed_fallback",
                "base_conf_index": -1,
                "base_conf_weight": 1.0,
                "base_conf_input_kind": ligand_input_kind,
                "base_conf_fallback_reason": "no_rotatable_bonds_or_no_rdkit_sidecar",
            })
            weights.append(1.0)
        return bases, metas, np.asarray(weights, dtype=np.float32) if weights else None

    pool = _as_numpy(theta_pool, dtype=np.float32).reshape(-1, T)
    tseed = _as_numpy(theta_seed, dtype=np.float32).reshape(-1)[:T]
    if pool.shape[0] <= 0 or tseed.shape[0] != T:
        if not bases:
            bases.append(seed_arr.copy())
            metas.append({
                "base_conf_source": "input_seed",
                "base_conf_coord_mode": "seed_fallback",
                "base_conf_index": -1,
                "base_conf_weight": 1.0,
                "base_conf_input_kind": ligand_input_kind,
                "base_conf_fallback_reason": "empty_or_invalid_rdkit_pool",
            })
            weights.append(1.0)
        return bases, metas, np.asarray(weights, dtype=np.float32) if weights else None

    mask = _as_numpy(theta_mask, dtype=np.uint8).reshape(pool.shape[0], T) if theta_mask is not None else np.ones_like(pool, dtype=np.uint8)
    cw = _as_numpy(conf_w, dtype=np.float32).reshape(-1) if conf_w is not None else np.ones((pool.shape[0],), dtype=np.float32)
    if cw.shape[0] < pool.shape[0]:
        cw = np.pad(cw, (0, pool.shape[0] - cw.shape[0]), constant_values=1.0)

    order = np.argsort(-np.nan_to_num(cw[:pool.shape[0]], nan=0.0), kind="stable")
    if int(top_k) > 0:
        order = order[: int(top_k)]

    rb = torch.as_tensor(rotatable_bonds, dtype=torch.long)
    gi, gt = _flat_torsion_membership(torsion_groups)
    seed_center = torch.as_tensor(seed_arr, dtype=torch.float32).mean(dim=0, keepdim=True)
    n_failed_apply = 0
    for j in order.tolist():
        valid = mask[int(j)].astype(bool)
        if not bool(valid.any()):
            continue
        delta = _wrap_angle_rad_np(pool[int(j)] - tseed)
        delta[~valid] = 0.0
        x = torch.as_tensor(seed_arr, dtype=torch.float32).clone()
        try:
            apply_torsions_inplace(x, rb, gt, gi, torch.as_tensor(delta, dtype=torch.float32))
            x = x + (seed_center - x.mean(dim=0, keepdim=True))
        except Exception:
            n_failed_apply += 1
            continue
        w = float(cw[int(j)]) if int(j) < int(cw.shape[0]) and math.isfinite(float(cw[int(j)])) else 1.0
        bases.append(x.numpy().astype(np.float32))
        metas.append({
            "base_conf_source": "rdkit_pool",
            "base_conf_coord_mode": "torsion_delta",
            "base_conf_index": int(j),
            "base_conf_weight": w,
            "base_conf_input_kind": ligand_input_kind,
        })
        weights.append(max(1e-6, w))

    if not bases:
        bases.append(seed_arr.copy())
        metas.append({
            "base_conf_source": "input_seed",
            "base_conf_coord_mode": "seed_fallback",
            "base_conf_index": -1,
            "base_conf_weight": 1.0,
            "base_conf_input_kind": ligand_input_kind,
            "base_conf_fallback_reason": "rdkit_pool_all_failed",
            "base_conf_failed_apply_count": int(n_failed_apply),
        })
        weights.append(1.0)

    w_arr = np.asarray(weights, dtype=np.float32)
    if not np.isfinite(w_arr).all() or float(w_arr.sum()) <= 0:
        w_arr = np.ones_like(w_arr, dtype=np.float32)
    w_arr = w_arr / float(w_arr.sum())
    return bases, metas, w_arr


def _base_source_hist(base_meta_pool: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    hist: Dict[str, int] = {}
    for m in base_meta_pool:
        src = str(m.get("base_conf_source", "unknown"))
        hist[src] = int(hist.get(src, 0)) + 1
    return hist


def _cycle_indices(indices: Sequence[int], n: int, rng: np.random.Generator) -> List[int]:
    idx = [int(x) for x in indices]
    if n <= 0 or not idx:
        return []
    out: List[int] = []
    # Cycle through every conformer before repeating, but shuffle order per cycle
    # so adjacent starts do not always use the same deterministic order.
    while len(out) < int(n):
        perm = np.asarray(idx, dtype=np.int64).copy()
        rng.shuffle(perm)
        out.extend([int(x) for x in perm.tolist()])
    return out[: int(n)]


def _make_base_index_schedule(
    n_starts: int,
    base_meta_pool: Sequence[Dict[str, Any]],
    base_probs: Optional[np.ndarray],
    rng: np.random.Generator,
    *,
    ligand_input_kind: str = "unknown",
    policy: str = "auto",
) -> Tuple[List[int], Dict[str, Any]]:
    """Choose which base conformer each placed start uses.

    auto policy:
      * structure_file: if both input_seed and rdkit_pool exist, exactly split
        starts 1:1 between input_seed and RDKit pool, with the RDKit half cycling
        across all RDKit conformers before repeats.
      * smiles_string: use RDKit pool only when available, cycling all retained
        conformers before repeats. input_seed is only a fallback.
      * fallback: old weighted sampling.
    """
    n = int(n_starts)
    m = int(len(base_meta_pool))
    if n <= 0:
        return [], {"base_schedule_policy_effective": "empty"}
    if m <= 0:
        return [0] * n, {"base_schedule_policy_effective": "no_base_meta"}

    ligand_input_kind = str(ligand_input_kind or "unknown").lower().strip()
    policy = str(policy or "auto").lower().strip()
    seed_idx = [i for i, x in enumerate(base_meta_pool) if str(x.get("base_conf_source", "")) == "input_seed"]
    rd_idx = [i for i, x in enumerate(base_meta_pool) if str(x.get("base_conf_source", "")) == "rdkit_pool"]

    if policy in ("auto", "balanced", "deterministic"):
        if ligand_input_kind in ("structure_file", "other_file") and seed_idx and rd_idx:
            n_seed = n // 2
            n_rd = n - n_seed
            schedule = _cycle_indices(seed_idx, n_seed, rng) + _cycle_indices(rd_idx, n_rd, rng)
            arr = np.asarray(schedule, dtype=np.int64)
            rng.shuffle(arr)
            schedule = [int(x) for x in arr.tolist()]
            return schedule, {
                "base_schedule_policy_effective": "structure_file_half_input_seed_half_rdkit_pool",
                "base_schedule_target_input_seed": int(n_seed),
                "base_schedule_target_rdkit_pool": int(n_rd),
            }
        if ligand_input_kind == "smiles_string" and rd_idx:
            schedule = _cycle_indices(rd_idx, n, rng)
            return schedule, {
                "base_schedule_policy_effective": "smiles_rdkit_pool_cycle_unique_before_repeat",
                "base_schedule_target_rdkit_pool": int(n),
            }
        if rd_idx and not seed_idx:
            schedule = _cycle_indices(rd_idx, n, rng)
            return schedule, {"base_schedule_policy_effective": "rdkit_pool_cycle_unique_before_repeat"}
        if seed_idx and not rd_idx:
            schedule = _cycle_indices(seed_idx, n, rng)
            return schedule, {"base_schedule_policy_effective": "input_seed_only_fallback"}

    # Old weighted/random fallback.
    probs = None
    if base_probs is not None and len(base_probs) == m:
        probs = np.asarray(base_probs, dtype=np.float32)
        probs = np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)
        if float(probs.sum()) <= 0:
            probs = None
        else:
            probs = probs / float(probs.sum())
    if probs is None:
        probs = np.ones((m,), dtype=np.float32) / float(m)
    schedule = [int(rng.choice(m, p=probs)) for _ in range(n)]
    return schedule, {"base_schedule_policy_effective": "weighted_random"}

def _sample_randomplace_starts(
    seed_coords: np.ndarray,
    anchor_pos: np.ndarray,
    protein_bbox_min: np.ndarray,
    protein_bbox_max: np.ndarray,
    rotatable_bonds: np.ndarray,
    torsion_groups: Sequence[Sequence[int]],
    *,
    n_starts: int,
    p_anchor: float,
    anchor_jitter: float,
    global_margin: float,
    rot_sigma: float,
    rot_deg_clip: float,
    p_torsion_local: float,
    torsion_local_max_deg: float,
    torsion_deg_clip: float,
    ligand_rotation_noise_scale: float = 1.0,
    ligand_torsion_noise_scale: float = 1.0,
    recenter_after_torsion: bool = True,
    t_start: float,
    seed: int,
    base_pool: Optional[List[np.ndarray]] = None,
    base_meta_pool: Optional[List[Dict[str, Any]]] = None,
    base_probs: Optional[np.ndarray] = None,
    ligand_input_kind: str = "unknown",
    base_sampling_policy: str = "auto",
) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
    rng = np.random.default_rng(int(seed))
    base_seed = np.asarray(seed_coords, dtype=np.float32)
    if base_pool is None or len(base_pool) == 0:
        base_pool = [base_seed]
        base_meta_pool = [{"base_conf_source": "input_seed", "base_conf_index": -1, "base_conf_weight": 1.0}]
        base_probs = np.asarray([1.0], dtype=np.float32)
    else:
        base_pool = [np.asarray(x, dtype=np.float32) for x in base_pool]
        if base_meta_pool is None or len(base_meta_pool) != len(base_pool):
            base_meta_pool = [{"base_conf_source": "base_pool", "base_conf_index": int(i), "base_conf_weight": 1.0} for i in range(len(base_pool))]
        if base_probs is None or len(base_probs) != len(base_pool):
            base_probs = np.ones((len(base_pool),), dtype=np.float32) / float(max(1, len(base_pool)))
        else:
            base_probs = np.asarray(base_probs, dtype=np.float32)
            base_probs = np.nan_to_num(base_probs, nan=0.0, posinf=0.0, neginf=0.0)
            if float(base_probs.sum()) <= 0:
                base_probs = np.ones((len(base_pool),), dtype=np.float32)
            base_probs = base_probs / float(base_probs.sum())
    anchors = np.asarray(anchor_pos, dtype=np.float32)
    bmin = np.asarray(protein_bbox_min, dtype=np.float32) - float(global_margin)
    bmax = np.asarray(protein_bbox_max, dtype=np.float32) + float(global_margin)

    T = int(rotatable_bonds.shape[0]) if rotatable_bonds is not None else 0
    rb = torch.as_tensor(rotatable_bonds, dtype=torch.long) if T > 0 else torch.zeros((0, 2), dtype=torch.long)
    gi, gt = _flat_torsion_membership(torsion_groups) if T > 0 else (torch.zeros((0,), dtype=torch.long), torch.zeros((0,), dtype=torch.long))
    s = float(max(0.0, min(1.0, 1.0 - float(t_start))))
    # Explicit random-initialization controls. Setting either scale to 0.0
    # disables that perturbation completely while preserving random placement.
    # This avoids the old footgun where p_torsion_local=0 with
    # torsion_local_max_deg=0 still generated global uniform torsion noise.
    rot_noise_scale = float(ligand_rotation_noise_scale)
    tor_noise_scale = float(ligand_torsion_noise_scale)
    rot_clip_rad = float(rot_deg_clip) * math.pi / 180.0 if float(rot_deg_clip) > 0 else None
    tor_clip_rad = float(torsion_deg_clip) * math.pi / 180.0 if float(torsion_deg_clip) > 0 else None
    local_rad = float(torsion_local_max_deg) * math.pi / 180.0

    base_schedule, schedule_info = _make_base_index_schedule(
        int(n_starts), base_meta_pool or [], base_probs, rng,
        ligand_input_kind=str(ligand_input_kind),
        policy=str(base_sampling_policy),
    )
    if not base_schedule:
        base_schedule = [0] * int(n_starts)

    coords_out: List[np.ndarray] = []
    meta_out: List[Dict[str, Any]] = []
    for i in range(int(n_starts)):
        bidx = int(base_schedule[i % len(base_schedule)])
        if bidx < 0 or bidx >= len(base_pool):
            bidx = 0
        base_i = np.asarray(base_pool[bidx], dtype=np.float32)
        x = torch.as_tensor(base_i, dtype=torch.float32).clone()
        c_seed = x.mean(dim=0, keepdim=True)
        used_local_torsion = 0
        applied_torsion_noise = False
        if T > 0 and abs(tor_noise_scale) > 0.0:
            u = rng.random(T)
            p_local = float(max(0.0, min(1.0, float(p_torsion_local))))
            local_mask = (u < p_local)
            dtheta0 = np.empty((T,), dtype=np.float32)
            if local_mask.any():
                dtheta0[local_mask] = ((rng.random(int(local_mask.sum())) * 2.0 - 1.0) * local_rad).astype(np.float32)
            if (~local_mask).any():
                dtheta0[~local_mask] = ((rng.random(int((~local_mask).sum())) * 2.0 - 1.0) * math.pi).astype(np.float32)
            angles = torch.as_tensor(dtheta0 * s * tor_noise_scale, dtype=torch.float32)
            if tor_clip_rad is not None:
                angles = angles.clamp(min=-tor_clip_rad, max=tor_clip_rad)
            if float(angles.abs().max().item()) > 0.0:
                apply_torsions_inplace(x, rb, gt, gi, angles)
                applied_torsion_noise = True
                if bool(recenter_after_torsion):
                    x = x + (c_seed - x.mean(dim=0, keepdim=True))
            used_local_torsion = int(local_mask.sum())
        applied_rotation_noise = False
        rot_noise_norm_rad = 0.0
        if abs(rot_noise_scale) > 0.0 and float(rot_sigma) > 0.0:
            w = torch.as_tensor(
                rng.normal(0.0, float(rot_sigma) * float(s) * rot_noise_scale, size=(3,)).astype(np.float32),
                dtype=torch.float32,
            )
            if rot_clip_rad is not None:
                wn = w.norm().clamp_min(1e-8)
                w = w * min(1.0, rot_clip_rad / float(wn.item()))
            rot_noise_norm_rad = float(w.norm().item())
            if rot_noise_norm_rad > 0.0:
                R = axis_angle_to_matrix(w[None])[0]
                c = x.mean(dim=0, keepdim=True)
                x = (x - c) @ R.T + c
                applied_rotation_noise = True
        if anchors.shape[0] > 0 and rng.random() < float(p_anchor):
            k = int(rng.integers(0, anchors.shape[0]))
            loc = anchors[k] + rng.normal(0.0, float(anchor_jitter), size=(3,)).astype(np.float32)
            init_mode = "anchor"
            anchor_idx = k
        else:
            loc = rng.uniform(bmin, bmax).astype(np.float32)
            init_mode = "global"
            anchor_idx = -1
        x = x + (torch.as_tensor(loc, dtype=torch.float32) - x.mean(dim=0))
        coords_out.append(np.asarray(x.numpy(), dtype=np.float32))
        meta = {
            "start_index": int(i),
            "init_mode": init_mode,
            "anchor_index": int(anchor_idx),
            "used_local_torsion_count": int(used_local_torsion),
            "applied_ligand_torsion_noise": bool(applied_torsion_noise),
            "ligand_torsion_noise_scale": float(tor_noise_scale),
            "applied_ligand_rotation_noise": bool(applied_rotation_noise),
            "ligand_rotation_noise_scale": float(rot_noise_scale),
            "rotation_noise_norm_rad": float(rot_noise_norm_rad),
            "placement_x": float(loc[0]),
            "placement_y": float(loc[1]),
            "placement_z": float(loc[2]),
            "placement_scale": float(s),
            "base_schedule_policy_effective": str(schedule_info.get("base_schedule_policy_effective", "")),
            "ligand_input_kind": str(ligand_input_kind),
        }
        for kk, vv in schedule_info.items():
            if kk not in meta:
                meta[kk] = vv
        try:
            meta.update(base_meta_pool[bidx])
        except Exception:
            pass
        meta_out.append(meta)
    return coords_out, meta_out


def _make_time_schedule(t_start: float, n_steps: int, time_power: float = 1.0, t_end: float = 1.0) -> torch.Tensor:
    t0 = float(t_start)
    tE = float(t_end)
    if tE < t0:
        raise ValueError(f"Invalid time schedule: t_end={tE} < t_start={t0}")
    if n_steps <= 0:
        return torch.as_tensor([t0, tE], dtype=torch.float32)
    u = torch.linspace(0.0, 1.0, steps=int(n_steps) + 1, dtype=torch.float32)
    if abs(float(time_power) - 1.0) > 1e-8:
        u = u.pow(max(1e-6, float(time_power)))
    ts = t0 + (tE - t0) * u
    ts[-1] = tE
    return ts




def _json_safe_value(x: Any) -> Any:
    """Convert tensors/numpy/non-finite values into JSON-safe scalars/lists."""
    try:
        if torch.is_tensor(x):
            if x.numel() == 0:
                return []
            if x.numel() == 1:
                v = float(x.detach().to(torch.float32).cpu().item())
                return v if math.isfinite(v) else None
            return _json_safe_value(x.detach().cpu().tolist())
        if isinstance(x, np.ndarray):
            return _json_safe_value(x.tolist())
        if isinstance(x, (np.floating, float)):
            v = float(x)
            return v if math.isfinite(v) else None
        if isinstance(x, (np.integer, int)):
            return int(x)
        if isinstance(x, (bool, np.bool_)):
            return bool(x)
        if x is None or isinstance(x, str):
            return x
        if isinstance(x, dict):
            return {str(k): _json_safe_value(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [_json_safe_value(v) for v in x]
        return str(x)
    except Exception:
        return None


def _append_jsonl(path: Path, payload: Dict[str, Any]) -> None:
    try:
        _ensure_dir(path.parent)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(_json_safe_value(payload), ensure_ascii=False, sort_keys=True) + "\n")
    except Exception as e:
        print(f"[TRACE-WARN] failed to write jsonl {path}: {e}", flush=True)


def _trace_enabled(args: argparse.Namespace | None) -> bool:
    return bool(args is not None and getattr(args, "save_step_trace", False))


def _field_audit_enabled(args: argparse.Namespace | None) -> bool:
    return bool(args is not None and getattr(args, "save_field_activity", False)) or _trace_enabled(args)


def _trace_path(args: argparse.Namespace, name: str) -> Path:
    root = Path(str(getattr(args, "output_root", ".") or ".")).resolve()
    return root / str(name)


def _safe_norm_tensor(x: Any) -> float:
    try:
        if not torch.is_tensor(x) or int(x.numel()) == 0:
            return float("nan")
        return float(torch.linalg.norm(x.detach().to(torch.float32)).cpu().item())
    except Exception:
        return float("nan")


def _tensor_abs_stats(x: Any, prefix: str) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        if not torch.is_tensor(x) or int(x.numel()) == 0:
            out[f"{prefix}_numel"] = 0
            out[f"{prefix}_abs_mean"] = float("nan")
            out[f"{prefix}_abs_max"] = float("nan")
            out[f"{prefix}_norm"] = float("nan")
            return out
        y = x.detach().to(torch.float32).reshape(-1)
        ay = y.abs()
        out[f"{prefix}_numel"] = int(y.numel())
        out[f"{prefix}_abs_mean"] = float(ay.mean().cpu().item())
        out[f"{prefix}_abs_max"] = float(ay.max().cpu().item())
        out[f"{prefix}_norm"] = float(torch.linalg.norm(y).cpu().item())
    except Exception:
        out[f"{prefix}_numel"] = 0
        out[f"{prefix}_abs_mean"] = float("nan")
        out[f"{prefix}_abs_max"] = float("nan")
        out[f"{prefix}_norm"] = float("nan")
    return out


def _mask_count(x: Any) -> int:
    try:
        if not torch.is_tensor(x) or int(x.numel()) == 0:
            return 0
        return int(x.detach().bool().sum().cpu().item())
    except Exception:
        return 0


def _field_activity_from_batch_aux(batch: Any, flex_state: "FlexState", preds: Any = None, aux: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    aux = aux or {}
    out: Dict[str, Any] = {}
    def _numel(name: str) -> int:
        v = getattr(batch, name, None)
        return int(v.numel()) if torch.is_tensor(v) else 0
    out.update({
        "has_esm": bool(torch.is_tensor(getattr(batch, "sidecar_esm_res_emb", None)) and int(getattr(batch, "sidecar_esm_res_emb").numel()) > 0),
        "has_prot_atom_static": bool(torch.is_tensor(getattr(batch, "prot_atom_pos", None)) and int(getattr(batch, "prot_atom_pos").numel()) > 0) or bool(torch.is_tensor(getattr(batch, "sidecar_prot_atom_pos", None)) and int(getattr(batch, "sidecar_prot_atom_pos").numel()) > 0),
        "has_energy_sidecar": bool(torch.is_tensor(getattr(batch, "sidecar_lig_vdw_radius", None)) and int(getattr(batch, "sidecar_lig_vdw_radius").numel()) > 0),
        "has_flex_state": bool(flex_state.chi_t is not None and torch.is_tensor(flex_state.chi_t) and int(flex_state.chi_t.numel()) > 0),
        "n_lig_atoms": _numel("atom_batch"),
        "n_res": _numel("res_batch"),
        "n_anchors": _numel("anchor_batch"),
        "n_rotatable_bonds": int(getattr(batch, "rotatable_bonds", torch.zeros((0, 2))).shape[0]) if torch.is_tensor(getattr(batch, "rotatable_bonds", None)) else 0,
        "n_torsion_groups": _numel("torsion_group_tid"),
        "n_chi_total": int(flex_state.chi_t.numel()) if torch.is_tensor(flex_state.chi_t) else 0,
        "n_chi_valid": _mask_count(getattr(batch, "chi_valid", None)),
        "n_chi_enable": _mask_count(flex_state.chi_enable_mask),
        "n_chi_core": _mask_count(getattr(batch, "chi_core_mask", None)),
        "n_chi_outer": _mask_count(getattr(batch, "chi_outer_mask", None)),
        "n_prot_atoms": _numel("prot_atom_batch") if _numel("prot_atom_batch") else _numel("sidecar_prot_atom_batch"),
        "n_prot_sites": _numel("prot_site_batch"),
    })
    for k in ("n_local_res", "n_local_atoms", "n_local_flex_atoms", "n_active_chi", "n_active_chi_res", "n_candidate_pairs", "n_inter_pairs"):
        v = aux.get(k, None) if isinstance(aux, dict) else None
        if torch.is_tensor(v) and v.numel() == 1:
            out[k] = int(v.detach().cpu().item())
        elif isinstance(v, (int, float)):
            out[k] = int(v)
        else:
            out[k] = None
    for k in ("physchem_ctx_norm", "physchem_force_norm", "flex_gate_mean", "response_gate_mean", "activation_gate_mean"):
        v = aux.get(k, None) if isinstance(aux, dict) else None
        out[k] = _safe_float(v, float("nan")) if v is not None else float("nan")
    if preds is not None:
        out.update(_tensor_abs_stats(getattr(preds, "v_trans", None), "pred_v_trans"))
        out.update(_tensor_abs_stats(getattr(preds, "omega", None), "pred_omega"))
        out.update(_tensor_abs_stats(getattr(preds, "theta_dot", None), "pred_theta_dot"))
        out.update(_tensor_abs_stats(getattr(preds, "chi_dot", None), "pred_chi_dot"))
        out.update(_tensor_abs_stats(getattr(preds, "res_tr_update", None), "pred_res_tr_update"))
        out.update(_tensor_abs_stats(getattr(preds, "res_rot_update", None), "pred_res_rot_update"))
    for k in (
        "state_conditioner_gate_lig",
        "state_conditioner_gate_res",
        "state_conditioner_residual_norm",
        "unified_res_frame_gate",
        "unified_res_tr_norm",
        "unified_res_rot_norm",
        "unified_torsion_abs_mean",
        "anchor_entry_score",
        "pocket_open_score",
        "tunnel_required_score",
        "key_residue_score",
        "mutation_sensitive_score",
    ):
        v = aux.get(k, None) if isinstance(aux, dict) else None
        if torch.is_tensor(v) and int(v.numel()) > 0:
            out[k + "_mean"] = float(v.detach().to(torch.float32).mean().cpu().item())
        else:
            out[k + "_mean"] = float("nan")
    return out


def _field_suppression_findings(payload: Dict[str, Any], args: argparse.Namespace | None, *, update_protein: bool) -> Tuple[List[str], List[str]]:
    """Split real missing-field errors from expected geometry-dependent inactivity."""
    errors: List[str] = []
    warnings: List[str] = []
    if args is None:
        return errors, warnings

    if bool(getattr(args, "use_esm_sidecar", True)) and payload.get("kw_has_esm") is False:
        errors.append("esm_sidecar_missing_from_model_kwargs")
    if bool(getattr(args, "use_protein_atom_static", True)) and payload.get("kw_has_prot_atom_pos") is False:
        errors.append("protein_atom_static_missing_from_model_kwargs")
    if bool(getattr(args, "use_energy_sidecar", True)) and payload.get("kw_has_energy_lig_vdw") is False:
        errors.append("energy_sidecar_missing_from_model_kwargs")

    if bool(update_protein):
        n_total = int(payload.get("n_chi_total") or 0)
        n_valid = int(payload.get("n_chi_valid") or 0)
        n_enable = int(payload.get("n_chi_enable") or 0)
        if n_total <= 0:
            warnings.append("protein_flex_requested_but_no_chi_sidecar")
        elif n_valid <= 0:
            warnings.append("protein_flex_requested_but_no_valid_chi")
        elif n_enable <= 0:
            warnings.append("protein_flex_current_pose_has_no_active_chi")
            if bool(getattr(args, "fail_on_inactive_flex", False)):
                errors.append("protein_flex_current_pose_has_no_active_chi")

    return errors, warnings


def _coords_by_sample(x: torch.Tensor, atom_batch: torch.Tensor, bi: int) -> np.ndarray:
    try:
        m = (atom_batch == int(bi))
        return x[m].detach().cpu().numpy().astype(np.float32)
    except Exception:
        return np.zeros((0, 3), dtype=np.float32)


def _eval_step_reference(coords: np.ndarray, ref_ctx: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not ref_ctx:
        return {}
    try:
        return _eval_pose_worker(({"coords": np.asarray(coords, dtype=np.float32)}, ref_ctx))
    except Exception:
        return {}


def _delta_after_before(after: Dict[str, Any], before: Dict[str, Any], key: str, out_key: Optional[str] = None) -> Tuple[str, float]:
    out_key = out_key or ("delta_" + key)
    a = _safe_float(after.get(key, float("nan")), float("nan"))
    b = _safe_float(before.get(key, float("nan")), float("nan"))
    return out_key, (float(a - b) if math.isfinite(a) and math.isfinite(b) else float("nan"))


def _step_coord_delta_stats(x_before: torch.Tensor, x_after: torch.Tensor, atom_batch: torch.Tensor, bi: int) -> Dict[str, Any]:
    try:
        m = (atom_batch == int(bi))
        if not bool(m.any()):
            return {"coord_delta_rms": float("nan"), "coord_delta_mean": float("nan"), "coord_delta_max": float("nan"), "center_delta_norm": float("nan")}
        xb = x_before[m].detach().to(torch.float32)
        xa = x_after[m].detach().to(torch.float32)
        d = torch.linalg.norm(xa - xb, dim=-1)
        cb = xb.mean(dim=0)
        ca = xa.mean(dim=0)
        return {
            "coord_delta_rms": float(torch.sqrt((d * d).mean()).cpu().item()),
            "coord_delta_mean": float(d.mean().cpu().item()),
            "coord_delta_max": float(d.max().cpu().item()),
            "center_delta_norm": float(torch.linalg.norm(ca - cb).cpu().item()),
        }
    except Exception:
        return {"coord_delta_rms": float("nan"), "coord_delta_mean": float("nan"), "coord_delta_max": float("nan"), "center_delta_norm": float("nan")}


def _flex_delta_stats(flex_before: "FlexState", flex_after: "FlexState") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    try:
        if torch.is_tensor(flex_before.chi_t) and torch.is_tensor(flex_after.chi_t) and flex_before.chi_t.shape == flex_after.chi_t.shape and int(flex_before.chi_t.numel()) > 0:
            dd = ((flex_after.chi_t.detach().to(torch.float32) - flex_before.chi_t.detach().to(torch.float32) + math.pi) % (2.0 * math.pi)) - math.pi
            ad = dd.abs() * (180.0 / math.pi)
            out["applied_chi_delta_deg_mean"] = float(ad.mean().cpu().item())
            out["applied_chi_delta_deg_max"] = float(ad.max().cpu().item())
        else:
            out["applied_chi_delta_deg_mean"] = float("nan")
            out["applied_chi_delta_deg_max"] = float("nan")
        if torch.is_tensor(flex_before.flex_atom_pos_t) and torch.is_tensor(flex_after.flex_atom_pos_t) and flex_before.flex_atom_pos_t.shape == flex_after.flex_atom_pos_t.shape and int(flex_before.flex_atom_pos_t.numel()) > 0:
            d = torch.linalg.norm(flex_after.flex_atom_pos_t.detach().to(torch.float32) - flex_before.flex_atom_pos_t.detach().to(torch.float32), dim=-1)
            out["flex_atom_coord_delta_rms"] = float(torch.sqrt((d * d).mean()).cpu().item())
            out["flex_atom_coord_delta_max"] = float(d.max().cpu().item())
        else:
            out["flex_atom_coord_delta_rms"] = float("nan")
            out["flex_atom_coord_delta_max"] = float("nan")
        if torch.is_tensor(flex_before.prot_res_pos_t) and torch.is_tensor(flex_after.prot_res_pos_t) and flex_before.prot_res_pos_t.shape == flex_after.prot_res_pos_t.shape and int(flex_before.prot_res_pos_t.numel()) > 0:
            d = torch.linalg.norm(flex_after.prot_res_pos_t.detach().to(torch.float32) - flex_before.prot_res_pos_t.detach().to(torch.float32), dim=-1)
            out["protein_res_frame_delta_rms"] = float(torch.sqrt((d * d).mean()).cpu().item())
            out["protein_res_frame_delta_max"] = float(d.max().cpu().item())
        else:
            out["protein_res_frame_delta_rms"] = float("nan")
            out["protein_res_frame_delta_max"] = float("nan")
        if torch.is_tensor(flex_before.prot_atom_pos_t) and torch.is_tensor(flex_after.prot_atom_pos_t) and flex_before.prot_atom_pos_t.shape == flex_after.prot_atom_pos_t.shape and int(flex_before.prot_atom_pos_t.numel()) > 0:
            d = torch.linalg.norm(flex_after.prot_atom_pos_t.detach().to(torch.float32) - flex_before.prot_atom_pos_t.detach().to(torch.float32), dim=-1)
            out["protein_atom_frame_delta_rms"] = float(torch.sqrt((d * d).mean()).cpu().item())
            out["protein_atom_frame_delta_max"] = float(d.max().cpu().item())
        else:
            out["protein_atom_frame_delta_rms"] = float("nan")
            out["protein_atom_frame_delta_max"] = float("nan")
        if torch.is_tensor(flex_before.prot_site_pos_t) and torch.is_tensor(flex_after.prot_site_pos_t) and flex_before.prot_site_pos_t.shape == flex_after.prot_site_pos_t.shape and int(flex_before.prot_site_pos_t.numel()) > 0:
            d = torch.linalg.norm(flex_after.prot_site_pos_t.detach().to(torch.float32) - flex_before.prot_site_pos_t.detach().to(torch.float32), dim=-1)
            out["protein_site_frame_delta_rms"] = float(torch.sqrt((d * d).mean()).cpu().item())
            out["protein_site_frame_delta_max"] = float(d.max().cpu().item())
        else:
            out["protein_site_frame_delta_rms"] = float("nan")
            out["protein_site_frame_delta_max"] = float("nan")
    except Exception:
        out["applied_chi_delta_deg_mean"] = float("nan")
        out["applied_chi_delta_deg_max"] = float("nan")
        out["flex_atom_coord_delta_rms"] = float("nan")
        out["flex_atom_coord_delta_max"] = float("nan")
        out["protein_res_frame_delta_rms"] = float("nan")
        out["protein_res_frame_delta_max"] = float("nan")
        out["protein_atom_frame_delta_rms"] = float("nan")
        out["protein_atom_frame_delta_max"] = float("nan")
        out["protein_site_frame_delta_rms"] = float("nan")
        out["protein_site_frame_delta_max"] = float("nan")
    return out

@dataclass
class FlexState:
    chi_t: Optional[torch.Tensor]
    flex_atom_pos_t: Optional[torch.Tensor]
    chi_enable_mask: Optional[torch.Tensor]
    flex_atom_pos_base: Optional[torch.Tensor]
    prot_res_pos_t: Optional[torch.Tensor] = None
    prot_atom_pos_t: Optional[torch.Tensor] = None
    prot_site_pos_t: Optional[torch.Tensor] = None
    prot_site_dir_t: Optional[torch.Tensor] = None


def _state_tensor_from_batch(batch: Any, name: str, device: torch.device, dtype: torch.dtype = torch.float32) -> Optional[torch.Tensor]:
    v = getattr(batch, name, None)
    if torch.is_tensor(v) and int(v.numel()) > 0:
        return v.to(device=device, dtype=dtype).clone()
    return None


def _with_flex_state(
    src: FlexState,
    *,
    chi_t: Optional[torch.Tensor] = None,
    flex_atom_pos_t: Optional[torch.Tensor] = None,
    chi_enable_mask: Optional[torch.Tensor] = None,
    flex_atom_pos_base: Optional[torch.Tensor] = None,
    prot_res_pos_t: Optional[torch.Tensor] = None,
    prot_atom_pos_t: Optional[torch.Tensor] = None,
    prot_site_pos_t: Optional[torch.Tensor] = None,
    prot_site_dir_t: Optional[torch.Tensor] = None,
) -> FlexState:
    return FlexState(
        chi_t=src.chi_t if chi_t is None else chi_t,
        flex_atom_pos_t=src.flex_atom_pos_t if flex_atom_pos_t is None else flex_atom_pos_t,
        chi_enable_mask=src.chi_enable_mask if chi_enable_mask is None else chi_enable_mask,
        flex_atom_pos_base=src.flex_atom_pos_base if flex_atom_pos_base is None else flex_atom_pos_base,
        prot_res_pos_t=src.prot_res_pos_t if prot_res_pos_t is None else prot_res_pos_t,
        prot_atom_pos_t=src.prot_atom_pos_t if prot_atom_pos_t is None else prot_atom_pos_t,
        prot_site_pos_t=src.prot_site_pos_t if prot_site_pos_t is None else prot_site_pos_t,
        prot_site_dir_t=src.prot_site_dir_t if prot_site_dir_t is None else prot_site_dir_t,
    )


def _init_flex_state(batch: Any, device: torch.device, update_protein: bool) -> FlexState:
    prot_res = _state_tensor_from_batch(batch, "prot_res_pos", device)
    prot_atom = _state_tensor_from_batch(batch, "prot_atom_pos", device)
    prot_site = _state_tensor_from_batch(batch, "sidecar_prot_site_pos", device)
    prot_site_dir = _state_tensor_from_batch(batch, "sidecar_prot_site_dir", device)
    if (not update_protein) or (not torch.is_tensor(batch.flex_atom_pos_gt)) or int(batch.flex_atom_pos_gt.numel()) == 0:
        return FlexState(None, None, None, None, prot_res, prot_atom, prot_site, prot_site_dir)
    flex_base = batch.flex_atom_pos_gt.to(device=device, dtype=torch.float32).clone()
    chi_t = build_chi_from_sidecar(batch.chi_init_deg, dtype=torch.float32, device=device)
    mask = batch.chi_active_mask.to(device=device).bool() if torch.is_tensor(batch.chi_active_mask) else None
    return FlexState(chi_t=chi_t, flex_atom_pos_t=flex_base.clone(), chi_enable_mask=mask, flex_atom_pos_base=flex_base, prot_res_pos_t=prot_res, prot_atom_pos_t=prot_atom, prot_site_pos_t=prot_site, prot_site_dir_t=prot_site_dir)



def _update_runtime_flex_masks_inplace(batch: Any, lig_atom_pos_t: torch.Tensor, flex_state: FlexState, args: argparse.Namespace | None) -> FlexState:
    """Update chi masks from the current generated ligand pose.

    New trace-audit version: the default current-pose path calls the same
    _build_current_pose_chi_masks helper used by training. This removes the
    previous duplicated inference-only mask implementation and makes flex
    activation auditable. Static/all_valid/none modes are preserved.
    """
    if args is None or flex_state.chi_t is None or flex_state.flex_atom_pos_t is None:
        return flex_state
    mode = str(getattr(args, "flex_runtime_mask_mode", "current_pose")).lower().strip()
    device = lig_atom_pos_t.device
    n_chi = int(flex_state.chi_t.numel()) if torch.is_tensor(flex_state.chi_t) else 0
    if n_chi == 0:
        return flex_state

    def _write_masks(enable: torch.Tensor, core: Optional[torch.Tensor] = None, outer: Optional[torch.Tensor] = None) -> FlexState:
        enable = enable.to(device=device).bool().view(-1)
        if enable.numel() != n_chi:
            enable = torch.zeros((n_chi,), device=device, dtype=torch.bool)
        if core is None:
            core = enable
        if outer is None:
            outer = enable
        core = core.to(device=device).bool().view(-1) if torch.is_tensor(core) else enable
        outer = outer.to(device=device).bool().view(-1) if torch.is_tensor(outer) else enable
        if core.numel() != n_chi:
            core = torch.zeros((n_chi,), device=device, dtype=torch.bool)
        if outer.numel() != n_chi:
            outer = enable.clone()
        if torch.is_tensor(getattr(batch, "chi_core_mask", None)) and int(batch.chi_core_mask.numel()) == n_chi:
            batch.chi_core_mask = core.to(dtype=batch.chi_core_mask.dtype)
        if torch.is_tensor(getattr(batch, "chi_outer_mask", None)) and int(batch.chi_outer_mask.numel()) == n_chi:
            batch.chi_outer_mask = outer.to(dtype=batch.chi_outer_mask.dtype)
        batch.chi_enable_mask = enable.to(dtype=torch.uint8)
        return _with_flex_state(flex_state, chi_enable_mask=enable)

    if mode in ("static", "sidecar", "train_sidecar"):
        mask = flex_state.chi_enable_mask
        if not torch.is_tensor(mask) or int(mask.numel()) != n_chi:
            mask = getattr(batch, "chi_active_mask", None)
        if torch.is_tensor(mask) and int(mask.numel()) == n_chi:
            return _write_masks(mask.to(device=device).bool())
        valid = getattr(batch, "chi_valid", None)
        if torch.is_tensor(valid) and int(valid.numel()) == n_chi:
            return _write_masks(valid.to(device=device).bool())
        return _write_masks(torch.ones((n_chi,), device=device, dtype=torch.bool))
    if mode in ("none", "off", "disable"):
        return _write_masks(torch.zeros((n_chi,), device=device, dtype=torch.bool))
    if mode in ("all", "all_valid"):
        if torch.is_tensor(getattr(batch, "chi_valid", None)) and int(batch.chi_valid.numel()) == n_chi:
            return _write_masks(batch.chi_valid.to(device=device).bool())
        return _write_masks(torch.ones((n_chi,), device=device, dtype=torch.bool))
    if mode not in ("current_pose", "dynamic", "ligand_distance"):
        raise ValueError(f"Unknown --flex-runtime-mask-mode: {mode}")

    if _build_current_pose_chi_masks is None:
        raise RuntimeError("_build_current_pose_chi_masks is not imported; call _lazy_repo_imports first")
    orig_res_pos = getattr(batch, "prot_res_pos", None)
    if torch.is_tensor(getattr(flex_state, "prot_res_pos_t", None)):
        batch.prot_res_pos = flex_state.prot_res_pos_t.to(device=device, dtype=torch.float32)
    try:
        enable, core, outer = _build_current_pose_chi_masks(
            batch,
            lig_atom_pos_t=lig_atom_pos_t,
            core_dist=float(getattr(args, "flex_runtime_core_dist", getattr(args, "flex_dist_core", 3.5))),
            outer_dist=float(getattr(args, "flex_runtime_outer_dist", getattr(args, "flex_dist_outer", 5.0))),
            top_k=int(getattr(args, "flex_runtime_top_k", 24)),
            min_active=int(getattr(args, "flex_runtime_min_active", 0)),
        )
    finally:
        if orig_res_pos is not None:
            batch.prot_res_pos = orig_res_pos
    if enable is None:
        if bool(getattr(args, "fail_on_field_suppression", False)):
            raise RuntimeError("current-pose flex mask construction returned None")
        enable = torch.zeros((n_chi,), device=device, dtype=torch.bool)
        core = torch.zeros((n_chi,), device=device, dtype=torch.bool)
        outer = torch.zeros((n_chi,), device=device, dtype=torch.bool)
    return _write_masks(enable, core, outer)

def _model_step(model: Any, batch: Any, x: torch.Tensor, flex_state: FlexState, *, t_scalar: float, use_esm_sidecar: bool, amp: bool, amp_dtype: str, device: torch.device, return_aux: bool = True, args: argparse.Namespace | None = None):
    B = int(batch.n_atom.shape[0])
    t_vec = torch.full((B,), float(t_scalar), device=device, dtype=torch.float32)
    fm_obj = None
    if flex_state.flex_atom_pos_t is not None and flex_state.chi_t is not None:
        class _FM: pass
        fm_obj = _FM()
        fm_obj.flex_atom_pos_t = flex_state.flex_atom_pos_t
        fm_obj.chi_t = flex_state.chi_t
        fm_obj.chi_enable_mask = flex_state.chi_enable_mask
        fm_obj.prot_res_pos_t = flex_state.prot_res_pos_t
    elif torch.is_tensor(getattr(flex_state, "prot_res_pos_t", None)):
        class _FM: pass
        fm_obj = _FM()
        fm_obj.prot_res_pos_t = flex_state.prot_res_pos_t
    schema = getattr(args, "ckpt_arch_schema", {}) if args is not None else {}
    max_types = int(schema.get("max_interaction_types", getattr(args, "max_interaction_types", 14) if args is not None else 14))
    # Strict inference rule:
    #   interaction_sidecar is training supervision from the crystal complex.
    #   Do NOT populate inter_pair_* during benchmark inference. Keep empty,
    #   checkpoint-shaped tensors only; the model creates online candidate pairs
    #   internally through build_local_flex_selection() and predicts their types.
    dyn_enabled = bool(args is not None and getattr(args, "dynamic_interaction_prior", False))
    dyn_enabled = dyn_enabled and (not bool(getattr(args, "_disable_dynamic_interaction_prior_runtime", False)))
    if dyn_enabled:
        # Fast inference can reuse the previous step's current-pose interaction prior
        # for a few denoising steps. This avoids expensive cdist/top-k rebuilding at
        # every integration step while still keeping a non-leaking current-pose inter
        # condition in the model input.
        force_update = bool(getattr(args, "_force_update_dynamic_interaction_prior", True))
        need_init = not torch.is_tensor(getattr(batch, "inter_pair_lig_atom_index", None))
        if force_update or need_init:
            orig_res_pos = getattr(batch, "prot_res_pos", None)
            if torch.is_tensor(getattr(flex_state, "prot_res_pos_t", None)):
                batch.prot_res_pos = flex_state.prot_res_pos_t.to(device=device, dtype=torch.float32)
            try:
                _update_dynamic_interaction_prior_inplace(
                    batch, x, max_types=max_types,
                    topk_per_lig=int(getattr(args, "inter_prior_topk_per_lig", 6)),
                    dist_cutoff=float(getattr(args, "inter_prior_dist_cutoff", 7.5)),
                    max_pairs_total=int(getattr(args, "inter_prior_max_pairs", 4096)),
                )
            finally:
                if orig_res_pos is not None:
                    batch.prot_res_pos = orig_res_pos
    else:
        _set_empty_interaction_tensors_inplace(batch, max_types=max_types, device=device)
    class _ForwardCfg:
        pass

    forward_cfg = _ForwardCfg()
    # Default strict path strips crystal/PLIP interaction labels.  If the user
    # explicitly enables --dynamic-interaction-prior, the tensors were rebuilt
    # above from the current generated pose, so pass that non-leaking ablation
    # through instead of silently computing and stripping it.
    forward_cfg.allow_label_interaction_forward = bool(dyn_enabled)
    forward_cfg.strip_interaction_from_forward = not bool(dyn_enabled)
    # Runtime masks are refreshed by _update_runtime_flex_masks_inplace() from
    # the generated ligand pose. Do not let the trainer helper rebuild/overwrite
    # them with its baked-in training defaults.
    forward_cfg.strip_flex_label_masks_from_forward = False
    forward_cfg.use_current_pose_flex_masks_forward = False
    kw = _model_kwargs_from_batch(
        batch,
        lig_atom_pos_t=x,
        t=t_vec,
        use_esm_sidecar=use_esm_sidecar,
        fm_batch=fm_obj,
        cfg=forward_cfg,
    )
    # Hard no-leak inference contract: model forward may only use current pose, protein fields,
    # topology, and optional RDKit/energy/ESM features.  GT PLIP/interaction labels are not
    # available in real use and are forced off even if a caller accidentally populated them.
    kw["allow_label_interaction_forward"] = bool(dyn_enabled)
    kw["strip_interaction_from_forward"] = not bool(dyn_enabled)
    kw["strip_flex_label_masks_from_forward"] = False
    kw["use_current_pose_flex_masks_forward"] = False
    if fm_obj is not None:
        kw["flex_atom_pos_t"] = flex_state.flex_atom_pos_t
        kw["chi_t"] = flex_state.chi_t
        kw["chi_enable_mask"] = flex_state.chi_enable_mask
        kw["chi_core_mask"] = getattr(batch, "chi_core_mask", None)
        kw["chi_outer_mask"] = getattr(batch, "chi_outer_mask", None)
    else:
        kw["flex_atom_pos_t"] = None
        kw["chi_t"] = None
        kw["chi_enable_mask"] = None
        kw["chi_core_mask"] = None
        kw["chi_outer_mask"] = None
    if torch.is_tensor(getattr(flex_state, "prot_res_pos_t", None)):
        kw["prot_res_pos"] = flex_state.prot_res_pos_t
    if torch.is_tensor(getattr(flex_state, "prot_atom_pos_t", None)):
        kw["prot_atom_pos"] = flex_state.prot_atom_pos_t
    if torch.is_tensor(getattr(flex_state, "prot_site_pos_t", None)):
        kw["sidecar_prot_site_pos"] = flex_state.prot_site_pos_t
    if torch.is_tensor(getattr(flex_state, "prot_site_dir_t", None)):
        kw["sidecar_prot_site_dir"] = flex_state.prot_site_dir_t
    forward_diag = {
        "kw_has_esm": bool(torch.is_tensor(kw.get("sidecar_esm_res_emb", None)) and int(kw["sidecar_esm_res_emb"].numel()) > 0),
        "kw_has_prot_atom_pos": bool(torch.is_tensor(kw.get("prot_atom_pos", None)) and int(kw["prot_atom_pos"].numel()) > 0),
        "kw_has_dynamic_prot_res_pos": bool(torch.is_tensor(getattr(flex_state, "prot_res_pos_t", None)) and int(flex_state.prot_res_pos_t.numel()) > 0),
        "kw_has_dynamic_prot_atom_pos": bool(torch.is_tensor(getattr(flex_state, "prot_atom_pos_t", None)) and int(flex_state.prot_atom_pos_t.numel()) > 0),
        "kw_has_dynamic_prot_site_pos": bool(torch.is_tensor(getattr(flex_state, "prot_site_pos_t", None)) and int(flex_state.prot_site_pos_t.numel()) > 0),
        "kw_has_energy_lig_vdw": bool(torch.is_tensor(kw.get("sidecar_lig_vdw_radius", None)) and int(kw["sidecar_lig_vdw_radius"].numel()) > 0),
        "kw_chi_enable_count": _mask_count(kw.get("chi_enable_mask", None)),
        "kw_chi_core_count": _mask_count(kw.get("chi_core_mask", None)),
        "kw_chi_outer_count": _mask_count(kw.get("chi_outer_mask", None)),
        "kw_strip_interaction_from_forward": bool(kw.get("strip_interaction_from_forward", True)),
        "kw_allow_label_interaction_forward": bool(kw.get("allow_label_interaction_forward", False)),
    }
    with torch.no_grad(), _autocast(amp, amp_dtype, device):
        out = _call_model(model, kw, {"return_aux": bool(return_aux), "epoch": 0})
    if isinstance(out, tuple) and len(out) == 2:
        aux = out[1] if isinstance(out[1], dict) else {}
        try:
            aux = dict(aux)
            aux["_forward_diag"] = forward_diag
        except Exception:
            pass
        return out[0], aux
    return out, {"_forward_diag": forward_diag}


def _apply_ligand_pred_step(
    x: torch.Tensor,
    preds: Any,
    batch: Any,
    dt: float,
    trans_scale: float,
    *,
    recenter_after_torsion: bool = True,
    args: Any = None,
) -> torch.Tensor:
    x = x.clone()
    B = int(batch.n_atom.shape[0])
    if getattr(preds, "theta_dot", None) is not None and preds.theta_dot.numel() > 0 and batch.rotatable_bonds.numel() > 0:
        centers_before = []
        if bool(recenter_after_torsion):
            for b in range(B):
                m = (batch.atom_batch == b)
                centers_before.append(x[m].mean(dim=0, keepdim=True) if bool(m.any()) else None)
        tor_scale = float(getattr(args, "ligand_torsion_update_scale", 1.0) if args is not None else 1.0)
        tor_clip_deg = float(getattr(args, "ligand_torsion_update_clip_deg", 45.0) if args is not None else 45.0)
        angles = preds.theta_dot.to(torch.float32) * float(dt) * tor_scale
        if tor_clip_deg > 0.0:
            angles = angles.clamp(-tor_clip_deg * math.pi / 180.0, tor_clip_deg * math.pi / 180.0)
        angles = angles.to(x.dtype)
        apply_torsions_inplace(x, batch.rotatable_bonds, batch.torsion_group_tid, batch.torsion_group_index, angles)
        if bool(recenter_after_torsion):
            for b, c_before in enumerate(centers_before):
                if c_before is None:
                    continue
                m = (batch.atom_batch == b)
                if bool(m.any()):
                    x[m] = x[m] + (c_before - x[m].mean(dim=0, keepdim=True))
    if getattr(preds, "omega", None) is not None:
        w = preds.omega.to(torch.float32) * float(dt)
        R = axis_angle_to_matrix(w).to(x.dtype)
        for b in range(B):
            m = (batch.atom_batch == b)
            if bool(m.any()):
                xb = x[m]
                c = xb.mean(dim=0, keepdim=True)
                x[m] = (xb - c) @ R[b].T + c
    if getattr(preds, "v_trans", None) is not None:
        delta = (preds.v_trans.to(torch.float32) * float(trans_scale) * float(dt)).to(x.dtype)
        x = x + delta[batch.atom_batch]
    return x


def _apply_flex_pred_step(flex_state: FlexState, preds: Any, aux: Dict[str, Any], batch: Any, dt: float) -> FlexState:
    if flex_state.chi_t is None or flex_state.flex_atom_pos_t is None or flex_state.flex_atom_pos_base is None:
        return flex_state
    if getattr(preds, "chi_dot", None) is None or int(preds.chi_dot.numel()) == 0:
        return flex_state
    local_idx = aux.get("local_chi_index", None)
    if not torch.is_tensor(local_idx) or int(local_idx.numel()) != int(preds.chi_dot.numel()):
        return flex_state
    local_idx = local_idx.to(device=flex_state.chi_t.device, dtype=torch.long)
    valid = (local_idx >= 0) & (local_idx < int(flex_state.chi_t.numel()))
    if not bool(valid.any()):
        return flex_state
    chi_new = flex_state.chi_t.clone()
    chi_new[local_idx[valid]] = ((chi_new[local_idx[valid]].to(torch.float32) + preds.chi_dot[valid].to(torch.float32) * float(dt) + math.pi) % (2.0 * math.pi)) - math.pi
    mask = flex_state.chi_enable_mask
    flex_new = rebuild_flex_atom_pos_from_chi(
        flex_atom_pos_base=flex_state.flex_atom_pos_base,
        chi_angles=chi_new,
        chi_init_deg=batch.chi_init_deg,
        chi_axis_bond_index=batch.chi_axis_bond_index,
        chi_atom_index=batch.chi_atom_index,
        chi_atom_ptr=batch.chi_atom_ptr,
        chi_mask=mask,
    )
    prot_atom_new = _sync_flex_atoms_into_prot_atoms(getattr(flex_state, "prot_atom_pos_t", None), flex_new, batch)
    return _with_flex_state(flex_state, chi_t=chi_new, flex_atom_pos_t=flex_new, chi_enable_mask=mask, prot_atom_pos_t=prot_atom_new)


def _apply_residue_rigid_transform(
    points: Optional[torch.Tensor],
    parent_res_index: Optional[torch.Tensor],
    center_before: torch.Tensor,
    center_after: torch.Tensor,
    rot_by_res: torch.Tensor,
) -> Optional[torch.Tensor]:
    if not torch.is_tensor(points) or not torch.is_tensor(parent_res_index):
        return points
    if int(points.numel()) == 0 or int(parent_res_index.numel()) != int(points.shape[0]):
        return points
    n_res = int(center_before.shape[0])
    parent = parent_res_index.to(device=points.device, dtype=torch.long).view(-1)
    valid = (parent >= 0) & (parent < n_res)
    if not bool(valid.any()):
        return points
    out = points.to(torch.float32).clone()
    p = parent[valid]
    rel = out[valid] - center_before.to(device=points.device, dtype=torch.float32)[p]
    R = rot_by_res.to(device=points.device, dtype=torch.float32)[p]
    out[valid] = torch.bmm(rel.unsqueeze(1), R.transpose(1, 2)).squeeze(1) + center_after.to(device=points.device, dtype=torch.float32)[p]
    return out.to(dtype=points.dtype)


def _apply_residue_rigid_rotation_to_dirs(
    dirs: Optional[torch.Tensor],
    parent_res_index: Optional[torch.Tensor],
    rot_by_res: torch.Tensor,
) -> Optional[torch.Tensor]:
    if not torch.is_tensor(dirs) or not torch.is_tensor(parent_res_index):
        return dirs
    if int(dirs.numel()) == 0 or int(parent_res_index.numel()) != int(dirs.shape[0]):
        return dirs
    n_res = int(rot_by_res.shape[0])
    parent = parent_res_index.to(device=dirs.device, dtype=torch.long).view(-1)
    valid = (parent >= 0) & (parent < n_res)
    if not bool(valid.any()):
        return dirs
    out = dirs.to(torch.float32).clone()
    R = rot_by_res.to(device=dirs.device, dtype=torch.float32)[parent[valid]]
    out[valid] = torch.bmm(out[valid].unsqueeze(1), R.transpose(1, 2)).squeeze(1)
    n = out.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    out = out / n
    return out.to(dtype=dirs.dtype)


def _flex_to_prot_atom_index(batch: Any, device: torch.device) -> Optional[torch.Tensor]:
    cached = getattr(batch, "_flex_to_prot_atom_index_cache", None)
    if torch.is_tensor(cached):
        return cached.to(device=device, dtype=torch.long)
    prot_pos = getattr(batch, "prot_atom_pos", None)
    prot_res = getattr(batch, "prot_atom_res_index", None)
    flex_pos = getattr(batch, "flex_atom_pos_gt", None)
    flex_res = getattr(batch, "flex_atom_parent_res_index", None)
    if not all(torch.is_tensor(x) for x in (prot_pos, prot_res, flex_pos, flex_res)):
        return None
    if int(prot_pos.numel()) == 0 or int(flex_pos.numel()) == 0:
        return None
    prot_pos_cpu = prot_pos.detach().to(device="cpu", dtype=torch.float32)
    prot_res_cpu = prot_res.detach().to(device="cpu", dtype=torch.long).view(-1)
    flex_pos_cpu = flex_pos.detach().to(device="cpu", dtype=torch.float32)
    flex_res_cpu = flex_res.detach().to(device="cpu", dtype=torch.long).view(-1)
    out = torch.full((int(flex_pos_cpu.shape[0]),), -1, dtype=torch.long)
    for r in torch.unique(flex_res_cpu[flex_res_cpu >= 0]).tolist():
        pidx = torch.nonzero(prot_res_cpu == int(r), as_tuple=False).view(-1)
        fidx = torch.nonzero(flex_res_cpu == int(r), as_tuple=False).view(-1)
        if int(pidx.numel()) == 0 or int(fidx.numel()) == 0:
            continue
        d = torch.cdist(flex_pos_cpu[fidx], prot_pos_cpu[pidx])
        best_d, best_j = d.min(dim=1)
        keep = best_d <= 1.0e-3
        if bool(keep.any()):
            out[fidx[keep]] = pidx[best_j[keep]]
    batch._flex_to_prot_atom_index_cache = out
    return out.to(device=device, dtype=torch.long)


def _sync_flex_atoms_into_prot_atoms(prot_atom_pos: Optional[torch.Tensor], flex_atom_pos: Optional[torch.Tensor], batch: Any) -> Optional[torch.Tensor]:
    if not torch.is_tensor(prot_atom_pos) or not torch.is_tensor(flex_atom_pos) or int(flex_atom_pos.numel()) == 0:
        return prot_atom_pos
    idx = _flex_to_prot_atom_index(batch, prot_atom_pos.device)
    if not torch.is_tensor(idx) or int(idx.numel()) != int(flex_atom_pos.shape[0]):
        return prot_atom_pos
    valid = (idx >= 0) & (idx < int(prot_atom_pos.shape[0]))
    if not bool(valid.any()):
        return prot_atom_pos
    out = prot_atom_pos.clone()
    out[idx[valid]] = flex_atom_pos.to(device=prot_atom_pos.device, dtype=out.dtype)[valid]
    return out




def _tensor_quantile_95(x: torch.Tensor) -> float:
    if not torch.is_tensor(x) or int(x.numel()) == 0:
        return float("nan")
    y = x.detach().to(torch.float32).view(-1)
    if int(y.numel()) == 1:
        return float(y.item())
    return float(torch.quantile(y, 0.95).item())


def _safe_mask_from_indices(indices: Any, n: int, device: torch.device) -> Optional[torch.Tensor]:
    if not torch.is_tensor(indices):
        return None
    idx = indices.detach().to(device=device, dtype=torch.long).view(-1)
    valid = (idx >= 0) & (idx < int(n))
    if not bool(valid.any()):
        return torch.zeros((int(n),), device=device, dtype=torch.bool)
    out = torch.zeros((int(n),), device=device, dtype=torch.bool)
    out[idx[valid]] = True
    return out


def _protein_frame_scope_masks(batch: Any, aux: Optional[Dict[str, Any]], n_res: int, device: torch.device) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], str]:
    if not isinstance(aux, dict):
        return None, None, "no_aux"
    context = _safe_mask_from_indices(aux.get("local_res_index", None), n_res, device)
    local = None
    local_chi = aux.get("local_chi_index", None)
    chi_res = getattr(batch, "chi_res_index", None)
    if torch.is_tensor(local_chi) and torch.is_tensor(chi_res):
        idx = local_chi.detach().to(device=chi_res.device, dtype=torch.long).view(-1)
        valid = (idx >= 0) & (idx < int(chi_res.numel()))
        if bool(valid.any()):
            local_res = chi_res.detach().to(device=device, dtype=torch.long).view(-1)[idx[valid].to(device=device)]
            local = _safe_mask_from_indices(local_res, n_res, device)
        else:
            local = torch.zeros((int(n_res),), device=device, dtype=torch.bool)
    if context is None and local is None:
        return None, None, "no_local_or_context_indices"
    return local, context, "ok"


def _protein_frame_stable_core_mask(batch: Any, n_res: int, device: torch.device) -> Optional[torch.Tensor]:
    for name in ("coflow_v05_stable_core_mask", "coflow_region_stable_core_mask", "coflow_stable_core_mask"):
        v = getattr(batch, name, None)
        if torch.is_tensor(v) and int(v.numel()) == int(n_res):
            return v.to(device=device, dtype=torch.bool).view(-1)
    return None


def _protein_ligand_clash_diag_from_state(lig_pos: torch.Tensor, batch: Any, flex_state: FlexState) -> Dict[str, float]:
    out = {"clash": float("nan"), "severe_clash_pairs": float("nan")}
    try:
        if not torch.is_tensor(lig_pos):
            return out
        site_pos = getattr(flex_state, "prot_site_pos_t", None)
        if not torch.is_tensor(site_pos):
            site_pos = getattr(batch, "sidecar_prot_site_pos", None)
        rA = getattr(batch, "sidecar_lig_vdw_radius", None)
        rS = getattr(batch, "sidecar_prot_site_vdw_radius", None)
        atom_batch = getattr(batch, "atom_batch", None)
        site_batch = getattr(batch, "prot_site_batch", None)
        valid_site = getattr(batch, "sidecar_prot_site_valid", None)
        if not all(torch.is_tensor(x) for x in (site_pos, rA, rS, atom_batch, site_batch)):
            return out
        device = lig_pos.device
        x = lig_pos.to(torch.float32)
        s = site_pos.to(device=device, dtype=torch.float32)
        rA = rA.to(device=device, dtype=torch.float32).view(-1)
        rS = rS.to(device=device, dtype=torch.float32).view(-1)
        ab = atom_batch.to(device=device, dtype=torch.long).view(-1)
        sb = site_batch.to(device=device, dtype=torch.long).view(-1)
        sv = valid_site.to(device=device).bool().view(-1) if torch.is_tensor(valid_site) and int(valid_site.numel()) == int(s.shape[0]) else torch.ones((int(s.shape[0]),), device=device, dtype=torch.bool)
        B = int(getattr(batch, "n_atom", torch.tensor([0])).numel()) if torch.is_tensor(getattr(batch, "n_atom", None)) else int(ab.max().item() + 1 if ab.numel() else 1)
        total_clash = 0.0
        total_atoms = 0
        total_severe = 0
        beta = 5.0
        for bi in range(B):
            am = (ab == bi)
            sm = (sb == bi) & sv
            if not bool(am.any()) or not bool(sm.any()):
                continue
            d = torch.cdist(x[am], s[sm]).clamp_min(1e-6)
            overlap = rA[am].view(-1, 1) + rS[sm].view(1, -1) - d
            pen = torch.nn.functional.softplus(beta * overlap) / beta
            total_clash += float(pen.sum().detach().cpu().item())
            total_atoms += int(am.sum().item())
            total_severe += int((overlap > 0.4).sum().detach().cpu().item())
        out["clash"] = total_clash / max(1, total_atoms)
        out["severe_clash_pairs"] = float(total_severe)
    except Exception:
        pass
    return out


def _protein_frame_schedule_factor(args: argparse.Namespace | None, *, rotation: bool = False) -> float:
    if args is None:
        return 1.0
    warmup = int(getattr(args, "protein_frame_warmup_steps", 0) or 0)
    typ = str(getattr(args, "protein_frame_schedule_type", "constant") or "constant").lower()
    start_name = "protein_frame_rotation_start_scale" if rotation else "protein_frame_start_scale"
    final_name = "protein_frame_rotation_final_scale" if rotation else "protein_frame_final_scale"
    try:
        start = float(getattr(args, start_name, 0.0))
    except Exception:
        start = 0.0
    try:
        final = float(getattr(args, final_name, 1.0))
    except Exception:
        final = 1.0
    step = int(getattr(args, "_protein_frame_step", 0) or 0)
    if warmup <= 0 or typ == "constant":
        return float(final)
    u = min(1.0, max(0.0, float(step + 1) / float(max(1, warmup))))
    if typ == "cosine":
        u = 0.5 - 0.5 * math.cos(math.pi * u)
    elif typ != "linear":
        u = 1.0
    return float(start + (final - start) * u)


def _protein_frame_distance_bin_diag(aux: Optional[Dict[str, Any]], update_norm: torch.Tensor, n_res: int, device: torch.device) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if not isinstance(aux, dict):
        return out
    ridx = aux.get("local_res_index", None)
    dmin = aux.get("local_res_min_dist", None)
    if not (torch.is_tensor(ridx) and torch.is_tensor(dmin)):
        return out
    try:
        ridx = ridx.to(device=device, dtype=torch.long).view(-1)
        dmin = dmin.to(device=device, dtype=torch.float32).view(-1)
        m = (ridx >= 0) & (ridx < int(n_res)) & torch.isfinite(dmin)
        if not bool(m.any()):
            return out
        r = ridx[m]; d = dmin[m]
        bins = [(0.0, 4.0, "0_4"), (4.0, 6.0, "4_6"), (6.0, 8.0, "6_8"), (8.0, 1e6, "8p")]
        for lo, hi, name in bins:
            bm = (d >= lo) & (d < hi)
            if bool(bm.any()):
                vals = update_norm[r[bm]]
                out[f"protein_frame_update_distbin_{name}_mean"] = float(vals.mean().detach().cpu().item())
                out[f"protein_frame_update_distbin_{name}_n"] = float(vals.numel())
            else:
                out[f"protein_frame_update_distbin_{name}_mean"] = 0.0
                out[f"protein_frame_update_distbin_{name}_n"] = 0.0
    except Exception:
        pass
    return out

def _apply_protein_frame_pred_step(flex_state: FlexState, preds: Any, batch: Any, dt: float, args: argparse.Namespace | None, aux: Optional[Dict[str, Any]] = None) -> FlexState:
    diag: Dict[str, Any] = {"protein_frame_diag_safe": 0.0, "protein_frame_diag_reason": "not_run"}
    if args is not None:
        setattr(args, "_last_protein_frame_diag", diag)
    if not bool(getattr(args, "protein_frame_closed_loop", False) if args is not None else False):
        diag.update({"protein_frame_diag_reason": "closed_loop_disabled"})
        return flex_state
    prot_pos = getattr(flex_state, "prot_res_pos_t", None)
    res_tr = getattr(preds, "res_tr_update", None)
    if not torch.is_tensor(prot_pos) or not torch.is_tensor(res_tr) or tuple(res_tr.shape) != tuple(prot_pos.shape):
        diag.update({"protein_frame_diag_reason": "missing_or_shape_mismatch"})
        return flex_state

    n_res = int(prot_pos.shape[0])
    device = prot_pos.device
    base_scale = float(getattr(args, "protein_frame_update_scale", 1.0) if args is not None else 1.0)
    base_rot_scale = float(getattr(args, "protein_frame_rotation_scale", 1.0) if args is not None else 1.0)
    sched_scale = _protein_frame_schedule_factor(args, rotation=False)
    sched_rot_scale = _protein_frame_schedule_factor(args, rotation=True)
    scale = base_scale * sched_scale
    rot_scale = base_rot_scale * sched_rot_scale
    gate = getattr(preds, "res_frame_gate", None)
    if torch.is_tensor(gate) and int(gate.numel()) == n_res:
        g1 = gate.to(device=device, dtype=torch.float32).view(-1).clamp(0.0, 1.0)
        gate_reason = "ok"
    else:
        g1 = torch.ones((n_res,), device=device, dtype=torch.float32)
        gate_reason = "missing_gate_using_ones"
    # Protein frame outputs already contain their state-conditioned amplitude.
    # Legacy gate fields are diagnostics/compatibility only and must not scale
    # or threshold the update a second time.
    apply_mask = torch.ones((n_res,), device=device, dtype=torch.bool)

    local_mask, context_mask, scope_reason = _protein_frame_scope_masks(batch, aux, n_res, device)
    scope = str(getattr(args, "protein_frame_apply_scope", "all") if args is not None else "all").lower()
    scope_diag_safe = 1.0
    if scope == "all":
        scope_mask = torch.ones((n_res,), device=device, dtype=torch.bool)
    elif scope == "context":
        if context_mask is None:
            scope_mask = torch.zeros((n_res,), device=device, dtype=torch.bool)
            scope_diag_safe = 0.0
        else:
            scope_mask = context_mask
    elif scope == "local_or_context":
        if local_mask is None and context_mask is None:
            scope_mask = torch.zeros((n_res,), device=device, dtype=torch.bool)
            scope_diag_safe = 0.0
        else:
            scope_mask = torch.zeros((n_res,), device=device, dtype=torch.bool)
            if local_mask is not None:
                scope_mask |= local_mask
            if context_mask is not None:
                scope_mask |= context_mask
    elif scope == "high_gate":
        scope_mask = torch.ones((n_res,), device=device, dtype=torch.bool)
    else:
        scope_mask = torch.ones((n_res,), device=device, dtype=torch.bool)
        scope_reason = f"unknown_scope_{scope}_using_all"
    if scope != "all" and scope_diag_safe <= 0.0:
        msg = f"[WARN][PROTEIN_FRAME_SCOPE] protein_frame_scope_diag_safe=0 reason={scope_reason} scope={scope}; applying no residue-frame update for this step"
        try:
            print(msg, flush=True)
        except Exception:
            pass
    apply_mask &= scope_mask

    stable_mask = _protein_frame_stable_core_mask(batch, n_res, device)
    stable_disabled_n = 0
    if bool(getattr(args, "protein_frame_disable_stable_core", True) if args is not None else True) and torch.is_tensor(stable_mask) and int(stable_mask.numel()) == n_res:
        stable_disabled_n = int((apply_mask & stable_mask).sum().item())
        apply_mask &= ~stable_mask
    apply_mask_f = apply_mask.to(torch.float32).view(-1, 1)

    max_step = float(getattr(args, "protein_frame_update_clip", 1.5) if args is not None else 1.5)
    raw_delta = res_tr.to(device=device, dtype=torch.float32) * float(dt) * scale
    delta = raw_delta * apply_mask_f
    if max_step > 0 and int(delta.numel()) > 0:
        n = delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        delta = delta * (torch.clamp(n, max=max_step) / n)
    prot_new = prot_pos.to(torch.float32) + delta

    res_rot = getattr(preds, "res_rot_update", None)
    if torch.is_tensor(res_rot) and tuple(res_rot.shape) == tuple(prot_pos.shape):
        rot_vec = res_rot.to(device=device, dtype=torch.float32) * float(dt) * rot_scale * apply_mask_f
        max_rot_deg = float(getattr(args, "protein_frame_rotation_clip_deg", 10.0) if args is not None else 10.0)
        if max_rot_deg > 0 and int(rot_vec.numel()) > 0:
            max_rot = float(max_rot_deg) * math.pi / 180.0
            rn = rot_vec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            rot_vec = rot_vec * (torch.clamp(rn, max=max_rot) / rn)
    else:
        rot_vec = torch.zeros_like(prot_new)

    capped_residue_n = 0
    cap = float(getattr(args, "protein_frame_cum_disp_cap", 0.0) if args is not None else 0.0)
    init_pos = getattr(batch, "prot_res_pos", None)
    if cap > 0.0 and torch.is_tensor(init_pos) and tuple(init_pos.shape) == tuple(prot_new.shape):
        init = init_pos.to(device=device, dtype=torch.float32)
        disp = prot_new - init
        dn = disp.norm(dim=-1, keepdim=True).clamp_min(1e-8)
        cap_mask = (dn.view(-1) > cap) & apply_mask
        capped_residue_n = int(cap_mask.sum().item())
        if bool(cap_mask.any()):
            prot_capped = init + disp * (torch.clamp(dn, max=cap) / dn)
            prot_new = torch.where(cap_mask.view(-1, 1), prot_capped, prot_new)
            delta = prot_new - prot_pos.to(torch.float32)

    R = axis_angle_to_matrix(rot_vec).to(torch.float32)

    prot_atom_new = _apply_residue_rigid_transform(
        getattr(flex_state, "prot_atom_pos_t", None),
        getattr(batch, "prot_atom_res_index", None),
        prot_pos.to(torch.float32),
        prot_new.to(torch.float32),
        R,
    )
    flex_base_new = _apply_residue_rigid_transform(
        getattr(flex_state, "flex_atom_pos_base", None),
        getattr(batch, "flex_atom_parent_res_index", None),
        prot_pos.to(torch.float32),
        prot_new.to(torch.float32),
        R,
    )
    flex_atom_new = _apply_residue_rigid_transform(
        getattr(flex_state, "flex_atom_pos_t", None),
        getattr(batch, "flex_atom_parent_res_index", None),
        prot_pos.to(torch.float32),
        prot_new.to(torch.float32),
        R,
    )
    prot_site_new = _apply_residue_rigid_transform(
        getattr(flex_state, "prot_site_pos_t", None),
        getattr(batch, "sidecar_site2res_index", None),
        prot_pos.to(torch.float32),
        prot_new.to(torch.float32),
        R,
    )
    prot_site_dir_new = _apply_residue_rigid_rotation_to_dirs(
        getattr(flex_state, "prot_site_dir_t", None),
        getattr(batch, "sidecar_site2res_index", None),
        R,
    )
    prot_atom_new = _sync_flex_atoms_into_prot_atoms(prot_atom_new, flex_atom_new, batch)

    step_tr = delta.norm(dim=-1)
    step_rot_deg = rot_vec.norm(dim=-1) * 180.0 / math.pi
    init_pos2 = getattr(batch, "prot_res_pos", None)
    if torch.is_tensor(init_pos2) and tuple(init_pos2.shape) == tuple(prot_new.shape):
        cum = (prot_new.detach().to(torch.float32) - init_pos2.to(device=device, dtype=torch.float32)).norm(dim=-1)
    else:
        cum = torch.full((n_res,), float("nan"), device=device)
    local_update_mean = float("nan")
    context_update_mean = float("nan")
    outside_update_mean = float("nan")
    if local_mask is not None and bool(local_mask.any()):
        local_update_mean = float(step_tr[local_mask].mean().detach().cpu().item())
    if context_mask is not None and bool(context_mask.any()):
        context_update_mean = float(step_tr[context_mask].mean().detach().cpu().item())
    if context_mask is not None:
        outside = ~context_mask
        if bool(outside.any()):
            outside_update_mean = float(step_tr[outside].mean().detach().cpu().item())
    diag.update({
        "protein_frame_diag_safe": 1.0,
        "protein_frame_diag_reason": "ok",
        "protein_frame_scope_diag_safe": float(scope_diag_safe),
        "protein_frame_scope_diag_reason": scope_reason,
        "protein_frame_gate_reason": gate_reason,
        "effective_protein_frame_scale": float(scale),
        "effective_protein_frame_rot_scale": float(rot_scale),
        "protein_frame_step_tr_norm_mean": float(step_tr.mean().detach().cpu().item()) if int(step_tr.numel()) else 0.0,
        "protein_frame_step_tr_norm_max": float(step_tr.max().detach().cpu().item()) if int(step_tr.numel()) else 0.0,
        "protein_frame_step_rot_deg_mean": float(step_rot_deg.mean().detach().cpu().item()) if int(step_rot_deg.numel()) else 0.0,
        "protein_frame_step_rot_deg_max": float(step_rot_deg.max().detach().cpu().item()) if int(step_rot_deg.numel()) else 0.0,
        "protein_frame_cum_ca_disp_mean": float(torch.nan_to_num(cum, nan=0.0).mean().detach().cpu().item()) if int(cum.numel()) else 0.0,
        "protein_frame_cum_ca_disp_max": float(torch.nan_to_num(cum, nan=0.0).max().detach().cpu().item()) if int(cum.numel()) else 0.0,
        "protein_frame_cum_ca_disp_p95": _tensor_quantile_95(torch.nan_to_num(cum, nan=0.0)),
        "res_frame_gate_mean": float(g1.mean().detach().cpu().item()) if int(g1.numel()) else 0.0,
        "res_frame_gate_p95": _tensor_quantile_95(g1),
        "res_frame_gate_active_frac": float((g1 > 0.5).to(torch.float32).mean().detach().cpu().item()) if int(g1.numel()) else 0.0,
        "local_res_frame_update_mean": local_update_mean,
        "context_res_frame_update_mean": context_update_mean,
        "outside_res_frame_update_mean": outside_update_mean,
        "protein_frame_apply_residue_n": float(apply_mask.to(torch.float32).sum().item()),
        "protein_frame_stable_core_disabled_n": float(stable_disabled_n),
        "protein_frame_capped_residue_n": float(capped_residue_n),
    })
    if bool(getattr(args, "protein_frame_log_distance_bins", False) if args is not None else False):
        diag.update(_protein_frame_distance_bin_diag(aux, step_tr, n_res, device))
    if args is not None:
        setattr(args, "_last_protein_frame_diag", diag)

    return _with_flex_state(
        flex_state,
        flex_atom_pos_t=flex_atom_new,
        flex_atom_pos_base=flex_base_new,
        prot_res_pos_t=prot_new,
        prot_atom_pos_t=prot_atom_new,
        prot_site_pos_t=prot_site_new,
        prot_site_dir_t=prot_site_dir_new,
    )

def _denoise_integrate(
    model: Any,
    batch: Any,
    x_init: torch.Tensor,
    *,
    t_start: float,
    n_steps: int,
    trans_scale: float,
    use_esm_sidecar: bool,
    amp: bool,
    amp_dtype: str,
    device: torch.device,
    update_protein: bool,
    time_power: float = 1.0,
    t_end: float = 1.0,
    integrator: str = "euler",
    args: argparse.Namespace | None = None,
) -> Tuple[torch.Tensor, FlexState]:
    x = x_init.clone()
    flex_state = _init_flex_state(batch, device=device, update_protein=bool(update_protein))
    t_end = float(t_end)
    if n_steps <= 0 or float(t_start) >= t_end - 1e-8:
        return x, flex_state
    ts = _make_time_schedule(float(t_start), int(n_steps), float(time_power), t_end=t_end)
    inter_every = max(1, int(getattr(args, "inter_prior_update_every", 1) if args is not None else 1))
    flex_every = max(1, int(getattr(args, "flex_mask_update_every", 1) if args is not None else 1))
    progress_every = int(getattr(args, "progress_every", 0) if args is not None else 0)
    stage_name = _canonical_stage_name(getattr(args, "_runtime_stage", "infer") if args is not None else "infer")
    recenter_after_torsion = bool(getattr(args, "recenter_after_torsion", True) if args is not None else True)
    ref_ctx = getattr(args, "_step_trace_ref_ctx", None) if args is not None else None
    complex_id = str(getattr(args, "_trace_complex_id", "") if args is not None else "")
    sample_offset = int(getattr(args, "_trace_sample_offset", 0) if args is not None else 0)
    trace_max = int(getattr(args, "step_trace_max_poses", 0) if args is not None else 0)
    trace_every = max(1, int(getattr(args, "step_trace_every", 1) if args is not None else 1))
    do_trace = _trace_enabled(args)
    do_field = _field_audit_enabled(args)
    trace_file = _trace_path(args, str(getattr(args, "step_trace_jsonl", "step_trace.jsonl"))) if args is not None else Path("step_trace.jsonl")
    field_file = _trace_path(args, str(getattr(args, "field_activity_jsonl", "field_activity.jsonl"))) if args is not None else Path("field_activity.jsonl")
    B = int(batch.n_atom.shape[0]) if torch.is_tensor(getattr(batch, "n_atom", None)) else 1
    for s in range(int(n_steps)):
        t0 = float(ts[s]); t1 = float(ts[s + 1]); dt = float(t1 - t0)
        if args is not None:
            setattr(args, "_protein_frame_step", int(s))
            setattr(args, "_protein_frame_n_steps", int(n_steps))
        refresh_flex = (s == 0) or (flex_every <= 1) or ((s % flex_every) == 0)
        refresh_inter = (s == 0) or (inter_every <= 1) or ((s % inter_every) == 0)
        if args is not None:
            setattr(args, "_force_update_dynamic_interaction_prior", bool(refresh_inter))
        if refresh_flex:
            flex_state = _update_runtime_flex_masks_inplace(batch, x, flex_state, args)
        if progress_every > 0 and (s == 0 or (s + 1) % progress_every == 0 or s == int(n_steps) - 1):
            print(f"[INTEGRATE] stage={stage_name} step={s+1}/{int(n_steps)} B={B} refresh_flex={int(refresh_flex)} refresh_inter={int(refresh_inter)}", flush=True)

        x_before = x.clone()
        flex_before = FlexState(
            chi_t=flex_state.chi_t.clone() if torch.is_tensor(flex_state.chi_t) else flex_state.chi_t,
            flex_atom_pos_t=flex_state.flex_atom_pos_t.clone() if torch.is_tensor(flex_state.flex_atom_pos_t) else flex_state.flex_atom_pos_t,
            chi_enable_mask=flex_state.chi_enable_mask.clone() if torch.is_tensor(flex_state.chi_enable_mask) else flex_state.chi_enable_mask,
            flex_atom_pos_base=flex_state.flex_atom_pos_base,
            prot_res_pos_t=flex_state.prot_res_pos_t.clone() if torch.is_tensor(flex_state.prot_res_pos_t) else flex_state.prot_res_pos_t,
            prot_atom_pos_t=flex_state.prot_atom_pos_t.clone() if torch.is_tensor(flex_state.prot_atom_pos_t) else flex_state.prot_atom_pos_t,
            prot_site_pos_t=flex_state.prot_site_pos_t.clone() if torch.is_tensor(flex_state.prot_site_pos_t) else flex_state.prot_site_pos_t,
            prot_site_dir_t=flex_state.prot_site_dir_t.clone() if torch.is_tensor(flex_state.prot_site_dir_t) else flex_state.prot_site_dir_t,
        )
        eval_before: Dict[int, Dict[str, Any]] = {}
        if do_trace and (s % trace_every == 0) and ref_ctx:
            max_b = B if trace_max <= 0 else min(B, trace_max)
            for bi in range(max_b):
                eval_before[bi] = _eval_step_reference(_coords_by_sample(x_before, batch.atom_batch, bi), ref_ctx)

        preds0, aux0 = _model_step(model, batch, x, flex_state, t_scalar=t0, use_esm_sidecar=use_esm_sidecar, amp=amp, amp_dtype=amp_dtype, device=device, return_aux=True, args=args)
        if do_field:
            payload = {
                "complex_id": complex_id,
                "stage": stage_name,
                "step": int(s),
                "t0": float(t0),
                "t1": float(t1),
                "dt": float(dt),
                "refresh_flex": bool(refresh_flex),
                "refresh_inter": bool(refresh_inter),
                "batch_size": int(B),
                "stage_row_index_start": int(sample_offset),
                "stage_row_index_end": int(sample_offset + max(0, B - 1)),
            }
            if B > 0:
                payload["candidate_id_start"] = _candidate_trace_fields(complex_id, stage_name, int(sample_offset))["candidate_id"]
                payload["candidate_id_end"] = _candidate_trace_fields(complex_id, stage_name, int(sample_offset + B - 1))["candidate_id"]
            payload.update(_field_activity_from_batch_aux(batch, flex_state, preds0, aux0))
            if isinstance(aux0, dict) and isinstance(aux0.get("_forward_diag", None), dict):
                payload.update(aux0["_forward_diag"])
            errors, warnings = _field_suppression_findings(payload, args, update_protein=bool(update_protein))
            payload["field_suppression_errors"] = errors
            payload["field_suppression_warnings"] = warnings
            _append_jsonl(field_file, payload)
            if bool(getattr(args, "fail_on_field_suppression", False)):
                if errors:
                    raise RuntimeError("FIELD-SUPPRESS: " + ",".join(str(x) for x in errors))

        if str(integrator).lower() == "heun":
            x_euler = _apply_ligand_pred_step(x, preds0, batch, dt, trans_scale, recenter_after_torsion=recenter_after_torsion, args=args)
            fs_euler = _apply_flex_pred_step(flex_state, preds0, aux0, batch, dt)
            fs_euler = _apply_protein_frame_pred_step(fs_euler, preds0, batch, dt, args, aux0)
            if refresh_flex:
                fs_euler = _update_runtime_flex_masks_inplace(batch, x_euler, fs_euler, args)
            preds1, aux1 = _model_step(model, batch, x_euler, fs_euler, t_scalar=min(1.0, t1), use_esm_sidecar=use_esm_sidecar, amp=amp, amp_dtype=amp_dtype, device=device, return_aux=True, args=args)
            class _P: pass
            avg = _P()
            avg.theta_dot = None if (getattr(preds0, "theta_dot", None) is None or getattr(preds1, "theta_dot", None) is None) else 0.5 * (preds0.theta_dot + preds1.theta_dot)
            avg.omega = None if (getattr(preds0, "omega", None) is None or getattr(preds1, "omega", None) is None) else 0.5 * (preds0.omega + preds1.omega)
            avg.v_trans = None if (getattr(preds0, "v_trans", None) is None or getattr(preds1, "v_trans", None) is None) else 0.5 * (preds0.v_trans + preds1.v_trans)
            avg.chi_dot = getattr(preds0, "chi_dot", None)
            x_after = _apply_ligand_pred_step(x, avg, batch, dt, trans_scale, recenter_after_torsion=recenter_after_torsion, args=args)
            flex_after = _apply_flex_pred_step(flex_state, preds0, aux0, batch, dt)
            flex_before_frame_apply = flex_after
            clash_before_frame = _protein_ligand_clash_diag_from_state(x_after, batch, flex_before_frame_apply)
            flex_after = _apply_protein_frame_pred_step(flex_after, preds0, batch, dt, args, aux0)
            clash_after_frame = _protein_ligand_clash_diag_from_state(x_after, batch, flex_after)
            if args is not None and isinstance(getattr(args, "_last_protein_frame_diag", None), dict):
                args._last_protein_frame_diag.update({
                    "clash_before_frame": float(clash_before_frame.get("clash", float("nan"))),
                    "clash_after_frame": float(clash_after_frame.get("clash", float("nan"))),
                    "severe_clash_pairs_before_frame": float(clash_before_frame.get("severe_clash_pairs", float("nan"))),
                    "severe_clash_pairs_after_frame": float(clash_after_frame.get("severe_clash_pairs", float("nan"))),
                })
            preds_for_trace = avg
        else:
            x_after = _apply_ligand_pred_step(x, preds0, batch, dt, trans_scale, recenter_after_torsion=recenter_after_torsion, args=args)
            flex_after = _apply_flex_pred_step(flex_state, preds0, aux0, batch, dt)
            flex_before_frame_apply = flex_after
            clash_before_frame = _protein_ligand_clash_diag_from_state(x_after, batch, flex_before_frame_apply)
            flex_after = _apply_protein_frame_pred_step(flex_after, preds0, batch, dt, args, aux0)
            clash_after_frame = _protein_ligand_clash_diag_from_state(x_after, batch, flex_after)
            if args is not None and isinstance(getattr(args, "_last_protein_frame_diag", None), dict):
                args._last_protein_frame_diag.update({
                    "clash_before_frame": float(clash_before_frame.get("clash", float("nan"))),
                    "clash_after_frame": float(clash_after_frame.get("clash", float("nan"))),
                    "severe_clash_pairs_before_frame": float(clash_before_frame.get("severe_clash_pairs", float("nan"))),
                    "severe_clash_pairs_after_frame": float(clash_after_frame.get("severe_clash_pairs", float("nan"))),
                })
            preds_for_trace = preds0

        protein_frame_diag = dict(getattr(args, "_last_protein_frame_diag", {}) or {}) if args is not None else {}
        diag_every = int(getattr(args, "protein_frame_diag_every", 1) if args is not None else 0)
        if diag_every > 0 and ((s % max(1, diag_every)) == 0):
            try:
                print(
                    f"[DETAIL][PROTEIN_FRAME_DIAG] stage={stage_name} step={s+1}/{int(n_steps)} "
                    f"protein_frame_diag_safe={float(protein_frame_diag.get('protein_frame_diag_safe', 0.0)):.0f} reason={protein_frame_diag.get('protein_frame_diag_reason', 'na')} "
                    f"protein_frame_scope_diag_safe={float(protein_frame_diag.get('protein_frame_scope_diag_safe', 0.0)):.0f} scope_reason={protein_frame_diag.get('protein_frame_scope_diag_reason', 'na')} "
                    f"effective_protein_frame_scale={float(protein_frame_diag.get('effective_protein_frame_scale', 0.0)):.6f} effective_protein_frame_rot_scale={float(protein_frame_diag.get('effective_protein_frame_rot_scale', 0.0)):.6f} "
                    f"protein_frame_step_tr_norm_mean={float(protein_frame_diag.get('protein_frame_step_tr_norm_mean', 0.0)):.8e} protein_frame_step_tr_norm_max={float(protein_frame_diag.get('protein_frame_step_tr_norm_max', 0.0)):.8e} "
                    f"protein_frame_step_rot_deg_mean={float(protein_frame_diag.get('protein_frame_step_rot_deg_mean', 0.0)):.8e} protein_frame_step_rot_deg_max={float(protein_frame_diag.get('protein_frame_step_rot_deg_max', 0.0)):.8e} "
                    f"protein_frame_cum_ca_disp_mean={float(protein_frame_diag.get('protein_frame_cum_ca_disp_mean', 0.0)):.8e} protein_frame_cum_ca_disp_max={float(protein_frame_diag.get('protein_frame_cum_ca_disp_max', 0.0)):.8e} protein_frame_cum_ca_disp_p95={float(protein_frame_diag.get('protein_frame_cum_ca_disp_p95', 0.0)):.8e} "
                    f"res_frame_gate_mean={float(protein_frame_diag.get('res_frame_gate_mean', 0.0)):.8e} res_frame_gate_p95={float(protein_frame_diag.get('res_frame_gate_p95', 0.0)):.8e} res_frame_gate_active_frac={float(protein_frame_diag.get('res_frame_gate_active_frac', 0.0)):.8e} "
                    f"local_res_frame_update_mean={float(protein_frame_diag.get('local_res_frame_update_mean', float('nan'))):.8e} context_res_frame_update_mean={float(protein_frame_diag.get('context_res_frame_update_mean', float('nan'))):.8e} outside_res_frame_update_mean={float(protein_frame_diag.get('outside_res_frame_update_mean', float('nan'))):.8e} "
                    f"protein_frame_apply_residue_n={float(protein_frame_diag.get('protein_frame_apply_residue_n', 0.0)):.0f} capped_residue_n={float(protein_frame_diag.get('protein_frame_capped_residue_n', 0.0)):.0f} "
                    f"severe_clash_pairs_before_frame={float(protein_frame_diag.get('severe_clash_pairs_before_frame', float('nan'))):.0f} severe_clash_pairs_after_frame={float(protein_frame_diag.get('severe_clash_pairs_after_frame', float('nan'))):.0f} "
                    f"clash_before_frame={float(protein_frame_diag.get('clash_before_frame', float('nan'))):.8e} clash_after_frame={float(protein_frame_diag.get('clash_after_frame', float('nan'))):.8e}",
                    flush=True,
                )
            except Exception:
                pass
        if do_trace and (s % trace_every == 0):
            max_b = B if trace_max <= 0 else min(B, trace_max)
            flex_delta = _flex_delta_stats(flex_before, flex_after)
            pred_stats: Dict[str, Any] = {}
            pred_stats.update(_tensor_abs_stats(getattr(preds_for_trace, "v_trans", None), "pred_v_trans"))
            pred_stats.update(_tensor_abs_stats(getattr(preds_for_trace, "omega", None), "pred_omega"))
            pred_stats.update(_tensor_abs_stats(getattr(preds_for_trace, "theta_dot", None), "pred_theta_dot"))
            pred_stats.update(_tensor_abs_stats(getattr(preds_for_trace, "chi_dot", None), "pred_chi_dot"))
            if torch.is_tensor(getattr(preds_for_trace, "omega", None)):
                try:
                    applied_rot = getattr(preds_for_trace, "omega").detach().to(torch.float32) * float(dt)
                    pred_stats["applied_rot_delta_deg_mean"] = float(torch.linalg.norm(applied_rot, dim=-1).mean().cpu().item() * 180.0 / math.pi)
                    pred_stats["applied_rot_delta_deg_max"] = float(torch.linalg.norm(applied_rot, dim=-1).max().cpu().item() * 180.0 / math.pi)
                except Exception:
                    pass
            if torch.is_tensor(getattr(preds_for_trace, "theta_dot", None)):
                try:
                    _tor_scale = abs(float(getattr(args, "ligand_torsion_update_scale", 1.0) or 1.0))
                    _tor_clip_deg = float(getattr(args, "ligand_torsion_update_clip_deg", 45.0) or 45.0)
                    applied_tor = getattr(preds_for_trace, "theta_dot").detach().to(torch.float32).abs() * abs(float(dt)) * _tor_scale
                    if _tor_clip_deg > 0.0:
                        applied_tor = applied_tor.clamp(max=_tor_clip_deg * math.pi / 180.0)
                    applied_tor = applied_tor * 180.0 / math.pi
                    pred_stats["applied_torsion_deg_mean"] = float(applied_tor.mean().cpu().item()) if applied_tor.numel() else float("nan")
                    pred_stats["applied_torsion_deg_max"] = float(applied_tor.max().cpu().item()) if applied_tor.numel() else float("nan")
                except Exception:
                    pass
            for bi in range(max_b):
                coords_after = _coords_by_sample(x_after, batch.atom_batch, bi)
                eval_after = _eval_step_reference(coords_after, ref_ctx) if ref_ctx else {}
                before = eval_before.get(bi, {})
                row = {
                    "complex_id": complex_id,
                    "stage": stage_name,
                    "sample_idx": int(sample_offset + bi),
                    "local_batch_index": int(bi),
                    "step": int(s),
                    "step_1based": int(s + 1),
                    "n_steps": int(n_steps),
                    "t0": float(t0),
                    "t1": float(t1),
                    "dt": float(dt),
                    "integrator": str(integrator),
                    "refresh_flex": bool(refresh_flex),
                    "refresh_inter": bool(refresh_inter),
                }
                row.update(_candidate_trace_fields(complex_id, stage_name, int(sample_offset + bi)))
                row.update(_step_coord_delta_stats(x_before, x_after, batch.atom_batch, bi))
                row.update(pred_stats)
                row.update(flex_delta)
                keys = ("true_rmsd", "pocket_center_dist", "translation_centroid_dist", "internal_conf_rmsd", "rotation_angle_deg", "torsion_mae_deg", "pocket_res_recall", "pocket_res_iou")
                for k, v in before.items():
                    if k in keys:
                        row[k + "_before"] = v
                for k, v in eval_after.items():
                    if k in keys:
                        row[k + "_after"] = v
                for k in keys:
                    dk, dv = _delta_after_before(eval_after, before, k)
                    row[dk] = dv
                    if k in ("pocket_res_recall", "pocket_res_iou"):
                        row["improvement_" + k] = dv
                    else:
                        row["improvement_" + k] = -dv if math.isfinite(dv) else float("nan")
                row.update(_field_activity_from_batch_aux(batch, flex_state, preds0, aux0))
                if isinstance(protein_frame_diag, dict):
                    row.update(protein_frame_diag)
                if isinstance(aux0, dict) and isinstance(aux0.get("_forward_diag", None), dict):
                    row.update(aux0["_forward_diag"])
                errors, warnings = _field_suppression_findings(row, args, update_protein=bool(update_protein))
                row["field_suppression_errors"] = errors
                row["field_suppression_warnings"] = warnings
                _append_jsonl(trace_file, row)
        x = x_after
        flex_state = flex_after
    return x, flex_state


# -----------------------------------------------------------------------------
# Reference-pose evaluation helpers
# -----------------------------------------------------------------------------


def _load_reference_ligand(ref_input: str, args: argparse.Namespace) -> Optional[Chem.Mol]:
    """Load crystal/reference ligand for evaluation ONLY.

    This function must preserve the input 3D coordinates.  It intentionally does
    not call _load_ligand_file_like_training(), because that loader may reembed
    ligand files under --ligand-file-conformer-policy reembed.  Reembedding the
    reference ligand corrupts true RMSD/oracle ranking and can make generated
    poses appear shifted away from the protein pocket.
    """
    if not str(ref_input or "").strip():
        return None
    p = Path(os.path.expanduser(str(ref_input).strip()))
    if not p.exists() or not p.is_file():
        raise FileNotFoundError(f"Reference ligand does not exist: {ref_input}")

    suf = p.suffix.lower()
    if suf in (".sdf", ".sd"):
        mol = _read_first_sdf_raw(p)
    elif suf == ".mol":
        mol = Chem.MolFromMolFile(str(p), removeHs=False, sanitize=False)
    elif suf == ".mol2":
        mol = Chem.MolFromMol2File(str(p), removeHs=False, sanitize=False)
    else:
        raise ValueError(f"Unsupported reference ligand suffix {suf}: {p}")

    if mol is None:
        raise ValueError(f"Failed to read reference ligand: {p}")

    # Keep the crystal/reference coordinates.  Only normalize hydrogens and
    # chemistry enough for symmetry-aware RMSD matching.
    if bool(getattr(args, "expect_no_h", True)):
        try:
            mol = Chem.RemoveHs(mol, sanitize=False)
        except Exception:
            mol = _robust_strip_h_keep_coords(mol)

    flag = Chem.SanitizeMol(mol, catchErrors=True)
    if int(flag) != 0:
        ops = int(Chem.SanitizeFlags.SANITIZE_ALL) ^ int(Chem.SanitizeFlags.SANITIZE_KEKULIZE)
        flag2 = Chem.SanitizeMol(mol, sanitizeOps=ops, catchErrors=True)
        if int(flag2) != 0:
            raise ValueError(f"reference ligand sanitize failed: flag={int(flag)} flag2={int(flag2)} path={p}")
        try:
            Chem.SetAromaticity(mol)
        except Exception:
            pass

    if not _mol_is_3d(mol):
        raise ValueError(f"Reference ligand is not 3D: {p}")
    return mol

def _heavy_mol(mol: Chem.Mol) -> Chem.Mol:
    try:
        return Chem.RemoveHs(mol, sanitize=False)
    except Exception:
        return mol


def _calc_pose_rmsd_no_alignment(pred_coords: np.ndarray, ligand_template: Chem.Mol, ref_mol: Chem.Mol, *, max_matches: int = 100000) -> float:
    """Docking RMSD in the fixed protein frame.

    Primary path uses RDKit CalcRMS on heavy atoms, which handles symmetry without aligning the molecules.
    Fallback uses atom-order RMSD when heavy atom counts match.
    """
    pred = _copy_mol_with_coords(ligand_template, np.asarray(pred_coords, dtype=np.float32))
    pred_h = _heavy_mol(pred)
    ref_h = _heavy_mol(ref_mol)
    try:
        return float(rdMolAlign.CalcRMS(pred_h, ref_h, maxMatches=int(max_matches)))
    except Exception:
        pass
    try:
        xp = _ligand_coords(pred_h)
        xr = _ligand_coords(ref_h)
        if xp.shape == xr.shape and xp.shape[0] > 0:
            return _rmsd_simple(xp, xr)
    except Exception:
        pass
    return float("nan")


def _annotate_true_rmsd(rows: List[Dict[str, Any]], ligand_template: Chem.Mol, ref_mol: Optional[Chem.Mol], args: argparse.Namespace) -> None:
    if ref_mol is None:
        return
    for r in rows:
        if "coords" not in r:
            r["true_rmsd"] = float("nan")
            continue
        r["true_rmsd"] = _calc_pose_rmsd_no_alignment(
            np.asarray(r["coords"], dtype=np.float32),
            ligand_template,
            ref_mol,
            max_matches=int(args.rmsd_max_matches),
        )


def _has_finite_true_rmsd(rows: Sequence[Dict[str, Any]]) -> bool:
    return any(math.isfinite(_safe_float(r.get("true_rmsd", float("nan")), float("nan"))) for r in rows)


def _success_rate(vals: Sequence[Any], thresh: float) -> float:
    xs = [_safe_float(v, float("nan")) for v in vals]
    xs = [x for x in xs if math.isfinite(x)]
    if not xs:
        return float("nan")
    return float(sum(1 for x in xs if x <= float(thresh)) / float(len(xs)))


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# Detailed reference diagnostics: pocket / rigid pose / torsion / protein-flex
# -----------------------------------------------------------------------------

def _as_float_array(x: Any, shape_last: Optional[int] = None) -> np.ndarray:
    arr = _as_numpy(x, dtype=np.float32)
    if shape_last is not None:
        arr = arr.reshape(-1, int(shape_last))
    return arr


def _kabsch_rotation(P: np.ndarray, Q: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return rotation R minimizing ||P @ R - Q|| and the rotation angle in degrees."""
    P = np.asarray(P, dtype=np.float64)
    Q = np.asarray(Q, dtype=np.float64)
    if P.shape != Q.shape or P.ndim != 2 or P.shape[0] < 3:
        return np.eye(3, dtype=np.float64), float("nan")
    C = P.T @ Q
    try:
        V, S, Wt = np.linalg.svd(C)
        d = np.sign(np.linalg.det(V @ Wt))
        D = np.diag([1.0, 1.0, float(d)])
        R = V @ D @ Wt
        tr = float(np.trace(R))
        cosang = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
        angle = math.degrees(math.acos(cosang))
        return R, float(angle)
    except Exception:
        return np.eye(3, dtype=np.float64), float("nan")


def _rigid_aligned_rmsd_ordered(pred: np.ndarray, ref: np.ndarray) -> Tuple[float, float]:
    """RMSD after optimal rigid alignment, plus the approximate rotation angle."""
    pred = np.asarray(pred, dtype=np.float64)
    ref = np.asarray(ref, dtype=np.float64)
    if pred.shape != ref.shape or pred.ndim != 2 or pred.shape[0] == 0:
        return float("nan"), float("nan")
    pc = pred - pred.mean(axis=0, keepdims=True)
    rc = ref - ref.mean(axis=0, keepdims=True)
    if pred.shape[0] >= 3:
        R, ang = _kabsch_rotation(pc, rc)
        pa = pc @ R
    else:
        pa = pc
        ang = float("nan")
    return _rmsd_simple(pa.astype(np.float32), rc.astype(np.float32)), float(ang)


def _dihedral_deg_from_coords(x: np.ndarray, q: Sequence[int]) -> float:
    q = [int(i) for i in q]
    if len(q) != 4 or any(i < 0 or i >= int(x.shape[0]) for i in q):
        return float("nan")
    p0, p1, p2, p3 = [np.asarray(x[i], dtype=np.float64) for i in q]
    b0 = -(p1 - p0)
    b1 = p2 - p1
    b2 = p3 - p2
    n = np.linalg.norm(b1)
    if n < 1e-9:
        return float("nan")
    b1 = b1 / n
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    nv = np.linalg.norm(v); nw = np.linalg.norm(w)
    if nv < 1e-9 or nw < 1e-9:
        return float("nan")
    v = v / nv; w = w / nw
    xval = np.dot(v, w)
    yval = np.dot(np.cross(b1, v), w)
    return float(np.degrees(np.arctan2(yval, xval)))


def _angle_absdiff_deg(a: float, b: float) -> float:
    if not (math.isfinite(float(a)) and math.isfinite(float(b))):
        return float("nan")
    return float(abs(((float(a) - float(b) + 180.0) % 360.0) - 180.0))


def _contact_residue_set(lig_coords: np.ndarray, prot_atom_pos: np.ndarray, prot_atom_res_index: np.ndarray, prot_atom_heavy: np.ndarray, cutoff: float) -> set:
    lig_coords = np.asarray(lig_coords, dtype=np.float32).reshape(-1, 3)
    prot_atom_pos = np.asarray(prot_atom_pos, dtype=np.float32).reshape(-1, 3)
    prot_atom_res_index = np.asarray(prot_atom_res_index, dtype=np.int64).reshape(-1)
    prot_atom_heavy = np.asarray(prot_atom_heavy, dtype=bool).reshape(-1)
    if lig_coords.shape[0] == 0 or prot_atom_pos.shape[0] == 0:
        return set()
    pm = prot_atom_heavy & (prot_atom_res_index >= 0)
    if not bool(pm.any()):
        return set()
    P = prot_atom_pos[pm]
    R = prot_atom_res_index[pm]
    # chunked numpy distances to keep memory bounded
    hit = np.zeros((P.shape[0],), dtype=bool)
    for s in range(0, lig_coords.shape[0], 64):
        L = lig_coords[s:s+64]
        d2 = np.sum((L[:, None, :] - P[None, :, :]) ** 2, axis=-1)
        hit |= (d2.min(axis=0) <= float(cutoff) ** 2)
    return set(int(x) for x in R[hit].tolist())


def _set_scores(pred_set: set, ref_set: set) -> Tuple[float, float, float, int, int, int]:
    inter = len(pred_set & ref_set)
    union = len(pred_set | ref_set)
    prec = inter / float(len(pred_set)) if len(pred_set) else float("nan")
    rec = inter / float(len(ref_set)) if len(ref_set) else float("nan")
    iou = inter / float(union) if union else float("nan")
    return float(prec), float(rec), float(iou), int(inter), int(len(pred_set)), int(len(ref_set))


def _build_reference_eval_context(item: Any, ligand_template: Chem.Mol, ref_mol: Chem.Mol, args: argparse.Namespace) -> Dict[str, Any]:
    g = item.graph
    lig_heavy_idx = np.asarray([i for i, a in enumerate(ligand_template.GetAtoms()) if int(a.GetAtomicNum()) > 1], dtype=np.int64)
    ref_heavy_idx = np.asarray([i for i, a in enumerate(ref_mol.GetAtoms()) if int(a.GetAtomicNum()) > 1], dtype=np.int64)
    if lig_heavy_idx.size == 0:
        lig_heavy_idx = np.arange(ligand_template.GetNumAtoms(), dtype=np.int64)
    if ref_heavy_idx.size == 0:
        ref_heavy_idx = np.arange(ref_mol.GetNumAtoms(), dtype=np.int64)
    ref_coords = _ligand_coords(ref_mol).astype(np.float32)
    torsion_quads = _as_numpy(g.get("torsion_dihedral_quads", np.zeros((0, 4), dtype=np.int64)), dtype=np.int64).reshape(-1, 4)
    prot_atom_pos = _as_numpy(g.get("sidecar_prot_atom_pos", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
    prot_atom_res_index = _as_numpy(g.get("sidecar_prot_atom_res_index", np.zeros((0,), dtype=np.int64)), dtype=np.int64).reshape(-1)
    prot_atom_heavy = _as_numpy(g.get("sidecar_prot_atom_is_heavy", np.ones((prot_atom_pos.shape[0],), dtype=np.uint8)), dtype=np.uint8).reshape(-1).astype(bool)
    anchor_pos = _as_numpy(g.get("anchor_pos", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
    flex_global = _as_numpy(g.get("sidecar_flex_atom_index_global", np.zeros((0,), dtype=np.int64)), dtype=np.int64).reshape(-1)
    flex_base = _as_numpy(g.get("sidecar_flex_atom_pos", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
    chi_quads_local = _as_numpy(g.get("sidecar_prot_chi_dihedral_quads_local", np.zeros((0, 4), dtype=np.int64)), dtype=np.int64).reshape(-1, 4)
    chi_valid = _as_numpy(g.get("sidecar_prot_chi_valid", np.ones((chi_quads_local.shape[0],), dtype=np.uint8)), dtype=np.uint8).reshape(-1).astype(bool)
    flex_atom_res_global = _as_numpy(g.get("sidecar_flex_atom_res_index_global", np.zeros((flex_base.shape[0],), dtype=np.int64)), dtype=np.int64).reshape(-1)

    # Reference pocket based on the crystal ligand and the cleaned protein-only atom set.
    n_common = min(lig_heavy_idx.size, ref_heavy_idx.size)
    ref_lig_heavy = ref_coords[ref_heavy_idx[:n_common]] if n_common else ref_coords
    ref_contact = _contact_residue_set(
        ref_lig_heavy,
        prot_atom_pos,
        prot_atom_res_index,
        prot_atom_heavy,
        cutoff=float(args.eval_contact_cutoff),
    )
    ref_center = ref_lig_heavy.mean(axis=0).astype(np.float32) if ref_lig_heavy.shape[0] else ref_coords.mean(axis=0).astype(np.float32)
    ref_anchor_index = -1
    ref_anchor_dist = float("nan")
    if anchor_pos.shape[0] > 0:
        dd = np.linalg.norm(anchor_pos - ref_center[None, :], axis=1)
        ref_anchor_index = int(np.argmin(dd))
        ref_anchor_dist = float(dd[ref_anchor_index])
    return {
        "ligand_template_bin": ligand_template.ToBinary(),
        "ref_mol_bin": ref_mol.ToBinary(),
        "lig_heavy_idx": lig_heavy_idx,
        "ref_heavy_idx": ref_heavy_idx,
        "ref_coords": ref_coords,
        "torsion_quads": torsion_quads,
        "prot_atom_pos": prot_atom_pos,
        "prot_atom_res_index": prot_atom_res_index,
        "prot_atom_heavy": prot_atom_heavy,
        "anchor_pos": anchor_pos,
        "ref_center": ref_center,
        "ref_anchor_index": ref_anchor_index,
        "ref_anchor_dist": ref_anchor_dist,
        "ref_contact_res": sorted(ref_contact),
        "flex_global": flex_global,
        "flex_base": flex_base,
        "flex_atom_res_global": flex_atom_res_global,
        "chi_quads_local": chi_quads_local,
        "chi_valid": chi_valid,
        "rmsd_max_matches": int(args.rmsd_max_matches),
        "contact_cutoff": float(args.eval_contact_cutoff),
        "pocket_center_bad_thresh": float(args.eval_pocket_center_bad_thresh),
        "pocket_recall_bad_thresh": float(args.eval_pocket_recall_bad_thresh),
        "internal_conf_bad_thresh": float(args.eval_internal_conf_bad_thresh),
        "rotation_bad_thresh_deg": float(args.eval_rotation_bad_thresh_deg),
        "torsion_bad_thresh_deg": float(args.eval_torsion_bad_thresh_deg),
        "flex_drift_bad_thresh": float(args.eval_flex_drift_bad_thresh),
    }


def _eval_pose_worker(payload: Tuple[Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
    r, ctx = payload
    out: Dict[str, Any] = {}
    coords = np.asarray(r.get("coords", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
    try:
        ligand_template = Chem.Mol(bytes(ctx["ligand_template_bin"]))
        ref_mol = Chem.Mol(bytes(ctx["ref_mol_bin"]))
        out["true_rmsd"] = _calc_pose_rmsd_no_alignment(coords, ligand_template, ref_mol, max_matches=int(ctx.get("rmsd_max_matches", 100000)))
    except Exception:
        out["true_rmsd"] = float("nan")

    lig_idx = np.asarray(ctx.get("lig_heavy_idx", []), dtype=np.int64)
    ref_idx = np.asarray(ctx.get("ref_heavy_idx", []), dtype=np.int64)
    ref_coords = np.asarray(ctx.get("ref_coords", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
    n = min(int(lig_idx.size), int(ref_idx.size))
    if n > 0 and coords.shape[0] > int(lig_idx[:n].max()) and ref_coords.shape[0] > int(ref_idx[:n].max()):
        xp = coords[lig_idx[:n]]
        xr = ref_coords[ref_idx[:n]]
    else:
        m = min(coords.shape[0], ref_coords.shape[0])
        xp = coords[:m]
        xr = ref_coords[:m]
    if xp.shape[0] > 0 and xr.shape == xp.shape:
        cp = xp.mean(axis=0); cr = xr.mean(axis=0)
        out["pocket_center_dist"] = float(np.linalg.norm(cp - cr))
        out["translation_centroid_dist"] = out["pocket_center_dist"]
        out["centered_noalign_rmsd"] = _rmsd_simple((xp - cp).astype(np.float32), (xr - cr).astype(np.float32))
        internal, rot_angle = _rigid_aligned_rmsd_ordered(xp, xr)
        out["internal_conf_rmsd"] = float(internal)
        out["rotation_angle_deg"] = float(rot_angle)
        cen = _safe_float(out.get("centered_noalign_rmsd", float("nan")), float("nan"))
        inn = _safe_float(internal, float("nan"))
        out["rotation_like_rmsd"] = float(math.sqrt(max(0.0, cen * cen - inn * inn))) if math.isfinite(cen) and math.isfinite(inn) else float("nan")
    else:
        out.update({
            "pocket_center_dist": float("nan"),
            "translation_centroid_dist": float("nan"),
            "centered_noalign_rmsd": float("nan"),
            "internal_conf_rmsd": float("nan"),
            "rotation_angle_deg": float("nan"),
            "rotation_like_rmsd": float("nan"),
        })

    # Pocket residue overlap against crystal-ligand contact residues.
    prot_atom_pos = np.asarray(ctx.get("prot_atom_pos", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
    prot_atom_res_index = np.asarray(ctx.get("prot_atom_res_index", np.zeros((0,), dtype=np.int64)), dtype=np.int64).reshape(-1)
    prot_atom_heavy = np.asarray(ctx.get("prot_atom_heavy", np.ones((prot_atom_pos.shape[0],), dtype=bool)), dtype=bool).reshape(-1)
    ref_set = set(int(x) for x in ctx.get("ref_contact_res", []))
    pred_set = _contact_residue_set(xp, prot_atom_pos, prot_atom_res_index, prot_atom_heavy, cutoff=float(ctx.get("contact_cutoff", 5.0))) if xp.shape[0] else set()
    prec, rec, iou, inter, npred, nref = _set_scores(pred_set, ref_set)
    out["pocket_res_precision"] = prec
    out["pocket_res_recall"] = rec
    out["pocket_res_iou"] = iou
    out["pocket_res_intersection"] = inter
    out["pocket_res_pred_count"] = npred
    out["pocket_res_ref_count"] = nref

    # Anchor localization diagnostics.
    anchor_pos = np.asarray(ctx.get("anchor_pos", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
    if anchor_pos.shape[0] > 0 and xp.shape[0] > 0:
        cp = xp.mean(axis=0)
        d = np.linalg.norm(anchor_pos - cp[None, :], axis=1)
        ai = int(np.argmin(d))
        out["pred_nearest_anchor_index"] = ai
        out["pred_nearest_anchor_dist"] = float(d[ai])
        out["ref_nearest_anchor_index"] = int(ctx.get("ref_anchor_index", -1))
        out["ref_nearest_anchor_dist"] = float(ctx.get("ref_anchor_dist", float("nan")))
        out["same_nearest_anchor_as_ref"] = float(1.0 if ai == int(ctx.get("ref_anchor_index", -1)) else 0.0)
    else:
        out.update({"pred_nearest_anchor_index": -1, "pred_nearest_anchor_dist": float("nan"), "ref_nearest_anchor_index": int(ctx.get("ref_anchor_index", -1)), "ref_nearest_anchor_dist": float(ctx.get("ref_anchor_dist", float("nan"))), "same_nearest_anchor_as_ref": float("nan")})

    # Ligand torsion diagnostics by the training graph torsion quads.
    quads = np.asarray(ctx.get("torsion_quads", np.zeros((0, 4), dtype=np.int64)), dtype=np.int64).reshape(-1, 4)
    tors_err: List[float] = []
    for q in quads.tolist():
        if any(int(i) < 0 for i in q):
            continue
        if max(q) >= coords.shape[0] or max(q) >= ref_coords.shape[0]:
            continue
        a = _dihedral_deg_from_coords(coords, q)
        b = _dihedral_deg_from_coords(ref_coords, q)
        e = _angle_absdiff_deg(a, b)
        if math.isfinite(e):
            tors_err.append(e)
    out["n_lig_torsion_eval"] = int(len(tors_err))
    out["torsion_mae_deg"] = float(np.mean(tors_err)) if tors_err else float("nan")
    out["torsion_median_ae_deg"] = float(np.median(tors_err)) if tors_err else float("nan")
    out["torsion_max_ae_deg"] = float(np.max(tors_err)) if tors_err else float("nan")
    out["torsion_frac_le_15deg"] = float(np.mean(np.asarray(tors_err) <= 15.0)) if tors_err else float("nan")
    out["torsion_frac_le_30deg"] = float(np.mean(np.asarray(tors_err) <= 30.0)) if tors_err else float("nan")

    # Protein local-flex drift relative to the cleaned input protein, which is the holo protein in PoseBusters.
    flex_pred = r.get("flex_atom_pos", None)
    flex_base = np.asarray(ctx.get("flex_base", np.zeros((0, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3)
    flex_global = np.asarray(ctx.get("flex_global", np.zeros((0,), dtype=np.int64)), dtype=np.int64).reshape(-1)
    if flex_pred is not None:
        fp = np.asarray(flex_pred, dtype=np.float32).reshape(-1, 3)
    else:
        fp = np.zeros((0, 3), dtype=np.float32)
    if fp.shape == flex_base.shape and fp.shape[0] > 0:
        disp = np.linalg.norm(fp - flex_base, axis=1)
        out["flex_atom_rmsd_to_input"] = _rmsd_simple(fp, flex_base)
        out["flex_atom_mean_disp"] = float(np.mean(disp))
        out["flex_atom_max_disp"] = float(np.max(disp))
        out["flex_atom_frac_gt_0p5A"] = float(np.mean(disp > 0.5))
        out["flex_atom_frac_gt_1A"] = float(np.mean(disp > 1.0))
        flex_res = np.asarray(ctx.get("flex_atom_res_global", np.zeros((fp.shape[0],), dtype=np.int64)), dtype=np.int64).reshape(-1)
        ref_set = set(int(x) for x in ctx.get("ref_contact_res", []))
        pocket_mask = np.asarray([int(rg) in ref_set for rg in flex_res.tolist()], dtype=bool) if flex_res.size == fp.shape[0] else np.zeros((fp.shape[0],), dtype=bool)
        if bool(pocket_mask.any()):
            out["pocket_flex_atom_rmsd_to_input"] = _rmsd_simple(fp[pocket_mask], flex_base[pocket_mask])
            out["pocket_flex_atom_mean_disp"] = float(np.mean(disp[pocket_mask]))
            out["pocket_flex_atom_max_disp"] = float(np.max(disp[pocket_mask]))
        else:
            out["pocket_flex_atom_rmsd_to_input"] = float("nan")
            out["pocket_flex_atom_mean_disp"] = float("nan")
            out["pocket_flex_atom_max_disp"] = float("nan")
        # Chi drift in the local flex subgraph.
        chi_quads = np.asarray(ctx.get("chi_quads_local", np.zeros((0, 4), dtype=np.int64)), dtype=np.int64).reshape(-1, 4)
        chi_valid = np.asarray(ctx.get("chi_valid", np.ones((chi_quads.shape[0],), dtype=bool)), dtype=bool).reshape(-1)
        chi_err: List[float] = []
        for k, q in enumerate(chi_quads.tolist()):
            if k < chi_valid.size and not bool(chi_valid[k]):
                continue
            if any(int(i) < 0 for i in q) or max(q) >= fp.shape[0]:
                continue
            a = _dihedral_deg_from_coords(fp, q)
            b = _dihedral_deg_from_coords(flex_base, q)
            e = _angle_absdiff_deg(a, b)
            if math.isfinite(e):
                chi_err.append(e)
        out["n_protein_chi_eval"] = int(len(chi_err))
        out["protein_chi_mae_deg_to_input"] = float(np.mean(chi_err)) if chi_err else float("nan")
        out["protein_chi_median_ae_deg_to_input"] = float(np.median(chi_err)) if chi_err else float("nan")
        out["protein_chi_max_ae_deg_to_input"] = float(np.max(chi_err)) if chi_err else float("nan")
    else:
        out.update({
            "flex_atom_rmsd_to_input": float("nan"),
            "flex_atom_mean_disp": float("nan"),
            "flex_atom_max_disp": float("nan"),
            "flex_atom_frac_gt_0p5A": float("nan"),
            "flex_atom_frac_gt_1A": float("nan"),
            "pocket_flex_atom_rmsd_to_input": float("nan"),
            "pocket_flex_atom_mean_disp": float("nan"),
            "pocket_flex_atom_max_disp": float("nan"),
            "n_protein_chi_eval": 0,
            "protein_chi_mae_deg_to_input": float("nan"),
            "protein_chi_median_ae_deg_to_input": float("nan"),
            "protein_chi_max_ae_deg_to_input": float("nan"),
        })

    # Human-readable failure decomposition.  This is diagnostic, not used for ranking.
    true_rmsd = _safe_float(out.get("true_rmsd", float("nan")), float("nan"))
    if math.isfinite(true_rmsd) and true_rmsd <= 2.0:
        cause = "success_le_2A"
    else:
        center_bad = _safe_float(out.get("pocket_center_dist", float("nan")), 1e9) > float(ctx.get("pocket_center_bad_thresh", 5.0))
        recall = _safe_float(out.get("pocket_res_recall", float("nan")), float("nan"))
        recall_bad = math.isfinite(recall) and recall < float(ctx.get("pocket_recall_bad_thresh", 0.30))
        internal_bad = _safe_float(out.get("internal_conf_rmsd", float("nan")), 0.0) > float(ctx.get("internal_conf_bad_thresh", 1.5))
        tors_bad = _safe_float(out.get("torsion_mae_deg", float("nan")), 0.0) > float(ctx.get("torsion_bad_thresh_deg", 45.0))
        rot_bad = _safe_float(out.get("rotation_angle_deg", float("nan")), 0.0) > float(ctx.get("rotation_bad_thresh_deg", 45.0))
        clash_bad = _safe_float(r.get("severe_clash_pairs", float("nan")), 0.0) > 0.0
        flex_bad = _safe_float(out.get("pocket_flex_atom_rmsd_to_input", float("nan")), 0.0) > float(ctx.get("flex_drift_bad_thresh", 1.0))
        if center_bad or recall_bad:
            cause = "pocket_localization_failure"
        elif internal_bad or tors_bad:
            cause = "ligand_torsion_conformation_failure"
        elif rot_bad:
            cause = "rigid_rotation_orientation_failure"
        elif clash_bad:
            cause = "local_clash_geometry_failure"
        elif flex_bad:
            cause = "protein_local_flex_drift_failure"
        else:
            cause = "mixed_or_scoring_failure"
    out["diagnostic_failure_type"] = cause
    return out


def _annotate_reference_diagnostics(rows: List[Dict[str, Any]], ligand_template: Chem.Mol, ref_mol: Optional[Chem.Mol], item: Any, args: argparse.Namespace) -> None:
    if ref_mol is None or not rows:
        return
    ctx = _build_reference_eval_context(item, ligand_template, ref_mol, args)
    workers = max(1, int(getattr(args, "cpu_workers", 1)))
    payloads = [(r, ctx) for r in rows]
    if workers <= 1 or len(payloads) <= 1:
        metrics = [_eval_pose_worker(p) for p in payloads]
    else:
        # CPU-parallel evaluation only.  GPU model inference remains in the main process.
        with futures.ProcessPoolExecutor(max_workers=workers) as ex:
            metrics = list(ex.map(_eval_pose_worker, payloads, chunksize=max(1, len(payloads) // (workers * 4))))
    for r, m in zip(rows, metrics):
        r.update(m)


def _best_row_by_metric(rows: Sequence[Dict[str, Any]], metric: str, minimize: bool = True) -> Optional[Dict[str, Any]]:
    vals = []
    for r in rows:
        v = _safe_float(r.get(metric, float("nan")), float("nan"))
        if math.isfinite(v):
            vals.append((v, r))
    if not vals:
        return None
    vals.sort(key=lambda x: x[0], reverse=not bool(minimize))
    return vals[0][1]


def _metric_from_top1(ranked: Sequence[Dict[str, Any]], metric: str) -> float:
    if not ranked:
        return float("nan")
    return _safe_float(ranked[0].get(metric, float("nan")), float("nan"))


def _count_failure_types(rows: Sequence[Dict[str, Any]], prefix: str = "failure_count") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for r in rows:
        k = str(r.get("diagnostic_failure_type", "unknown"))
        out[f"{prefix}_{k}"] = int(out.get(f"{prefix}_{k}", 0)) + 1
    return out

# Scoring/selection/output
# -----------------------------------------------------------------------------

def _get_unique_bond_pairs(edge_index: np.ndarray) -> np.ndarray:
    seen = set(); pairs = []
    for u, v in edge_index.T.tolist():
        a, b = (int(u), int(v)) if int(u) < int(v) else (int(v), int(u))
        if a == b or (a, b) in seen:
            continue
        seen.add((a, b)); pairs.append((a, b))
    return np.asarray(pairs, dtype=np.int64) if pairs else np.zeros((0, 2), dtype=np.int64)


def _geometry_metrics(coords: torch.Tensor, batch: Any, bond_pairs_unique: np.ndarray, bond_ref_len: np.ndarray, prot_site_pos_override: Optional[torch.Tensor] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    B = int(batch.n_atom.shape[0])
    min_prot_dist = np.full((B,), np.nan, dtype=np.float32)
    severe_pairs = np.zeros((B,), dtype=np.float32)
    bond_len_mae = np.full((B,), np.nan, dtype=np.float32)
    for b in range(B):
        a_mask = (batch.atom_batch == b)
        s_mask = (batch.prot_site_batch == b)
        if bool(a_mask.any()) and bool(s_mask.any()):
            xa = coords[a_mask].to(torch.float32)
            site_pos = prot_site_pos_override if torch.is_tensor(prot_site_pos_override) and tuple(prot_site_pos_override.shape) == tuple(batch.sidecar_prot_site_pos.shape) else batch.sidecar_prot_site_pos
            xs = site_pos[s_mask].to(torch.float32)
            rA = batch.sidecar_lig_vdw_radius[a_mask].to(torch.float32)
            rS = batch.sidecar_prot_site_vdw_radius[s_mask].to(torch.float32)
            d = torch.cdist(xa, xs)
            min_prot_dist[b] = float(d.min().item()) if d.numel() > 0 else np.nan
            overlap = (rA[:, None] + rS[None, :]) - d
            severe_pairs[b] = float((overlap > 0.4).sum().item())
        idx = torch.where(a_mask)[0].detach().cpu().numpy()
        local = {int(g): i for i, g in enumerate(idx.tolist())}
        if bond_pairs_unique.shape[0] > 0:
            pts = coords[a_mask].detach().cpu().numpy()
            cur, ref = [], []
            for (u, v), rr in zip(bond_pairs_unique.tolist(), bond_ref_len.tolist()):
                if int(u) in local and int(v) in local:
                    cur.append(np.linalg.norm(pts[local[int(u)]] - pts[local[int(v)]])); ref.append(float(rr))
            if cur:
                bond_len_mae[b] = float(np.mean(np.abs(np.asarray(cur) - np.asarray(ref))))
    return min_prot_dist, severe_pairs, bond_len_mae


def _annotate_consensus(rows: List[Dict[str, Any]], heavy_mask: np.ndarray, rmsd_thresh: float) -> None:
    if not rows:
        return
    n = len(rows)
    vals = np.zeros((n,), dtype=np.float32)
    for i in range(n):
        cnt = 0
        xi = np.asarray(rows[i]["coords"], dtype=np.float32)[heavy_mask]
        for j in range(n):
            xj = np.asarray(rows[j]["coords"], dtype=np.float32)[heavy_mask]
            if _rmsd_simple(xi, xj) <= float(rmsd_thresh):
                cnt += 1
        vals[i] = cnt
    denom = float(max(1.0, float(vals.max())))
    for i, r in enumerate(rows):
        r["consensus"] = float(vals[i] / denom)



def _proximity_penalty_from_min_dist(min_d: float, *, good_min: float = 1.2, good_max: float = 7.0) -> float:
    """Non-leaking contact sanity penalty from predicted ligand-protein distance.

    Far-away poses are physically invalid docking hypotheses even though they often
    have zero clash.  Very small distances are clashes and are penalized elsewhere,
    but we also keep a small lower bound here for stable sorting.
    """
    d = _safe_float(min_d, float("nan"))
    if not math.isfinite(d):
        return 1e6
    if d < float(good_min):
        return float(good_min - d) * 10.0
    if d > float(good_max):
        return float(d - good_max)
    return 0.0


def _model_internal_pose_key(r: Dict[str, Any]) -> Tuple[float, float, float, float, float]:
    """Ranking key for blind inference without using reference ligand.

    Old behavior sorted by clash first and then by -min_protein_dist, which can
    prefer far-away zero-clash poses.  This key instead first enforces a contact
    sanity window using only predicted ligand coordinates and input protein atoms.
    """
    min_d = _safe_float(r.get("min_protein_dist", float("nan")), float("nan"))
    prox = _proximity_penalty_from_min_dist(min_d)
    severe = _safe_float(r.get("severe_clash_pairs", float("nan")), 1e9)
    clash = _safe_float(r.get("clash", float("nan")), 1e9)
    consensus = _safe_float(r.get("consensus", 0.0), 0.0)
    if not math.isfinite(severe): severe = 1e9
    if not math.isfinite(clash): clash = 1e9
    # severe > 0 is the first flag, but far-away poses no longer win just because clash=0.
    return (float(severe > 0), float(prox), float(severe), float(clash), float(-consensus))


def _select_upperbound_rows(rows: List[Dict[str, Any]], heavy_mask: np.ndarray, final_dedup_rmsd: float, topk: int) -> List[Dict[str, Any]]:
    """Select generated candidates for generation-upper-bound analysis only.

    Model-score ranking is deliberately disabled here. If reference RMSD is
    available, candidates are ordered by true docking RMSD so top-1 means the
    best generated sample, not the model's preferred sample. If no reference is
    available, an upper bound cannot be measured; we keep diverse samples in
    sample order and mark that explicitly.
    """
    use_true = _has_finite_true_rmsd(rows)

    def key(r: Dict[str, Any]):
        if use_true:
            tr = _safe_float(r.get("true_rmsd", float("nan")), float("nan"))
            return (tr if math.isfinite(tr) else 1e9, int(r.get("sample_idx", 10**9)))
        return (int(r.get("sample_idx", 10**9)),)

    ordered = sorted(rows, key=key)
    uniq: List[Dict[str, Any]] = []
    for r in ordered:
        ok = True
        xr = np.asarray(r["coords"], dtype=np.float32)[heavy_mask]
        for u in uniq:
            xu = np.asarray(u["coords"], dtype=np.float32)[heavy_mask]
            if float(final_dedup_rmsd) > 0 and _rmsd_simple(xr, xu) <= float(final_dedup_rmsd):
                ok = False
                break
        if ok:
            uniq.append(r)
            if len(uniq) >= int(topk):
                break

    metric = "generation_upper_bound_true_rmsd" if use_true else "generated_sample_order_no_reference"
    for i, r in enumerate(uniq, start=1):
        r["rank"] = int(i)
        r["upperbound_index"] = int(i)
        r["rank_metric"] = metric
        r["selection_metric"] = metric
        r["proximity_penalty"] = _proximity_penalty_from_min_dist(r.get("min_protein_dist", float("nan")))
    return uniq


def _stage_rows(rows: Sequence[Dict[str, Any]], *names: str) -> List[Dict[str, Any]]:
    wanted = {str(x).lower() for x in names}
    return [r for r in rows if str(r.get("stage", "")).lower() in wanted]


def _best_metric_for_rows(rows: Sequence[Dict[str, Any]], metric: str) -> float:
    return _safe_min([r.get(metric, float("nan")) for r in rows])


def _stage_best_sample_idx(rows: Sequence[Dict[str, Any]], metric: str = "true_rmsd") -> int:
    r = _best_row_by_metric(rows, metric, minimize=True)
    if not r:
        return -1
    try:
        return int(r.get("sample_idx", -1))
    except Exception:
        return -1


def _extract_flex_for_local_pose(batch: Any, flex_atom_pos_all: Optional[torch.Tensor], bi: int) -> Optional[np.ndarray]:
    if flex_atom_pos_all is None or (not torch.is_tensor(flex_atom_pos_all)) or int(flex_atom_pos_all.numel()) == 0:
        return None
    m = (batch.flex_atom_batch == int(bi))
    if not bool(m.any()):
        return None
    return flex_atom_pos_all[m].detach().cpu().numpy().astype(np.float32)


def _extract_tensor_for_local_pose(batch: Any, tensor_all: Optional[torch.Tensor], batch_attr: str, bi: int) -> Optional[np.ndarray]:
    if tensor_all is None or (not torch.is_tensor(tensor_all)) or int(tensor_all.numel()) == 0:
        return None
    idx_batch = getattr(batch, batch_attr, None)
    if not torch.is_tensor(idx_batch) or int(idx_batch.numel()) != int(tensor_all.shape[0]):
        return None
    m = idx_batch.to(device=tensor_all.device).long() == int(bi)
    if not bool(m.any()):
        return None
    return tensor_all[m].detach().cpu().numpy().astype(np.float32)


def _state_displacement_stats(prefix: str, before: Optional[np.ndarray], after: Optional[np.ndarray], *, moved_eps: float = 0.10) -> Dict[str, Any]:
    keys = {
        f"{prefix}_n": 0,
        f"{prefix}_rmsd_to_input": float("nan"),
        f"{prefix}_mean_disp": float("nan"),
        f"{prefix}_max_disp": float("nan"),
        f"{prefix}_p95_disp": float("nan"),
        f"{prefix}_moved_frac_gt_0p1A": float("nan"),
    }
    try:
        if before is None or after is None:
            return keys
        a = np.asarray(before, dtype=np.float32).reshape(-1, 3)
        b = np.asarray(after, dtype=np.float32).reshape(-1, 3)
        if a.shape != b.shape or a.shape[0] == 0:
            return keys
        d = np.linalg.norm(b - a, axis=-1)
        m = np.isfinite(d)
        if not np.any(m):
            return keys
        d = d[m].astype(np.float64)
        keys[f"{prefix}_n"] = int(d.shape[0])
        keys[f"{prefix}_rmsd_to_input"] = float(np.sqrt(np.mean(d * d)))
        keys[f"{prefix}_mean_disp"] = float(np.mean(d))
        keys[f"{prefix}_max_disp"] = float(np.max(d))
        keys[f"{prefix}_p95_disp"] = float(np.quantile(d, 0.95))
        keys[f"{prefix}_moved_frac_gt_0p1A"] = float(np.mean(d > float(moved_eps)))
    except Exception:
        return keys
    return keys


def _run_pose_chunk(
    model: Any,
    cfg: Dict[str, Any],
    item: Any,
    init_poses: List[np.ndarray],
    init_meta: List[Dict[str, Any]],
    *,
    args: argparse.Namespace,
    poses_per_batch: int,
    t_start: float,
    n_steps: int,
    time_power: float,
    integrator: str,
    device: torch.device,
    amp: bool,
    amp_dtype: str,
    update_protein: bool,
    t_end: float = 1.0,
    trace_stage_offset: int = 0,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    if not init_poses:
        return rows
    trans_scale = float(_cfg_get(cfg, "trans_scale", 10.0))
    use_esm = bool(_cfg_get(cfg, "use_esm_sidecar", True))
    seed_coords = np.asarray(item.graph["lig_atom_pos_seed"], dtype=np.float32)
    heavy_mask = np.asarray([bool(x) for x in item.meta.get("heavy_mask", [])], dtype=bool)
    if heavy_mask.size != seed_coords.shape[0]:
        heavy_mask = np.ones((seed_coords.shape[0],), dtype=bool)
    bond_pairs = _get_unique_bond_pairs(_as_numpy(item.graph["lig_bond_edge_index"], dtype=np.int64))
    if bond_pairs.shape[0] > 0:
        bond_ref_len = np.linalg.norm(seed_coords[bond_pairs[:, 0]] - seed_coords[bond_pairs[:, 1]], axis=1).astype(np.float32)
    else:
        bond_ref_len = np.zeros((0,), dtype=np.float32)
    for s0 in range(0, len(init_poses), int(poses_per_batch)):
        chunk = init_poses[s0:s0 + int(poses_per_batch)]
        metas = init_meta[s0:s0 + int(poses_per_batch)]
        B = len(chunk)
        batch = _prepare_batch_for_ckpt_schema(collate_packed([item] * B), args, context=f"{item.complex_id} batch B={B}").to(device)
        x_init = torch.cat([torch.as_tensor(x, dtype=torch.float32) for x in chunk], dim=0).to(device)
        if args is not None:
            setattr(args, "_trace_complex_id", str(item.complex_id))
            setattr(args, "_trace_sample_offset", int(trace_stage_offset) + int(s0))
        x_final, flex_final_state = _denoise_integrate(
            model, batch, x_init,
            t_start=float(t_start), t_end=float(t_end), n_steps=int(n_steps), trans_scale=trans_scale,
            use_esm_sidecar=use_esm, amp=amp, amp_dtype=amp_dtype, device=device,
            update_protein=bool(update_protein), time_power=float(time_power), integrator=str(integrator), args=args,
        )
        flex_final = flex_final_state.flex_atom_pos_t if isinstance(flex_final_state, FlexState) else None
        prot_atom_final = flex_final_state.prot_atom_pos_t if isinstance(flex_final_state, FlexState) else None
        prot_res_final = flex_final_state.prot_res_pos_t if isinstance(flex_final_state, FlexState) else None
        prot_site_final = flex_final_state.prot_site_pos_t if isinstance(flex_final_state, FlexState) else None
        try:
            _orig_site_pos = getattr(batch, "sidecar_prot_site_pos", None)
            if torch.is_tensor(prot_site_final) and torch.is_tensor(_orig_site_pos) and tuple(prot_site_final.shape) == tuple(_orig_site_pos.shape):
                batch.sidecar_prot_site_pos = prot_site_final
            clash, _ = _clash_energy_softplus_per_complex(x_final, batch, cutoff=2.2, beta=5.0, site_chunk=2048)
        except Exception:
            clash = torch.full((B,), float("nan"), device=device)
        finally:
            if "_orig_site_pos" in locals() and _orig_site_pos is not None:
                batch.sidecar_prot_site_pos = _orig_site_pos
        min_prot_dist, severe_pairs, bond_len_mae = _geometry_metrics(x_final, batch, bond_pairs, bond_ref_len, prot_site_pos_override=prot_site_final)
        for bi in range(B):
            m = (batch.atom_batch == bi)
            coords = x_final[m].detach().cpu().numpy().astype(np.float32)
            flex_coords = _extract_flex_for_local_pose(batch, flex_final, bi)
            protein_atom_coords = _extract_tensor_for_local_pose(batch, prot_atom_final, "prot_atom_batch", bi)
            protein_res_coords = _extract_tensor_for_local_pose(batch, prot_res_final, "res_batch", bi)
            protein_site_coords = _extract_tensor_for_local_pose(batch, prot_site_final, "prot_site_batch", bi)
            protein_atom_base = _extract_tensor_for_local_pose(batch, getattr(batch, "prot_atom_pos", None), "prot_atom_batch", bi)
            protein_res_base = _extract_tensor_for_local_pose(batch, getattr(batch, "prot_res_pos", None), "res_batch", bi)
            protein_site_base = _extract_tensor_for_local_pose(batch, getattr(batch, "sidecar_prot_site_pos", None), "prot_site_batch", bi)
            stage_row_index = int(trace_stage_offset) + int(s0) + int(bi)
            r: Dict[str, Any] = {
                "complex_id": item.complex_id,
                "sample_idx": int(stage_row_index),
                "stage_row_index": int(stage_row_index),
                "stage": "onestage",
                "coords": coords,
                "flex_atom_pos": flex_coords,
                "protein_atom_pos": protein_atom_coords,
                "protein_res_pos": protein_res_coords,
                "protein_site_pos": protein_site_coords,
                "clash": float(clash[bi].item()) if torch.isfinite(clash[bi]) else float("nan"),
                "min_protein_dist": float(min_prot_dist[bi]),
                "severe_clash_pairs": float(severe_pairs[bi]),
                "bond_len_mae": float(bond_len_mae[bi]),
            }
            r.update(_state_displacement_stats("protein_atom", protein_atom_base, protein_atom_coords))
            r.update(_state_displacement_stats("protein_res_frame", protein_res_base, protein_res_coords))
            r.update(_state_displacement_stats("protein_site", protein_site_base, protein_site_coords))
            r.update(metas[bi])
            rows.append(r)
    _annotate_consensus(rows, heavy_mask=heavy_mask, rmsd_thresh=1.5)
    return rows


# pocket-first support: compact version based on the project script idea.

def _cluster_pockets_from_rows(rows: List[Dict[str, Any]], anchor_pos: np.ndarray, max_pockets: int, dist_thresh: float) -> List[Dict[str, Any]]:
    if not rows:
        return []
    centers = np.asarray([np.asarray(r["coords"], dtype=np.float32).mean(axis=0) for r in rows], dtype=np.float32)
    anchors = np.asarray(anchor_pos, dtype=np.float32)
    if anchors.shape[0] > 0:
        d = np.linalg.norm(centers[:, None, :] - anchors[None, :, :], axis=-1)
        aid = np.argmin(d, axis=1)
        c0 = anchors[aid]
    else:
        aid = np.full((centers.shape[0],), -1, dtype=np.int64)
        c0 = centers

    # Important bug fix: clustering seeds must not be chosen by clash alone.
    # Far outside poses have clash=0 and used to dominate pocket hypotheses.
    # Use a non-leaking contact-aware key based on generated pose vs input protein.
    order = sorted(range(len(rows)), key=lambda i: _model_internal_pose_key(rows[i]))
    pockets: List[Dict[str, Any]] = []
    assigned = np.zeros((len(rows),), dtype=bool)
    for idx in order:
        if assigned[idx]:
            continue
        cen = c0[idx]
        d = np.linalg.norm(c0 - cen[None, :], axis=-1)
        members = np.where((d <= float(dist_thresh)) & (~assigned))[0]
        assigned[members] = True
        pockets.append({
            "pocket_id": len(pockets),
            "pocket_rank": len(pockets),
            "center": centers[members].mean(axis=0).astype(np.float32),
            "anchor_center": cen.astype(np.float32),
            "anchor_index": int(aid[idx]),
            "count": int(len(members)),
            "seed_min_protein_dist": float(_safe_float(rows[idx].get("min_protein_dist", float("nan")), float("nan"))),
            "seed_proximity_penalty": float(_proximity_penalty_from_min_dist(rows[idx].get("min_protein_dist", float("nan")))),
        })
        if len(pockets) >= int(max_pockets):
            break
    return pockets

def _row_center(row: Dict[str, Any]) -> np.ndarray:
    return np.asarray(row.get("coords", np.zeros((1, 3), dtype=np.float32)), dtype=np.float32).reshape(-1, 3).mean(axis=0).astype(np.float32)



def _select_coarse_rows_for_pocket(rows: List[Dict[str, Any]], pocket: Dict[str, Any], *, dist_thresh: float, topk: int) -> List[Dict[str, Any]]:
    if not rows:
        return []
    cen = np.asarray(pocket.get("anchor_center", pocket.get("center", np.zeros(3))), dtype=np.float32).reshape(3)
    cand: List[Tuple[Tuple[float, float, float, float, float, float], Dict[str, Any]]] = []
    for r in rows:
        d = float(np.linalg.norm(_row_center(r) - cen))
        if d > float(dist_thresh):
            continue
        # Prefer coarse rows that are near the protein and also close to this pocket center.
        cand.append((_model_internal_pose_key(r) + (d,), r))
    if not cand:
        for r in rows:
            d = float(np.linalg.norm(_row_center(r) - cen))
            cand.append(((d,) + _model_internal_pose_key(r), r))
    cand.sort(key=lambda x: x[0])
    k = int(topk) if int(topk) > 0 else len(cand)
    return [r for _, r in cand[: max(1, k)]]

def _sample_refine_restarts_from_coarse_rows(
    coarse_rows: List[Dict[str, Any]],
    rotatable_bonds: np.ndarray,
    torsion_groups: Sequence[Sequence[int]],
    *,
    n_restarts: int,
    trans_std: float,
    rot_sigma: float,
    torsion_local_max_deg: float,
    seed: int,
    ligand_rotation_noise_scale: float = 1.0,
    ligand_torsion_noise_scale: float = 1.0,
) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
    """Refine from coarse final poses instead of resetting to the seed conformer."""
    rng = np.random.default_rng(int(seed))
    if not coarse_rows:
        return [], []
    out: List[np.ndarray] = []
    meta: List[Dict[str, Any]] = []
    T = int(rotatable_bonds.shape[0]) if rotatable_bonds is not None else 0
    rb = torch.as_tensor(rotatable_bonds, dtype=torch.long) if T > 0 else torch.zeros((0, 2), dtype=torch.long)
    gi, gt = _flat_torsion_membership(torsion_groups) if T > 0 else (torch.zeros((0,), dtype=torch.long), torch.zeros((0,), dtype=torch.long))
    local_rad = float(torsion_local_max_deg) * math.pi / 180.0
    rot_noise_scale = float(ligand_rotation_noise_scale)
    tor_noise_scale = float(ligand_torsion_noise_scale)
    weights = []
    for r in coarse_rows:
        clash = _safe_float(r.get("clash", float("nan")), 1e9)
        consensus = _safe_float(r.get("consensus", 0.0), 0.0)
        weights.append(float(math.exp(-min(25.0, max(0.0, clash))) * (0.25 + consensus)))
    w = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(w).all() or float(w.sum()) <= 0:
        w = np.ones((len(coarse_rows),), dtype=np.float64)
    w = w / float(w.sum())
    for i in range(int(n_restarts)):
        ridx = int(rng.choice(len(coarse_rows), p=w)) if len(coarse_rows) > 1 else 0
        src = coarse_rows[ridx]
        x = torch.as_tensor(np.asarray(src["coords"], dtype=np.float32), dtype=torch.float32).clone()
        c0 = x.mean(dim=0, keepdim=True)
        applied_torsion_noise = False
        if T > 0 and float(torsion_local_max_deg) > 0 and abs(tor_noise_scale) > 0.0:
            angles = torch.as_tensor((rng.random(T) * 2.0 - 1.0) * local_rad * tor_noise_scale, dtype=torch.float32)
            if float(angles.abs().max().item()) > 0.0:
                apply_torsions_inplace(x, rb, gt, gi, angles)
                x = x + (c0 - x.mean(dim=0, keepdim=True))
                applied_torsion_noise = True
        applied_rotation_noise = False
        rot_noise_norm_rad = 0.0
        if float(rot_sigma) > 0 and abs(rot_noise_scale) > 0.0:
            ww = torch.as_tensor(
                rng.normal(0.0, float(rot_sigma) * rot_noise_scale, size=(3,)).astype(np.float32),
                dtype=torch.float32,
            )
            rot_noise_norm_rad = float(ww.norm().item())
            if rot_noise_norm_rad > 0.0:
                R = axis_angle_to_matrix(ww[None])[0]
                c = x.mean(dim=0, keepdim=True)
                x = (x - c) @ R.T + c
                applied_rotation_noise = True
        if float(trans_std) > 0:
            shift = torch.as_tensor(rng.normal(0.0, float(trans_std), size=(3,)).astype(np.float32), dtype=torch.float32)
            x = x + shift
        out.append(x.numpy().astype(np.float32))
        meta.append({
            "restart_index": int(i),
            "refine_source": "coarse_pose",
            "coarse_sample_idx": int(src.get("sample_idx", -1)),
            "coarse_clash": _safe_float(src.get("clash", float("nan")), float("nan")),
            "coarse_consensus": _safe_float(src.get("consensus", float("nan")), float("nan")),
            "applied_ligand_torsion_noise": bool(applied_torsion_noise),
            "ligand_torsion_noise_scale": float(tor_noise_scale),
            "applied_ligand_rotation_noise": bool(applied_rotation_noise),
            "ligand_rotation_noise_scale": float(rot_noise_scale),
            "rotation_noise_norm_rad": float(rot_noise_norm_rad),
            "placement_x": float(x.mean(dim=0)[0].item()),
            "placement_y": float(x.mean(dim=0)[1].item()),
            "placement_z": float(x.mean(dim=0)[2].item()),
            "refine_start_coords": x.numpy().astype(np.float32).copy(),
            "parent_search_sample_idx": int(src.get("sample_idx", -1)),
        })
    return out, meta


def _make_direct_refine_restarts_from_search_rows(
    search_rows: Sequence[Dict[str, Any]],
    *,
    max_restarts: int = 0,
) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
    """Use search-stage final poses as refine starts exactly, without resampling noise."""
    selected = list(search_rows)
    if int(max_restarts) > 0:
        selected = selected[: int(max_restarts)]
    out: List[np.ndarray] = []
    meta: List[Dict[str, Any]] = []
    for i, src in enumerate(selected):
        x = np.asarray(src["coords"], dtype=np.float32).copy()
        center = x.reshape(-1, 3).mean(axis=0)
        out.append(x)
        meta.append({
            "restart_index": int(i),
            "refine_source": "search_pose_direct",
            "coarse_sample_idx": int(src.get("sample_idx", -1)),
            "coarse_clash": _safe_float(src.get("clash", float("nan")), float("nan")),
            "coarse_consensus": _safe_float(src.get("consensus", float("nan")), float("nan")),
            "applied_ligand_torsion_noise": False,
            "ligand_torsion_noise_scale": 0.0,
            "applied_ligand_rotation_noise": False,
            "ligand_rotation_noise_scale": 0.0,
            "rotation_noise_norm_rad": 0.0,
            "placement_x": float(center[0]),
            "placement_y": float(center[1]),
            "placement_z": float(center[2]),
            "refine_start_coords": x.astype(np.float32).copy(),
            "parent_search_sample_idx": int(src.get("sample_idx", -1)),
        })
    return out, meta


def _sample_refine_restarts(
    base_coords: np.ndarray,
    center: np.ndarray,
    rotatable_bonds: np.ndarray,
    torsion_groups: Sequence[Sequence[int]],
    *,
    n_restarts: int,
    trans_std: float,
    rot_sigma: float,
    torsion_local_max_deg: float,
    seed: int,
    ligand_rotation_noise_scale: float = 1.0,
    ligand_torsion_noise_scale: float = 1.0,
    recenter_after_torsion: bool = True,
) -> Tuple[List[np.ndarray], List[Dict[str, Any]]]:
    rng = np.random.default_rng(int(seed))
    out: List[np.ndarray] = []
    meta: List[Dict[str, Any]] = []
    T = int(rotatable_bonds.shape[0]) if rotatable_bonds is not None else 0
    rb = torch.as_tensor(rotatable_bonds, dtype=torch.long) if T > 0 else torch.zeros((0, 2), dtype=torch.long)
    gi, gt = _flat_torsion_membership(torsion_groups) if T > 0 else (torch.zeros((0,), dtype=torch.long), torch.zeros((0,), dtype=torch.long))
    local_rad = float(torsion_local_max_deg) * math.pi / 180.0
    rot_noise_scale = float(ligand_rotation_noise_scale)
    tor_noise_scale = float(ligand_torsion_noise_scale)
    for i in range(int(n_restarts)):
        x = torch.as_tensor(base_coords, dtype=torch.float32).clone()
        c0 = x.mean(dim=0, keepdim=True)
        applied_torsion_noise = False
        if T > 0 and float(torsion_local_max_deg) > 0 and abs(tor_noise_scale) > 0.0:
            angles = torch.as_tensor((rng.random(T) * 2.0 - 1.0) * local_rad * tor_noise_scale, dtype=torch.float32)
            if float(angles.abs().max().item()) > 0.0:
                apply_torsions_inplace(x, rb, gt, gi, angles)
                if bool(recenter_after_torsion):
                    x = x + (c0 - x.mean(dim=0, keepdim=True))
                applied_torsion_noise = True
        applied_rotation_noise = False
        rot_noise_norm_rad = 0.0
        if float(rot_sigma) > 0 and abs(rot_noise_scale) > 0.0:
            w = torch.as_tensor(
                rng.normal(0.0, float(rot_sigma) * rot_noise_scale, size=(3,)).astype(np.float32),
                dtype=torch.float32,
            )
            rot_noise_norm_rad = float(w.norm().item())
            if rot_noise_norm_rad > 0.0:
                R = axis_angle_to_matrix(w[None])[0]
                c = x.mean(dim=0, keepdim=True)
                x = (x - c) @ R.T + c
                applied_rotation_noise = True
        loc = np.asarray(center, dtype=np.float32) + rng.normal(0.0, float(trans_std), size=(3,)).astype(np.float32)
        x = x + (torch.as_tensor(loc, dtype=torch.float32) - x.mean(dim=0))
        out.append(x.numpy().astype(np.float32))
        meta.append({
            "restart_index": int(i),
            "refine_source": "seed_center",
            "applied_ligand_torsion_noise": bool(applied_torsion_noise),
            "ligand_torsion_noise_scale": float(tor_noise_scale),
            "applied_ligand_rotation_noise": bool(applied_rotation_noise),
            "ligand_rotation_noise_scale": float(rot_noise_scale),
            "rotation_noise_norm_rad": float(rot_noise_norm_rad),
            "placement_x": float(loc[0]),
            "placement_y": float(loc[1]),
            "placement_z": float(loc[2]),
            "refine_start_coords": x.numpy().astype(np.float32).copy(),
            "parent_search_sample_idx": -1,
        })
    return out, meta


def _effective_refine_restart_noise(args: argparse.Namespace) -> Tuple[float, float, float, float]:
    """Return effective clustered-refine restart noise values.

    Training constructs corruption as (1-t) times the sampled t=0 displacement.
    Search/one-stage initial ligand rotation/torsion already follow that
    convention.  Clustered pocket-first refine historically used the raw restart
    knobs directly; keep that behavior by default, but allow an explicitly
    training-aligned path for controlled experiments.
    """
    trans_std = float(getattr(args, "refine_trans_std", 0.0))
    rot_sigma = float(getattr(args, "refine_rot_sigma", 0.0))
    torsion_max_deg = float(getattr(args, "refine_torsion_local_max_deg", 0.0))
    factor = 1.0
    if bool(getattr(args, "refine_noise_time_scale", False)):
        factor = max(0.0, min(1.0, 1.0 - float(getattr(args, "t_start_refine", 1.0))))
        trans_std *= factor
        rot_sigma *= factor
        torsion_max_deg *= factor
    return float(trans_std), float(rot_sigma), float(torsion_max_deg), float(factor)



def _make_stage_runtime_args(args: argparse.Namespace, stage: str) -> argparse.Namespace:
    """Return a shallow-copy argparse namespace with stage-specific fast inference knobs.

    The default path is training-aligned: keep current-pose flex enabled during
    coarse search because the stage-6 checkpoints were trained with this branch.
    --fast-search-lite reduces the coarse-search protein-flex budget, but no
    profile now disables protein closed-loop updates unless
    --search-no-update-protein-flex is explicitly supplied. This keeps search
    and refine in the same state semantics.
    """
    aa = copy.copy(args)
    setattr(aa, "_runtime_stage", str(stage))
    st = str(stage).lower().strip()
    if st == "search" and bool(getattr(args, "fast_search_lite", False)):
        if bool(getattr(args, "search_no_update_protein_flex", False)):
            aa.update_protein_flex = False
            aa.flex_runtime_mask_mode = "none"
            aa.flex_runtime_top_k = 0
            aa.flex_runtime_min_active = 0
        else:
            aa.flex_runtime_top_k = int(getattr(args, "search_flex_runtime_top_k", max(0, min(6, int(getattr(args, "flex_runtime_top_k", 8))))))
            aa.flex_runtime_min_active = int(getattr(args, "search_flex_runtime_min_active", 0))
        if bool(getattr(args, "search_no_dynamic_interaction_prior", True)):
            aa.dynamic_interaction_prior = False
            setattr(aa, "_disable_dynamic_interaction_prior_runtime", True)
        else:
            aa.inter_prior_topk_per_lig = int(getattr(args, "search_inter_prior_topk_per_lig", max(1, min(2, int(getattr(args, "inter_prior_topk_per_lig", 3))))))
            aa.inter_prior_max_pairs = int(getattr(args, "search_inter_prior_max_pairs", max(128, min(512, int(getattr(args, "inter_prior_max_pairs", 768))))))
    return aa

def run_inference_for_item(model: Any, cfg: Dict[str, Any], item: Any, ligand_mol: Chem.Mol, args: argparse.Namespace, device: torch.device) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    # Step-level reference diagnostics are strictly post-hoc. The context is never
    # used to choose starts, update the trajectory, stop integration, or rank poses.
    # It only allows step_trace.jsonl to report RMSD/DCC/torsion improvements.
    try:
        if bool(getattr(args, "step_trace_with_reference", False)) and str(item.meta.get("ref_ligand_input", "") or "").strip():
            _ref_mol_for_trace = _load_reference_ligand(str(item.meta.get("ref_ligand_input", "")), args)
            setattr(args, "_step_trace_ref_ctx", _build_reference_eval_context(item, ligand_mol, _ref_mol_for_trace, args))
        else:
            setattr(args, "_step_trace_ref_ctx", None)
    except Exception as e:
        print(f"[TRACE-WARN] reference trace context disabled for {item.complex_id}: {e}", flush=True)
        setattr(args, "_step_trace_ref_ctx", None)
    g = item.graph
    seed_coords = _as_numpy(g["lig_atom_pos_seed"], dtype=np.float32)
    prot_res_pos = _as_numpy(g["prot_res_pos"], dtype=np.float32)
    anchor_pos = _as_numpy(g["anchor_pos"], dtype=np.float32)
    rot = _as_numpy(g["rotatable_bonds"], dtype=np.int64).reshape(-1, 2)
    torsion_groups = g.get("torsion_groups", [])
    heavy_mask = np.asarray([a.GetAtomicNum() > 1 for a in ligand_mol.GetAtoms()], dtype=bool)
    item.meta["heavy_mask"] = [bool(x) for x in heavy_mask.tolist()]
    rdkit_start_top_k = int(getattr(args, "rdkit_start_top_k", 0) or 0)
    effective_start_top_k = rdkit_start_top_k if rdkit_start_top_k > 0 else int(getattr(args, "rdkit_keep_top_k", 8))
    base_pool, base_meta_pool, base_probs = _make_rdkit_start_pool_from_graph(
        g, seed_coords, rot, torsion_groups,
        mode=str(getattr(args, "start_conformer_mode", "mixed")),
        top_k=int(effective_start_top_k),
        include_seed=bool(getattr(args, "include_input_conformer_start", True)),
        ligand_input_kind=str(item.meta.get("ligand_input_kind", "unknown")),
        coords_mode=str(getattr(args, "rdkit_start_coords_mode", "auto")),
    )
    item.meta["effective_rdkit_start_top_k"] = int(effective_start_top_k)
    item.meta["rdkit_start_coords_mode"] = str(getattr(args, "rdkit_start_coords_mode", "auto"))
    item.meta["rdkit_pool_error"] = str(g.get("sidecar_rdkit_pool_error", "") or "")
    base_source_hist = _base_source_hist(base_meta_pool)
    item.meta["n_start_base_conformers"] = int(len(base_pool))
    item.meta["n_start_base_input_seed"] = int(base_source_hist.get("input_seed", 0))
    item.meta["n_start_base_rdkit_pool"] = int(base_source_hist.get("rdkit_pool", 0))
    item.meta["start_base_source_hist"] = dict(base_source_hist)

    search_rows: List[Dict[str, Any]] = []
    refine_rows: List[Dict[str, Any]] = []
    pockets: List[Dict[str, Any]] = []

    if str(args.infer_mode).lower() == "pocket-first":
        search_coords, search_meta = _sample_randomplace_starts(
            seed_coords, anchor_pos, prot_res_pos.min(axis=0), prot_res_pos.max(axis=0), rot, torsion_groups,
            n_starts=int(args.n_search_starts), p_anchor=float(args.search_anchor_frac), anchor_jitter=float(args.search_anchor_jitter),
            global_margin=float(args.search_global_margin), rot_sigma=float(args.search_rot_sigma), rot_deg_clip=float(args.search_rot_deg_clip),
            p_torsion_local=float(args.search_torsion_local_frac), torsion_local_max_deg=float(args.search_torsion_local_max_deg),
            torsion_deg_clip=float(args.search_torsion_deg_clip),
            ligand_rotation_noise_scale=float(args.search_ligand_rotation_noise_scale),
            ligand_torsion_noise_scale=float(args.search_ligand_torsion_noise_scale),
            recenter_after_torsion=True,
            t_start=float(args.t_start_search), seed=int(args.seed) + _stable_int_hash(item.complex_id + "|coarse"),
            base_pool=base_pool, base_meta_pool=base_meta_pool, base_probs=base_probs,
            ligand_input_kind=str(item.meta.get("ligand_input_kind", "unknown")),
            base_sampling_policy=str(getattr(args, "base_conformer_sampling_policy", "auto")),
        )
        search_args = _make_stage_runtime_args(args, "search")
        search_rows = _run_pose_chunk(
            model, cfg, item, search_coords, search_meta,
            args=search_args,
            poses_per_batch=int(args.poses_per_batch), t_start=float(args.t_start_search), n_steps=int(args.n_steps_search),
            t_end=float(getattr(args, "t_end_search", 1.0)),
            time_power=float(args.search_time_power), integrator=str(args.integrator), device=device,
            amp=bool(args.amp), amp_dtype=str(args.amp_dtype), update_protein=bool(search_args.update_protein_flex),
        )
        for r in search_rows:
            r["stage"] = "search"
        if bool(getattr(args, "refine_all_search_poses", False)):
            # Pure generation upper-bound path: every search final pose receives
            # one continuous refine trajectory.  No non-oracle pocket clustering
            # or restart noise is allowed to decide which samples get refined.
            pockets = []
            coords, meta = _make_direct_refine_restarts_from_search_rows(
                search_rows,
                max_restarts=int(getattr(args, "refine_total_starts", 0)),
            )
            refine_args = _make_stage_runtime_args(args, "refine")
            rows = _run_pose_chunk(
                model, cfg, item, coords, meta,
                args=refine_args,
                poses_per_batch=int(args.poses_per_batch), t_start=float(args.t_start_refine), n_steps=int(args.n_steps_refine),
                time_power=float(args.refine_time_power), integrator=str(args.integrator), device=device,
                amp=bool(args.amp), amp_dtype=str(args.amp_dtype), update_protein=bool(refine_args.update_protein_flex),
            )
            for r in rows:
                r["stage"] = "refine"
                r["pocket_id"] = -1
                r["pocket_rank"] = -1
            refine_rows.extend(rows)
        else:
            pockets = _cluster_pockets_from_rows(search_rows, anchor_pos, max_pockets=int(args.n_pocket_hypotheses), dist_thresh=float(args.pocket_cluster_dist))
            per_pocket = max(1, int(math.ceil(float(args.refine_total_starts) / float(max(1, len(pockets))))))
            refine_trans_std_eff, refine_rot_sigma_eff, refine_torsion_local_max_deg_eff, _refine_noise_factor = _effective_refine_restart_noise(args)
            for p in pockets:
                center = p["anchor_center"] if int(p.get("anchor_index", -1)) >= 0 else p["center"]
                if str(getattr(args, "pocket_refine_source", "coarse_pose")).lower().strip() == "coarse_pose":
                    coarse_for_pocket = _select_coarse_rows_for_pocket(
                        search_rows, p,
                        dist_thresh=float(args.pocket_cluster_dist) * float(getattr(args, "refine_coarse_dist_mult", 1.5)),
                        topk=int(getattr(args, "refine_coarse_topk_per_pocket", 8)),
                    )
                    coords, meta = _sample_refine_restarts_from_coarse_rows(
                        coarse_for_pocket, rot, torsion_groups,
                        n_restarts=per_pocket, trans_std=float(refine_trans_std_eff), rot_sigma=float(refine_rot_sigma_eff),
                        torsion_local_max_deg=float(refine_torsion_local_max_deg_eff), seed=int(args.seed) + _stable_int_hash(item.complex_id + f"|refine_coarse|{p['pocket_id']}"),
                        ligand_rotation_noise_scale=float(args.refine_ligand_rotation_noise_scale),
                        ligand_torsion_noise_scale=float(args.refine_ligand_torsion_noise_scale),
                    )
                    if not coords:
                        coords, meta = _sample_refine_restarts(
                            seed_coords, center, rot, torsion_groups,
                            n_restarts=per_pocket, trans_std=float(refine_trans_std_eff), rot_sigma=float(refine_rot_sigma_eff),
                            torsion_local_max_deg=float(refine_torsion_local_max_deg_eff), seed=int(args.seed) + _stable_int_hash(item.complex_id + f"|refine_seed_fallback|{p['pocket_id']}"),
                            ligand_rotation_noise_scale=float(args.refine_ligand_rotation_noise_scale),
                            ligand_torsion_noise_scale=float(args.refine_ligand_torsion_noise_scale),
                        )
                else:
                    coords, meta = _sample_refine_restarts(
                        seed_coords, center, rot, torsion_groups,
                        n_restarts=per_pocket, trans_std=float(refine_trans_std_eff), rot_sigma=float(refine_rot_sigma_eff),
                        torsion_local_max_deg=float(refine_torsion_local_max_deg_eff), seed=int(args.seed) + _stable_int_hash(item.complex_id + f"|refine|{p['pocket_id']}"),
                        ligand_rotation_noise_scale=float(args.refine_ligand_rotation_noise_scale),
                        ligand_torsion_noise_scale=float(args.refine_ligand_torsion_noise_scale),
                    )
                refine_args = _make_stage_runtime_args(args, "refine")
                refine_stage_offset = int(len(refine_rows))
                rows = _run_pose_chunk(
                    model, cfg, item, coords, meta,
                    args=refine_args,
                    poses_per_batch=int(args.poses_per_batch), t_start=float(args.t_start_refine), n_steps=int(args.n_steps_refine),
                    time_power=float(args.refine_time_power), integrator=str(args.integrator), device=device,
                    amp=bool(args.amp), amp_dtype=str(args.amp_dtype), update_protein=bool(refine_args.update_protein_flex),
                    trace_stage_offset=refine_stage_offset,
                )
                for r in rows:
                    r["stage"] = "refine"; r["pocket_id"] = int(p["pocket_id"]); r["pocket_rank"] = int(p["pocket_rank"]); r["anchor_index"] = int(p.get("anchor_index", -1))
                refine_rows.extend(rows)
        if bool(getattr(args, "retain_search_rows_in_upperbound", True)):
            # Generation-upper-bound mode must count every candidate the model generated.
            # The previous behavior used only refine_rows whenever refinement existed,
            # which could hide a good search-stage pose that refinement damaged or never selected.
            rank_source_rows = list(search_rows) + list(refine_rows)
        else:
            # Compatibility/debug mode: old behavior.
            rank_source_rows = refine_rows if refine_rows else search_rows
        all_rows = list(search_rows) + list(refine_rows)
        if (
            bool(getattr(args, "refine_all_search_poses", False))
            and bool(refine_rows)
            and float(getattr(args, "t_end_search", 1.0)) < 1.0 - 1e-8
            and not bool(getattr(args, "score_intermediate_search_rows", False))
        ):
            # In continuous search->refine, search rows are intermediate states.
            # Keep them in all_generated_candidates.csv for diagnosis, but do not
            # let unfinished t<1 poses win the final upper-bound ranking by default.
            rank_source_rows = list(refine_rows)
        if not rank_source_rows:
            rank_source_rows = list(all_rows)
    else:
        init_coords, init_meta = _sample_randomplace_starts(
            seed_coords, anchor_pos, prot_res_pos.min(axis=0), prot_res_pos.max(axis=0), rot, torsion_groups,
            n_starts=int(args.n_starts), p_anchor=float(args.p_anchor), anchor_jitter=float(args.anchor_jitter),
            global_margin=float(args.global_margin), rot_sigma=float(args.rot_sigma), rot_deg_clip=float(args.rot_deg_clip),
            p_torsion_local=float(args.p_torsion_local), torsion_local_max_deg=float(args.torsion_local_max_deg),
            torsion_deg_clip=float(args.torsion_deg_clip),
            ligand_rotation_noise_scale=float(args.init_ligand_rotation_noise_scale),
            ligand_torsion_noise_scale=float(args.init_ligand_torsion_noise_scale),
            recenter_after_torsion=bool(args.recenter_after_torsion),
            t_start=float(args.t_start), seed=int(args.seed) + _stable_int_hash(item.complex_id + "|randomplace"),
            base_pool=base_pool, base_meta_pool=base_meta_pool, base_probs=base_probs,
            ligand_input_kind=str(item.meta.get("ligand_input_kind", "unknown")),
            base_sampling_policy=str(getattr(args, "base_conformer_sampling_policy", "auto")),
        )
        one_args = _make_stage_runtime_args(args, "one_stage")
        all_rows = _run_pose_chunk(
            model, cfg, item, init_coords, init_meta,
            args=one_args,
            poses_per_batch=int(args.poses_per_batch), t_start=float(args.t_start), n_steps=int(args.n_steps),
            time_power=float(args.time_power), integrator=str(args.integrator), device=device,
            amp=bool(args.amp), amp_dtype=str(args.amp_dtype), update_protein=bool(one_args.update_protein_flex),
        )
        for r in all_rows:
            r["stage"] = "one_stage"
        rank_source_rows = list(all_rows)

    _assign_candidate_ids(str(item.complex_id), all_rows)

    ref_mol = None
    ref_ligand_input = str(item.meta.get("ref_ligand_input", "") or "").strip()
    if ref_ligand_input:
        ref_mol = _load_reference_ligand(ref_ligand_input, args)
        _annotate_reference_diagnostics(all_rows, ligand_mol, ref_mol, item, args)

    ranked = _select_upperbound_rows(
        rank_source_rows,
        heavy_mask,
        final_dedup_rmsd=float(args.final_dedup_rmsd),
        topk=int(args.topk),
    )
    all_true = [r.get("true_rmsd", float("nan")) for r in rank_source_rows]
    ranked_true = [r.get("true_rmsd", float("nan")) for r in ranked]
    has_ref = bool(_has_finite_true_rmsd(all_rows))
    best_generated_rmsd = _safe_min(all_true)
    upperbound_success_2a = float(1.0 if has_ref and math.isfinite(best_generated_rmsd) and best_generated_rmsd <= 2.0 else 0.0) if has_ref else float("nan")
    upperbound_success_5a = float(1.0 if has_ref and math.isfinite(best_generated_rmsd) and best_generated_rmsd <= 5.0 else 0.0) if has_ref else float("nan")
    summary = {
        "complex_id": item.complex_id,
        "infer_mode": str(args.infer_mode),
        "evaluation_mode": "generation_upper_bound_only",
        "n_sampled": int(len(rank_source_rows)),
        "n_generated_total": int(len(all_rows)),
        "n_rank_candidate_rows": int(len(rank_source_rows)),
        "n_final_unique": int(len(ranked)),
        "upperbound_rank_candidate_policy": (
            "refine_only_after_continuous_direct_refine"
            if bool(getattr(args, "refine_all_search_poses", False))
            and float(getattr(args, "t_end_search", 1.0)) < 1.0 - 1e-8
            and not bool(getattr(args, "score_intermediate_search_rows", False))
            else ("search_plus_refine" if any(str(r.get("stage", "")).lower() == "search" for r in rank_source_rows) else "final_stage_only")
        ),
        "selected_by": "true_rmsd_upper_bound" if has_ref else "sample_order_no_reference",
        "ranked_by": "generation_upper_bound_only",
        "ref_ligand_input": ref_ligand_input,
        "has_reference_rmsd": has_ref,
        "best_generated_true_rmsd": best_generated_rmsd,
        "upperbound_best_true_rmsd": best_generated_rmsd,
        "upperbound_success_2A": upperbound_success_2a,
        "upperbound_success_5A": upperbound_success_5a,
        # Backward-compatible names used by existing plotting/aggregation scripts.
        "best_true_rmsd_all": best_generated_rmsd,
        "top1_true_rmsd": _safe_float(ranked[0].get("true_rmsd", float("nan")), float("nan")) if ranked else float("nan"),
        "median_true_rmsd_topk": _safe_median(ranked_true),
        "success_2A_top1": upperbound_success_2a,
        "success_5A_top1": upperbound_success_5a,
        "oracle_success_2A_all": upperbound_success_2a,
        "oracle_success_5A_all": upperbound_success_5a,
        "best_clash": _safe_min([r.get("clash", float("nan")) for r in ranked]),
        "median_clash": _safe_median([r.get("clash", float("nan")) for r in ranked]),
        "best_min_protein_dist": _safe_min([r.get("min_protein_dist", float("nan")) for r in ranked]),
        "mean_bond_len_mae": _safe_mean([r.get("bond_len_mae", float("nan")) for r in ranked]),
    }
    search_stage_rows = _stage_rows(all_rows, "search", "coarse")
    refine_stage_rows = _stage_rows(all_rows, "refine")
    one_stage_rows = _stage_rows(all_rows, "one_stage")
    refine_trans_std_eff, refine_rot_sigma_eff, refine_torsion_local_max_deg_eff, refine_noise_factor = _effective_refine_restart_noise(args)
    summary.update({
        "upperbound_profile": str(getattr(args, "upperbound_profile", "manual")),
        "ligand_input_kind": str(item.meta.get("ligand_input_kind", "")),
        "n_start_base_conformers": int(item.meta.get("n_start_base_conformers", 0)),
        "effective_rdkit_start_top_k": int(item.meta.get("effective_rdkit_start_top_k", 0)),
        "rdkit_start_coords_mode": str(item.meta.get("rdkit_start_coords_mode", "")),
        "rdkit_pool_error": str(item.meta.get("rdkit_pool_error", "")),
        "n_start_base_input_seed": int(item.meta.get("n_start_base_input_seed", 0)),
        "n_start_base_rdkit_pool": int(item.meta.get("n_start_base_rdkit_pool", 0)),
        "start_base_source_hist": json.dumps(item.meta.get("start_base_source_hist", {}), ensure_ascii=False),
        "retain_search_rows_in_upperbound": bool(getattr(args, "retain_search_rows_in_upperbound", True)),
        "fast_search_lite": bool(getattr(args, "fast_search_lite", False)),
        "search_update_protein_flex": bool(not bool(getattr(args, "search_no_update_protein_flex", False))),
        "update_protein_flex": bool(getattr(args, "update_protein_flex", True)),
        "flex_runtime_mask_mode": str(getattr(args, "flex_runtime_mask_mode", "")),
        "flex_runtime_top_k": int(getattr(args, "flex_runtime_top_k", -1)),
        "search_flex_runtime_top_k": int(getattr(args, "search_flex_runtime_top_k", -1)),
        "rot_sigma": float(getattr(args, "rot_sigma", float("nan"))),
        "rot_deg_clip": float(getattr(args, "rot_deg_clip", float("nan"))),
        "p_torsion_local": float(getattr(args, "p_torsion_local", float("nan"))),
        "torsion_local_max_deg": float(getattr(args, "torsion_local_max_deg", float("nan"))),
        "torsion_deg_clip": float(getattr(args, "torsion_deg_clip", float("nan"))),
        "ligand_torsion_update_clip_deg": float(getattr(args, "ligand_torsion_update_clip_deg", float("nan"))),
        "p_anchor": float(getattr(args, "p_anchor", float("nan"))),
        "search_rot_sigma": float(getattr(args, "search_rot_sigma", float("nan"))),
        "search_rot_deg_clip": float(getattr(args, "search_rot_deg_clip", float("nan"))),
        "search_torsion_local_frac": float(getattr(args, "search_torsion_local_frac", float("nan"))),
        "search_torsion_local_max_deg": float(getattr(args, "search_torsion_local_max_deg", float("nan"))),
        "search_torsion_deg_clip": float(getattr(args, "search_torsion_deg_clip", float("nan"))),
        "search_anchor_frac": float(getattr(args, "search_anchor_frac", float("nan"))),
        "t_start_search": float(getattr(args, "t_start_search", float("nan"))),
        "t_end_search": float(getattr(args, "t_end_search", float("nan"))),
        "t_start_refine": float(getattr(args, "t_start_refine", float("nan"))),
        "refine_trans_std": float(getattr(args, "refine_trans_std", float("nan"))),
        "refine_rot_sigma": float(getattr(args, "refine_rot_sigma", float("nan"))),
        "refine_torsion_local_max_deg": float(getattr(args, "refine_torsion_local_max_deg", float("nan"))),
        "refine_noise_time_scale": bool(getattr(args, "refine_noise_time_scale", False)),
        "refine_noise_time_factor": float(refine_noise_factor),
        "effective_refine_trans_std": float(refine_trans_std_eff),
        "effective_refine_rot_sigma": float(refine_rot_sigma_eff),
        "effective_refine_torsion_local_max_deg": float(refine_torsion_local_max_deg_eff),
        "pocket_refine_source": str(getattr(args, "pocket_refine_source", "")),
        "refine_all_search_poses": bool(getattr(args, "refine_all_search_poses", False)),
        "refine_all_search_poses_truncated": bool(
            getattr(args, "refine_all_search_poses", False)
            and int(getattr(args, "refine_total_starts", 0)) > 0
            and int(getattr(args, "refine_total_starts", 0)) < int(len(search_stage_rows))
        ),
        "direct_refine_time_continuous": bool(
            (not bool(getattr(args, "refine_all_search_poses", False)))
            or abs(float(getattr(args, "t_end_search", 1.0)) - float(getattr(args, "t_start_refine", 1.0))) < 1e-6
        ),
        "score_intermediate_search_rows": bool(getattr(args, "score_intermediate_search_rows", False)),
        "refine_coarse_topk_per_pocket": int(getattr(args, "refine_coarse_topk_per_pocket", -1)),
        "n_search_generated": int(len(search_stage_rows)),
        "n_refine_generated": int(len(refine_stage_rows)),
        "n_one_stage_generated": int(len(one_stage_rows)),
        "actual_start_input_seed_count": int(sum(1 for r in all_rows if str(r.get("base_conf_source", "")) == "input_seed")),
        "actual_start_rdkit_pool_count": int(sum(1 for r in all_rows if str(r.get("base_conf_source", "")) == "rdkit_pool")),
        "actual_start_rdkit_full_coords_count": int(sum(1 for r in all_rows if str(r.get("base_conf_coord_mode", "")) == "full_coords")),
        "actual_start_rdkit_torsion_delta_count": int(sum(1 for r in all_rows if str(r.get("base_conf_coord_mode", "")) == "torsion_delta")),
        "actual_start_base_source_hist": json.dumps(_base_source_hist(all_rows), ensure_ascii=False),
        "n_pocket_hypotheses_selected": int(len(pockets)) if str(args.infer_mode).lower() == "pocket-first" else 0,
        "best_search_true_rmsd": _best_metric_for_rows(search_stage_rows, "true_rmsd"),
        "best_refine_true_rmsd": _best_metric_for_rows(refine_stage_rows, "true_rmsd"),
        "best_one_stage_true_rmsd": _best_metric_for_rows(one_stage_rows, "true_rmsd"),
        "best_search_pocket_center_dist": _best_metric_for_rows(search_stage_rows, "pocket_center_dist"),
        "best_refine_pocket_center_dist": _best_metric_for_rows(refine_stage_rows, "pocket_center_dist"),
        "best_search_internal_conf_rmsd": _best_metric_for_rows(search_stage_rows, "internal_conf_rmsd"),
        "best_refine_internal_conf_rmsd": _best_metric_for_rows(refine_stage_rows, "internal_conf_rmsd"),
        "best_search_sample_idx": _stage_best_sample_idx(search_stage_rows, "true_rmsd"),
        "best_refine_sample_idx": _stage_best_sample_idx(refine_stage_rows, "true_rmsd"),
        "search_rows_were_competed_in_oracle": bool(any(str(r.get("stage", "")).lower() == "search" for r in rank_source_rows)),
    })
    # Detailed diagnostic summary.  These fields decompose high RMSD into
    # pocket localization, rigid orientation, ligand torsion/conformation,
    # steric geometry, and protein-flex drift components.
    top1 = ranked[0] if ranked else {}
    best_true_row = _best_row_by_metric(rank_source_rows, "true_rmsd", minimize=True)
    best_pocket_row = _best_row_by_metric(all_rows, "pocket_center_dist", minimize=True)
    best_internal_row = _best_row_by_metric(all_rows, "internal_conf_rmsd", minimize=True)
    summary.update({
        "top1_pocket_center_dist": _metric_from_top1(ranked, "pocket_center_dist"),
        "top1_pocket_res_recall": _metric_from_top1(ranked, "pocket_res_recall"),
        "top1_pocket_res_precision": _metric_from_top1(ranked, "pocket_res_precision"),
        "top1_pocket_res_iou": _metric_from_top1(ranked, "pocket_res_iou"),
        "top1_internal_conf_rmsd": _metric_from_top1(ranked, "internal_conf_rmsd"),
        "top1_centered_noalign_rmsd": _metric_from_top1(ranked, "centered_noalign_rmsd"),
        "top1_rotation_angle_deg": _metric_from_top1(ranked, "rotation_angle_deg"),
        "top1_rotation_like_rmsd": _metric_from_top1(ranked, "rotation_like_rmsd"),
        "top1_torsion_mae_deg": _metric_from_top1(ranked, "torsion_mae_deg"),
        "top1_torsion_frac_le_30deg": _metric_from_top1(ranked, "torsion_frac_le_30deg"),
        "top1_flex_atom_rmsd_to_input": _metric_from_top1(ranked, "flex_atom_rmsd_to_input"),
        "top1_pocket_flex_atom_rmsd_to_input": _metric_from_top1(ranked, "pocket_flex_atom_rmsd_to_input"),
        "top1_protein_chi_mae_deg_to_input": _metric_from_top1(ranked, "protein_chi_mae_deg_to_input"),
        "top1_protein_atom_rmsd_to_input": _metric_from_top1(ranked, "protein_atom_rmsd_to_input"),
        "top1_protein_atom_mean_disp": _metric_from_top1(ranked, "protein_atom_mean_disp"),
        "top1_protein_atom_max_disp": _metric_from_top1(ranked, "protein_atom_max_disp"),
        "top1_protein_atom_p95_disp": _metric_from_top1(ranked, "protein_atom_p95_disp"),
        "top1_protein_atom_moved_frac_gt_0p1A": _metric_from_top1(ranked, "protein_atom_moved_frac_gt_0p1A"),
        "top1_protein_res_frame_rmsd_to_input": _metric_from_top1(ranked, "protein_res_frame_rmsd_to_input"),
        "top1_protein_res_frame_mean_disp": _metric_from_top1(ranked, "protein_res_frame_mean_disp"),
        "top1_protein_res_frame_max_disp": _metric_from_top1(ranked, "protein_res_frame_max_disp"),
        "top1_protein_res_frame_p95_disp": _metric_from_top1(ranked, "protein_res_frame_p95_disp"),
        "top1_protein_res_frame_moved_frac_gt_0p1A": _metric_from_top1(ranked, "protein_res_frame_moved_frac_gt_0p1A"),
        "top1_protein_site_rmsd_to_input": _metric_from_top1(ranked, "protein_site_rmsd_to_input"),
        "top1_protein_site_mean_disp": _metric_from_top1(ranked, "protein_site_mean_disp"),
        "top1_protein_site_max_disp": _metric_from_top1(ranked, "protein_site_max_disp"),
        "top1_protein_site_p95_disp": _metric_from_top1(ranked, "protein_site_p95_disp"),
        "top1_protein_site_moved_frac_gt_0p1A": _metric_from_top1(ranked, "protein_site_moved_frac_gt_0p1A"),
        "top1_diagnostic_failure_type": str(top1.get("diagnostic_failure_type", "")) if top1 else "",
        "best_pocket_center_dist_all": _safe_float(best_pocket_row.get("pocket_center_dist", float("nan")), float("nan")) if best_pocket_row else float("nan"),
        "best_internal_conf_rmsd_all": _safe_float(best_internal_row.get("internal_conf_rmsd", float("nan")), float("nan")) if best_internal_row else float("nan"),
        "best_true_failure_type_all": str(best_true_row.get("diagnostic_failure_type", "")) if best_true_row else "",
        "mean_topk_pocket_center_dist": _safe_mean([r.get("pocket_center_dist", float("nan")) for r in ranked]),
        "mean_topk_pocket_res_recall": _safe_mean([r.get("pocket_res_recall", float("nan")) for r in ranked]),
        "mean_topk_internal_conf_rmsd": _safe_mean([r.get("internal_conf_rmsd", float("nan")) for r in ranked]),
        "mean_topk_rotation_angle_deg": _safe_mean([r.get("rotation_angle_deg", float("nan")) for r in ranked]),
        "mean_topk_torsion_mae_deg": _safe_mean([r.get("torsion_mae_deg", float("nan")) for r in ranked]),
        "mean_topk_pocket_flex_atom_rmsd_to_input": _safe_mean([r.get("pocket_flex_atom_rmsd_to_input", float("nan")) for r in ranked]),
        "mean_topk_protein_atom_rmsd_to_input": _safe_mean([r.get("protein_atom_rmsd_to_input", float("nan")) for r in ranked]),
        "mean_topk_protein_atom_mean_disp": _safe_mean([r.get("protein_atom_mean_disp", float("nan")) for r in ranked]),
        "mean_topk_protein_atom_p95_disp": _safe_mean([r.get("protein_atom_p95_disp", float("nan")) for r in ranked]),
        "mean_topk_protein_res_frame_rmsd_to_input": _safe_mean([r.get("protein_res_frame_rmsd_to_input", float("nan")) for r in ranked]),
        "mean_topk_protein_res_frame_mean_disp": _safe_mean([r.get("protein_res_frame_mean_disp", float("nan")) for r in ranked]),
        "mean_topk_protein_res_frame_p95_disp": _safe_mean([r.get("protein_res_frame_p95_disp", float("nan")) for r in ranked]),
        "mean_topk_protein_site_rmsd_to_input": _safe_mean([r.get("protein_site_rmsd_to_input", float("nan")) for r in ranked]),
        "mean_topk_protein_site_mean_disp": _safe_mean([r.get("protein_site_mean_disp", float("nan")) for r in ranked]),
        "mean_topk_protein_site_p95_disp": _safe_mean([r.get("protein_site_p95_disp", float("nan")) for r in ranked]),
        "mean_topk_protein_site_moved_frac_gt_0p1A": _safe_mean([r.get("protein_site_moved_frac_gt_0p1A", float("nan")) for r in ranked]),
    })
    summary.update(_count_failure_types(ranked, prefix="topk_failure_count"))
    summary.update(_count_failure_types(all_rows, prefix="all_failure_count"))

    return ranked, summary, all_rows


def _format_pdb_atom_line(serial: int, atom_name: str, resname: str, chain: str, resseq: int, icode: str, x: float, y: float, z: float, occ: float, bfac: float, elem: str) -> str:
    name = str(atom_name)[:4]
    elem2 = str(elem).strip().upper()[:2]
    ch = (str(chain).strip() or " ")[:1]
    ic = " " if str(icode) == "_" else (str(icode).strip() or " ")[:1]
    return f"ATOM  {int(serial):5d} {name:>4s} {str(resname)[:3]:>3s} {ch:1s}{int(resseq):4d}{ic:1s}   {float(x):8.3f}{float(y):8.3f}{float(z):8.3f}{float(occ):6.2f}{float(bfac):6.2f}          {elem2:>2s}\n"


def _write_protein_pdb_from_static(path: Path, item: Any, flex_atom_pos: Optional[np.ndarray], protein_atom_pos: Optional[np.ndarray] = None) -> None:
    g = item.graph
    atom_pos = _as_numpy(g.get("sidecar_prot_atom_pos", np.zeros((0, 3))), dtype=np.float32)
    if atom_pos.shape[0] == 0:
        # fallback: copy original PDB if static sidecar disabled
        src = item.meta.get("input_protein_pdb", "")
        if src and Path(src).exists():
            shutil.copyfile(src, path)
            return
        path.write_text("", encoding="utf-8")
        return
    if protein_atom_pos is not None and int(np.asarray(protein_atom_pos).reshape(-1, 3).shape[0]) == int(atom_pos.shape[0]):
        atom_pos = np.asarray(protein_atom_pos, dtype=np.float32).reshape(-1, 3).copy()
    else:
        flex_global = _as_numpy(g.get("sidecar_flex_atom_index_global", np.zeros((0,), dtype=np.int64)), dtype=np.int64).reshape(-1)
        if flex_atom_pos is not None and flex_global.size == int(np.asarray(flex_atom_pos).shape[0]):
            atom_pos = atom_pos.copy()
            atom_pos[flex_global] = np.asarray(flex_atom_pos, dtype=np.float32)
    names = list(g.get("sidecar_prot_atom_name", ["C"] * atom_pos.shape[0]))
    elems = list(g.get("sidecar_prot_atom_element", ["C"] * atom_pos.shape[0]))
    serial = _as_numpy(g.get("sidecar_prot_atom_serial", np.arange(1, atom_pos.shape[0] + 1)), dtype=np.int32).reshape(-1)
    resname = list(g.get("sidecar_prot_atom_resname", ["UNK"] * atom_pos.shape[0]))
    chain = list(g.get("sidecar_prot_atom_chain", ["A"] * atom_pos.shape[0]))
    resseq = _as_numpy(g.get("sidecar_prot_atom_resseq", np.ones((atom_pos.shape[0],), dtype=np.int32)), dtype=np.int32).reshape(-1)
    icode = list(g.get("sidecar_prot_atom_icode", ["_"] * atom_pos.shape[0]))
    occ = _as_numpy(g.get("sidecar_prot_atom_occupancy", np.ones((atom_pos.shape[0],), dtype=np.float32)), dtype=np.float32).reshape(-1)
    _ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        f.write("REMARK  USFM-Dock in-memory inference protein output\n")
        for i in range(atom_pos.shape[0]):
            x, y, z = atom_pos[i].tolist()
            f.write(_format_pdb_atom_line(int(serial[i]) if i < serial.size else i + 1, str(names[i]), str(resname[i]), str(chain[i]), int(resseq[i]), str(icode[i]), x, y, z, float(occ[i]) if i < occ.size else 1.0, 0.0, str(elems[i])))
        f.write("END\n")


def _write_selection_mode_marker(out_dir: Path, summary: Dict[str, Any], args: argparse.Namespace, *, scope: str = "complex") -> None:
    """Write an explicit marker so compatibility filenames are not mistaken for model ranking."""
    try:
        _ensure_dir(out_dir)
        has_ref = bool(summary.get("has_reference_rmsd", False))
        selected_by = str(summary.get("selected_by", "") or ("true_rmsd_upper_bound" if has_ref else "sample_order_no_reference"))
        payload = {
            "scope": str(scope),
            "evaluation_mode": str(summary.get("evaluation_mode", "generation_upper_bound_only")),
            "upperbound_profile": str(summary.get("upperbound_profile", getattr(args, "upperbound_profile", ""))),
            "selected_by": selected_by,
            "ranked_by": str(summary.get("ranked_by", "generation_upper_bound_only")),
            "has_reference_rmsd": has_ref,
            "compatibility_warning": "topk_ranked.sdf/top1_ligand.sdf are compatibility aliases for generated upper-bound outputs; they are not model-score ranked poses.",
        }
        (out_dir / "SELECTION_MODE.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        txt = (
            "USFM-Dock trace-audit selection mode\n"
            f"scope: {payload['scope']}\n"
            f"evaluation_mode: {payload['evaluation_mode']}\n"
            f"upperbound_profile: {payload['upperbound_profile']}\n"
            f"selected_by: {payload['selected_by']}\n"
            f"ranked_by: {payload['ranked_by']}\n"
            f"has_reference_rmsd: {int(payload['has_reference_rmsd'])}\n"
            "note: compatibility files named topk_ranked/top1 are generated upper-bound outputs, not model-score ranking.\n"
        )
        (out_dir / "SELECTION_MODE.txt").write_text(txt, encoding="utf-8")
    except Exception as e:
        print(f"[WARN] failed to write selection mode marker under {out_dir}: {e}", flush=True)


def _export_complex_outputs(output_root: Path, item: Any, ligand_mol: Chem.Mol, protein_pdb: str, ranked: List[Dict[str, Any]], summary: Dict[str, Any], args: argparse.Namespace, all_generated: Optional[List[Dict[str, Any]]] = None) -> None:
    out_dir = output_root / item.complex_id
    _ensure_dir(out_dir)
    # These are not model-ranked poses. They are best generated candidates
    # according to reference RMSD when reference is available.
    _write_sdf(out_dir / "upperbound_topk.sdf", ligand_mol, ranked)
    _write_sdf(out_dir / "topk_ranked.sdf", ligand_mol, ranked)  # compatibility alias
    for i, row in enumerate(ranked, start=1):
        _write_sdf(out_dir / f"upperbound_{i:03d}.sdf", ligand_mol, [row])
        _write_sdf(out_dir / f"rank_{i:03d}.sdf", ligand_mol, [row])  # compatibility alias
        if bool(args.write_ranked_proteins):
            _write_protein_pdb_from_static(out_dir / f"upperbound_{i:03d}_protein.pdb", item, row.get("flex_atom_pos", None), row.get("protein_atom_pos", None))
            _write_protein_pdb_from_static(out_dir / f"rank_{i:03d}_protein.pdb", item, row.get("flex_atom_pos", None), row.get("protein_atom_pos", None))
    if ranked:
        _write_sdf(out_dir / "best_generated_ligand.sdf", ligand_mol, [ranked[0]])
        _write_sdf(out_dir / "top1_ligand.sdf", ligand_mol, [ranked[0]])  # compatibility alias
        _write_protein_pdb_from_static(out_dir / "best_generated_protein.pdb", item, ranked[0].get("flex_atom_pos", None), ranked[0].get("protein_atom_pos", None))
        _write_protein_pdb_from_static(out_dir / "top1_protein.pdb", item, ranked[0].get("flex_atom_pos", None), ranked[0].get("protein_atom_pos", None))
    else:
        _write_protein_pdb_from_static(out_dir / "best_generated_protein.pdb", item, None)
        _write_protein_pdb_from_static(out_dir / "top1_protein.pdb", item, None)
    _write_csv(out_dir / "generated_candidates_upperbound.csv", ranked)
    _write_csv(out_dir / "per_pose_ranked.csv", ranked)  # compatibility alias
    if bool(getattr(args, "write_all_generated_csv", True)) and all_generated is not None:
        _write_csv(out_dir / "all_generated_candidates.csv", all_generated)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_selection_mode_marker(out_dir, summary, args, scope="complex")
    try:
        if protein_pdb and Path(protein_pdb).exists():
            shutil.copyfile(protein_pdb, out_dir / "input_protein.pdb")
    except Exception:
        pass
    _write_train_ready_artifacts_for_complex(output_root, item, ligand_mol, ranked, all_generated, summary, args)


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------


# -----------------------------------------------------------------------------
# Multi-GPU process launcher and aggregation
# -----------------------------------------------------------------------------

def _parse_gpu_ids(gpu_ids: str) -> List[int]:
    txt = str(gpu_ids or "").strip()
    if not txt:
        return []
    out: List[int] = []
    for part in txt.replace(";", ",").replace(" ", ",").split(","):
        part = part.strip()
        if not part:
            continue
        out.append(int(part))
    seen = set()
    uniq: List[int] = []
    for x in out:
        if x not in seen:
            uniq.append(x)
            seen.add(x)
    return uniq


def _strip_cli_options(argv: List[str], option_names: Sequence[str]) -> List[str]:
    """Remove argparse options from sys.argv-style list, handling --x y and --x=y."""
    names = set(option_names)
    out: List[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        matched = None
        for name in names:
            if a == name or a.startswith(name + "="):
                matched = name
                break
        if matched is None:
            out.append(a)
            i += 1
            continue
        if a == matched and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
            i += 2
        else:
            i += 1
    return out


def _read_csv_dicts(path: Path) -> List[Dict[str, Any]]:
    if not path.exists() or path.stat().st_size == 0:
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _build_global_summary_from_complex_rows(all_summary_rows: List[Dict[str, Any]], extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    global_summary = {
        "n_complexes": len(all_summary_rows),
        "mean_n_final_unique": _safe_mean([x.get("n_final_unique", float("nan")) for x in all_summary_rows]),
        "evaluation_mode": "generation_upper_bound_only",
        "mean_best_generated_true_rmsd": _safe_mean([x.get("best_generated_true_rmsd", x.get("best_true_rmsd_all", float("nan"))) for x in all_summary_rows]),
        "upperbound_success_2A_rate": _safe_mean([x.get("upperbound_success_2A", x.get("oracle_success_2A_all", float("nan"))) for x in all_summary_rows]),
        "upperbound_success_5A_rate": _safe_mean([x.get("upperbound_success_5A", x.get("oracle_success_5A_all", float("nan"))) for x in all_summary_rows]),
        # Backward-compatible names; they now refer to upper-bound selected poses, not model ranking.
        "mean_top1_true_rmsd": _safe_mean([x.get("top1_true_rmsd", float("nan")) for x in all_summary_rows]),
        "mean_best_true_rmsd_all": _safe_mean([x.get("best_true_rmsd_all", float("nan")) for x in all_summary_rows]),
        "mean_best_search_true_rmsd": _safe_mean([x.get("best_search_true_rmsd", float("nan")) for x in all_summary_rows]),
        "mean_best_refine_true_rmsd": _safe_mean([x.get("best_refine_true_rmsd", float("nan")) for x in all_summary_rows]),
        "mean_n_search_generated": _safe_mean([x.get("n_search_generated", float("nan")) for x in all_summary_rows]),
        "mean_n_refine_generated": _safe_mean([x.get("n_refine_generated", float("nan")) for x in all_summary_rows]),
        "refine_noise_time_scale_enabled_rate": _safe_mean([1.0 if str(x.get("refine_noise_time_scale", "")).lower() in ("1", "true", "yes", "y", "on") else 0.0 for x in all_summary_rows]),
        "mean_refine_noise_time_factor": _safe_mean([x.get("refine_noise_time_factor", float("nan")) for x in all_summary_rows]),
        "mean_effective_refine_trans_std": _safe_mean([x.get("effective_refine_trans_std", float("nan")) for x in all_summary_rows]),
        "mean_effective_refine_rot_sigma": _safe_mean([x.get("effective_refine_rot_sigma", float("nan")) for x in all_summary_rows]),
        "mean_effective_refine_torsion_local_max_deg": _safe_mean([x.get("effective_refine_torsion_local_max_deg", float("nan")) for x in all_summary_rows]),
        "top1_success_2A_rate": _success_rate([x.get("top1_true_rmsd", float("nan")) for x in all_summary_rows], 2.0),
        "top1_success_5A_rate": _success_rate([x.get("top1_true_rmsd", float("nan")) for x in all_summary_rows], 5.0),
        "oracle_success_2A_rate": _safe_mean([x.get("oracle_success_2A_all", float("nan")) for x in all_summary_rows]),
        "oracle_success_5A_rate": _safe_mean([x.get("oracle_success_5A_all", float("nan")) for x in all_summary_rows]),
        "mean_best_clash": _safe_mean([x.get("best_clash", float("nan")) for x in all_summary_rows]),
        "mean_bond_len_mae": _safe_mean([x.get("mean_bond_len_mae", float("nan")) for x in all_summary_rows]),
        "mean_top1_pocket_center_dist": _safe_mean([x.get("top1_pocket_center_dist", float("nan")) for x in all_summary_rows]),
        "mean_top1_pocket_res_recall": _safe_mean([x.get("top1_pocket_res_recall", float("nan")) for x in all_summary_rows]),
        "mean_top1_pocket_res_iou": _safe_mean([x.get("top1_pocket_res_iou", float("nan")) for x in all_summary_rows]),
        "mean_top1_internal_conf_rmsd": _safe_mean([x.get("top1_internal_conf_rmsd", float("nan")) for x in all_summary_rows]),
        "mean_top1_rotation_angle_deg": _safe_mean([x.get("top1_rotation_angle_deg", float("nan")) for x in all_summary_rows]),
        "mean_top1_torsion_mae_deg": _safe_mean([x.get("top1_torsion_mae_deg", float("nan")) for x in all_summary_rows]),
        "mean_top1_pocket_flex_atom_rmsd_to_input": _safe_mean([x.get("top1_pocket_flex_atom_rmsd_to_input", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_chi_mae_deg_to_input": _safe_mean([x.get("top1_protein_chi_mae_deg_to_input", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_atom_rmsd_to_input": _safe_mean([x.get("top1_protein_atom_rmsd_to_input", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_atom_mean_disp": _safe_mean([x.get("top1_protein_atom_mean_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_atom_p95_disp": _safe_mean([x.get("top1_protein_atom_p95_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_atom_max_disp": _safe_mean([x.get("top1_protein_atom_max_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_atom_moved_frac_gt_0p1A": _safe_mean([x.get("top1_protein_atom_moved_frac_gt_0p1A", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_res_frame_rmsd_to_input": _safe_mean([x.get("top1_protein_res_frame_rmsd_to_input", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_res_frame_mean_disp": _safe_mean([x.get("top1_protein_res_frame_mean_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_res_frame_p95_disp": _safe_mean([x.get("top1_protein_res_frame_p95_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_res_frame_max_disp": _safe_mean([x.get("top1_protein_res_frame_max_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_res_frame_moved_frac_gt_0p1A": _safe_mean([x.get("top1_protein_res_frame_moved_frac_gt_0p1A", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_site_rmsd_to_input": _safe_mean([x.get("top1_protein_site_rmsd_to_input", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_site_mean_disp": _safe_mean([x.get("top1_protein_site_mean_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_site_p95_disp": _safe_mean([x.get("top1_protein_site_p95_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_site_max_disp": _safe_mean([x.get("top1_protein_site_max_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_site_moved_frac_gt_0p1A": _safe_mean([x.get("top1_protein_site_moved_frac_gt_0p1A", float("nan")) for x in all_summary_rows]),
        "pocket_success_center_le_5A_rate": _success_rate([x.get("top1_pocket_center_dist", float("nan")) for x in all_summary_rows], 5.0),
        "torsion_success_mae_le_30deg_rate": _success_rate([x.get("top1_torsion_mae_deg", float("nan")) for x in all_summary_rows], 30.0),
        "internal_conf_success_le_1p5A_rate": _success_rate([x.get("top1_internal_conf_rmsd", float("nan")) for x in all_summary_rows], 1.5),
        "protein_flex_stable_pocket_rmsd_le_1A_rate": _success_rate([x.get("top1_pocket_flex_atom_rmsd_to_input", float("nan")) for x in all_summary_rows], 1.0),
        "protein_frame_top1_res_mean_disp_le_2A_rate": _success_rate([x.get("top1_protein_res_frame_mean_disp", float("nan")) for x in all_summary_rows], 2.0),
        "protein_frame_top1_atom_mean_disp_le_2A_rate": _success_rate([x.get("top1_protein_atom_mean_disp", float("nan")) for x in all_summary_rows], 2.0),
    }
    failure_hist: Dict[str, int] = {}
    for x in all_summary_rows:
        k = str(x.get("top1_diagnostic_failure_type", "unknown"))
        failure_hist[k] = int(failure_hist.get(k, 0)) + 1
    for k, v in sorted(failure_hist.items()):
        global_summary[f"top1_failure_hist_{k}"] = int(v)
    if extra:
        global_summary.update(extra)
    return global_summary


def _aggregate_worker_outputs(output_root: Path, worker_roots: List[Path], gpu_ids: List[int], cpu_workers_per_gpu: int, args: Optional[argparse.Namespace] = None) -> Dict[str, Any]:
    all_pose_rows: List[Dict[str, Any]] = []
    all_raw_pose_rows: List[Dict[str, Any]] = []
    all_summary_rows: List[Dict[str, Any]] = []
    all_failed_rows: List[Dict[str, Any]] = []
    _ensure_dir(output_root)
    for wr in worker_roots:
        if not wr.exists():
            continue
        all_pose_rows.extend(_read_csv_dicts(wr / "per_pose_ranked.csv"))
        all_raw_pose_rows.extend(_read_csv_dicts(wr / "all_generated_candidates.csv"))
        all_summary_rows.extend(_read_csv_dicts(wr / "per_complex_summary.csv"))
        failed_here = _read_csv_dicts(wr / "failed_complexes.csv")
        for fr in failed_here:
            fr.setdefault("worker_root", str(wr))
        all_failed_rows.extend(failed_here)
        for child in sorted(wr.iterdir()):
            if not child.is_dir():
                continue
            if child.name.startswith(".") or child.name.startswith("_mfd"):
                continue
            dst = output_root / child.name
            if dst.exists():
                shutil.rmtree(dst, ignore_errors=True)
            shutil.copytree(child, dst)

    def _row_key(r: Dict[str, Any]):
        try:
            return (int(float(r.get("row_index", 10**12))), str(r.get("complex_id", "")))
        except Exception:
            return (10**12, str(r.get("complex_id", "")))

    all_summary_rows.sort(key=_row_key)
    all_pose_rows.sort(key=lambda r: (str(r.get("complex_id", "")), int(float(r.get("rank", 10**9))) if str(r.get("rank", "")).replace('.', '', 1).isdigit() else 10**9))
    _write_csv(output_root / "generated_candidates_upperbound.csv", all_pose_rows)
    _write_csv(output_root / "per_pose_ranked.csv", all_pose_rows)  # compatibility alias
    # Aggregate diagnostic JSONL files from worker roots, when present.
    for _diag_name in (str(getattr(args, "step_trace_jsonl", "step_trace.jsonl")) if args is not None else "step_trace.jsonl",
                       str(getattr(args, "field_activity_jsonl", "field_activity.jsonl")) if args is not None else "field_activity.jsonl"):
        try:
            _dst = output_root / _diag_name
            with _dst.open("w", encoding="utf-8") as _out:
                for _wr in worker_roots:
                    _src = Path(_wr) / _diag_name
                    if _src.exists():
                        _out.write(_src.read_text(encoding="utf-8"))
        except Exception as _e:
            print(f"[AGG-WARN] failed to aggregate {_diag_name}: {_e}", flush=True)
    if all_raw_pose_rows:
        _write_csv(output_root / "all_generated_candidates.csv", all_raw_pose_rows)
    _write_csv(output_root / "per_complex_summary.csv", all_summary_rows)
    _write_csv(output_root / "failed_complexes.csv", all_failed_rows)
    if not all_summary_rows and all_failed_rows:
        first = all_failed_rows[0]
        raise RuntimeError(
            "All multi-GPU worker complexes failed; see failed_complexes.csv and worker logs. "
            f"first_error={first.get('complex_id', '')} {first.get('stage', '')} "
            f"{first.get('error_type', '')}: {first.get('error', '')}"
        )
    global_summary = _build_global_summary_from_complex_rows(
        all_summary_rows,
        extra={
            "multi_gpu": True,
            "gpu_ids": ",".join(str(x) for x in gpu_ids),
            "n_gpu_workers": int(len(gpu_ids)),
            "cpu_workers_per_gpu": int(cpu_workers_per_gpu),
            "n_failed_complexes": int(len(all_failed_rows)),
        },
    )
    if args is not None:
        _finalize_train_ready_root(output_root, args, global_summary)
        try:
            train_manifest = json.loads((output_root / "train_ready_manifest.json").read_text(encoding="utf-8"))
            global_summary["train_ready_generated_repair_rows"] = int(train_manifest.get("n_generated_pose_repair_rows", 0))
            global_summary["train_ready_generated_repair_complexes"] = int(train_manifest.get("n_generated_pose_repair_complexes", 0))
            global_summary["train_ready_generated_repair_index"] = str(train_manifest.get("generated_pose_repair_index", ""))
        except Exception:
            pass
        _write_selection_mode_marker(output_root, global_summary, args, scope="run")
    (output_root / "global_summary.json").write_text(json.dumps(global_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return global_summary



def _terminate_worker_processes(procs: Sequence[Tuple[int, int, Path, subprocess.Popen]], *, reason: str = "interrupt") -> None:
    """Terminate all multi-GPU worker subprocesses and their process groups."""
    print(f"[MULTI-GPU] terminating {len(procs)} worker(s), reason={reason}", flush=True)
    for rank, gpu, wr, p in procs:
        try:
            if p.poll() is None:
                print(f"[MULTI-GPU] SIGTERM worker rank={rank} gpu={gpu} pid={p.pid}", flush=True)
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGTERM)
                except Exception:
                    p.terminate()
        except Exception as e:
            print(f"[MULTI-GPU][WARN] failed to SIGTERM worker rank={rank} gpu={gpu}: {e}", flush=True)
    deadline = time.time() + 8.0
    for rank, gpu, wr, p in procs:
        while p.poll() is None and time.time() < deadline:
            time.sleep(0.1)
    for rank, gpu, wr, p in procs:
        try:
            if p.poll() is None:
                print(f"[MULTI-GPU] SIGKILL worker rank={rank} gpu={gpu} pid={p.pid}", flush=True)
                try:
                    os.killpg(os.getpgid(p.pid), signal.SIGKILL)
                except Exception:
                    p.kill()
        except Exception as e:
            print(f"[MULTI-GPU][WARN] failed to SIGKILL worker rank={rank} gpu={gpu}: {e}", flush=True)

def _run_multi_gpu_master(args: argparse.Namespace) -> None:
    gpu_ids = _parse_gpu_ids(getattr(args, "gpu_ids", ""))
    if len(gpu_ids) <= 1:
        return
    output_root = Path(args.output_root).resolve()
    _ensure_dir(output_root)
    worker_base = output_root / "_mfd_gpu_workers"
    if worker_base.exists():
        shutil.rmtree(worker_base, ignore_errors=True)
    _ensure_dir(worker_base)
    n = len(gpu_ids)
    cpu_total = max(1, int(getattr(args, "cpu_workers", 1)))
    cpu_per_gpu = int(getattr(args, "cpu_workers_per_gpu", 0))
    if cpu_per_gpu <= 0:
        cpu_per_gpu = max(1, cpu_total // n)
    base_argv = _strip_cli_options(
        sys.argv[1:],
        [
            "--gpu-ids", "--gpu-id", "--output-root", "--worker-num-shards", "--worker-shard-index",
            "--worker-rank", "--cpu-workers", "--cpu-workers-per-gpu", "--esm-device",
        ],
    )
    procs: List[Tuple[int, int, Path, subprocess.Popen]] = []
    log_files: List[Any] = []
    print(f"[MULTI-GPU] launching {n} workers on physical GPUs {gpu_ids}; cpu_workers_per_gpu={cpu_per_gpu}", flush=True)
    try:
        for rank, gpu in enumerate(gpu_ids):
            wr = worker_base / f"worker_{rank}_gpu{gpu}"
            _ensure_dir(wr)
            log_path = worker_base / f"worker_{rank}_gpu{gpu}.log"
            cmd = [
                sys.executable,
                str(Path(__file__).resolve()),
                *base_argv,
                "--output-root", str(wr),
                "--gpu-id", "0",
                "--worker-num-shards", str(n),
                "--worker-shard-index", str(rank),
                "--worker-rank", str(rank),
                "--cpu-workers", str(cpu_per_gpu),
            ]
            if str(getattr(args, "esm_device", "")).strip() in ("", "cuda"):
                cmd.extend(["--esm-device", "cuda:0"])
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env.setdefault("OMP_NUM_THREADS", str(max(1, cpu_per_gpu)))
            env.setdefault("MKL_NUM_THREADS", str(max(1, cpu_per_gpu)))
            env.setdefault("OPENBLAS_NUM_THREADS", str(max(1, cpu_per_gpu)))
            env.setdefault("NUMEXPR_NUM_THREADS", str(max(1, cpu_per_gpu)))
            log_f = open(log_path, "w", encoding="utf-8")
            log_files.append(log_f)
            p = subprocess.Popen(
                cmd,
                stdout=log_f,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            procs.append((rank, gpu, wr, p))
            print(f"[MULTI-GPU] worker rank={rank} physical_gpu={gpu} log={log_path}", flush=True)

        failed = []
        alive = {p.pid for _, _, _, p in procs}
        master_start = time.time()
        last_master_progress = 0.0
        # Polling loop instead of blocking wait() so Ctrl-C can cleanly stop all workers.
        while alive:
            for rank, gpu, wr, p in procs:
                if p.pid not in alive:
                    continue
                rc = p.poll()
                if rc is not None:
                    alive.remove(p.pid)
                    if rc != 0:
                        failed.append((rank, gpu, rc, worker_base / f"worker_{rank}_gpu{gpu}.log"))
            now = time.time()
            if bool(getattr(args, "show_progress", True)) and (now - last_master_progress) >= float(getattr(args, "master_progress_every_sec", 30.0)):
                totals = {"done": 0, "total": 0, "ok": 0, "failed": 0}
                parts = []
                for rank, gpu, wr, p in procs:
                    progress_path = wr / str(getattr(args, "progress_json_name", "progress.json"))
                    if progress_path.exists():
                        try:
                            pr = json.loads(progress_path.read_text(encoding="utf-8"))
                            for k in totals:
                                totals[k] += int(pr.get(k, 0) or 0)
                            parts.append(f"r{rank}/g{gpu}:{int(pr.get('done',0))}/{int(pr.get('total',0))}")
                        except Exception:
                            parts.append(f"r{rank}/g{gpu}:?")
                    else:
                        parts.append(f"r{rank}/g{gpu}:starting")
                eta, elapsed = _eta_from_progress(master_start, int(totals['done']), int(totals['total']))
                print(f"[MULTI-GPU][PROGRESS] done={totals['done']}/{totals['total']} ok={totals['ok']} failed={totals['failed']} elapsed={_format_duration(elapsed)} eta={eta} workers={' '.join(parts)}", flush=True)
                last_master_progress = now
            if alive:
                time.sleep(0.5)
        if failed:
            msg = "; ".join([f"rank={r} gpu={g} rc={rc} log={lp}" for r, g, rc, lp in failed])
            raise RuntimeError(f"Multi-GPU worker failure: {msg}")
        global_summary = _aggregate_worker_outputs(output_root, [x[2] for x in procs], gpu_ids, cpu_per_gpu, args)
        print(json.dumps(global_summary, indent=2, ensure_ascii=False), flush=True)
    except KeyboardInterrupt:
        _terminate_worker_processes(procs, reason="ctrl-c")
        raise
    except BaseException:
        # Also clean workers on master-side errors so orphan inference processes do not keep GPUs busy.
        _terminate_worker_processes(procs, reason="master-exception")
        raise
    finally:
        for f in log_files:
            try:
                f.close()
            except Exception:
                pass

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="USFM-Dock deploy-style inference: CSV protein+ligand inputs, no PT/cache, no GT leakage.", formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--repo-root", type=str, required=True)
    ap.add_argument("--csv", type=str, required=True)
    ap.add_argument("--ligand-col", type=str, default="ligand")
    ap.add_argument("--protein-col", type=str, default="protein")
    ap.add_argument("--id-col", type=str, default="complex_id", help="CSV column used as the train/cache-facing complex_id. Defaults to complex_id. If absent, a row_ artifact id is used only for eval; train-ready mode refuses row_ ids unless --allow-row-id-as-complex-id is set.")
    ap.add_argument("--normalize-complex-id", type=str, default="strip", choices=["strip", "lower", "upper", "none"], help="Normalize CSV complex_id before output/index writing. Use lower for lower-case cache directories such as CASF if needed.")
    ap.add_argument("--allow-row-id-as-complex-id", action="store_true", default=False, help="Allow transient row_XXXX ids to be written as complex_id. Not recommended for train-ready outputs because training cache ids will not match.")
    ap.add_argument("--ref-ligand-col", "--ref-col", dest="ref_ligand_col", type=str, default="ref_ligand", help="Optional CSV column for crystal/reference ligand SDF used only for RMSD evaluation.")
    ap.add_argument("--posebusters-auto-ref", dest="posebusters_auto_ref", action="store_true", default=True, help="If ligand is *_ligand_start_conf.sdf, auto-use sibling *_ligand.sdf as reference when it exists.")
    ap.add_argument("--no-posebusters-auto-ref", dest="posebusters_auto_ref", action="store_false")
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--output-root", "--outdir", dest="output_root", type=str, default="", help="Output directory for predicted SDF/PDB/CSV summaries.")
    ap.add_argument("--max-complexes", type=int, default=0)
    ap.add_argument("--skip-failed-complexes", dest="skip_failed_complexes", action="store_true", default=True, help="Continue when a single complex fails and record it in failed_complexes.csv.")
    ap.add_argument("--no-skip-failed-complexes", dest="skip_failed_complexes", action="store_false", help="Abort the whole run on the first failed complex.")

    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--gpu-id", type=int, default=None, help="Single-process GPU id. In multi-GPU mode each worker sees one CUDA device and uses gpu-id=0 internally.")
    ap.add_argument("--gpu-ids", type=str, default="", help="Comma-separated physical GPU ids for process-parallel inference, e.g. '1,2,3'. Each GPU runs an independent worker over a CSV shard.")
    ap.add_argument("--multi-gpu-launch", dest="multi_gpu_launch", action="store_true", default=True, help="When --gpu-ids contains more than one id, launch one isolated worker process per GPU and aggregate outputs.")
    ap.add_argument("--no-multi-gpu-launch", dest="multi_gpu_launch", action="store_false")
    ap.add_argument("--worker-num-shards", type=int, default=1, help=argparse.SUPPRESS)
    ap.add_argument("--worker-shard-index", type=int, default=0, help=argparse.SUPPRESS)
    ap.add_argument("--worker-rank", type=int, default=-1, help=argparse.SUPPRESS)
    ap.add_argument("--cpu-workers-per-gpu", type=int, default=0, help="In multi-GPU master mode, CPU diagnostic workers assigned to each GPU worker. 0 means split --cpu-workers across GPUs.")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--amp-dtype", type=str, default="bf16")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--poses-per-batch", type=int, default=4)
    ap.add_argument("--topk", "--top-k", dest="topk", type=int, default=20)
    ap.add_argument("--final-dedup-rmsd", type=float, default=1.0)
    ap.add_argument("--integrator", type=str, default="euler", choices=["euler", "heun"])
    ap.add_argument("--upperbound-profile", type=str, default="generation", choices=["fast", "generation", "exhaustive", "pure", "manual", "formal_v05", "coflow_v05_formal", "train_aligned_v05"],
                    help="Preset for probing generation upper bound. formal_v05/train_aligned_v05 aligns inference noise/flex caps with the current CoFlowDock v05 formal training distribution.")
    ap.add_argument("--retain-search-rows-in-upperbound", dest="retain_search_rows_in_upperbound", action="store_true", default=True,
                    help="In pocket-first mode, include both search and refine candidates in oracle upper-bound selection. This is the correct generation-capability probe.")
    ap.add_argument("--drop-search-rows-if-refined", dest="retain_search_rows_in_upperbound", action="store_false",
                    help="Compatibility with old behavior: once refine candidates exist, oracle selection ignores search candidates.")
    ap.add_argument("--score-intermediate-search-rows", dest="score_intermediate_search_rows", action="store_true", default=False,
                    help="If pocket-first search ends at t<1 before direct refine, also let those intermediate search states compete in final upper-bound ranking. They are always written to all_generated_candidates.csv.")
    ap.add_argument("--no-score-intermediate-search-rows", dest="score_intermediate_search_rows", action="store_false")
    ap.add_argument("--write-all-generated-csv", dest="write_all_generated_csv", action="store_true", default=True,
                    help="Write every generated candidate as CSV diagnostics in addition to the upper-bound top-k SDF/CSV.")
    ap.add_argument("--no-write-all-generated-csv", dest="write_all_generated_csv", action="store_false")

    # Output/artifact profiles.  These switches only control saving side-products;
    # they do not change search/refine sampling, denoising, or oracle upper-bound selection.
    ap.add_argument("--artifact-profile", type=str, default="eval", choices=["eval", "train", "full"],
                    help="eval: original human-readable outputs only; train: also write train-ready torch banks and generated repair index; full: train plus all-candidate SDFs for visual inspection.")
    ap.add_argument("--write-train-ready-bundle", action="store_true", default=False,
                    help="Write all training-oriented artifacts: all_candidate_bank.pt, replay_bank.pt, generated_pose_repair_index.csv, and TRAINING_READY.md.")
    ap.add_argument("--training-artifact-dir-name", type=str, default="_training_artifacts")
    ap.add_argument("--write-all-candidate-bank", action="store_true", default=False,
                    help="Save all generated candidate coordinates and metadata as torch bank per complex.")
    ap.add_argument("--write-replay-bank", action="store_true", default=False,
                    help="Save search_final/refine_start/refine_final coordinates and parent map per complex.")
    ap.add_argument("--write-all-candidate-sdf", action="store_true", default=False,
                    help="Also write every all-candidate pose as SDF. Off by default because torch banks are faster and smaller.")
    ap.add_argument("--all-candidate-sdf-max", type=int, default=0, help="Maximum all-candidate SDFs per complex; 0 means no cap when enabled.")
    ap.add_argument("--write-generated-repair-index", action="store_true", default=False,
                    help="Automatically write generated_pose_repair_index.csv so training can start without a separate index-building step.")
    ap.add_argument("--generated-repair-index-source", type=str, default="all", choices=["all", "topk"],
                    help="Use all generated candidates or only upper-bound top-k candidates to build generated repair index.")
    ap.add_argument("--generated-repair-max-sdf-per-complex", type=int, default=0, help="Cap generated repair SDF/index rows per complex; 0 means no cap.")
    ap.add_argument("--generated-repair-min-pocket-center", type=float, default=0.8)
    ap.add_argument("--generated-repair-max-pocket-center", type=float, default=6.0)
    ap.add_argument("--generated-repair-min-true-rmsd", type=float, default=2.0)
    ap.add_argument("--generated-repair-max-internal-conf-rmsd", type=float, default=3.5)
    ap.add_argument("--generated-repair-max-bond-len-mae", type=float, default=0.08)
    ap.add_argument("--generated-repair-max-severe-clash-pairs", type=float, default=20.0)
    ap.add_argument("--generated-repair-min-torsion-mae", type=float, default=45.0)
    ap.add_argument("--generated-repair-min-rotation-angle", type=float, default=45.0)
    ap.add_argument("--generated-repair-require-rot-or-torsion-bad", dest="generated_repair_require_rot_or_torsion_bad", action="store_true", default=True)
    ap.add_argument("--no-generated-repair-require-rot-or-torsion-bad", dest="generated_repair_require_rot_or_torsion_bad", action="store_false")
    ap.add_argument("--strict-train-ready-validation", dest="strict_train_ready_validation", action="store_true", default=True,
                    help="After train-ready index aggregation, fail if lightweight validation finds row_ complex ids, missing files, or requested cache mismatches. Default on for direct-train safety.")
    ap.add_argument("--no-strict-train-ready-validation", dest="strict_train_ready_validation", action="store_false",
                    help="Disable strict train-ready validation. Use only for debugging legacy outputs.")
    ap.add_argument("--train-ready-cache-root", type=str, default="", help="Optional comma-separated training cache root(s) used to verify generated index complex_id matches cache directories.")
    ap.add_argument("--require-train-ready-cache-match", action="store_true", default=False, help="When --train-ready-cache-root is provided, fail if any generated index complex_id is absent from the cache root(s).")
    ap.add_argument("--train-ready-validation-sample-per-complex", type=int, default=2,
                    help="Rows per complex checked by the lightweight train-ready validation; 0 checks all rows.")

    # Compatibility only: model-ranking is disabled in this upper-bound script.
    # Do not pass ranking flags; generated candidates are selected by true RMSD when reference exists.
    ap.add_argument("--rank-by-true-rmsd", dest="rank_by_true_rmsd", action="store_true", default=True, help=argparse.SUPPRESS)
    ap.add_argument("--no-rank-by-true-rmsd", dest="rank_by_true_rmsd", action="store_false", help=argparse.SUPPRESS)
    ap.add_argument("--rmsd-max-matches", type=int, default=100000)

    # CPU / diagnostics
    ap.add_argument("--cpu-workers", type=int, default=1, help="CPU processes used for reference diagnostics/RMSD/torsion/contact/flex evaluation. GPU inference itself remains in the main process.")

    # Step-level trajectory and field-suppression audit. These diagnostics are
    # evaluation-only: reference metrics are logged after each update but never
    # used to control generation, early stopping, restart selection, or ranking.
    ap.add_argument("--save-step-trace", action="store_true", default=False, help="Write per-step trajectory diagnostics to step_trace.jsonl.")
    ap.add_argument("--step-trace-jsonl", type=str, default="step_trace.jsonl", help="JSONL filename under output_root for per-step trajectory diagnostics.")
    ap.add_argument("--step-trace-every", type=int, default=1, help="Record every N integration steps when --save-step-trace is enabled.")
    ap.add_argument("--step-trace-max-poses", type=int, default=64, help="Maximum poses per batch to trace; <=0 traces all poses in the batch.")
    ap.add_argument("--step-trace-with-reference", action="store_true", default=True, help="Use reference ligand only for post-hoc step-level RMSD/DCC/torsion improvement logging.")
    ap.add_argument("--no-step-trace-with-reference", dest="step_trace_with_reference", action="store_false", help="Disable reference-derived metrics in step trace.")
    ap.add_argument("--save-field-activity", action="store_true", default=False, help="Write per-step forward field/activity diagnostics to field_activity.jsonl. Implied by --save-step-trace.")
    ap.add_argument("--field-activity-jsonl", type=str, default="field_activity.jsonl", help="JSONL filename under output_root for field/activity diagnostics.")
    ap.add_argument("--fail-on-field-suppression", action="store_true", default=False, help="Fail fast when a requested critical field branch is missing from model kwargs, e.g. ESM/protein-atom/energy sidecars.")
    ap.add_argument("--fail-on-inactive-flex", action="store_true", default=False, help="Also fail when protein flex is requested but current-pose geometry activates zero valid chi. Off by default because far-away poses can make this a normal diagnostic state.")
    ap.add_argument("--torch-num-threads", type=int, default=0, help="Optional torch intra-op CPU thread limit. 0 keeps the library default.")
    ap.add_argument("--eval-contact-cutoff", type=float, default=5.0, help="Protein residue contact cutoff for pocket-recall/precision diagnostics.")
    ap.add_argument("--eval-pocket-center-bad-thresh", type=float, default=5.0)
    ap.add_argument("--eval-pocket-recall-bad-thresh", type=float, default=0.30)
    ap.add_argument("--eval-internal-conf-bad-thresh", type=float, default=1.5)
    ap.add_argument("--eval-rotation-bad-thresh-deg", type=float, default=45.0)
    ap.add_argument("--eval-torsion-bad-thresh-deg", type=float, default=45.0)
    ap.add_argument("--eval-flex-drift-bad-thresh", type=float, default=1.0)

    # input construction
    ap.add_argument("--sequence-structure-backend", type=str, default="esmfold")
    ap.add_argument("--clean-protein-like-training", dest="clean_protein_like_training", action="store_true", default=True, help="Clean receptor PDB with the same protein-only rule used before training PT construction.")
    ap.add_argument("--no-clean-protein-like-training", dest="clean_protein_like_training", action="store_false")
    ap.add_argument("--clean-protein-strict-atom-only", action="store_true", default=False, help="Drop all HETATM. Default keeps chain-like modified amino acids and allowed_hetres, converted to ATOM.")
    ap.add_argument("--allowed-hetres", type=str, default="MSE,SEC,PYL")
    ap.add_argument("--expect-no-h", dest="expect_no_h", action="store_true", default=True, help="Strip explicit ligand hydrogens before model field construction, matching training cleaner default.")
    ap.add_argument("--no-expect-no-h", dest="expect_no_h", action="store_false")
    ap.add_argument("--require-kekulize", dest="require_kekulize", action="store_true", default=True)
    ap.add_argument("--no-require-kekulize", dest="require_kekulize", action="store_false")
    ap.add_argument("--smiles-n-confs", type=int, default=16)
    ap.add_argument("--smiles-embed-max-attempts", type=int, default=100)
    ap.add_argument("--smiles-ff-iters", type=int, default=200)
    ap.add_argument("--smiles-ff", type=str, default="mmff", choices=["mmff", "uff"])
    ap.add_argument("--strict-blind-inference", dest="strict_blind_inference", action="store_true", default=True,
                    help="Deployment/benchmark mode: no crystal ligand coordinates, no PLIP labels, no crystal flex masks enter forward.")
    ap.add_argument("--allow-unsafe-file-conformer", dest="strict_blind_inference", action="store_false",
                    help="Unsafe ablation only: permits keeping ligand file 3D coordinates if ligand-file-conformer-policy=keep.")
    ap.add_argument("--ligand-file-conformer-policy", type=str, default="reembed", choices=["reembed", "topology_only", "smiles", "keep"],
                    help="For ligand file inputs, default reembed discards file 3D coordinates and generates a fresh RDKit conformer. keep is unsafe for crystal SDF benchmarks.")

    # sidecar construction switches: default on because the user's checkpoint used all fields.
    ap.add_argument("--use-esm-sidecar", dest="use_esm_sidecar", action="store_true", default=True)
    ap.add_argument("--no-esm-sidecar", dest="use_esm_sidecar", action="store_false")
    ap.add_argument("--esm-model-path", type=str, default="/home/dataset-local/data_local/wuzheyu/software/esm/esm2_t33_650M_UR50D.pt")
    ap.add_argument("--esm-device", type=str, default="")
    ap.add_argument("--esm-layer", type=int, default=-1)
    ap.add_argument("--esm-model-dtype", type=str, default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--esm-out-dtype", type=str, default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--esm-chunk-len", type=int, default=1022)
    ap.add_argument("--esm-overlap", type=int, default=128)

    ap.add_argument("--use-energy-sidecar", action="store_true", default=True)
    ap.add_argument("--use-protein-atom-static", action="store_true", default=True)
    ap.add_argument("--use-flex-sidecar", action="store_true", default=True)
    ap.add_argument("--use-rdkit-torsion-sidecar", action="store_true", default=True)
    ap.add_argument("--use-interaction-sidecar-schema", action="store_true", default=True)
    ap.add_argument("--keep-protein-h", action="store_true")
    ap.add_argument("--max-interaction-types", type=int, default=16)
    ap.add_argument("--dynamic-interaction-prior", action="store_true", default=False, help="Optional ablation: inject heuristic current-pose inter_pair_* priors. OFF by default because interaction sidecar is training supervision.")
    ap.add_argument("--no-dynamic-interaction-prior", action="store_false", dest="dynamic_interaction_prior")
    ap.add_argument("--inter-prior-topk-per-lig", type=int, default=6)
    ap.add_argument("--inter-prior-dist-cutoff", type=float, default=7.5)
    ap.add_argument("--inter-prior-max-pairs", type=int, default=4096)
    # speed controls for deployment-like inference: opt in explicitly.  The
    # default keeps the trained current-pose flex branch active in search.
    ap.add_argument("--fast-search-lite", dest="fast_search_lite", action="store_true", default=False, help="In pocket-first mode, make coarse search cheaper while keeping protein closed-loop updates unless --search-no-update-protein-flex is explicitly set.")
    ap.add_argument("--no-fast-search-lite", dest="fast_search_lite", action="store_false")
    ap.add_argument("--search-no-update-protein-flex", dest="search_no_update_protein_flex", action="store_true", default=False, help="Disable protein-flex updates during coarse search only; refine still uses protein flex.")
    ap.add_argument("--search-update-protein-flex", dest="search_no_update_protein_flex", action="store_false")
    ap.add_argument("--search-no-dynamic-interaction-prior", dest="search_no_dynamic_interaction_prior", action="store_true", default=True, help="Disable dynamic interaction prior during coarse search only; refine still uses it.")
    ap.add_argument("--search-dynamic-interaction-prior", dest="search_no_dynamic_interaction_prior", action="store_false")
    ap.add_argument("--search-flex-runtime-top-k", type=int, default=24)
    ap.add_argument("--search-flex-runtime-min-active", type=int, default=0)
    ap.add_argument("--search-inter-prior-topk-per-lig", type=int, default=2)
    ap.add_argument("--search-inter-prior-max-pairs", type=int, default=512)
    ap.add_argument("--inter-prior-update-every", type=int, default=2, help="Recompute dynamic interaction prior every K integration steps; intermediate steps reuse previous current-pose prior.")
    ap.add_argument("--flex-mask-update-every", type=int, default=1, help="Recompute current-pose flex masks every K integration steps; intermediate steps reuse previous masks.")
    ap.add_argument("--progress-every", type=int, default=0, help="Print integration progress every K steps inside each chunk; 0 disables integration-step progress prints.")
    ap.add_argument("--show-progress", dest="show_progress", action="store_true", default=True, help="Print per-complex progress with elapsed time and ETA.")
    ap.add_argument("--no-show-progress", dest="show_progress", action="store_false", help="Disable per-complex progress/ETA prints.")
    ap.add_argument("--progress-log-every-complexes", type=int, default=1, help="Print complex-level progress every N completed complexes.")
    ap.add_argument("--master-progress-every-sec", type=float, default=30.0, help="In multi-GPU master mode, print aggregated worker progress every N seconds.")
    ap.add_argument("--progress-json-name", type=str, default="progress.json", help="Progress json filename written under output roots for master aggregation.")

    # anchors
    ap.add_argument("--anchor-grid-spacing", type=float, default=2.0)
    ap.add_argument("--anchor-threshold", type=float, default=6.0)
    ap.add_argument("--anchor-dist-min", type=float, default=2.0)
    ap.add_argument("--anchor-dist-max", type=float, default=4.0)
    ap.add_argument("--anchor-bbox-margin", type=float, default=6.0)
    ap.add_argument("--anchor-max", type=int, default=512)
    ap.add_argument("--anchor-min", type=int, default=128)
    ap.add_argument("--anchor-pool-factor", type=int, default=8)
    ap.add_argument("--anchor-local-atom-radius", type=float, default=6.0)
    ap.add_argument("--inter-mode", type=str, default="implicit", choices=["implicit", "explicit"])

    # flex topology
    ap.add_argument("--flex-selection-mode", type=str, default="all_valid", choices=["all_valid", "seed_distance", "none"])
    ap.add_argument("--flex-top-k", type=int, default=0, help="0 means keep all selected valid chi residues; training top_k=24 can be set explicitly.")
    ap.add_argument("--flex-dist-core", type=float, default=3.5)
    ap.add_argument("--flex-dist-outer", type=float, default=5.0)
    ap.add_argument("--flex-exclude-pro", action="store_true", default=True)
    ap.add_argument("--no-flex-exclude-pro", dest="flex_exclude_pro", action="store_false")
    ap.add_argument("--flex-exclude-disulfide-cys", action="store_true", default=True)
    ap.add_argument("--no-flex-exclude-disulfide-cys", dest="flex_exclude_disulfide_cys", action="store_false")
    ap.add_argument("--update-protein-flex", action="store_true", default=True)
    ap.add_argument("--no-update-protein-flex", dest="update_protein_flex", action="store_false")
    ap.add_argument("--flex-runtime-mask-mode", type=str, default="current_pose", choices=["current_pose", "all_valid", "static", "none"],
                    help="How chi_enable/core/outer masks are chosen during inference. current_pose is deployment-matched: no crystal ligand mask is used.")
    ap.add_argument("--flex-runtime-core-dist", type=float, default=3.5)
    ap.add_argument("--flex-runtime-outer-dist", type=float, default=5.0)
    ap.add_argument("--flex-runtime-top-k", type=int, default=24, help="Max active chi per pose at each step; 0 means no cap.")
    ap.add_argument("--flex-runtime-min-active", type=int, default=0, help="Activate at least this many nearest chis per pose at early noisy steps.")
    ap.add_argument("--protein-frame-closed-loop", dest="protein_frame_closed_loop", action="store_true", default=True,
                    help="Apply predicted residue-frame translation/rotation updates to dynamic protein residue, atom, site and flex states, then feed the updated protein state into the next model step.")
    ap.add_argument("--no-protein-frame-closed-loop", dest="protein_frame_closed_loop", action="store_false",
                    help="Ablation only: do not apply predicted residue-frame updates during inference.")
    ap.add_argument("--protein-frame-update-scale", type=float, default=1.0,
                    help="Scale applied to predicted residue-frame translation velocity during protein closed-loop inference.")
    ap.add_argument("--protein-frame-update-clip", type=float, default=1.5,
                    help="Per-step residue-frame translation update clip in Angstrom; <=0 disables.")
    ap.add_argument("--protein-frame-rotation-scale", type=float, default=1.0,
                    help="Scale applied to predicted residue-frame rotation velocity during protein closed-loop inference.")
    ap.add_argument("--protein-frame-rotation-clip-deg", type=float, default=10.0,
                    help="Per-step residue-frame rotation update clip in degrees; <=0 disables.")
    ap.add_argument("--protein-frame-diag-every", type=int, default=1,
                    help="Print [DETAIL][PROTEIN_FRAME_DIAG] every N denoising steps; <=0 disables stdout frame diagnostics.")
    ap.add_argument("--protein-frame-warmup-steps", type=int, default=5,
                    help="Warmup steps for additional protein-frame schedule multiplier. Default is conservative; set 0 with final scales 1.0 to recover old timing.")
    ap.add_argument("--protein-frame-start-scale", type=float, default=0.0,
                    help="Translation schedule multiplier at the beginning of warmup.")
    ap.add_argument("--protein-frame-final-scale", type=float, default=1.0,
                    help="Translation schedule multiplier after warmup; multiplied by --protein-frame-update-scale.")
    ap.add_argument("--protein-frame-schedule-type", type=str, default="cosine", choices=["constant", "linear", "cosine"],
                    help="Additional protein-frame schedule. constant uses final scales for all steps.")
    ap.add_argument("--protein-frame-rotation-start-scale", type=float, default=0.0,
                    help="Rotation schedule multiplier at the beginning of warmup.")
    ap.add_argument("--protein-frame-rotation-final-scale", type=float, default=0.5,
                    help="Rotation schedule multiplier after warmup. Default is more conservative than translation; set to 1.0 to recover old rotation scale.")
    ap.add_argument("--protein-frame-gate-threshold", type=float, default=0.0,
                    help="Deprecated compatibility option. Protein frame amplitudes are state-conditioned directly and are no longer gate-thresholded.")
    ap.add_argument("--protein-frame-apply-scope", type=str, default="local_or_context", choices=["all", "context", "local_or_context", "high_gate"],
                    help="Residue scope for protein-frame apply. all recovers old broad behavior; local_or_context is safer and uses model aux indices.")
    ap.add_argument("--protein-frame-cum-disp-cap", type=float, default=2.0,
                    help="Cumulative C-alpha displacement cap in Angstrom for residue-frame closed loop. <=0 disables and recovers old uncapped behavior.")
    ap.add_argument("--protein-frame-disable-stable-core", dest="protein_frame_disable_stable_core", action="store_true", default=True,
                    help="Do not apply residue-frame updates to stable-core residues when a stable-core mask is available.")
    ap.add_argument("--no-protein-frame-disable-stable-core", dest="protein_frame_disable_stable_core", action="store_false",
                    help="Recover old behavior: allow residue-frame updates on stable-core residues.")
    ap.add_argument("--protein-frame-log-distance-bins", action="store_true", default=False,
                    help="Add optional context-residue distance-bin frame-update diagnostics when aux local_res_min_dist is available.")

    # rdkit torsion pool
    ap.add_argument("--rdkit-n-confs", type=int, default=16)
    ap.add_argument("--rdkit-keep-top-k", type=int, default=8)
    ap.add_argument("--rdkit-prune-rms-thresh", type=float, default=0.35)
    ap.add_argument("--rdkit-max-attempts", type=int, default=50)
    ap.add_argument("--rdkit-ff-mode", type=str, default="mmff", choices=["mmff", "uff"])
    ap.add_argument("--rdkit-max-ff-iters", type=int, default=200)
    ap.add_argument("--rdkit-energy-window", type=float, default=15.0)
    ap.add_argument("--rdkit-include-input", action="store_true", default=False)
    ap.add_argument("--rdkit-weight-temperature", type=float, default=2.0)
    ap.add_argument("--rdkit-start-coords-mode", type=str, default="auto", choices=["auto", "full_coords", "torsion_delta"],
                    help="How RDKit pool conformers become start conformers. auto/full_coords use full 3D RDKit conformer coordinates when available; torsion_delta preserves the older torsion-only replay from the seed conformer.")
    ap.add_argument("--start-conformer-mode", type=str, default="rdkit_pool", choices=["seed", "rdkit_pool", "mixed"],
                    help="Base conformer source for sampled starts. mixed uses input seed plus RDKit conformer-pool starts without using any reference ligand.")
    ap.add_argument("--rdkit-start-top-k", type=int, default=0, help="Optional cap on RDKit pool conformers used as base starts. 0 means use --rdkit-keep-top-k/all retained conformers, so most runs no longer need this extra knob.")
    ap.add_argument("--base-conformer-sampling-policy", type=str, default="auto", choices=["auto", "balanced", "deterministic", "weighted_random"], help="How actual placed starts choose base conformers. auto balances structure-file inputs 1:1 between input_seed and RDKit pool; for SMILES it cycles RDKit pool conformers before repeats.")
    ap.add_argument("--include-input-conformer-start", dest="include_input_conformer_start", action="store_true", default=False)
    ap.add_argument("--no-include-input-conformer-start", dest="include_input_conformer_start", action="store_false")

    # inference modes
    ap.add_argument("--infer-mode", type=str, default="pocket-first", choices=["one-stage", "pocket-first"])
    ap.add_argument("--n-starts", "--num-samples", dest="n_starts", type=int, default=80, help="Number of independent ligand initial states per complex.")
    ap.add_argument("--t-start", type=float, default=0.05)
    ap.add_argument("--n-steps", "--num-steps", dest="n_steps", type=int, default=60, help="Number of denoising/flow integration steps.")
    ap.add_argument("--time-power", type=float, default=1.0)
    ap.add_argument("--p-anchor", type=float, default=1.0)
    ap.add_argument("--anchor-jitter", type=float, default=2.0)
    ap.add_argument("--global-margin", type=float, default=5.0)
    ap.add_argument("--rot-sigma", type=float, default=0.35)
    ap.add_argument("--rot-deg-clip", type=float, default=90.0)
    ap.add_argument("--p-torsion-local", type=float, default=0.995)
    ap.add_argument("--torsion-local-max-deg", type=float, default=15.0)
    ap.add_argument("--torsion-deg-clip", type=float, default=75.0)
    ap.add_argument("--ligand-torsion-update-scale", type=float, default=1.0, help="Scale applied to predicted ligand torsion velocity during no-leak inference integration.")
    ap.add_argument("--ligand-torsion-update-clip-deg", type=float, default=45.0, help="Per-step ligand torsion update clip in degrees after dt and scale.")
    ap.add_argument("--init-ligand-rotation-noise-scale", type=float, default=1.0,
                    help="Multiplier for one-stage initial whole-ligand random rotation. 0 disables rotation noise; translation placement remains random.")
    ap.add_argument("--init-ligand-torsion-noise-scale", type=float, default=1.0,
                    help="Multiplier for one-stage initial ligand torsion randomization. 0 disables torsion noise; base conformer/RDKit-pool selection remains unchanged.")
    ap.add_argument("--no-init-ligand-rotation-noise", dest="init_ligand_rotation_noise_scale", action="store_const", const=0.0)
    ap.add_argument("--no-init-ligand-torsion-noise", dest="init_ligand_torsion_noise_scale", action="store_const", const=0.0)
    ap.add_argument("--recenter-after-torsion", action="store_true", default=True)

    # pocket-first compact controls
    ap.add_argument("--n-search-starts", type=int, default=128)
    ap.add_argument("--t-start-search", type=float, default=0.02)
    ap.add_argument("--t-end-search", type=float, default=1.0,
                    help="End time for pocket-first search integration. Use <1.0 with --refine-all-search-poses for true continuous search->refine control experiments.")
    ap.add_argument("--n-steps-search", type=int, default=50)
    ap.add_argument("--search-time-power", type=float, default=1.2)
    ap.add_argument("--search-anchor-frac", type=float, default=1.0)
    ap.add_argument("--search-anchor-jitter", type=float, default=2.0)
    ap.add_argument("--search-global-margin", type=float, default=5.0)
    ap.add_argument("--search-rot-sigma", type=float, default=0.35)
    ap.add_argument("--search-rot-deg-clip", type=float, default=90.0)
    ap.add_argument("--search-torsion-local-frac", type=float, default=0.995)
    ap.add_argument("--search-torsion-local-max-deg", type=float, default=15.0)
    ap.add_argument("--search-torsion-deg-clip", type=float, default=75.0)
    ap.add_argument("--search-ligand-rotation-noise-scale", type=float, default=1.0,
                    help="Multiplier for pocket-first search initial whole-ligand random rotation. 0 disables rotation noise.")
    ap.add_argument("--search-ligand-torsion-noise-scale", type=float, default=1.0,
                    help="Multiplier for pocket-first search initial ligand torsion randomization. 0 disables torsion noise.")
    ap.add_argument("--no-search-ligand-rotation-noise", dest="search_ligand_rotation_noise_scale", action="store_const", const=0.0)
    ap.add_argument("--no-search-ligand-torsion-noise", dest="search_ligand_torsion_noise_scale", action="store_const", const=0.0)
    ap.add_argument("--n-pocket-hypotheses", type=int, default=8)
    ap.add_argument("--pocket-cluster-dist", type=float, default=6.0)
    ap.add_argument("--refine-total-starts", type=int, default=256)
    ap.add_argument("--t-start-refine", type=float, default=0.65)
    ap.add_argument("--n-steps-refine", type=int, default=60)
    ap.add_argument("--refine-time-power", type=float, default=1.0)
    ap.add_argument("--refine-trans-std", type=float, default=2.0)
    ap.add_argument("--refine-rot-sigma", type=float, default=0.35)
    ap.add_argument("--refine-torsion-local-max-deg", type=float, default=25.0)
    ap.add_argument("--refine-noise-time-scale", dest="refine_noise_time_scale", action="store_true", default=False,
                    help="Scale clustered pocket-first refine restart trans/rot/torsion noise by (1 - t_start_refine), matching the FM corruption time convention. Direct refine ignores restart noise knobs.")
    ap.add_argument("--no-refine-noise-time-scale", dest="refine_noise_time_scale", action="store_false")
    ap.add_argument("--refine-ligand-rotation-noise-scale", type=float, default=1.0,
                    help="Multiplier for pocket-first refine restart rotation perturbation. 0 disables refine rotation noise.")
    ap.add_argument("--refine-ligand-torsion-noise-scale", type=float, default=1.0,
                    help="Multiplier for pocket-first refine restart torsion perturbation. 0 disables refine torsion noise.")
    ap.add_argument("--no-refine-ligand-rotation-noise", dest="refine_ligand_rotation_noise_scale", action="store_const", const=0.0)
    ap.add_argument("--no-refine-ligand-torsion-noise", dest="refine_ligand_torsion_noise_scale", action="store_const", const=0.0)
    ap.add_argument("--pocket-refine-source", type=str, default="coarse_pose", choices=["coarse_pose", "seed_center"],
                    help="In pocket-first mode, refine from coarse final poses instead of resetting to seed at pocket center. coarse_pose better matches state-conditioned flow inference.")
    ap.add_argument("--refine-all-search-poses", dest="refine_all_search_poses", action="store_true", default=False,
                    help="In pocket-first mode, bypass pocket resampling and refine each search-stage final pose exactly once, without adding restart noise.")
    ap.add_argument("--no-refine-all-search-poses", dest="refine_all_search_poses", action="store_false")
    ap.add_argument("--refine-coarse-topk-per-pocket", type=int, default=16)
    ap.add_argument("--refine-coarse-dist-mult", type=float, default=1.5)

    ap.add_argument("--write-ranked-proteins", action="store_true", help="Also write rank_XXX_protein.pdb for every top-k pose; top1_protein.pdb is always written.")
    return ap



def _cli_option_present(argv: Sequence[str], option_names: Sequence[str]) -> bool:
    names = tuple(option_names)
    for a in argv[1:]:
        for name in names:
            if a == name or a.startswith(name + "="):
                return True
    return False


def _profile_set_if_not_user(args: argparse.Namespace, attr: str, value: Any, option_names: Sequence[str], argv: Sequence[str], changes: Dict[str, Tuple[Any, Any]]) -> None:
    if _cli_option_present(argv, option_names):
        return
    old = getattr(args, attr, None)
    if old != value:
        setattr(args, attr, value)
        changes[attr] = (old, value)


def _apply_upperbound_profile(args: argparse.Namespace, argv: Optional[Sequence[str]] = None) -> None:
    """Apply generation-probe presets without overriding explicitly supplied CLI flags.

    The original script was closer to a fast deploy-style pocket-first run.  For
    model-capability probing we want the generated-sample set to be as inclusive
    as possible: search candidates compete with refine candidates, coarse search
    should not silently disable the trained flex branch, refine should start from
    a less local time, and RDKit/base-start diversity should be larger.
    """
    argv = list(sys.argv if argv is None else argv)
    prof = str(getattr(args, "upperbound_profile", "manual") or "manual").lower().strip()
    changes: Dict[str, Tuple[Any, Any]] = {}
    if prof == "manual":
        return
    if prof == "fast":
        # Legacy/deployment-like behavior, except retain_search_rows remains the safe default
        # unless the user explicitly asks for --drop-search-rows-if-refined.
        _profile_set_if_not_user(args, "retain_search_rows_in_upperbound", True,
                                 ["--retain-search-rows-in-upperbound", "--drop-search-rows-if-refined"], argv, changes)
        _profile_set_if_not_user(args, "fast_search_lite", True,
                                 ["--fast-search-lite", "--no-fast-search-lite"], argv, changes)
        _profile_set_if_not_user(args, "search_no_update_protein_flex", False,
                                 ["--search-no-update-protein-flex", "--search-update-protein-flex"], argv, changes)
        _profile_set_if_not_user(args, "search_flex_runtime_top_k", 4,
                                 ["--search-flex-runtime-top-k"], argv, changes)
    elif prof == "pure":
        # Controlled generation-capability probe:
        # search integrates only to t_end_search, then every search pose is
        # refined directly from the same time with no additional restart noise.
        # This removes the non-oracle pocket-clustering/refine-selection bottleneck.
        _profile_set_if_not_user(args, "infer_mode", "pocket-first", ["--infer-mode"], argv, changes)
        _profile_set_if_not_user(args, "retain_search_rows_in_upperbound", True,
                                 ["--retain-search-rows-in-upperbound", "--drop-search-rows-if-refined"], argv, changes)
        _profile_set_if_not_user(args, "write_all_generated_csv", True,
                                 ["--write-all-generated-csv", "--no-write-all-generated-csv"], argv, changes)
        _profile_set_if_not_user(args, "score_intermediate_search_rows", False,
                                 ["--score-intermediate-search-rows", "--no-score-intermediate-search-rows"], argv, changes)
        _profile_set_if_not_user(args, "fast_search_lite", False,
                                 ["--fast-search-lite", "--no-fast-search-lite"], argv, changes)
        _profile_set_if_not_user(args, "search_no_update_protein_flex", False,
                                 ["--search-no-update-protein-flex", "--search-update-protein-flex"], argv, changes)
        _profile_set_if_not_user(args, "search_flex_runtime_top_k", 24,
                                 ["--search-flex-runtime-top-k"], argv, changes)
        _profile_set_if_not_user(args, "start_conformer_mode", "mixed", ["--start-conformer-mode"], argv, changes)
        _profile_set_if_not_user(args, "include_input_conformer_start", True,
                                 ["--include-input-conformer-start", "--no-include-input-conformer-start"], argv, changes)
        _profile_set_if_not_user(args, "rdkit_start_coords_mode", "auto", ["--rdkit-start-coords-mode"], argv, changes)
        _profile_set_if_not_user(args, "rdkit_n_confs", 32, ["--rdkit-n-confs"], argv, changes)
        _profile_set_if_not_user(args, "rdkit_keep_top_k", 12, ["--rdkit-keep-top-k"], argv, changes)
        _profile_set_if_not_user(args, "rdkit_start_top_k", 0, ["--rdkit-start-top-k"], argv, changes)
        _profile_set_if_not_user(args, "n_search_starts", 64, ["--n-search-starts"], argv, changes)
        _profile_set_if_not_user(args, "n_steps_search", 20, ["--n-steps-search"], argv, changes)
        _profile_set_if_not_user(args, "t_start_search", 0.02, ["--t-start-search"], argv, changes)
        _profile_set_if_not_user(args, "t_end_search", 0.85, ["--t-end-search"], argv, changes)
        _profile_set_if_not_user(args, "search_time_power", 1.0, ["--search-time-power"], argv, changes)
        _profile_set_if_not_user(args, "search_anchor_frac", 1.0, ["--search-anchor-frac"], argv, changes)
        _profile_set_if_not_user(args, "search_global_margin", 5.0, ["--search-global-margin"], argv, changes)
        _profile_set_if_not_user(args, "refine_all_search_poses", True,
                                 ["--refine-all-search-poses", "--no-refine-all-search-poses"], argv, changes)
        _profile_set_if_not_user(args, "refine_total_starts", 0, ["--refine-total-starts"], argv, changes)
        _profile_set_if_not_user(args, "t_start_refine", 0.85, ["--t-start-refine"], argv, changes)
        _profile_set_if_not_user(args, "n_steps_refine", 10, ["--n-steps-refine"], argv, changes)
        _profile_set_if_not_user(args, "refine_time_power", 1.0, ["--refine-time-power"], argv, changes)
        _profile_set_if_not_user(args, "refine_trans_std", 0.0, ["--refine-trans-std"], argv, changes)
        _profile_set_if_not_user(args, "refine_rot_sigma", 0.0, ["--refine-rot-sigma"], argv, changes)
        _profile_set_if_not_user(args, "refine_torsion_local_max_deg", 0.0, ["--refine-torsion-local-max-deg"], argv, changes)
        _profile_set_if_not_user(args, "refine_ligand_rotation_noise_scale", 0.0,
                                 ["--refine-ligand-rotation-noise-scale", "--no-refine-ligand-rotation-noise"], argv, changes)
        _profile_set_if_not_user(args, "refine_ligand_torsion_noise_scale", 0.0,
                                 ["--refine-ligand-torsion-noise-scale", "--no-refine-ligand-torsion-noise"], argv, changes)
        _profile_set_if_not_user(args, "topk", 50, ["--topk", "--top-k"], argv, changes)
        _profile_set_if_not_user(args, "final_dedup_rmsd", 0.5, ["--final-dedup-rmsd"], argv, changes)
    elif prof in ("generation", "exhaustive"):
        exhaustive = prof == "exhaustive"
        # Upper-bound correctness.
        _profile_set_if_not_user(args, "retain_search_rows_in_upperbound", True,
                                 ["--retain-search-rows-in-upperbound", "--drop-search-rows-if-refined"], argv, changes)
        _profile_set_if_not_user(args, "write_all_generated_csv", True,
                                 ["--write-all-generated-csv", "--no-write-all-generated-csv"], argv, changes)
        # Do not suppress trained flex behavior in search unless the user explicitly wants speed.
        _profile_set_if_not_user(args, "fast_search_lite", False,
                                 ["--fast-search-lite", "--no-fast-search-lite"], argv, changes)
        _profile_set_if_not_user(args, "search_no_update_protein_flex", False,
                                 ["--search-no-update-protein-flex", "--search-update-protein-flex"], argv, changes)
        _profile_set_if_not_user(args, "search_flex_runtime_top_k", 24,
                                 ["--search-flex-runtime-top-k"], argv, changes)
        # Broader initial conformer diversity.  Under strict mode ligand file coordinates are re-embedded,
        # so the input conformer here is not the crystal pose unless the user explicitly disables strict mode.
        _profile_set_if_not_user(args, "start_conformer_mode", "mixed", ["--start-conformer-mode"], argv, changes)
        _profile_set_if_not_user(args, "include_input_conformer_start", True,
                                 ["--include-input-conformer-start", "--no-include-input-conformer-start"], argv, changes)
        _profile_set_if_not_user(args, "rdkit_start_coords_mode", "auto", ["--rdkit-start-coords-mode"], argv, changes)
        _profile_set_if_not_user(args, "rdkit_n_confs", 64 if exhaustive else 32, ["--rdkit-n-confs"], argv, changes)
        _profile_set_if_not_user(args, "rdkit_keep_top_k", 16 if exhaustive else 12, ["--rdkit-keep-top-k"], argv, changes)
        _profile_set_if_not_user(args, "rdkit_start_top_k", 32 if exhaustive else 16, ["--rdkit-start-top-k"], argv, changes)
        # One-stage defaults for a clean no-filter generation baseline.
        _profile_set_if_not_user(args, "n_starts", 512 if exhaustive else 256, ["--n-starts", "--num-samples"], argv, changes)
        _profile_set_if_not_user(args, "t_start", 0.02, ["--t-start"], argv, changes)
        _profile_set_if_not_user(args, "n_steps", 100 if exhaustive else 80, ["--n-steps", "--num-steps"], argv, changes)
        _profile_set_if_not_user(args, "p_anchor", 1.0, ["--p-anchor"], argv, changes)
        _profile_set_if_not_user(args, "global_margin", 5.0, ["--global-margin"], argv, changes)
        # Pocket-first: more search, more pocket hypotheses, less over-local refine.
        _profile_set_if_not_user(args, "n_search_starts", 256 if exhaustive else 128, ["--n-search-starts"], argv, changes)
        _profile_set_if_not_user(args, "n_steps_search", 80 if exhaustive else 60, ["--n-steps-search"], argv, changes)
        _profile_set_if_not_user(args, "search_anchor_frac", 1.0, ["--search-anchor-frac"], argv, changes)
        _profile_set_if_not_user(args, "search_global_margin", 5.0, ["--search-global-margin"], argv, changes)
        _profile_set_if_not_user(args, "n_pocket_hypotheses", 16 if exhaustive else 8, ["--n-pocket-hypotheses"], argv, changes)
        _profile_set_if_not_user(args, "refine_total_starts", 512 if exhaustive else 256, ["--refine-total-starts"], argv, changes)
        _profile_set_if_not_user(args, "refine_coarse_topk_per_pocket", 32 if exhaustive else 16, ["--refine-coarse-topk-per-pocket"], argv, changes)
        _profile_set_if_not_user(args, "t_start_refine", 0.60 if exhaustive else 0.65, ["--t-start-refine"], argv, changes)
        _profile_set_if_not_user(args, "n_steps_refine", 80 if exhaustive else 60, ["--n-steps-refine"], argv, changes)
        _profile_set_if_not_user(args, "refine_trans_std", 2.5 if exhaustive else 2.0, ["--refine-trans-std"], argv, changes)
        _profile_set_if_not_user(args, "refine_rot_sigma", 0.40 if exhaustive else 0.35, ["--refine-rot-sigma"], argv, changes)
        _profile_set_if_not_user(args, "refine_torsion_local_max_deg", 30.0 if exhaustive else 25.0, ["--refine-torsion-local-max-deg"], argv, changes)
        _profile_set_if_not_user(args, "topk", 100 if exhaustive else 50, ["--topk", "--top-k"], argv, changes)
        _profile_set_if_not_user(args, "final_dedup_rmsd", 0.5, ["--final-dedup-rmsd"], argv, changes)
    elif prof in ("formal_v05", "coflow_v05_formal", "train_aligned_v05"):
        # CoFlowDock v05 formal-training aligned probe.  This is not the most
        # aggressive oracle setting; it preserves the deployment-like pocket-first
        # path while matching the current training corruption scale more closely
        # than the legacy generation profile.
        _profile_set_if_not_user(args, "retain_search_rows_in_upperbound", True,
                                 ["--retain-search-rows-in-upperbound", "--drop-search-rows-if-refined"], argv, changes)
        _profile_set_if_not_user(args, "write_all_generated_csv", True,
                                 ["--write-all-generated-csv", "--no-write-all-generated-csv"], argv, changes)
        _profile_set_if_not_user(args, "fast_search_lite", False,
                                 ["--fast-search-lite", "--no-fast-search-lite"], argv, changes)
        _profile_set_if_not_user(args, "search_no_update_protein_flex", False,
                                 ["--search-no-update-protein-flex", "--search-update-protein-flex"], argv, changes)
        _profile_set_if_not_user(args, "flex_runtime_top_k", 16, ["--flex-runtime-top-k"], argv, changes)
        _profile_set_if_not_user(args, "search_flex_runtime_top_k", 16,
                                 ["--search-flex-runtime-top-k"], argv, changes)
        _profile_set_if_not_user(args, "start_conformer_mode", "mixed", ["--start-conformer-mode"], argv, changes)
        _profile_set_if_not_user(args, "include_input_conformer_start", True,
                                 ["--include-input-conformer-start", "--no-include-input-conformer-start"], argv, changes)
        _profile_set_if_not_user(args, "rdkit_start_coords_mode", "auto", ["--rdkit-start-coords-mode"], argv, changes)
        _profile_set_if_not_user(args, "rdkit_n_confs", 32, ["--rdkit-n-confs"], argv, changes)
        _profile_set_if_not_user(args, "rdkit_keep_top_k", 8, ["--rdkit-keep-top-k"], argv, changes)
        _profile_set_if_not_user(args, "rdkit_prune_rms_thresh", 0.5, ["--rdkit-prune-rms-thresh"], argv, changes)
        _profile_set_if_not_user(args, "rdkit_start_top_k", 8, ["--rdkit-start-top-k"], argv, changes)
        _profile_set_if_not_user(args, "infer_mode", "pocket-first", ["--infer-mode"], argv, changes)
        _profile_set_if_not_user(args, "n_starts", 256, ["--n-starts", "--num-samples"], argv, changes)
        _profile_set_if_not_user(args, "t_start", 0.02, ["--t-start"], argv, changes)
        _profile_set_if_not_user(args, "n_steps", 80, ["--n-steps", "--num-steps"], argv, changes)
        _profile_set_if_not_user(args, "rot_sigma", 0.55, ["--rot-sigma"], argv, changes)
        _profile_set_if_not_user(args, "rot_deg_clip", 120.0, ["--rot-deg-clip"], argv, changes)
        _profile_set_if_not_user(args, "p_torsion_local", 0.95, ["--p-torsion-local"], argv, changes)
        _profile_set_if_not_user(args, "torsion_local_max_deg", 35.0, ["--torsion-local-max-deg"], argv, changes)
        _profile_set_if_not_user(args, "torsion_deg_clip", 120.0, ["--torsion-deg-clip"], argv, changes)
        _profile_set_if_not_user(args, "ligand_torsion_update_clip_deg", 60.0,
                                 ["--ligand-torsion-update-clip-deg"], argv, changes)
        _profile_set_if_not_user(args, "p_anchor", 1.0, ["--p-anchor"], argv, changes)
        _profile_set_if_not_user(args, "global_margin", 5.0, ["--global-margin"], argv, changes)
        _profile_set_if_not_user(args, "n_search_starts", 128, ["--n-search-starts"], argv, changes)
        _profile_set_if_not_user(args, "t_start_search", 0.02, ["--t-start-search"], argv, changes)
        _profile_set_if_not_user(args, "t_end_search", 1.0, ["--t-end-search"], argv, changes)
        _profile_set_if_not_user(args, "n_steps_search", 60, ["--n-steps-search"], argv, changes)
        _profile_set_if_not_user(args, "search_time_power", 1.0, ["--search-time-power"], argv, changes)
        _profile_set_if_not_user(args, "search_anchor_frac", 1.0, ["--search-anchor-frac"], argv, changes)
        _profile_set_if_not_user(args, "search_global_margin", 5.0, ["--search-global-margin"], argv, changes)
        _profile_set_if_not_user(args, "search_rot_sigma", 0.55, ["--search-rot-sigma"], argv, changes)
        _profile_set_if_not_user(args, "search_rot_deg_clip", 120.0, ["--search-rot-deg-clip"], argv, changes)
        _profile_set_if_not_user(args, "search_torsion_local_frac", 0.95,
                                 ["--search-torsion-local-frac"], argv, changes)
        _profile_set_if_not_user(args, "search_torsion_local_max_deg", 35.0,
                                 ["--search-torsion-local-max-deg"], argv, changes)
        _profile_set_if_not_user(args, "search_torsion_deg_clip", 120.0,
                                 ["--search-torsion-deg-clip"], argv, changes)
        _profile_set_if_not_user(args, "n_pocket_hypotheses", 8, ["--n-pocket-hypotheses"], argv, changes)
        _profile_set_if_not_user(args, "refine_total_starts", 256, ["--refine-total-starts"], argv, changes)
        _profile_set_if_not_user(args, "refine_coarse_topk_per_pocket", 16, ["--refine-coarse-topk-per-pocket"], argv, changes)
        _profile_set_if_not_user(args, "t_start_refine", 0.65, ["--t-start-refine"], argv, changes)
        _profile_set_if_not_user(args, "n_steps_refine", 60, ["--n-steps-refine"], argv, changes)
        _profile_set_if_not_user(args, "refine_time_power", 1.0, ["--refine-time-power"], argv, changes)
        _profile_set_if_not_user(args, "refine_trans_std", 2.0, ["--refine-trans-std"], argv, changes)
        _profile_set_if_not_user(args, "refine_rot_sigma", 1.15, ["--refine-rot-sigma"], argv, changes)
        _profile_set_if_not_user(args, "refine_torsion_local_max_deg", 105.0,
                                 ["--refine-torsion-local-max-deg"], argv, changes)
        _profile_set_if_not_user(args, "refine_noise_time_scale", True,
                                 ["--refine-noise-time-scale", "--no-refine-noise-time-scale"], argv, changes)
        _profile_set_if_not_user(args, "topk", 50, ["--topk", "--top-k"], argv, changes)
        _profile_set_if_not_user(args, "final_dedup_rmsd", 0.5, ["--final-dedup-rmsd"], argv, changes)
    else:
        raise ValueError(f"Unknown --upperbound-profile: {prof}")
    if prof == "pure":
        has_refine_t = _cli_option_present(argv, ["--t-start-refine"])
        has_search_end = _cli_option_present(argv, ["--t-end-search"])
        if has_refine_t and not has_search_end:
            old = getattr(args, "t_end_search", None)
            new = float(getattr(args, "t_start_refine", old))
            if old != new:
                setattr(args, "t_end_search", new)
                changes["t_end_search"] = (old, new)
        elif has_search_end and not has_refine_t:
            old = getattr(args, "t_start_refine", None)
            new = float(getattr(args, "t_end_search", old))
            if old != new:
                setattr(args, "t_start_refine", new)
                changes["t_start_refine"] = (old, new)
    if changes:
        compact = {k: {"old": v[0], "new": v[1]} for k, v in sorted(changes.items())}
        print("[UPPERBOUND_PROFILE] " + json.dumps({"profile": prof, "applied": compact}, ensure_ascii=False, sort_keys=True), flush=True)


def _warn_pocket_first_alignment(args: argparse.Namespace) -> None:
    if str(getattr(args, "infer_mode", "")).lower().strip() != "pocket-first":
        return
    notes: List[str] = []
    if bool(getattr(args, "fast_search_lite", False)) and bool(getattr(args, "search_no_update_protein_flex", False)):
        notes.append("search_flex_disabled_by_fast_search_lite")
    elif bool(getattr(args, "search_no_update_protein_flex", False)):
        notes.append("search_protein_flex_disabled")
    direct_refine = bool(getattr(args, "refine_all_search_poses", False))
    if direct_refine:
        if abs(float(getattr(args, "t_end_search", 1.0)) - float(getattr(args, "t_start_refine", 1.0))) > 1e-6:
            notes.append("direct_refine_time_mismatch_t_end_search_vs_t_start_refine")
        if int(getattr(args, "refine_total_starts", 0)) > 0 and int(getattr(args, "refine_total_starts", 0)) < int(getattr(args, "n_search_starts", 0)):
            notes.append("direct_refine_truncates_search_poses")
        if (
            abs(float(getattr(args, "refine_trans_std", 0.0))) > 1e-8
            or abs(float(getattr(args, "refine_rot_sigma", 0.0))) > 1e-8
            or abs(float(getattr(args, "refine_torsion_local_max_deg", 0.0))) > 1e-8
        ):
            notes.append("direct_refine_ignores_restart_noise_knobs")
    else:
        if not bool(getattr(args, "refine_noise_time_scale", False)) and float(getattr(args, "t_start_refine", 0.0)) > 0.0:
            notes.append("clustered_refine_restart_noise_not_time_scaled")
        if float(getattr(args, "t_start_refine", 0.0)) > 0.75:
            notes.append("refine_t_start_is_very_late")
        if float(getattr(args, "refine_rot_sigma", 0.0)) < 0.20:
            notes.append("refine_rotation_noise_is_weak")
        if float(getattr(args, "refine_torsion_local_max_deg", 0.0)) < 15.0:
            notes.append("refine_torsion_noise_is_weak")
    if float(getattr(args, "search_anchor_frac", 1.0)) < 0.999:
        notes.append("search_includes_global_bbox_starts")
    if notes:
        payload = {
            "notes": notes,
            "fast_search_lite": bool(getattr(args, "fast_search_lite", False)),
            "search_update_protein_flex": bool(not bool(getattr(args, "search_no_update_protein_flex", False))),
            "search_anchor_frac": float(getattr(args, "search_anchor_frac", float("nan"))),
            "t_end_search": float(getattr(args, "t_end_search", float("nan"))),
            "t_start_refine": float(getattr(args, "t_start_refine", float("nan"))),
            "refine_all_search_poses": bool(getattr(args, "refine_all_search_poses", False)),
            "refine_total_starts": int(getattr(args, "refine_total_starts", -1)),
            "refine_trans_std": float(getattr(args, "refine_trans_std", float("nan"))),
            "refine_rot_sigma": float(getattr(args, "refine_rot_sigma", float("nan"))),
            "refine_torsion_local_max_deg": float(getattr(args, "refine_torsion_local_max_deg", float("nan"))),
            "refine_noise_time_scale": bool(getattr(args, "refine_noise_time_scale", False)),
        }
        print("[POCKET_FIRST_ALIGNMENT] " + json.dumps(payload, ensure_ascii=False, sort_keys=True), flush=True)


def main() -> None:
    args = build_argparser().parse_args()
    prof = str(getattr(args, "artifact_profile", "eval")).lower().strip()
    if prof in ("train", "full"):
        args.write_train_ready_bundle = True
        args.write_all_candidate_bank = True
        args.write_replay_bank = True
        args.write_generated_repair_index = True
        args.write_all_generated_csv = True
    if prof == "full":
        args.write_all_candidate_sdf = True
    if bool(getattr(args, "write_train_ready_bundle", False)):
        args.write_all_candidate_bank = True
        args.write_replay_bank = True
        args.write_generated_repair_index = True
        args.write_all_generated_csv = True
    _apply_upperbound_profile(args, sys.argv)
    _warn_pocket_first_alignment(args)
    if not str(getattr(args, "output_root", "")).strip():
        raise ValueError("Please provide --outdir or --output-root.")
    if bool(getattr(args, "strict_blind_inference", True)):
        if str(getattr(args, "ligand_file_conformer_policy", "reembed")).lower().strip() == "keep":
            raise ValueError("Strict blind inference forbids --ligand-file-conformer-policy keep; use reembed or pass SMILES.")
        if bool(getattr(args, "dynamic_interaction_prior", False)):
            print("[WARN][STRICT_INFER] --dynamic-interaction-prior is enabled; it is current-pose heuristic, not GT, but strict default is OFF.", flush=True)
        if str(getattr(args, "flex_runtime_mask_mode", "current_pose")).lower().strip() == "static":
            raise ValueError("Strict blind inference forbids --flex-runtime-mask-mode static; use current_pose or all_valid.")
        if str(getattr(args, "flex_selection_mode", "all_valid")).lower().strip() == "seed_distance":
            raise ValueError("Strict blind inference forbids --flex-selection-mode seed_distance; use all_valid.")
    # Master process launcher: one independent worker per physical GPU.
    # Workers set CUDA_VISIBLE_DEVICES to their assigned physical GPU and use cuda:0 internally.
    gpu_ids = _parse_gpu_ids(getattr(args, "gpu_ids", ""))
    if bool(getattr(args, "multi_gpu_launch", True)) and len(gpu_ids) > 1 and int(getattr(args, "worker_num_shards", 1)) <= 1:
        _run_multi_gpu_master(args)
        return
    if len(gpu_ids) == 1 and getattr(args, "gpu_id", None) is None:
        args.gpu_id = int(gpu_ids[0])
    args.cpu_workers = max(1, int(args.cpu_workers))
    if int(getattr(args, "torch_num_threads", 0)) > 0:
        torch.set_num_threads(int(args.torch_num_threads))
        try:
            torch.set_num_interop_threads(max(1, min(int(args.torch_num_threads), 4)))
        except Exception:
            pass
    _lazy_repo_imports(args.repo_root)
    _patch_rdkit_logging()
    _set_seed(int(args.seed))
    if args.gpu_id is not None and str(args.device).startswith("cuda"):
        torch.cuda.set_device(int(args.gpu_id))
        device = torch.device("cuda", int(args.gpu_id))
    else:
        device = torch.device(args.device if (str(args.device) != "cuda" or torch.cuda.is_available()) else "cpu")

    print("[USFM-INFER] mode=deploy_nocache strict_no_gt=1 input=protein_structure+ligand_smiles_or_file", flush=True)
    print("[USFM-INFER] static fields are built once per CSV row; RDKit conformers are sampled as initial states, not separate PT/cache files.", flush=True)

    rows = _read_csv_rows(
        args.csv,
        args.ligand_col,
        args.protein_col,
        args.id_col,
        ref_ligand_col=str(args.ref_ligand_col),
        auto_posebusters_ref=bool(args.posebusters_auto_ref),
        normalize_complex_id=str(getattr(args, "normalize_complex_id", "strip")),
    )
    if int(args.max_complexes) > 0:
        rows = rows[: int(args.max_complexes)]
    if (str(getattr(args, "artifact_profile", "eval")).lower().strip() in ("train", "full") or bool(getattr(args, "write_train_ready_bundle", False))):
        row_like = [r.complex_id for r in rows if _is_transient_row_id(r.complex_id)]
        if row_like and not bool(getattr(args, "allow_row_id_as_complex_id", False)):
            raise ValueError(
                "Train-ready inference refuses transient row_ complex_id values because they cannot match training cache IDs. "
                "Your CSV must contain a real complex_id column or pass --id-col <column>. "
                f"Examples: {row_like[:10]}"
            )
        cache_roots = _parse_cache_roots_arg(getattr(args, "train_ready_cache_root", ""))
        if cache_roots:
            cache_ids = _cache_ids_from_roots(cache_roots)
            row_ids = {str(r.complex_id).strip() for r in rows}
            missing = sorted(row_ids - cache_ids)
            overlap = len(row_ids & cache_ids)
            print(f"[TRAIN_READY_PREFLIGHT] rows={len(rows)} unique_ids={len(row_ids)} cache_ids={len(cache_ids)} overlap={overlap} missing_cache={len(missing)}", flush=True)
            if overlap == 0 or (bool(getattr(args, "require_train_ready_cache_match", False)) and missing):
                raise ValueError(f"Train-ready cache preflight failed: overlap={overlap} missing={len(missing)} examples={missing[:20]}")
    if int(getattr(args, "worker_num_shards", 1)) > 1:
        n_shards = max(1, int(args.worker_num_shards))
        shard_idx = int(args.worker_shard_index)
        rows = [r for j, r in enumerate(rows) if (j % n_shards) == shard_idx]
        print(f"[SHARD] rank={int(getattr(args, 'worker_rank', -1))} shard={shard_idx}/{n_shards} n_rows={len(rows)}", flush=True)
    output_root = Path(args.output_root)
    _ensure_dir(output_root)
    runtime_tmp_ctx = tempfile.TemporaryDirectory(prefix="mfd_infer_runtime_")
    args._runtime_tmp_dir = runtime_tmp_ctx.name

    # Checkpoint schema must decide architecture-critical dimensions before any graph/sidecar is built.
    _apply_ckpt_arch_schema_to_args(args, args.ckpt)
    _print_inference_field_policy(args)

    if not rows:
        print("[EMPTY] no rows assigned to this worker/shard; writing empty summaries.", flush=True)
        _write_csv(output_root / "per_pose_ranked.csv", [])
        _write_csv(output_root / "per_complex_summary.csv", [])
        empty_summary = _build_global_summary_from_complex_rows([], extra={"multi_gpu_worker_empty": True})
        (output_root / "global_summary.json").write_text(json.dumps(empty_summary, indent=2, ensure_ascii=False), encoding="utf-8")
        runtime_tmp_ctx.cleanup()
        return

    embedder = None
    if bool(args.use_esm_sidecar):
        if not str(args.esm_model_path).strip():
            raise RuntimeError("--use-esm-sidecar is on, but --esm-model-path is empty. This checkpoint expects ESM fields.")
        esm_dev = str(args.esm_device).strip() or str(device)
        print(f"[ESM] loading ESM2 model: {args.esm_model_path} on {esm_dev}", flush=True)
        embedder = b_esm.ESM2Embedder(
            model_path=str(args.esm_model_path),
            device=esm_dev,
            layer=int(args.esm_layer),
            model_dtype=str(args.esm_model_dtype),
            chunk_len=int(args.esm_chunk_len),
            overlap=int(args.esm_overlap),
        )

    print(f"[BUILD] constructing first item in memory for model shape inference...", flush=True)
    first_pack = None
    failed_rows: List[Dict[str, Any]] = []
    first_idx = -1
    for j, r0 in enumerate(rows):
        try:
            pack = build_inference_item_in_memory(r0, args, embedder=embedder)
            item0 = pack[0]
            _validate_item_against_ckpt_schema(item0, args, context=f"first item {item0.complex_id}")
            first_pack = pack
            first_idx = j
            if j > 0:
                print(f"[BUILD] skipped {j} failed row(s) before first valid item", flush=True)
            break
        except KeyboardInterrupt:
            raise
        except Exception as e:
            failed_rows.append({
                "row_index": int(r0.row_index),
                "complex_id": r0.complex_id,
                "stage": "build_first_item",
                "error_type": type(e).__name__,
                "error": str(e),
                "ligand_input": r0.ligand_input,
                "protein_input": r0.protein_input,
                "ref_ligand_input": r0.ref_ligand_input,
            })
            print(f"[WARN][SKIP_COMPLEX] {r0.complex_id} build failed before model init: {type(e).__name__}: {e}", flush=True)
            if not bool(getattr(args, "skip_failed_complexes", True)):
                raise
    if first_pack is None:
        _write_csv(output_root / "per_pose_ranked.csv", [])
        _write_csv(output_root / "per_complex_summary.csv", [])
        _write_csv(output_root / "failed_complexes.csv", failed_rows)
        empty_summary = _build_global_summary_from_complex_rows([], extra={"all_rows_failed": True, "n_failed_complexes": len(failed_rows)})
        (output_root / "global_summary.json").write_text(json.dumps(empty_summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps(empty_summary, indent=2, ensure_ascii=False), flush=True)
        runtime_tmp_ctx.cleanup()
        if failed_rows:
            first = failed_rows[0]
            raise RuntimeError(
                "All assigned complexes failed before model initialization. "
                f"first_error={first.get('complex_id', '')} {first.get('stage', '')} "
                f"{first.get('error_type', '')}: {first.get('error', '')}"
            )
        return

    first_item, first_mol, first_pdb, first_aux = first_pack
    model, cfg = _make_model_from_ckpt(args.ckpt, first_item, device, args)

    all_pose_rows: List[Dict[str, Any]] = []
    all_raw_pose_rows: List[Dict[str, Any]] = []
    all_summary_rows: List[Dict[str, Any]] = []
    progress_start_time = time.time()
    assigned_total = int(len(rows))
    progress_every_complexes = max(1, int(getattr(args, "progress_log_every_complexes", 1) or 1))
    def _emit_worker_progress(current_i: int, current_id: str, status: str = "running") -> None:
        done = int(len(all_summary_rows) + len(failed_rows))
        eta, elapsed = _eta_from_progress(progress_start_time, done, assigned_total)
        payload = {
            "status": status,
            "worker_rank": int(getattr(args, "worker_rank", -1)),
            "done": int(done),
            "total": int(assigned_total),
            "ok": int(len(all_summary_rows)),
            "failed": int(len(failed_rows)),
            "current_index": int(current_i),
            "current_complex_id": str(current_id),
            "elapsed_sec": float(elapsed),
            "elapsed": _format_duration(elapsed),
            "eta": eta,
            "updated_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        _write_progress_json(output_root, payload, args)
        if _progress_enabled(args):
            print(f"[PROGRESS] rank={payload['worker_rank']} {done}/{assigned_total} ok={payload['ok']} failed={payload['failed']} current={current_id} elapsed={payload['elapsed']} eta={eta}", flush=True)

    for i, r in enumerate(rows):
        if i < first_idx:
            continue
        done0 = int(len(all_summary_rows) + len(failed_rows))
        eta0, elapsed0 = _eta_from_progress(progress_start_time, done0, assigned_total)
        print(f"[RUN] {i+1}/{len(rows)} {r.complex_id} source_row_id={r.source_row_id} elapsed={_format_duration(elapsed0)} eta={eta0}", flush=True)
        try:
            if i == first_idx:
                item, mol, pdb_path, aux = first_item, first_mol, first_pdb, first_aux
            else:
                item, mol, pdb_path, aux = build_inference_item_in_memory(r, args, embedder=embedder)
                _validate_item_against_ckpt_schema(item, args, context=f"item {item.complex_id}")
            ranked, summary, all_generated = run_inference_for_item(model, cfg, item, mol, args, device)
            summary.update({
                "row_index": int(r.row_index),
                "source_csv_row_i": int(r.row_index),
                "source_row_id": str(r.source_row_id or _row_artifact_id(r.row_index, r.ligand_input, r.protein_input)),
                "source_csv_complex_id": str(r.input_complex_id or r.complex_id),
                "resolved_complex_id": str(item.complex_id),
                "ligand_input": r.ligand_input,
                "protein_input": r.protein_input,
                "ref_ligand_input": r.ref_ligand_input,
            })
            _export_complex_outputs(output_root, item, mol, pdb_path, ranked, summary, args, all_generated=all_generated)
            for rr in ranked:
                slim = {k: v for k, v in rr.items() if k not in _ARRAY_ROW_KEYS}
                slim["complex_id"] = item.complex_id
                all_pose_rows.append(slim)
            if bool(getattr(args, "write_all_generated_csv", True)):
                for rr in all_generated:
                    slim_all = {k: v for k, v in rr.items() if k not in _ARRAY_ROW_KEYS}
                    slim_all["complex_id"] = item.complex_id
                    all_raw_pose_rows.append(slim_all)
            all_summary_rows.append(summary)
            done_now = int(len(all_summary_rows) + len(failed_rows))
            if done_now == assigned_total or (done_now % progress_every_complexes) == 0:
                _emit_worker_progress(i, r.complex_id, status="running")
        except KeyboardInterrupt:
            raise
        except Exception as e:
            failed_rows.append({
                "row_index": int(r.row_index),
                "complex_id": r.complex_id,
                "stage": "run_complex",
                "error_type": type(e).__name__,
                "error": str(e),
                "ligand_input": r.ligand_input,
                "protein_input": r.protein_input,
                "ref_ligand_input": r.ref_ligand_input,
            })
            print(f"[WARN][SKIP_COMPLEX] {r.complex_id} failed: {type(e).__name__}: {e}", flush=True)
            print(traceback.format_exc(limit=4), flush=True)
            if not bool(getattr(args, "skip_failed_complexes", True)):
                raise
            done_now = int(len(all_summary_rows) + len(failed_rows))
            if done_now == assigned_total or (done_now % progress_every_complexes) == 0:
                _emit_worker_progress(i, r.complex_id, status="running")
            continue

    _emit_worker_progress(assigned_total - 1, "", status="done")
    _write_csv(output_root / "generated_candidates_upperbound.csv", all_pose_rows)
    _write_csv(output_root / "per_pose_ranked.csv", all_pose_rows)  # compatibility alias
    if bool(getattr(args, "write_all_generated_csv", True)):
        _write_csv(output_root / "all_generated_candidates.csv", all_raw_pose_rows)
    _write_csv(output_root / "per_complex_summary.csv", all_summary_rows)
    _write_csv(output_root / "failed_complexes.csv", failed_rows)
    if not all_summary_rows and failed_rows:
        first = failed_rows[0]
        raise RuntimeError(
            "All assigned complexes failed during inference. "
            f"first_error={first.get('complex_id', '')} {first.get('stage', '')} "
            f"{first.get('error_type', '')}: {first.get('error', '')}"
        )
    global_summary = {
        "n_complexes": len(all_summary_rows),
        "n_failed_complexes": len(failed_rows),
        "mean_n_final_unique": _safe_mean([x.get("n_final_unique", float("nan")) for x in all_summary_rows]),
        "evaluation_mode": "generation_upper_bound_only",
        "mean_best_generated_true_rmsd": _safe_mean([x.get("best_generated_true_rmsd", x.get("best_true_rmsd_all", float("nan"))) for x in all_summary_rows]),
        "upperbound_success_2A_rate": _safe_mean([x.get("upperbound_success_2A", x.get("oracle_success_2A_all", float("nan"))) for x in all_summary_rows]),
        "upperbound_success_5A_rate": _safe_mean([x.get("upperbound_success_5A", x.get("oracle_success_5A_all", float("nan"))) for x in all_summary_rows]),
        # Backward-compatible names; they now refer to upper-bound selected poses, not model ranking.
        "mean_top1_true_rmsd": _safe_mean([x.get("top1_true_rmsd", float("nan")) for x in all_summary_rows]),
        "mean_best_true_rmsd_all": _safe_mean([x.get("best_true_rmsd_all", float("nan")) for x in all_summary_rows]),
        "mean_best_search_true_rmsd": _safe_mean([x.get("best_search_true_rmsd", float("nan")) for x in all_summary_rows]),
        "mean_best_refine_true_rmsd": _safe_mean([x.get("best_refine_true_rmsd", float("nan")) for x in all_summary_rows]),
        "mean_n_search_generated": _safe_mean([x.get("n_search_generated", float("nan")) for x in all_summary_rows]),
        "mean_n_refine_generated": _safe_mean([x.get("n_refine_generated", float("nan")) for x in all_summary_rows]),
        "refine_noise_time_scale_enabled_rate": _safe_mean([1.0 if str(x.get("refine_noise_time_scale", "")).lower() in ("1", "true", "yes", "y", "on") else 0.0 for x in all_summary_rows]),
        "mean_refine_noise_time_factor": _safe_mean([x.get("refine_noise_time_factor", float("nan")) for x in all_summary_rows]),
        "mean_effective_refine_trans_std": _safe_mean([x.get("effective_refine_trans_std", float("nan")) for x in all_summary_rows]),
        "mean_effective_refine_rot_sigma": _safe_mean([x.get("effective_refine_rot_sigma", float("nan")) for x in all_summary_rows]),
        "mean_effective_refine_torsion_local_max_deg": _safe_mean([x.get("effective_refine_torsion_local_max_deg", float("nan")) for x in all_summary_rows]),
        "top1_success_2A_rate": _success_rate([x.get("top1_true_rmsd", float("nan")) for x in all_summary_rows], 2.0),
        "top1_success_5A_rate": _success_rate([x.get("top1_true_rmsd", float("nan")) for x in all_summary_rows], 5.0),
        "oracle_success_2A_rate": _safe_mean([x.get("oracle_success_2A_all", float("nan")) for x in all_summary_rows]),
        "oracle_success_5A_rate": _safe_mean([x.get("oracle_success_5A_all", float("nan")) for x in all_summary_rows]),
        "mean_best_clash": _safe_mean([x.get("best_clash", float("nan")) for x in all_summary_rows]),
        "mean_bond_len_mae": _safe_mean([x.get("mean_bond_len_mae", float("nan")) for x in all_summary_rows]),
    }
    # Aggregate detailed diagnostics over complexes.
    global_summary.update({
        "cpu_workers": int(args.cpu_workers),
        "torch_num_threads": int(torch.get_num_threads()),
        "mean_top1_pocket_center_dist": _safe_mean([x.get("top1_pocket_center_dist", float("nan")) for x in all_summary_rows]),
        "mean_top1_pocket_res_recall": _safe_mean([x.get("top1_pocket_res_recall", float("nan")) for x in all_summary_rows]),
        "mean_top1_pocket_res_iou": _safe_mean([x.get("top1_pocket_res_iou", float("nan")) for x in all_summary_rows]),
        "mean_top1_internal_conf_rmsd": _safe_mean([x.get("top1_internal_conf_rmsd", float("nan")) for x in all_summary_rows]),
        "mean_top1_rotation_angle_deg": _safe_mean([x.get("top1_rotation_angle_deg", float("nan")) for x in all_summary_rows]),
        "mean_top1_torsion_mae_deg": _safe_mean([x.get("top1_torsion_mae_deg", float("nan")) for x in all_summary_rows]),
        "mean_top1_pocket_flex_atom_rmsd_to_input": _safe_mean([x.get("top1_pocket_flex_atom_rmsd_to_input", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_chi_mae_deg_to_input": _safe_mean([x.get("top1_protein_chi_mae_deg_to_input", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_atom_rmsd_to_input": _safe_mean([x.get("top1_protein_atom_rmsd_to_input", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_atom_mean_disp": _safe_mean([x.get("top1_protein_atom_mean_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_atom_p95_disp": _safe_mean([x.get("top1_protein_atom_p95_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_atom_max_disp": _safe_mean([x.get("top1_protein_atom_max_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_atom_moved_frac_gt_0p1A": _safe_mean([x.get("top1_protein_atom_moved_frac_gt_0p1A", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_res_frame_rmsd_to_input": _safe_mean([x.get("top1_protein_res_frame_rmsd_to_input", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_res_frame_mean_disp": _safe_mean([x.get("top1_protein_res_frame_mean_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_res_frame_p95_disp": _safe_mean([x.get("top1_protein_res_frame_p95_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_res_frame_max_disp": _safe_mean([x.get("top1_protein_res_frame_max_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_res_frame_moved_frac_gt_0p1A": _safe_mean([x.get("top1_protein_res_frame_moved_frac_gt_0p1A", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_site_rmsd_to_input": _safe_mean([x.get("top1_protein_site_rmsd_to_input", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_site_mean_disp": _safe_mean([x.get("top1_protein_site_mean_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_site_p95_disp": _safe_mean([x.get("top1_protein_site_p95_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_site_max_disp": _safe_mean([x.get("top1_protein_site_max_disp", float("nan")) for x in all_summary_rows]),
        "mean_top1_protein_site_moved_frac_gt_0p1A": _safe_mean([x.get("top1_protein_site_moved_frac_gt_0p1A", float("nan")) for x in all_summary_rows]),
        "pocket_success_center_le_5A_rate": _success_rate([x.get("top1_pocket_center_dist", float("nan")) for x in all_summary_rows], 5.0),
        "torsion_success_mae_le_30deg_rate": _success_rate([x.get("top1_torsion_mae_deg", float("nan")) for x in all_summary_rows], 30.0),
        "internal_conf_success_le_1p5A_rate": _success_rate([x.get("top1_internal_conf_rmsd", float("nan")) for x in all_summary_rows], 1.5),
        "protein_flex_stable_pocket_rmsd_le_1A_rate": _success_rate([x.get("top1_pocket_flex_atom_rmsd_to_input", float("nan")) for x in all_summary_rows], 1.0),
        "protein_frame_top1_res_mean_disp_le_2A_rate": _success_rate([x.get("top1_protein_res_frame_mean_disp", float("nan")) for x in all_summary_rows], 2.0),
        "protein_frame_top1_atom_mean_disp_le_2A_rate": _success_rate([x.get("top1_protein_atom_mean_disp", float("nan")) for x in all_summary_rows], 2.0),
    })
    failure_hist: Dict[str, int] = {}
    for x in all_summary_rows:
        k = str(x.get("top1_diagnostic_failure_type", "unknown"))
        failure_hist[k] = int(failure_hist.get(k, 0)) + 1
    for k, v in sorted(failure_hist.items()):
        global_summary[f"top1_failure_hist_{k}"] = int(v)

    _finalize_train_ready_root(output_root, args, global_summary)
    try:
        train_manifest = json.loads((output_root / "train_ready_manifest.json").read_text(encoding="utf-8"))
        global_summary["train_ready_generated_repair_rows"] = int(train_manifest.get("n_generated_pose_repair_rows", 0))
        global_summary["train_ready_generated_repair_complexes"] = int(train_manifest.get("n_generated_pose_repair_complexes", 0))
        global_summary["train_ready_generated_repair_index"] = str(train_manifest.get("generated_pose_repair_index", ""))
    except Exception:
        pass
    _write_selection_mode_marker(output_root, global_summary, args, scope="run")
    (output_root / "global_summary.json").write_text(json.dumps(global_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(global_summary, indent=2, ensure_ascii=False), flush=True)
    runtime_tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
