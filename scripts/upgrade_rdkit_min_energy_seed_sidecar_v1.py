#!/usr/bin/env python3
from __future__ import annotations

"""Strictly upgrade old RDKit v0.2 caches with a sibling canonical XYZ sidecar.

The old PT is never overwritten unless a regenerated v0.2 Dynamic pool matches
its stored numerical/string contract.  This prevents a Static-only migration
from silently changing the Dynamic conformer distribution.
"""

import argparse
import importlib.util
import json
import shutil
import tempfile
import sys
import os
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("mfd_rdkit_builder", REPO / "scripts" / "build_rdkit_torsion_sidecar.py")
MOD = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
sys.modules[SPEC.name] = MOD
SPEC.loader.exec_module(MOD)

FIELDS = (
    "rdkit_torsion_version",
    "theta_crystal_rad",
    "theta_crystal_valid",
    "theta_rdkit_pool_rad",
    "theta_valid_mask",
    "conf_energy",
    "conf_weight",
    "conf_source",
    "rotatable_bonds",
    "torsion_dihedral_quads",
)


def _eq(a: Any, b: Any) -> bool:
    if torch.is_tensor(a): a = a.detach().cpu().numpy()
    if torch.is_tensor(b): b = b.detach().cpu().numpy()
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        aa, bb = np.asarray(a), np.asarray(b)
        if aa.shape != bb.shape: return False
        if np.issubdtype(aa.dtype, np.floating) or np.issubdtype(bb.dtype, np.floating):
            return bool(np.allclose(aa.astype(np.float64), bb.astype(np.float64), rtol=1e-6, atol=1e-5, equal_nan=True))
        return bool(np.array_equal(aa, bb))
    return a == b


def compare(old: dict, new: dict) -> list[str]:
    return [k for k in FIELDS if not _eq(old.get(k), new.get(k))]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_root", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--fail_fast", action="store_true")
    args = ap.parse_args()
    root = Path(args.cache_root)
    dirs = [d for d in sorted(root.iterdir()) if d.is_dir() and (d / "graph.pt").exists()]
    if args.limit > 0: dirs = dirs[:args.limit]
    ok = skip = mismatch = fail = 0
    for d in dirs:
        old_pt = d / "rdkit_torsion_sidecar.pt"
        old_meta = d / "rdkit_torsion_sidecar_meta.json"
        canon = d / "ligand_rdkit_min_energy_sidecar.pt"
        if canon.exists():
            try:
                if old_pt.exists():
                    existing_tor = torch.load(old_pt, map_location="cpu", weights_only=False)
                    existing_can = torch.load(canon, map_location="cpu", weights_only=False)
                    MOD._validate_cross_contract(existing_tor, existing_can)
                    if str(existing_can.get("schema_version", "")) == MOD.CANONICAL_SEED_SCHEMA_VERSION:
                        skip += 1
                        print(f"[SKIP] {d.name}: existing sibling contract is valid")
                        continue
            except Exception as e:
                print(f"[REPAIR] {d.name}: existing canonical sibling is incomplete/mismatched ({type(e).__name__}: {e}); regenerating")
        if not old_pt.exists() or not old_meta.exists():
            fail += 1
            print(f"[FAIL] {d.name}: missing old torsion PT/meta")
            if args.fail_fast: raise SystemExit(2)
            continue
        try:
            old = torch.load(old_pt, map_location="cpu", weights_only=False)
            meta = json.loads(old_meta.read_text(encoding="utf-8"))
            params = {
                "n_confs": int(meta.get("n_confs_request", 32)),
                "keep_top_k": int(meta.get("keep_top_k", 8)),
                "prune_rms_thresh": float(meta.get("prune_rms_thresh", 0.5)),
                "ff_mode": str(meta.get("ff_mode", "mmff")),
                "max_ff_iters": int(meta.get("max_ff_iters", 200)),
                "seed": int(meta.get("random_seed", 0)),
                "atom_order_rmsd_tol": 0.5,
                "energy_temperature": float(meta.get("energy_temperature", 1.0)),
            }
            with tempfile.TemporaryDirectory(prefix=f"mfd_upgrade_{d.name}_") as td:
                td = Path(td) / d.name; td.mkdir(parents=True)
                shutil.copy2(d / "graph.pt", td / "graph.pt")
                shutil.copy2(d / "meta.json", td / "meta.json")
                qc = MOD.build_one(td, out_name="rdkit_torsion_sidecar.pt", canonical_out_name="ligand_rdkit_min_energy_sidecar.pt", overwrite=True, **params)
                if not qc.get("ok", False):
                    raise RuntimeError(qc.get("message", "regeneration failed"))
                new = torch.load(td / "rdkit_torsion_sidecar.pt", map_location="cpu", weights_only=False)
                diff = compare(old, new)
                if diff:
                    mismatch += 1
                    print(f"[MISMATCH] {d.name}: {diff}")
                    if args.fail_fast: raise SystemExit(3)
                    continue
                publish_names = (
                    "rdkit_torsion_sidecar.pt", "rdkit_torsion_sidecar_meta.json", "rdkit_torsion_sidecar_qc.json",
                    "ligand_rdkit_min_energy_sidecar.pt", "ligand_rdkit_min_energy_sidecar_meta.json", "ligand_rdkit_min_energy_sidecar_qc.json",
                )
                token = f"{os.getpid()}.{uuid.uuid4().hex}"
                staged: list[tuple[Path, Path]] = []
                backups: list[tuple[Path, Path, bool]] = []
                try:
                    for name in publish_names:
                        target = d / name
                        tmp_target = d / f".{name}.upgrade_tmp.{token}"
                        shutil.copy2(td / name, tmp_target)
                        staged.append((tmp_target, target))
                    # Revalidate the serialized PT pair in the destination directory before publication.
                    staged_by_name = {target.name: tmp_target for tmp_target, target in staged}
                    staged_tor = torch.load(staged_by_name["rdkit_torsion_sidecar.pt"], map_location="cpu", weights_only=False)
                    staged_can = torch.load(staged_by_name["ligand_rdkit_min_energy_sidecar.pt"], map_location="cpu", weights_only=False)
                    MOD._validate_cross_contract(staged_tor, staged_can)

                    for _, target in staged:
                        had_old = target.exists()
                        backup = d / f".{target.name}.upgrade_backup.{token}"
                        if had_old:
                            os.replace(target, backup)
                        backups.append((backup, target, had_old))
                    for tmp_target, target in staged:
                        os.replace(tmp_target, target)
                    MOD._validate_cross_contract(
                        torch.load(d / "rdkit_torsion_sidecar.pt", map_location="cpu", weights_only=False),
                        torch.load(d / "ligand_rdkit_min_energy_sidecar.pt", map_location="cpu", weights_only=False),
                    )
                except Exception:
                    # The six files are one logical cache generation. Restore
                    # the previous generation if any publication step fails.
                    for backup, target, had_old in backups:
                        if backup.exists():
                            os.replace(backup, target)
                        elif not had_old and target.exists():
                            target.unlink()
                    raise
                finally:
                    for tmp_target, _ in staged:
                        try:
                            if tmp_target.exists():
                                tmp_target.unlink()
                        except Exception:
                            pass
                    for backup, _, _ in backups:
                        try:
                            if backup.exists():
                                backup.unlink()
                        except Exception:
                            pass
                ok += 1
                print(f"[OK] {d.name}: strict pool match; published sibling canonical seed")
        except SystemExit:
            raise
        except Exception as e:
            fail += 1
            print(f"[FAIL] {d.name}: {type(e).__name__}: {e}")
            if args.fail_fast: raise SystemExit(2)
    print(f"[DONE] n={len(dirs)} upgraded={ok} skip={skip} mismatch={mismatch} fail={fail}")
    if mismatch or fail: raise SystemExit(2)


if __name__ == "__main__":
    main()
