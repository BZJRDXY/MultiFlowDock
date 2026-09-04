#!/usr/bin/env python3
from __future__ import annotations

"""Repair failed raw ligand SDFs into an overlay Apo2Mol/APObind root.

This tool is intentionally conservative:

* it never edits the original raw dataset;
* it only creates sample directories for IDs that can be repaired;
* non-ligand files are symlinked or copied from the original sample dir;
* repaired ligands must pass the same training-compatible ligand reader used by
  cache construction before being accepted.

Typical input is ``_preflight_raw_inputs/raw_pt_preflight_flags.csv`` from
``scripts/audit_raw_pt_inputs.py``.  The output root can then be passed to
``scripts/build_coflowdock_all_pt.py`` to build only the recovered samples.
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from rdkit import Chem, RDLogger
except Exception as e:  # pragma: no cover
    raise RuntimeError("RDKit is required") from e

from multiflowdock.io import read_ligand_sdf as robust_read_ligand_sdf


PDB_APO_NAMES = ("receptor_apo_prot.pdb", "apo.pdb")
PDB_HOLO_NAMES = ("receptor_holo_prot.pdb", "holo.pdb")


def _disable_rdkit_logging() -> None:
    try:
        RDLogger.DisableLog("rdApp.*")
    except Exception:
        pass


def _read_failed_ids(flags_csv: Path, flags: set[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    with flags_csv.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            sample_id = str(row.get("sample_id", "")).strip()
            row_flags = {x for x in str(row.get("flags", "")).split(";") if x}
            if sample_id and row_flags.intersection(flags) and sample_id not in seen:
                out.append(sample_id)
                seen.add(sample_id)
    return out


def _pick_ligand_sdf(sample_dir: Path) -> Path | None:
    exact = sample_dir / "ligand.sdf"
    if exact.exists():
        return exact
    cands = sorted([p for p in sample_dir.glob("*.sdf") if "ligand" in p.name.lower()])
    if not cands:
        cands = sorted(sample_dir.glob("*.sdf"))
    return cands[0] if cands else None


def _read_unsanitized(path: Path) -> Chem.Mol | None:
    try:
        suppl = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
        mols = [m for m in suppl if m is not None]
        return mols[0] if mols else None
    except Exception:
        return None


def _is_good_sdf(path: Path) -> tuple[bool, str]:
    try:
        suppl = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=True)
        mols = [m for m in suppl if m is not None]
        if not mols:
            return False, "rdkit_read_empty"
        mol = mols[0]
        if mol.GetNumAtoms() <= 0:
            return False, "no_atoms"
        if mol.GetNumConformers() <= 0:
            return False, "no_conformer"
        try:
            Chem.SanitizeMol(mol)
        except Exception as e:
            return False, f"sanitize_fail:{type(e).__name__}:{str(e)[:120]}"
        return True, "ok"
    except Exception as e:
        return False, f"read_fail:{type(e).__name__}:{str(e)[:120]}"


def _is_training_compatible_sdf(path: Path) -> tuple[bool, str]:
    try:
        mol = robust_read_ligand_sdf(str(path))
        if mol.GetNumAtoms() <= 0:
            return False, "no_atoms"
        if mol.GetNumConformers() <= 0:
            return False, "no_conformer"
        return True, "training_read_ok"
    except Exception as e:
        return False, f"training_read_fail:{type(e).__name__}:{str(e)[:160]}"


def _write_mol(mol: Chem.Mol, out: Path) -> tuple[bool, str]:
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        writer = Chem.SDWriter(str(out))
        writer.write(mol)
        writer.close()
    except Exception as e:
        return False, f"write_fail:{type(e).__name__}:{str(e)[:120]}"
    ok, msg = _is_good_sdf(out)
    if ok:
        return ok, msg
    ok2, msg2 = _is_training_compatible_sdf(out)
    return ok2, msg2 if ok2 else msg


def _try_rdkit_basic(src: Path, out: Path) -> tuple[bool, str]:
    mol = _read_unsanitized(src)
    if mol is None:
        return False, "rdkit_unsanitized_read_empty"
    try:
        mol.UpdatePropertyCache(strict=False)
    except Exception:
        pass
    try:
        Chem.GetSymmSSSR(mol)
    except Exception:
        pass
    try:
        Chem.SanitizeMol(mol)
    except Exception as e:
        return False, f"rdkit_basic_sanitize_fail:{type(e).__name__}:{str(e)[:120]}"
    return _write_mol(mol, out)


def _try_rdkit_dearomatize(src: Path, out: Path) -> tuple[bool, str]:
    mol = _read_unsanitized(src)
    if mol is None:
        return False, "rdkit_unsanitized_read_empty"
    try:
        for atom in mol.GetAtoms():
            atom.SetIsAromatic(False)
        for bond in mol.GetBonds():
            bond.SetIsAromatic(False)
            if bond.GetBondType() == Chem.BondType.AROMATIC:
                bond.SetBondType(Chem.BondType.SINGLE)
        mol.UpdatePropertyCache(strict=False)
        Chem.SanitizeMol(mol)
    except Exception as e:
        return False, f"rdkit_dearomatize_fail:{type(e).__name__}:{str(e)[:120]}"
    return _write_mol(mol, out)


def _try_rdkit_partial_then_write(src: Path, out: Path) -> tuple[bool, str]:
    mol = _read_unsanitized(src)
    if mol is None:
        return False, "rdkit_unsanitized_read_empty"
    try:
        mol.UpdatePropertyCache(strict=False)
        flags = Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_KEKULIZE
        Chem.SanitizeMol(mol, sanitizeOps=flags)
    except Exception:
        pass
    return _write_mol(mol, out)


def _run_obabel(src: Path, out: Path, obabel_cmd: str, extra_args: list[str]) -> tuple[bool, str]:
    exe = shutil.which(obabel_cmd) or shutil.which("obabel")
    if not exe:
        return False, "obabel_not_found"
    out.parent.mkdir(parents=True, exist_ok=True)
    cmd = [exe, str(src), "-O", str(out), *extra_args]
    cp = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False)
    if cp.returncode != 0:
        return False, f"obabel_rc={cp.returncode}:{(cp.stderr or cp.stdout)[:200]}"
    ok, msg = _is_good_sdf(out)
    if ok:
        return ok, msg
    ok2, msg2 = _is_training_compatible_sdf(out)
    return ok2, msg2 if ok2 else msg


def _repair_one(src: Path, out: Path, *, obabel_cmd: str, use_obabel: bool) -> tuple[bool, str]:
    ok, msg = _is_training_compatible_sdf(src)
    if ok:
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, out)
        return True, "original_training_read_ok"
    strategies = [
        ("rdkit_basic", lambda p: _try_rdkit_basic(src, p)),
        ("rdkit_dearomatize", lambda p: _try_rdkit_dearomatize(src, p)),
        ("rdkit_partial_write", lambda p: _try_rdkit_partial_then_write(src, p)),
    ]
    if use_obabel:
        strategies.extend([
            ("obabel_sdf", lambda p: _run_obabel(src, p, obabel_cmd, [])),
            ("obabel_sdf_addh", lambda p: _run_obabel(src, p, obabel_cmd, ["-h"])),
        ])
    last = ""
    with tempfile.TemporaryDirectory(prefix="lig_repair_") as td:
        tmp = Path(td)
        for name, fn in strategies:
            cand = tmp / f"{name}.sdf"
            ok, msg = fn(cand)
            if ok:
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cand, out)
                return True, name
            last = f"{name}:{msg}"
    return False, last or "all_failed"


def _link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        if dst.is_dir() and not dst.is_symlink():
            shutil.rmtree(dst)
        else:
            dst.unlink()
    if mode == "copy":
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    else:
        os.symlink(src, dst, target_is_directory=src.is_dir())


def _materialize_overlay_sample(raw_dir: Path, overlay_dir: Path, repaired_ligand: Path, link_mode: str) -> None:
    overlay_dir.mkdir(parents=True, exist_ok=True)
    for p in raw_dir.iterdir():
        dst = overlay_dir / p.name
        if p.resolve() == repaired_ligand.resolve():
            continue
        if p.name == "ligand.sdf" or (p.suffix.lower() == ".sdf" and "ligand" in p.name.lower()):
            continue
        _link_or_copy(p, dst, link_mode)
    dst_ligand = overlay_dir / "ligand.sdf"
    if repaired_ligand.resolve() != dst_ligand.resolve():
        shutil.copy2(repaired_ligand, dst_ligand)


def main() -> None:
    ap = argparse.ArgumentParser(description="Repair failed ligand SDFs into a raw-data overlay root.")
    ap.add_argument("--input_root", required=True)
    ap.add_argument("--flags_csv", required=True, help="raw_pt_preflight_flags.csv")
    ap.add_argument("--overlay_root", required=True)
    ap.add_argument("--report", default="")
    ap.add_argument("--flags", nargs="+", default=["lig_sanitize_fail"], help="Preflight flags to attempt repairing.")
    ap.add_argument("--id_list", default="", help="Optional explicit IDs to intersect with flags_csv.")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--link_mode", choices=["symlink", "copy"], default="symlink")
    ap.add_argument("--use_obabel", type=int, default=1, choices=[0, 1])
    ap.add_argument("--obabel_cmd", default="obabel")
    ap.add_argument("--overwrite", type=int, default=0, choices=[0, 1])
    ap.add_argument("--progress_every", type=int, default=200)
    ap.add_argument("--verbose_success", type=int, default=0, choices=[0, 1])
    ap.add_argument("--verbose_fail", type=int, default=0, choices=[0, 1])
    args = ap.parse_args()

    _disable_rdkit_logging()
    input_root = Path(args.input_root).expanduser().resolve()
    flags_csv = Path(args.flags_csv).expanduser().resolve()
    overlay_root = Path(args.overlay_root).expanduser().resolve()
    overlay_root.mkdir(parents=True, exist_ok=True)

    ids = _read_failed_ids(flags_csv, set(args.flags))
    if str(args.id_list).strip():
        keep = {x.strip() for x in Path(args.id_list).read_text(encoding="utf-8").splitlines() if x.strip()}
        ids = [x for x in ids if x in keep]
    if int(args.limit) > 0:
        ids = ids[: int(args.limit)]

    rows: list[dict[str, Any]] = []
    ok_ids: list[str] = []
    fail_counter: Counter[str] = Counter()
    progress_every = max(1, int(args.progress_every))
    print(f"[REPAIR][START] ids={len(ids)} input={input_root} overlay={overlay_root}", flush=True)
    for i, cid in enumerate(ids, 1):
        raw_dir = input_root / cid
        out_dir = overlay_root / cid
        repaired = out_dir / "ligand.sdf"
        row: dict[str, Any] = {"id": cid, "ok": False, "reason": "", "src": "", "overlay_dir": str(out_dir)}
        try:
            if not raw_dir.is_dir():
                row["reason"] = "raw_dir_missing"
            else:
                src = _pick_ligand_sdf(raw_dir)
                row["src"] = str(src or "")
                if src is None:
                    row["reason"] = "ligand_sdf_missing"
                elif repaired.exists() and not int(args.overwrite):
                    ok, msg = _is_training_compatible_sdf(repaired)
                    row["ok"] = bool(ok)
                    row["reason"] = "existing_ok" if ok else f"existing_bad:{msg}"
                else:
                    ok, reason = _repair_one(src, repaired, obabel_cmd=str(args.obabel_cmd), use_obabel=bool(args.use_obabel))
                    row["ok"] = bool(ok)
                    row["reason"] = reason
                if row["ok"]:
                    _materialize_overlay_sample(raw_dir, out_dir, repaired, str(args.link_mode))
                    ok_ids.append(cid)
        except Exception as e:
            row["ok"] = False
            row["reason"] = f"{type(e).__name__}:{str(e)[:200]}"
        rows.append(row)
        if row["ok"]:
            if int(args.verbose_success):
                print(f"[REPAIR][OK] {cid} method={row['reason']}", flush=True)
        else:
            fail_counter[str(row["reason"])] += 1
            if int(args.verbose_fail):
                print(f"[REPAIR][FAIL] {cid} reason={row['reason']}", flush=True)
        if i % progress_every == 0 or i == len(ids):
            top_fail = ", ".join(f"{k}={v}" for k, v in fail_counter.most_common(5))
            suffix = f" top_fail=[{top_fail}]" if top_fail else ""
            print(f"[REPAIR][PROGRESS] {i}/{len(ids)} ok={len(ok_ids)} fail={len(rows)-len(ok_ids)}{suffix}", flush=True)

    (overlay_root / "repaired_ok_ids.txt").write_text("\n".join(ok_ids) + ("\n" if ok_ids else ""), encoding="utf-8")
    payload = {
        "input_root": str(input_root),
        "flags_csv": str(flags_csv),
        "overlay_root": str(overlay_root),
        "n_total": len(rows),
        "n_ok": len(ok_ids),
        "n_fail": len(rows) - len(ok_ids),
        "ok_ids_file": str(overlay_root / "repaired_ok_ids.txt"),
        "rows": rows,
    }
    report = Path(args.report).expanduser().resolve() if str(args.report).strip() else (overlay_root / "repair_report.json")
    report.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: payload[k] for k in ("overlay_root", "n_total", "n_ok", "n_fail", "ok_ids_file")}, indent=2, ensure_ascii=False), flush=True)
    if not ok_ids:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
