#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Prepare APObind_v3 clean dataset using OpenBabel ligand bond re-perception.

Input default, when this script is placed in datasets/raw:
  /home/dataset-local/data_local/wuzheyu/datasets/raw/apobind_v3/v2019-other-PL

Output default:
  /home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/APObind_v3_clean_obabel

Each valid sample folder directly contains exactly:
  apo.pdb
  holo.pdb
  ligand.sdf

Protein rule:
  apo.pdb  <- *_apo_added.pdb, waters removed, primary altloc kept
  holo.pdb <- prefer *_protein_nowat.pdb; if missing, use *_protein.pdb and remove waters

Ligand rule:
  1. Read original *_ligand.sdf with RDKit sanitize=False.
  2. Extract atom symbols and original 3D coordinates.
  3. Write temporary XYZ with no bonds.
  4. Run OpenBabel: XYZ -> SDF, forcing bond re-perception from coordinates.
  5. Read OpenBabel SDF with RDKit sanitize=False.
  6. Accept only if atom count, atom order, and coordinates are unchanged within tolerance.

This script does NOT require RDKit sanitize=True for final ligand.
It prioritizes coordinate preservation and OpenBabel-perceived bond table.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
except Exception as e:
    print("[FATAL] RDKit import failed. Run inside your docking conda env.", file=sys.stderr)
    print(str(e), file=sys.stderr)
    sys.exit(1)


WATER_RESN = {"HOH", "WAT", "DOD", "H2O", "TIP", "TIP3", "SOL"}


def read_ligand_nosanitize(path: Path) -> Tuple[Optional[Chem.Mol], str]:
    try:
        suppl = Chem.SDMolSupplier(str(path), sanitize=False, removeHs=False, strictParsing=False)
        if len(suppl) == 0:
            return None, "empty_supplier"
        mol = suppl[0]
        if mol is None:
            return None, "mol_none"
        if mol.GetNumAtoms() <= 0:
            return None, "zero_atoms"
        if mol.GetNumConformers() <= 0:
            return None, "no_conformer"
        conf = mol.GetConformer()
        for i in range(mol.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            if not (math.isfinite(p.x) and math.isfinite(p.y) and math.isfinite(p.z)):
                return None, "non_finite_coordinate"
        return mol, "ok"
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:300]}"


def ligand_signature(mol: Chem.Mol) -> Tuple[List[str], List[Tuple[float, float, float]]]:
    conf = mol.GetConformer()
    symbols = []
    coords = []
    for i, atom in enumerate(mol.GetAtoms()):
        p = conf.GetAtomPosition(i)
        symbols.append(atom.GetSymbol())
        coords.append((float(p.x), float(p.y), float(p.z)))
    return symbols, coords


def max_coord_delta(coords_a: List[Tuple[float, float, float]], coords_b: List[Tuple[float, float, float]]) -> float:
    if len(coords_a) != len(coords_b):
        return float("inf")
    max_d = 0.0
    for a, b in zip(coords_a, coords_b):
        d = math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)
        max_d = max(max_d, d)
    return max_d


def write_xyz(symbols: List[str], coords: List[Tuple[float, float, float]], xyz_path: Path, title: str) -> None:
    with xyz_path.open("w") as f:
        f.write(f"{len(symbols)}\n")
        f.write(f"{title}\n")
        for s, (x, y, z) in zip(symbols, coords):
            f.write(f"{s:2s} {x:.8f} {y:.8f} {z:.8f}\n")


def run_cmd(cmd: List[str], timeout: int = 120) -> Tuple[bool, str]:
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
        msg = ((p.stderr or "") + "\n" + (p.stdout or "")).strip()[:1000]
        return p.returncode == 0, msg
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:1000]}"


def clean_pdb(src_pdb: Path, out_pdb: Path, drop_nonwater_hetatm: bool = False) -> Tuple[bool, Dict[str, object]]:
    info: Dict[str, object] = {
        "source": str(src_pdb),
        "atom_lines": 0,
        "hetatm_lines": 0,
        "ter_lines": 0,
        "dropped_water": 0,
        "dropped_altloc": 0,
        "dropped_nonwater_hetatm": 0,
        "error": "",
    }
    if not src_pdb.exists():
        info["error"] = "source_missing"
        return False, info

    lines_out: List[str] = []
    model_seen = False
    in_first_model = False

    try:
        with src_pdb.open("r", errors="ignore") as f:
            for raw in f:
                line = raw.rstrip("\n\r")
                rec = line[:6].strip()

                if rec == "MODEL":
                    if not model_seen:
                        model_seen = True
                        in_first_model = True
                        continue
                    break
                if rec == "ENDMDL":
                    if model_seen and in_first_model:
                        break
                    continue

                if rec not in {"ATOM", "HETATM", "TER"}:
                    continue
                if rec == "TER":
                    lines_out.append("TER\n")
                    info["ter_lines"] += 1
                    continue
                if len(line) < 54:
                    continue

                resn = line[17:20].strip().upper()
                if resn in WATER_RESN:
                    info["dropped_water"] += 1
                    continue
                if rec == "HETATM" and drop_nonwater_hetatm:
                    info["dropped_nonwater_hetatm"] += 1
                    continue

                altloc = line[16].strip() if len(line) > 16 else ""
                if altloc not in {"", "A", "1"}:
                    info["dropped_altloc"] += 1
                    continue
                if altloc in {"A", "1"}:
                    line = line[:16] + " " + line[17:]

                lines_out.append(line + "\n")
                if rec == "ATOM":
                    info["atom_lines"] += 1
                elif rec == "HETATM":
                    info["hetatm_lines"] += 1

        if int(info["atom_lines"]) <= 0:
            info["error"] = "no_ATOM_lines_after_cleaning"
            return False, info

        out_pdb.parent.mkdir(parents=True, exist_ok=True)
        with out_pdb.open("w") as f:
            f.writelines(lines_out)
            f.write("END\n")
        return True, info
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        return False, info


def prepare_ligand_obabel(
    src_sdf: Path,
    out_sdf: Path,
    cid: str,
    obabel_bin: str,
    coord_tol: float,
    keep_obabel_sdf_if_coord_ok: bool = True,
) -> Tuple[bool, Dict[str, object]]:
    info: Dict[str, object] = {
        "ligand_source": str(src_sdf),
        "ligand_method": "openbabel_xyz_reperceive_bonds",
        "ligand_atoms": "",
        "ligand_bonds": "",
        "ligand_sanitize_true_ok": "",
        "ligand_max_coord_delta": "",
        "ligand_error": "",
    }

    mol0, err0 = read_ligand_nosanitize(src_sdf)
    if mol0 is None:
        info["ligand_error"] = f"original_sdf_nosanitize_read_failed: {err0}"
        return False, info

    symbols0, coords0 = ligand_signature(mol0)

    with tempfile.TemporaryDirectory(prefix=f"lig_{cid}_") as td:
        tmp = Path(td)
        xyz = tmp / f"{cid}.xyz"
        ob_sdf = tmp / f"{cid}.obabel.sdf"
        write_xyz(symbols0, coords0, xyz, cid)

        # XYZ has no bond table, so OpenBabel must perceive connectivity/bond orders from coordinates.
        cmd = [obabel_bin, "-ixyz", str(xyz), "-osdf", "-O", str(ob_sdf)]
        ok, msg = run_cmd(cmd)
        if not ok or not ob_sdf.exists() or ob_sdf.stat().st_size == 0:
            info["ligand_error"] = f"obabel_xyz_to_sdf_failed: {msg}"
            return False, info

        mol1, err1 = read_ligand_nosanitize(ob_sdf)
        if mol1 is None:
            info["ligand_error"] = f"obabel_sdf_nosanitize_read_failed: {err1}"
            return False, info

        symbols1, coords1 = ligand_signature(mol1)
        if symbols0 != symbols1:
            info["ligand_error"] = "atom_symbol_order_changed_after_obabel"
            info["ligand_atoms"] = mol1.GetNumAtoms()
            info["ligand_bonds"] = mol1.GetNumBonds()
            return False, info

        delta = max_coord_delta(coords0, coords1)
        info["ligand_max_coord_delta"] = f"{delta:.8g}"
        if delta > coord_tol:
            info["ligand_error"] = f"coordinate_changed_after_obabel: max_delta={delta:.8g}, tol={coord_tol}"
            return False, info

        # Check sanitize=True as metadata only. Do not require it.
        try:
            suppl = Chem.SDMolSupplier(str(ob_sdf), sanitize=True, removeHs=False, strictParsing=True)
            m_san = suppl[0] if len(suppl) else None
            info["ligand_sanitize_true_ok"] = bool(m_san is not None and m_san.GetNumAtoms() > 0)
        except Exception:
            info["ligand_sanitize_true_ok"] = False

        out_sdf.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ob_sdf, out_sdf)

        # Final validation.
        mol2, err2 = read_ligand_nosanitize(out_sdf)
        if mol2 is None:
            info["ligand_error"] = f"final_sdf_nosanitize_read_failed: {err2}"
            return False, info
        symbols2, coords2 = ligand_signature(mol2)
        if symbols0 != symbols2:
            info["ligand_error"] = "final_atom_symbol_order_changed"
            return False, info
        delta2 = max_coord_delta(coords0, coords2)
        info["ligand_max_coord_delta"] = f"{delta2:.8g}"
        if delta2 > coord_tol:
            info["ligand_error"] = f"final_coordinate_changed: max_delta={delta2:.8g}, tol={coord_tol}"
            return False, info

        info["ligand_atoms"] = mol2.GetNumAtoms()
        info["ligand_bonds"] = mol2.GetNumBonds()
        return True, info


def process_one(
    cid: str,
    src_dir: Path,
    out_root: Path,
    obabel_bin: str,
    overwrite: bool,
    coord_tol: float,
    drop_nonwater_hetatm: bool,
) -> Tuple[bool, Dict[str, object]]:
    src_apo = src_dir / f"{cid}_apo_added.pdb"
    src_holo_nowat = src_dir / f"{cid}_protein_nowat.pdb"
    src_holo_raw = src_dir / f"{cid}_protein.pdb"
    src_lig = src_dir / f"{cid}_ligand.sdf"

    rec: Dict[str, object] = {
        "id": cid,
        "sample_dir": str(out_root / cid),
        "apo_source": str(src_apo),
        "holo_source": "",
        "holo_source_type": "",
        "ligand_source": str(src_lig),
        "ligand_method": "",
        "ligand_atoms": "",
        "ligand_bonds": "",
        "ligand_sanitize_true_ok": "",
        "ligand_max_coord_delta": "",
        "apo_atom_lines": "",
        "apo_hetatm_lines": "",
        "holo_atom_lines": "",
        "holo_hetatm_lines": "",
        "status": "",
        "reason": "",
    }

    if not src_apo.exists():
        rec["status"] = "failed"
        rec["reason"] = "missing_apo_added"
        return False, rec
    if not src_lig.exists():
        rec["status"] = "failed"
        rec["reason"] = "missing_ligand"
        return False, rec
    if src_holo_nowat.exists():
        src_holo = src_holo_nowat
        rec["holo_source_type"] = "protein_nowat"
    elif src_holo_raw.exists():
        src_holo = src_holo_raw
        rec["holo_source_type"] = "protein_raw_remove_water"
    else:
        rec["status"] = "failed"
        rec["reason"] = "missing_holo_protein"
        return False, rec
    rec["holo_source"] = str(src_holo)

    sample_out = out_root / cid
    if sample_out.exists() and overwrite:
        shutil.rmtree(sample_out)
    if sample_out.exists() and not overwrite:
        if all((sample_out / x).exists() for x in ["apo.pdb", "holo.pdb", "ligand.sdf"]):
            rec["status"] = "skipped_existing"
            rec["reason"] = "already_exists"
            return True, rec
        rec["status"] = "failed"
        rec["reason"] = "output_exists_but_incomplete_use_overwrite"
        return False, rec

    tmp_parent = out_root / ".tmp_work"
    tmp_parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"{cid}_", dir=str(tmp_parent)) as td:
        tmp_sample = Path(td) / cid
        tmp_sample.mkdir(parents=True, exist_ok=True)

        ok_apo, apo_info = clean_pdb(src_apo, tmp_sample / "apo.pdb", drop_nonwater_hetatm=drop_nonwater_hetatm)
        if not ok_apo:
            rec["status"] = "failed"
            rec["reason"] = f"apo_clean_failed: {apo_info.get('error', '')}"
            return False, rec

        ok_holo, holo_info = clean_pdb(src_holo, tmp_sample / "holo.pdb", drop_nonwater_hetatm=drop_nonwater_hetatm)
        if not ok_holo:
            rec["status"] = "failed"
            rec["reason"] = f"holo_clean_failed: {holo_info.get('error', '')}"
            return False, rec

        ok_lig, lig_info = prepare_ligand_obabel(
            src_lig,
            tmp_sample / "ligand.sdf",
            cid,
            obabel_bin=obabel_bin,
            coord_tol=coord_tol,
        )
        if not ok_lig:
            rec["status"] = "failed"
            rec["reason"] = f"ligand_obabel_failed: {lig_info.get('ligand_error', '')}"
            return False, rec

        for fn in ["apo.pdb", "holo.pdb", "ligand.sdf"]:
            fp = tmp_sample / fn
            if not fp.exists() or fp.stat().st_size == 0:
                rec["status"] = "failed"
                rec["reason"] = f"final_file_missing_or_empty: {fn}"
                return False, rec

        shutil.move(str(tmp_sample), str(sample_out))

        rec["ligand_method"] = lig_info.get("ligand_method", "")
        rec["ligand_atoms"] = lig_info.get("ligand_atoms", "")
        rec["ligand_bonds"] = lig_info.get("ligand_bonds", "")
        rec["ligand_sanitize_true_ok"] = lig_info.get("ligand_sanitize_true_ok", "")
        rec["ligand_max_coord_delta"] = lig_info.get("ligand_max_coord_delta", "")
        rec["apo_atom_lines"] = apo_info.get("atom_lines", "")
        rec["apo_hetatm_lines"] = apo_info.get("hetatm_lines", "")
        rec["holo_atom_lines"] = holo_info.get("atom_lines", "")
        rec["holo_hetatm_lines"] = holo_info.get("hetatm_lines", "")
        rec["status"] = "valid"
        rec["reason"] = ""
        return True, rec


def write_reports(out_root: Path, valid: List[Dict[str, object]], failed: List[Dict[str, object]], summary: Dict[str, object]) -> None:
    fields = [
        "id", "sample_dir", "apo_source", "holo_source", "holo_source_type", "ligand_source",
        "ligand_method", "ligand_atoms", "ligand_bonds", "ligand_sanitize_true_ok", "ligand_max_coord_delta",
        "apo_atom_lines", "apo_hetatm_lines", "holo_atom_lines", "holo_hetatm_lines", "status", "reason",
    ]
    with (out_root / "manifest.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in valid:
            w.writerow({k: r.get(k, "") for k in fields})
    with (out_root / "failed_ids.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in failed:
            w.writerow({k: r.get(k, "") for k in fields})
    with (out_root / "valid_ids.txt").open("w") as f:
        for r in valid:
            f.write(str(r["id"]) + "\n")
    with (out_root / "processing_summary.json").open("w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    readme = f"""# APObind_v3_clean_obabel

Generated from APObind_v3 with OpenBabel ligand bond re-perception.

Each valid folder directly contains:

```text
<id>/
  apo.pdb
  holo.pdb
  ligand.sdf
```

Ligand processing:

1. Original ligand SDF is read with RDKit sanitize=False.
2. Atom symbols and 3D coordinates are exported to XYZ without bonds.
3. OpenBabel converts XYZ to SDF and re-perceives connectivity/bond orders from coordinates.
4. The output ligand is accepted only if atom order and coordinates are unchanged within tolerance.
5. RDKit sanitize=True is recorded in manifest but is not required.

Summary:

```json
{json.dumps(summary, indent=2, ensure_ascii=False)}
```
"""
    (out_root / "README.md").write_text(readme)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    default_src = script_dir / "apobind_v3" / "v2019-other-PL"
    default_out = script_dir.parent / "aigen_doocking" / "APObind_v3_clean_obabel"

    ap = argparse.ArgumentParser()
    ap.add_argument("--src-root", type=Path, default=default_src)
    ap.add_argument("--out-root", type=Path, default=default_out)
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--coord-tol", type=float, default=1e-3, help="maximum allowed atom coordinate shift after OpenBabel")
    ap.add_argument("--drop-nonwater-hetatm", action="store_true")
    ap.add_argument("--progress-every", type=int, default=200)
    args = ap.parse_args()

    src_root = args.src_root
    out_root = args.out_root
    obabel = shutil.which("obabel")

    if not obabel:
        print("[FATAL] obabel not found in PATH. Activate docking env first.", file=sys.stderr)
        sys.exit(1)
    if not src_root.exists():
        print(f"[FATAL] source root not found: {src_root}", file=sys.stderr)
        sys.exit(1)

    if args.fresh and out_root.exists():
        if "aigen_doocking" not in str(out_root):
            print(f"[FATAL] refusing to remove suspicious out-root: {out_root}", file=sys.stderr)
            sys.exit(1)
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    dirs = [p for p in sorted(src_root.iterdir()) if p.is_dir()]
    if args.max_samples and args.max_samples > 0:
        dirs = dirs[: args.max_samples]

    print("=== APObind_v3 OpenBabel coordinate-preserving preparation ===")
    print("src_root:", src_root)
    print("out_root:", out_root)
    print("obabel:", obabel)
    print("coord_tol:", args.coord_tol)
    print("fresh:", args.fresh)
    print("overwrite:", args.overwrite)
    print("samples:", len(dirs))
    print()

    valid: List[Dict[str, object]] = []
    failed: List[Dict[str, object]] = []
    c = {
        "source_total_dirs_seen": len(dirs),
        "valid_total": 0,
        "failed_total": 0,
        "missing_apo_added": 0,
        "missing_ligand": 0,
        "missing_holo_protein": 0,
        "apo_clean_failed": 0,
        "holo_clean_failed": 0,
        "ligand_obabel_failed": 0,
        "holo_from_protein_nowat": 0,
        "holo_generated_from_protein_raw_remove_water": 0,
        "ligand_sanitize_true_ok": 0,
        "ligand_sanitize_true_not_ok": 0,
    }

    for i, d in enumerate(dirs, start=1):
        ok, rec = process_one(
            cid=d.name,
            src_dir=d,
            out_root=out_root,
            obabel_bin=obabel,
            overwrite=(args.overwrite or args.fresh),
            coord_tol=args.coord_tol,
            drop_nonwater_hetatm=args.drop_nonwater_hetatm,
        )
        if ok and rec.get("status") in {"valid", "skipped_existing"}:
            valid.append(rec)
            c["valid_total"] += 1
            if rec.get("holo_source_type") == "protein_nowat":
                c["holo_from_protein_nowat"] += 1
            elif rec.get("holo_source_type") == "protein_raw_remove_water":
                c["holo_generated_from_protein_raw_remove_water"] += 1
            if str(rec.get("ligand_sanitize_true_ok")) == "True":
                c["ligand_sanitize_true_ok"] += 1
            else:
                c["ligand_sanitize_true_not_ok"] += 1
        else:
            failed.append(rec)
            c["failed_total"] += 1
            reason = str(rec.get("reason", ""))
            if reason.startswith("missing_apo_added"):
                c["missing_apo_added"] += 1
            elif reason.startswith("missing_ligand"):
                c["missing_ligand"] += 1
            elif reason.startswith("missing_holo_protein"):
                c["missing_holo_protein"] += 1
            elif reason.startswith("apo_clean_failed"):
                c["apo_clean_failed"] += 1
            elif reason.startswith("holo_clean_failed"):
                c["holo_clean_failed"] += 1
            elif reason.startswith("ligand_obabel_failed"):
                c["ligand_obabel_failed"] += 1

        if i % args.progress_every == 0 or i == len(dirs):
            print(f"[{i}/{len(dirs)}] valid={c['valid_total']} failed={c['failed_total']} san_ok={c['ligand_sanitize_true_ok']} san_bad={c['ligand_sanitize_true_not_ok']}")

    tmp_work = out_root / ".tmp_work"
    if tmp_work.exists():
        shutil.rmtree(tmp_work)

    summary: Dict[str, object] = {
        "source_root": str(src_root),
        "output_root": str(out_root),
        "obabel_path": obabel,
        "coord_tol": args.coord_tol,
        "drop_nonwater_hetatm": bool(args.drop_nonwater_hetatm),
        **c,
    }
    write_reports(out_root, valid, failed, summary)

    print() 
    print("=== DONE ===")
    print("valid_total:", c["valid_total"])
    print("failed_total:", c["failed_total"])
    print("output:", out_root)
    print("summary:", out_root / "processing_summary.json")


if __name__ == "__main__":
    main()
