#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Prepare Apo2Mol / Apo2Mo into APObind-style 3-file dataset.

Expected input default, if this script is placed in:
  /home/dataset-local/data_local/wuzheyu/datasets/raw/

Input:
  /home/dataset-local/data_local/wuzheyu/datasets/raw/Apo2Mo/

Each raw sample folder is expected to contain:
  receptor_apo_prot.pdb
  receptor_holo_prot.pdb
  receptor_apo_pocket10.pdb      # checked only if --require-pocket is set
  receptor_holo_pocket10.pdb     # checked only if --require-pocket is set
  exactly one *.sdf, e.g. 1.M.sdf

Output:
  /home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/Apo2Mol_clean_obabel/
    <sample_id>/
      apo.pdb
      holo.pdb
      ligand.sdf
    manifest.csv
    failed_ids.csv
    valid_ids.txt
    processing_summary.json
    README.md

Ligand policy:
  - read original ligand by RDKit sanitize=False to preserve atom coordinates;
  - write atom symbols + coordinates to XYZ;
  - use OpenBabel to re-perceive bonds and write SDF;
  - final SDF must be RDKit sanitize=False readable;
  - atom count, atom order, and coordinates must remain unchanged within --coord-tol;
  - sanitize=True is recorded but NOT required.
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
    print("[FATAL] RDKit import failed. Please run inside your docking conda env.", file=sys.stderr)
    print(str(e), file=sys.stderr)
    sys.exit(1)


WATER_RESN = {"HOH", "WAT", "DOD", "H2O", "TIP", "TIP3", "SOL"}


def is_finite_conformer(mol: Chem.Mol) -> bool:
    if mol is None or mol.GetNumAtoms() <= 0 or mol.GetNumConformers() <= 0:
        return False
    conf = mol.GetConformer()
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        if not (math.isfinite(p.x) and math.isfinite(p.y) and math.isfinite(p.z)):
            return False
    return True


def read_sdf(path: Path, sanitize: bool) -> Tuple[Optional[Chem.Mol], str]:
    try:
        suppl = Chem.SDMolSupplier(
            str(path),
            sanitize=sanitize,
            removeHs=False,
            strictParsing=False,
        )
        if len(suppl) == 0:
            return None, "empty_supplier"
        mol = suppl[0]
        if mol is None:
            return None, "mol_none"
        if not is_finite_conformer(mol):
            return None, "invalid_or_no_conformer"
        return mol, "ok"
    except Exception as e:
        return None, f"{type(e).__name__}: {str(e)[:300]}"


def mol_elements_and_coords(mol: Chem.Mol) -> Tuple[List[str], List[Tuple[float, float, float]]]:
    conf = mol.GetConformer()
    elems: List[str] = []
    coords: List[Tuple[float, float, float]] = []
    for i, atom in enumerate(mol.GetAtoms()):
        p = conf.GetAtomPosition(i)
        elems.append(atom.GetSymbol())
        coords.append((float(p.x), float(p.y), float(p.z)))
    return elems, coords


def max_coord_delta(coords_a: List[Tuple[float, float, float]], coords_b: List[Tuple[float, float, float]]) -> float:
    if len(coords_a) != len(coords_b):
        return float("inf")
    mx = 0.0
    for a, b in zip(coords_a, coords_b):
        d = math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)
        if d > mx:
            mx = d
    return mx


def write_xyz(elems: List[str], coords: List[Tuple[float, float, float]], out_xyz: Path, title: str) -> None:
    with out_xyz.open("w") as f:
        f.write(f"{len(elems)}\n")
        f.write(f"{title}\n")
        for e, (x, y, z) in zip(elems, coords):
            f.write(f"{e:>2s} {x:.8f} {y:.8f} {z:.8f}\n")


def run_obabel_xyz_to_sdf(obabel_bin: str, xyz: Path, sdf: Path, timeout: int = 120) -> Tuple[bool, str]:
    cmd = [obabel_bin, "-ixyz", str(xyz), "-osdf", "-O", str(sdf)]
    try:
        p = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
        )
        msg = (p.stderr or p.stdout or "").strip()[:800]
        if p.returncode != 0:
            return False, msg
        if not sdf.exists() or sdf.stat().st_size == 0:
            return False, "obabel_output_missing_or_empty"
        return True, msg
    except Exception as e:
        return False, f"{type(e).__name__}: {str(e)[:500]}"


def prepare_ligand_obabel(src_sdf: Path, tmp_sample: Path, cid: str, obabel_bin: str, coord_tol: float) -> Tuple[bool, Dict[str, object]]:
    info: Dict[str, object] = {
        "ligand_source": str(src_sdf),
        "ligand_method": "openbabel_xyz_reperceive_bonds_coord_locked",
        "ligand_atoms": "",
        "ligand_bonds": "",
        "ligand_sanitize_true_ok": "",
        "ligand_max_coord_delta": "",
        "ligand_error": "",
    }

    mol0, err0 = read_sdf(src_sdf, sanitize=False)
    if mol0 is None:
        info["ligand_error"] = f"original_sanitize_false_read_failed: {err0}"
        return False, info

    elems0, coords0 = mol_elements_and_coords(mol0)
    xyz = tmp_sample / "ligand.xyz"
    ob_sdf = tmp_sample / "ligand_obabel.sdf"
    write_xyz(elems0, coords0, xyz, cid)

    ok, msg = run_obabel_xyz_to_sdf(obabel_bin, xyz, ob_sdf)
    if not ok:
        info["ligand_error"] = f"obabel_xyz_to_sdf_failed: {msg}"
        return False, info

    mol1, err1 = read_sdf(ob_sdf, sanitize=False)
    if mol1 is None:
        info["ligand_error"] = f"obabel_sdf_sanitize_false_read_failed: {err1}"
        return False, info

    elems1, coords1 = mol_elements_and_coords(mol1)
    if elems1 != elems0:
        info["ligand_error"] = f"atom_order_or_element_changed: original={elems0[:20]} obabel={elems1[:20]}"
        return False, info

    delta = max_coord_delta(coords0, coords1)
    info["ligand_max_coord_delta"] = f"{delta:.8g}"
    if delta > coord_tol:
        info["ligand_error"] = f"coord_changed_too_much: max_delta={delta:.8g}, tol={coord_tol}"
        return False, info

    # Check strict sanitize only as metadata; not a filtering criterion.
    mol_strict, _ = read_sdf(ob_sdf, sanitize=True)
    info["ligand_sanitize_true_ok"] = int(mol_strict is not None)
    info["ligand_atoms"] = mol1.GetNumAtoms()
    info["ligand_bonds"] = mol1.GetNumBonds()

    out_lig = tmp_sample / "ligand.sdf"
    shutil.copy2(ob_sdf, out_lig)
    return True, info


def clean_pdb(
    src_pdb: Path,
    out_pdb: Path,
    drop_nonwater_hetatm: bool = False,
    keep_first_model_only: bool = True,
) -> Tuple[bool, Dict[str, object]]:
    info: Dict[str, object] = {
        "source": str(src_pdb),
        "atom_lines": 0,
        "hetatm_lines": 0,
        "ter_lines": 0,
        "dropped_water": 0,
        "dropped_altloc": 0,
        "dropped_nonwater_hetatm": 0,
        "protein_atom_lines": 0,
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

                if keep_first_model_only and rec == "MODEL":
                    if not model_seen:
                        model_seen = True
                        in_first_model = True
                        continue
                    break

                if keep_first_model_only and rec == "ENDMDL":
                    if model_seen and in_first_model:
                        break
                    continue

                if keep_first_model_only and model_seen and not in_first_model:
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
                    info["protein_atom_lines"] += 1
                elif rec == "HETATM":
                    info["hetatm_lines"] += 1

        if info["protein_atom_lines"] <= 0:
            info["error"] = "no_protein_ATOM_lines_after_cleaning"
            return False, info

        out_pdb.parent.mkdir(parents=True, exist_ok=True)
        with out_pdb.open("w") as f:
            f.writelines(lines_out)
            f.write("END\n")

        if not out_pdb.exists() or out_pdb.stat().st_size == 0:
            info["error"] = "output_empty"
            return False, info

        return True, info

    except Exception as e:
        info["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        return False, info


def process_one_sample(
    cid: str,
    src_dir: Path,
    out_root: Path,
    obabel_bin: str,
    coord_tol: float,
    overwrite: bool,
    drop_nonwater_hetatm: bool,
    require_pocket: bool,
) -> Tuple[bool, Dict[str, object]]:
    src_apo = src_dir / "receptor_apo_prot.pdb"
    src_holo = src_dir / "receptor_holo_prot.pdb"
    src_apo_pocket = src_dir / "receptor_apo_pocket10.pdb"
    src_holo_pocket = src_dir / "receptor_holo_pocket10.pdb"
    sdfs = sorted(src_dir.glob("*.sdf"))
    src_lig = sdfs[0] if len(sdfs) == 1 else None

    record: Dict[str, object] = {
        "id": cid,
        "sample_dir": str(out_root / cid),
        "apo_source": str(src_apo),
        "holo_source": str(src_holo),
        "apo_pocket_source": str(src_apo_pocket),
        "holo_pocket_source": str(src_holo_pocket),
        "ligand_source": str(src_lig) if src_lig else "",
        "ligand_original_name": src_lig.name if src_lig else "",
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
        record["status"] = "failed"
        record["reason"] = "missing_receptor_apo_prot"
        return False, record
    if not src_holo.exists():
        record["status"] = "failed"
        record["reason"] = "missing_receptor_holo_prot"
        return False, record
    if require_pocket and not src_apo_pocket.exists():
        record["status"] = "failed"
        record["reason"] = "missing_receptor_apo_pocket10"
        return False, record
    if require_pocket and not src_holo_pocket.exists():
        record["status"] = "failed"
        record["reason"] = "missing_receptor_holo_pocket10"
        return False, record
    if len(sdfs) == 0:
        record["status"] = "failed"
        record["reason"] = "missing_ligand_sdf"
        return False, record
    if len(sdfs) > 1:
        record["status"] = "failed"
        record["reason"] = "multiple_ligand_sdf: " + ";".join(p.name for p in sdfs)
        return False, record

    sample_out = out_root / cid
    if sample_out.exists() and not overwrite:
        if all((sample_out / fn).exists() for fn in ["apo.pdb", "holo.pdb", "ligand.sdf"]):
            record["status"] = "skipped_existing"
            record["reason"] = "already_exists"
            return True, record
        record["status"] = "failed"
        record["reason"] = "output_exists_but_incomplete_use_overwrite_or_fresh"
        return False, record

    tmp_parent = out_root / ".tmp_work"
    tmp_parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=f"{cid}_", dir=str(tmp_parent)) as td:
        tmp_dir = Path(td)
        tmp_sample = tmp_dir / cid
        tmp_sample.mkdir(parents=True, exist_ok=True)

        ok_apo, apo_info = clean_pdb(
            src_apo,
            tmp_sample / "apo.pdb",
            drop_nonwater_hetatm=drop_nonwater_hetatm,
        )
        if not ok_apo:
            record["status"] = "failed"
            record["reason"] = f"apo_clean_failed: {apo_info.get('error', '')}"
            return False, record

        ok_holo, holo_info = clean_pdb(
            src_holo,
            tmp_sample / "holo.pdb",
            drop_nonwater_hetatm=drop_nonwater_hetatm,
        )
        if not ok_holo:
            record["status"] = "failed"
            record["reason"] = f"holo_clean_failed: {holo_info.get('error', '')}"
            return False, record

        assert src_lig is not None
        ok_lig, lig_info = prepare_ligand_obabel(
            src_lig,
            tmp_sample,
            cid,
            obabel_bin=obabel_bin,
            coord_tol=coord_tol,
        )
        if not ok_lig:
            record["status"] = "failed"
            record["reason"] = f"ligand_obabel_failed: {lig_info.get('ligand_error', '')}"
            return False, record

        for fn in ["apo.pdb", "holo.pdb", "ligand.sdf"]:
            fp = tmp_sample / fn
            if not fp.exists() or fp.stat().st_size == 0:
                record["status"] = "failed"
                record["reason"] = f"final_file_missing_or_empty: {fn}"
                return False, record

        if sample_out.exists():
            shutil.rmtree(sample_out)
        shutil.move(str(tmp_sample), str(sample_out))

        record["apo_atom_lines"] = apo_info.get("atom_lines", "")
        record["apo_hetatm_lines"] = apo_info.get("hetatm_lines", "")
        record["holo_atom_lines"] = holo_info.get("atom_lines", "")
        record["holo_hetatm_lines"] = holo_info.get("hetatm_lines", "")
        record["ligand_method"] = lig_info.get("ligand_method", "")
        record["ligand_atoms"] = lig_info.get("ligand_atoms", "")
        record["ligand_bonds"] = lig_info.get("ligand_bonds", "")
        record["ligand_sanitize_true_ok"] = lig_info.get("ligand_sanitize_true_ok", "")
        record["ligand_max_coord_delta"] = lig_info.get("ligand_max_coord_delta", "")
        record["status"] = "valid"
        record["reason"] = ""
        return True, record


def write_outputs(out_root: Path, valid_records: List[Dict[str, object]], failed_records: List[Dict[str, object]], summary: Dict[str, object]) -> None:
    fields = [
        "id",
        "sample_dir",
        "apo_source",
        "holo_source",
        "apo_pocket_source",
        "holo_pocket_source",
        "ligand_source",
        "ligand_original_name",
        "ligand_method",
        "ligand_atoms",
        "ligand_bonds",
        "ligand_sanitize_true_ok",
        "ligand_max_coord_delta",
        "apo_atom_lines",
        "apo_hetatm_lines",
        "holo_atom_lines",
        "holo_hetatm_lines",
        "status",
        "reason",
    ]

    with (out_root / "manifest.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in valid_records:
            writer.writerow({k: r.get(k, "") for k in fields})

    with (out_root / "failed_ids.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in failed_records:
            writer.writerow({k: r.get(k, "") for k in fields})

    with (out_root / "valid_ids.txt").open("w") as f:
        for r in valid_records:
            f.write(str(r["id"]) + "\n")

    with (out_root / "processing_summary.json").open("w") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    readme = f"""# Apo2Mol_clean_obabel

Generated from local raw Apo2Mo directory.

Each valid sample folder directly contains exactly three files:

```text
<sample_id>/
  apo.pdb
  holo.pdb
  ligand.sdf
```

## File mapping

- `apo.pdb`  <- `receptor_apo_prot.pdb`
- `holo.pdb` <- `receptor_holo_prot.pdb`
- `ligand.sdf` <- the only raw `*.sdf` file in the sample folder, converted through OpenBabel from XYZ to re-perceive bonds while preserving atom order and coordinates.

Pocket files are not copied into sample folders, but their original paths are recorded in `manifest.csv`.

## Ligand policy

The final `ligand.sdf` is required to:

- be RDKit `sanitize=False` readable;
- keep the same atom count and element order as the original SDF;
- keep coordinates unchanged within the configured tolerance;
- record whether RDKit `sanitize=True` succeeds, without requiring it.

## Summary

```json
{json.dumps(summary, indent=2, ensure_ascii=False)}
```
"""
    (out_root / "README.md").write_text(readme)


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    default_src = script_dir / "Apo2Mo"
    default_out = script_dir.parent / "aigen_doocking" / "Apo2Mol_clean_obabel"

    parser = argparse.ArgumentParser()
    parser.add_argument("--src-root", type=Path, default=default_src)
    parser.add_argument("--out-root", type=Path, default=default_out)
    parser.add_argument("--fresh", action="store_true", help="remove output directory before processing")
    parser.add_argument("--overwrite", action="store_true", help="overwrite existing sample folders")
    parser.add_argument("--max-samples", type=int, default=0, help="debug only; 0 means all")
    parser.add_argument("--coord-tol", type=float, default=1e-3, help="maximum allowed coordinate drift after OpenBabel conversion")
    parser.add_argument("--drop-nonwater-hetatm", action="store_true", help="drop all non-water HETATM in apo/holo PDB")
    parser.add_argument("--require-pocket", action="store_true", help="also require receptor_apo_pocket10.pdb and receptor_holo_pocket10.pdb to exist")
    parser.add_argument("--progress-every", type=int, default=500)
    args = parser.parse_args()

    src_root: Path = args.src_root
    out_root: Path = args.out_root

    if not src_root.exists():
        print(f"[FATAL] source root not found: {src_root}", file=sys.stderr)
        sys.exit(1)

    obabel_bin = shutil.which("obabel")
    if not obabel_bin:
        print("[FATAL] OpenBabel executable 'obabel' not found in PATH.", file=sys.stderr)
        print("Please activate the docking environment or install OpenBabel.", file=sys.stderr)
        sys.exit(1)

    if args.fresh and out_root.exists():
        if "aigen_doocking" not in str(out_root):
            print(f"[FATAL] refusing to remove suspicious out-root: {out_root}", file=sys.stderr)
            sys.exit(1)
        shutil.rmtree(out_root)

    out_root.mkdir(parents=True, exist_ok=True)

    sample_dirs = [p for p in sorted(src_root.iterdir()) if p.is_dir()]
    if args.max_samples and args.max_samples > 0:
        sample_dirs = sample_dirs[: args.max_samples]

    counters: Dict[str, int] = {
        "source_total_dirs_seen": len(sample_dirs),
        "valid_total": 0,
        "failed_total": 0,
        "missing_receptor_apo_prot": 0,
        "missing_receptor_holo_prot": 0,
        "missing_receptor_apo_pocket10": 0,
        "missing_receptor_holo_pocket10": 0,
        "missing_ligand_sdf": 0,
        "multiple_ligand_sdf": 0,
        "apo_clean_failed": 0,
        "holo_clean_failed": 0,
        "ligand_obabel_failed": 0,
        "ligand_sanitize_true_ok": 0,
        "ligand_sanitize_true_not_ok": 0,
        "other_failed": 0,
    }

    valid_records: List[Dict[str, object]] = []
    failed_records: List[Dict[str, object]] = []

    print("=== Apo2Mol OpenBabel coordinate-preserving preparation ===")
    print("src_root:", src_root)
    print("out_root:", out_root)
    print("obabel:", obabel_bin)
    print("coord_tol:", args.coord_tol)
    print("fresh:", args.fresh)
    print("overwrite:", args.overwrite)
    print("drop_nonwater_hetatm:", args.drop_nonwater_hetatm)
    print("require_pocket:", args.require_pocket)
    print("samples:", len(sample_dirs))
    print()

    for i, src_dir in enumerate(sample_dirs, start=1):
        cid = src_dir.name
        ok, rec = process_one_sample(
            cid=cid,
            src_dir=src_dir,
            out_root=out_root,
            obabel_bin=obabel_bin,
            coord_tol=args.coord_tol,
            overwrite=(args.overwrite or args.fresh),
            drop_nonwater_hetatm=args.drop_nonwater_hetatm,
            require_pocket=args.require_pocket,
        )

        if ok and rec.get("status") in {"valid", "skipped_existing"}:
            valid_records.append(rec)
            counters["valid_total"] += 1
            if int(rec.get("ligand_sanitize_true_ok") or 0) == 1:
                counters["ligand_sanitize_true_ok"] += 1
            else:
                counters["ligand_sanitize_true_not_ok"] += 1
        else:
            failed_records.append(rec)
            counters["failed_total"] += 1
            reason = str(rec.get("reason", ""))
            if reason.startswith("missing_receptor_apo_prot"):
                counters["missing_receptor_apo_prot"] += 1
            elif reason.startswith("missing_receptor_holo_prot"):
                counters["missing_receptor_holo_prot"] += 1
            elif reason.startswith("missing_receptor_apo_pocket10"):
                counters["missing_receptor_apo_pocket10"] += 1
            elif reason.startswith("missing_receptor_holo_pocket10"):
                counters["missing_receptor_holo_pocket10"] += 1
            elif reason.startswith("missing_ligand_sdf"):
                counters["missing_ligand_sdf"] += 1
            elif reason.startswith("multiple_ligand_sdf"):
                counters["multiple_ligand_sdf"] += 1
            elif reason.startswith("apo_clean_failed"):
                counters["apo_clean_failed"] += 1
            elif reason.startswith("holo_clean_failed"):
                counters["holo_clean_failed"] += 1
            elif reason.startswith("ligand_obabel_failed"):
                counters["ligand_obabel_failed"] += 1
            else:
                counters["other_failed"] += 1

        if i % args.progress_every == 0 or i == len(sample_dirs):
            print(
                f"[{i}/{len(sample_dirs)}] "
                f"valid={counters['valid_total']} "
                f"failed={counters['failed_total']} "
                f"san_ok={counters['ligand_sanitize_true_ok']} "
                f"san_bad={counters['ligand_sanitize_true_not_ok']}"
            )

    tmp_work = out_root / ".tmp_work"
    if tmp_work.exists():
        shutil.rmtree(tmp_work)

    summary: Dict[str, object] = {
        "source_root": str(src_root),
        "output_root": str(out_root),
        "obabel_path": obabel_bin,
        "coord_tol": args.coord_tol,
        "drop_nonwater_hetatm": bool(args.drop_nonwater_hetatm),
        "require_pocket": bool(args.require_pocket),
        **counters,
    }

    write_outputs(out_root, valid_records, failed_records, summary)

    print()
    print("=== DONE ===")
    print("valid_total:", counters["valid_total"])
    print("failed_total:", counters["failed_total"])
    print("output:", out_root)
    print("summary:", out_root / "processing_summary.json")


if __name__ == "__main__":
    main()
