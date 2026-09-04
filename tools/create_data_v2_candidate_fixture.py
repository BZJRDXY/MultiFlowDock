#!/usr/bin/env python3
"""Create a small deterministic Data V2 candidate fixture tree.

This tool is test/audit-only. It does not write RAW or legacy project datasets;
the caller must choose a fresh output directory, preferably under the required
server task output root.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Geometry import Point3D

from multiflowdock.data_v2_candidate.identity import (
    canonical_json_bytes,
    canonical_tree_hash,
    sha256_file,
)


def _pdb_atom_line(serial: int, atom: str, res: str, chain: str, resseq: int, x: float, y: float, z: float, elem: str) -> str:
    return (
        f"ATOM  {serial:5d} {atom:^4s} {res:>3s} {chain:1s}{resseq:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{1.00:6.2f}{20.00:6.2f}          {elem:>2s}\n"
    )


def _write_protein(path: Path, residues: list[str], *, chain: str = "A", offset: float = 0.0) -> None:
    lines: list[str] = []
    serial = 1
    for i, res in enumerate(residues, start=1):
        base = offset + i * 3.8
        for atom, dx, elem in (("N", 0.0, "N"), ("CA", 1.2, "C"), ("C", 2.4, "C"), ("O", 3.0, "O"), ("CB", 1.2, "C")):
            lines.append(_pdb_atom_line(serial, atom, res, chain, i, base + dx, 0.0, 0.0, elem))
            serial += 1
    lines.append("END\n")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(lines), encoding="utf-8")


def _write_sdf(path: Path, smiles: str, *, stereo_2d: bool = False) -> None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(smiles)
    if stereo_2d:
        rdDepictor.Compute2DCoords(mol)
        Chem.WedgeMolBonds(mol, mol.GetConformer())
    else:
        conf = Chem.Conformer(mol.GetNumAtoms())
        for i in range(mol.GetNumAtoms()):
            conf.SetAtomPosition(i, Point3D(float(i) * 1.45, float(i % 2) * 0.2, float(i % 3) * 0.1))
        mol.AddConformer(conf)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()


def create_fixture(root: Path) -> dict[str, object]:
    if root.exists():
        raise FileExistsError(root)
    root.mkdir(parents=True)

    # Apo2Mol: one valid sample plus ambiguity and missing-source cases.
    a2_good = root / "apo2mol_raw" / "a2_good"
    _write_protein(a2_good / "receptor_apo_prot.pdb", ["ALA", "GLY", "SER"])
    _write_protein(a2_good / "receptor_holo_prot.pdb", ["ALA", "GLY", "SER"], offset=0.2)
    _write_sdf(a2_good / "ligand.sdf", "C[NH3+]")
    a2_amb = root / "apo2mol_raw" / "a2_ambiguous"
    _write_protein(a2_amb / "receptor_apo_prot.pdb", ["ALA"])
    _write_protein(a2_amb / "receptor_holo_prot.pdb", ["ALA"])
    _write_sdf(a2_amb / "one.sdf", "CC")
    _write_sdf(a2_amb / "two.sdf", "CO")
    a2_missing = root / "apo2mol_raw" / "a2_missing_holo"
    _write_protein(a2_missing / "receptor_apo_prot.pdb", ["ALA"])
    _write_sdf(a2_missing / "ligand.sdf", "CC")
    legacy_a2 = root / "apo2mol_legacy" / "a2_good"
    _write_sdf(legacy_a2 / "ligand.sdf", "CN")

    # APObind: explicit good sample, ambiguous holo, wrongly named ligand.
    b_good = root / "apobind_raw" / "1abc"
    _write_protein(b_good / "1abc_apo.pdb", ["ALA", "GLY", "SER"])
    _write_protein(b_good / "1abc_apo_added.pdb", ["ALA", "GLY", "SER"])
    _write_protein(b_good / "1abc_protein_nowat.pdb", ["ALA", "GLY", "SER"], offset=0.3)
    _write_sdf(b_good / "1abc_ligand.sdf", "CCO")
    b_amb = root / "apobind_raw" / "2abc"
    _write_protein(b_amb / "2abc_apo.pdb", ["ALA"])
    _write_protein(b_amb / "2abc_protein_nowat.pdb", ["ALA"])
    _write_protein(b_amb / "2abc_protein.pdb", ["ALA"])
    _write_sdf(b_amb / "2abc_ligand.sdf", "CC")
    b_wrong = root / "apobind_raw" / "3abc"
    _write_protein(b_wrong / "3abc_apo.pdb", ["ALA"])
    _write_protein(b_wrong / "3abc_protein_nowat.pdb", ["ALA"])
    _write_sdf(b_wrong / "not_the_target.sdf", "CC")
    legacy_b = root / "apobind_legacy" / "1abc"
    _write_sdf(legacy_b / "ligand.sdf", "CCO")

    authority = root / "authority"
    authority.mkdir()
    entry = authority / "1abc.cif"
    entry.write_text(
        """data_1abc
loop_
_entity.id
_entity.type
1 polymer
2 non-polymer
loop_
_pdbx_entity_nonpoly.entity_id
_pdbx_entity_nonpoly.name
_pdbx_entity_nonpoly.comp_id
2 'TEST LIGAND' LIG
loop_
_struct_asym.id
_struct_asym.entity_id
A 1
X 2
loop_
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_comp_id
_atom_site.label_atom_id
_atom_site.type_symbol
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
X 2 LIG C1 C 0.0 0.0 0.0
X 2 LIG C2 C 1.45 0.2 0.1
X 2 LIG O1 O 2.90 0.0 0.2
""",
        encoding="utf-8",
    )
    ccd = authority / "ccd"
    ccd.mkdir()
    (ccd / "LIG.cif").write_text(
        """data_LIG
loop_
_chem_comp_atom.atom_id
_chem_comp_atom.type_symbol
_chem_comp_atom.charge
_chem_comp_atom.pdbx_stereo_config
C1 C 0 N
C2 C 0 N
O1 O 0 N
loop_
_chem_comp_bond.atom_id_1
_chem_comp_bond.atom_id_2
_chem_comp_bond.value_order
_chem_comp_bond.pdbx_aromatic_flag
_chem_comp_bond.pdbx_stereo_config
C1 C2 SING N N
C2 O1 SING N N
""",
        encoding="utf-8",
    )
    index = authority / "entry_index.tsv"
    index.write_text(
        "raw_sample_id\tentry_mmcif_path\n1abc\t1abc.cif\n",
        encoding="utf-8",
    )

    files = [p for p in sorted(root.rglob("*")) if p.is_file()]
    manifest = {
        "schema": "coflowdock-data-v2-candidate-synthetic-fixture-v1",
        "files": [
            {"path": p.relative_to(root).as_posix(), "sha256": sha256_file(p)}
            for p in files
        ],
    }
    (root / "fixture_manifest.json").write_bytes(canonical_json_bytes(manifest) + b"\n")
    return {
        "root": str(root),
        "tree_hash": canonical_tree_hash(root),
        "file_count": len(files) + 1,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    result = create_fixture(Path(args.output_root))
    print(json.dumps(result, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

