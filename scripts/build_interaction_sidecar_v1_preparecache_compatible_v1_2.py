#!/usr/bin/env python3
from __future__ import annotations

"""
Build per-complex interaction sidecars for MultiFlowDock.

Design goals
------------
1) Preserve the existing cache contract:
      <cache_root>/<complex_id>/graph.pt
      <cache_root>/<complex_id>/meta.json
      <cache_root>/<complex_id>/qc.json
   and write a new, optional sidecar beside them:
      <complex_dir>/interaction_sidecar.pt
      <complex_dir>/interaction_sidecar_meta.json
      <complex_dir>/interaction_sidecar_qc.json

2) Keep alignment *strictly* tied to the already-built graph cache:
   - ligand atom indices follow graph.pt / RDKit SDF order
   - protein residue indices follow graph.pt['prot_res_ids'] order

3) Use a community-standard interaction detector (PLIP) and convert its
   interaction instances into sparse typed atom-residue pairs suitable for
   later auxiliary supervision.

4) Preserve richer interaction-instance semantics in addition to flattened
   pair labels, so that later training can either:
   - use sparse pair labels directly, or
   - reconstruct residue/anchor/site-level labels by aggregation.

Main output schema (interaction_sidecar.pt)
------------------------------------------
Flat dict loaded by CacheGraphDataset(sidecar_name='interaction_sidecar.pt'):

  interaction_version            : str
  interaction_tool               : str
  interaction_type_vocab         : list[str]

  pair_index                     : LongTensor [2, E]
  pair_type_bits                 : LongTensor [E]
  pair_type_mask                 : UInt8Tensor [E, T]
  pair_min_dist                  : FloatTensor [E]
  pair_conf                      : FloatTensor [E]

  inst_type_id                   : ByteTensor [M]
  inst_res_index                 : LongTensor [M]
  inst_lig_atom_indices          : list[list[int]]
  inst_pair_ids                  : list[list[int]]
  inst_distance                  : FloatTensor [M]
  inst_angle                     : FloatTensor [M]
  inst_angle2                    : FloatTensor [M]
  inst_offset                    : FloatTensor [M]
  inst_prot_atom_serials         : list[list[int]]
  inst_lig_atom_serials          : list[list[int]]

  prot_res_ids                   : list[str]
  prot_res_ids_sha1              : str
  lig_n_atom                     : int

Dependencies
------------
Compatibility
-------------
- CLI kept compatible with the existing sidecar-building scripts used in this repo:
  * accepts --graph_cache_root like build_energy_sidecar_v2.py
  * accepts --id_list and --log_every for prepare_cache worker mode
  * also accepts --cache_root as an alias for convenience
- Temporary files are created ONLY under --tmp_dir (defaulting to the user-requested path).

- RDKit, torch
- PLIP command line or docker image. This script supports:
    * a direct `plip` executable
    * a custom command via --plip_cmd
    * docker image pharmai/plip via --plip_mode docker / auto if docker exists

Notes
-----
- The script writes a temporary complex PDB assembled from:
      cleaned protein PDB  + ligand SDF converted to HETATM + CONECT
  so that PLIP can operate on a single complex structure while ligand atom
  serials remain under our control.
- By default we pass --nofix and --nopdbcanmap to PLIP because the temporary
  complex is already normalized and we want ligand atom numbering to stay tied
  to the PDB serials we generated from the RDKit / graph order.
- Water bridges / metal complexes are supported in the schema, but if your
  cleaned protein file has already removed HOH / metal HETATM entries, these
  interaction classes will usually be absent.
"""

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import xml.etree.ElementTree as ET

import numpy as np

try:
    import torch
except Exception as e:  # pragma: no cover
    raise RuntimeError("torch is required to load/save graph and sidecar .pt files") from e

try:
    from rdkit import Chem
except Exception as e:  # pragma: no cover
    raise RuntimeError("RDKit is required") from e

# -----------------------------------------------------------------------------
# Import MultiFlowDock internals without requiring editable install
# -----------------------------------------------------------------------------
_THIS = Path(__file__).resolve()
_REPO_HINTS = [
    _THIS.parent,
    _THIS.parent / "MultiFlowDock",
    _THIS.parent / "mfd" / "MultiFlowDock",
    Path.cwd(),
]
for p in _REPO_HINTS:
    if (p / "multiflowdock").exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

from multiflowdock.io import read_ligand_sdf  # type: ignore
from multiflowdock.chemistry.protein import parse_pdb_residues, map_resname  # type: ignore

# -----------------------------------------------------------------------------
# Constants / vocab
# -----------------------------------------------------------------------------
INTERACTION_VERSION = "interaction_sidecar_v1.2_plip_preparecache_compatible"

TYPE_VOCAB: List[str] = [
    "hydrophobic",                  # 0
    "hbond_ligand_donor",          # 1
    "hbond_ligand_acceptor",       # 2
    "saltbridge_ligand_cation",    # 3
    "saltbridge_ligand_anion",     # 4
    "pistacking_parallel",         # 5
    "pistacking_tshape",           # 6
    "pication_ligand_ring",        # 7
    "pication_ligand_cation",      # 8
    "halogen_ligand_donor",        # 9
    "halogen_ligand_acceptor",     # 10
    "waterbridge_ligand_donor",    # 11
    "waterbridge_ligand_acceptor", # 12
    "metal_complex",               # 13
]
TYPE_TO_ID: Dict[str, int] = {x: i for i, x in enumerate(TYPE_VOCAB)}

ENTRY_TAGS: Dict[str, set[str]] = {
    "hydrophobic": {"hydrophobicinteraction", "hydrophobiccontact"},
    "hbond": {"hydrogenbond", "hbond", "hydrogenbondinteraction"},
    "saltbridge": {"saltbridge"},
    "pistack": {"pistack", "pistacking", "pistackinteraction"},
    "pication": {"pication", "picationinteraction"},
    "halogen": {"halogenbond", "halogenbondinteraction"},
    "waterbridge": {"waterbridge"},
    "metal": {"metalcomplex", "metalcoordination", "metalinteraction"},
}

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------

def _norm_tag(tag: str) -> str:
    tag = str(tag)
    if "}" in tag:
        tag = tag.split("}", 1)[1]
    return re.sub(r"[^a-z0-9]+", "", tag.lower())


def _find_complex_dirs(cache_root: Path) -> List[Path]:
    out: List[Path] = []
    for p in sorted(cache_root.iterdir()):
        if not p.is_dir():
            continue
        if (p / "graph.pt").exists() and (p / "meta.json").exists():
            out.append(p)
    return out


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_pt(path: Path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _save_pt(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(obj, path)


def _sha1_str_list(xs: Sequence[str]) -> str:
    h = hashlib.sha1()
    for x in xs:
        h.update(str(x).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _as_float(x, default=float("nan")) -> float:
    if x is None:
        return float(default)
    try:
        s = str(x).strip()
        if s == "":
            return float(default)
        return float(s)
    except Exception:
        return float(default)


def _as_int(x, default=None):
    if x is None:
        return default
    try:
        s = str(x).strip()
        if s == "":
            return default
        return int(float(s))
    except Exception:
        return default


def _as_bool(x, default=False) -> bool:
    if x is None:
        return bool(default)
    s = str(x).strip().lower()
    if s in {"1", "true", "yes", "y", "t"}:
        return True
    if s in {"0", "false", "no", "n", "f"}:
        return False
    return bool(default)


def _parse_int_list(x) -> List[int]:
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        out: List[int] = []
        for y in x:
            iy = _as_int(y, None)
            if iy is not None:
                out.append(int(iy))
        return out
    s = str(x)
    vals = re.findall(r"-?\d+", s)
    return [int(v) for v in vals]


def _parse_vec3(x) -> Optional[np.ndarray]:
    if x is None:
        return None
    if isinstance(x, (list, tuple)) and len(x) >= 3:
        try:
            return np.asarray([float(x[0]), float(x[1]), float(x[2])], dtype=np.float32)
        except Exception:
            return None
    s = str(x).replace(";", ",").replace("(", " ").replace(")", " ")
    vals = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", s)
    if len(vals) < 3:
        return None
    try:
        return np.asarray([float(vals[0]), float(vals[1]), float(vals[2])], dtype=np.float32)
    except Exception:
        return None


def _first_text(elem: ET.Element, names: Sequence[str]) -> Optional[str]:
    names_n = {_norm_tag(x) for x in names}
    for ch in elem.iter():
        if ch is elem:
            continue
        if _norm_tag(ch.tag) in names_n:
            txt = (ch.text or "").strip()
            if txt != "":
                return txt
    return None


def _all_texts(elem: ET.Element, names: Sequence[str]) -> List[str]:
    names_n = {_norm_tag(x) for x in names}
    out: List[str] = []
    for ch in elem.iter():
        if ch is elem:
            continue
        if _norm_tag(ch.tag) in names_n:
            txt = (ch.text or "").strip()
            if txt != "":
                out.append(txt)
    return out


def _graph_ligand_atomic_numbers(graph: dict) -> np.ndarray:
    feat = np.asarray(graph["lig_atom_feat"], dtype=np.float32)
    if feat.ndim != 2 or feat.shape[1] < 21:
        raise ValueError("graph.lig_atom_feat has unexpected shape; cannot validate ligand atom order")
    z = np.round(np.clip(feat[:, 20], 0.0, 1.0) * 100.0).astype(np.int32)
    z[z < 1] = 1
    return z


def _validate_graph_ligand_alignment(graph: dict, mol: Chem.Mol) -> None:
    z_graph = _graph_ligand_atomic_numbers(graph)
    z_mol = np.asarray([int(a.GetAtomicNum()) for a in mol.GetAtoms()], dtype=np.int32)
    if z_graph.shape[0] != z_mol.shape[0]:
        raise ValueError(
            f"ligand atom count mismatch between graph ({z_graph.shape[0]}) and SDF ({z_mol.shape[0]})"
        )
    bad = np.nonzero(z_graph != z_mol)[0]
    if len(bad) > 0:
        i = int(bad[0])
        raise ValueError(
            f"ligand atom order mismatch at atom {i}: graph_Z={int(z_graph[i])} sdf_Z={int(z_mol[i])}"
        )


def _parse_graph_prot_res_ids(graph: dict) -> List[str]:
    xs = graph.get("prot_res_ids", None)
    if xs is None:
        raise ValueError("graph.pt missing prot_res_ids")
    return [str(x) for x in xs]


@dataclass
class ResidueMaps:
    prot_res_ids: List[str]
    prot_res_ids_sha1: str
    exact: Dict[Tuple[str, int, str, str], int]
    chain_res_icode: Dict[Tuple[str, int, str], List[int]]
    chain_res: Dict[Tuple[str, int], List[int]]
    chain_res_resname: Dict[Tuple[str, int, str], List[int]]


def _build_residue_maps_from_graph(graph: dict) -> ResidueMaps:
    prot_res_ids = _parse_graph_prot_res_ids(graph)
    exact: Dict[Tuple[str, int, str, str], int] = {}
    chain_res_icode: Dict[Tuple[str, int, str], List[int]] = {}
    chain_res: Dict[Tuple[str, int], List[int]] = {}
    chain_res_resname: Dict[Tuple[str, int, str], List[int]] = {}
    for i, rid in enumerate(prot_res_ids):
        parts = str(rid).split(":")
        if len(parts) != 4:
            raise ValueError(f"unexpected prot_res_id format: {rid}")
        chain, resseq_s, icode, resname = parts
        resseq = int(resseq_s)
        icode = icode if icode != "" else "_"
        resname, _ = map_resname(resname)
        exact[(chain, resseq, icode, resname)] = i
        chain_res_icode.setdefault((chain, resseq, icode), []).append(i)
        chain_res.setdefault((chain, resseq), []).append(i)
        chain_res_resname.setdefault((chain, resseq, resname), []).append(i)
    return ResidueMaps(
        prot_res_ids=prot_res_ids,
        prot_res_ids_sha1=_sha1_str_list(prot_res_ids),
        exact=exact,
        chain_res_icode=chain_res_icode,
        chain_res=chain_res,
        chain_res_resname=chain_res_resname,
    )


def _map_prot_residue(elem: ET.Element, maps: ResidueMaps) -> Optional[int]:
    reschain = _first_text(elem, ["reschain", "chain", "chainid"])
    restype = _first_text(elem, ["restype", "resname"])
    resnr = _as_int(_first_text(elem, ["resnr", "resnum", "resseq", "resid"]), None)
    icode = _first_text(elem, ["resicode", "icode", "inscode", "insertioncode"])
    if reschain is None or resnr is None:
        return None
    chain = str(reschain).strip() or "_"
    ins = str(icode).strip() if icode is not None else "_"
    if ins == "":
        ins = "_"
    resname = None
    if restype is not None:
        resname, _ = map_resname(str(restype).strip().upper())

    if resname is not None:
        idx = maps.exact.get((chain, int(resnr), ins, resname), None)
        if idx is not None:
            return int(idx)
    xs = maps.chain_res_icode.get((chain, int(resnr), ins), [])
    if len(xs) == 1:
        return int(xs[0])
    if resname is not None:
        xs = maps.chain_res_resname.get((chain, int(resnr), resname), [])
        if len(xs) == 1:
            return int(xs[0])
    xs = maps.chain_res.get((chain, int(resnr)), [])
    if len(xs) == 1:
        return int(xs[0])
    return None


def _pdb_atom_name(atom: Chem.Atom, idx1: int) -> str:
    sym = atom.GetSymbol().upper()
    # PDB atom name width is 4. For small molecules, a readable deterministic
    # scheme is sufficient as long as serials remain stable.
    if len(sym) == 1:
        base = f"{sym}{idx1%1000}"
    else:
        base = f"{sym[:2]}{idx1%100}"
    return base[:4].rjust(4)


def _format_pdb_atom_line(serial: int, atom_name: str, resname: str, chain: str, resseq: int,
                          x: float, y: float, z: float, element: str, record: str = "HETATM") -> str:
    if serial > 99999:
        raise ValueError(f"PDB serial exceeds 99999: {serial}")
    return (
        f"{record:<6}{serial:>5d} {atom_name:<4s} "
        f"{resname:>3s} {chain:1s}{resseq:>4d}    "
        f"{x:>8.3f}{y:>8.3f}{z:>8.3f}"
        f"{1.00:>6.2f}{0.00:>6.2f}          {element:>2s}\n"
    )


def _safe_float_field(line: str, start: int, end: int, default: float = 0.0) -> float:
    try:
        return float(line[start:end].strip() or default)
    except Exception:
        return float(default)


def _safe_int_field(line: str, start: int, end: int, default: int = 10**9) -> int:
    try:
        return int(line[start:end].strip() or default)
    except Exception:
        return int(default)


def _altloc_priority(altloc: str) -> int:
    alt = (altloc or "").strip()
    if alt in {"", "A"}:
        return 2
    return 1


def _iter_clean_protein_structure_lines(protein_pdb: str) -> List[str]:
    """
    Read a protein structure file and resolve altlocs for ATOM/HETATM records.

    We keep only the first MODEL and choose one line per atom key using:
    blank/'A' altloc > higher occupancy > smaller serial.
    """
    selected: Dict[Tuple[str, str, str, str, str], Tuple[Tuple[int, float, int], int, str]] = {}
    prefix_lines: List[Tuple[int, str]] = []
    suffix_lines: List[Tuple[int, str]] = []
    saw_model = False
    in_model = False

    for line_no, raw_line in enumerate(Path(protein_pdb).read_text(errors="ignore").splitlines(True)):
        line = raw_line if raw_line.endswith("\n") else (raw_line + "\n")
        rec = line[:6].strip().upper()
        if rec == "MODEL":
            if saw_model:
                break
            saw_model = True
            in_model = True
            continue
        if rec == "ENDMDL":
            if in_model:
                break
            continue
        if rec in {"END", "MASTER", "CONECT"}:
            continue

        if rec in {"ATOM", "HETATM"}:
            altloc = line[16] if len(line) > 16 else " "
            atom_name = line[12:16]
            chain = line[21] if len(line) > 21 else " "
            resseq = line[22:26] if len(line) > 25 else "    "
            icode = line[26] if len(line) > 26 else " "
            occ = _safe_float_field(line, 54, 60, default=0.0)
            serial = _safe_int_field(line, 6, 11)
            key = (rec, chain, resseq, icode, atom_name)
            rank = (_altloc_priority(altloc), occ, -serial)
            prev = selected.get(key)
            if prev is None or rank > prev[0]:
                selected[key] = (rank, line_no, line)
            continue

        if not selected:
            prefix_lines.append((line_no, line))
        else:
            suffix_lines.append((line_no, line))

    atom_lines = [(line_no, line) for _, line_no, line in selected.values()]
    merged = prefix_lines + sorted(atom_lines, key=lambda x: x[0]) + suffix_lines
    return [line for _, line in sorted(merged, key=lambda x: x[0])]


def _write_temp_complex_pdb(protein_pdb: str, ligand_mol: Chem.Mol, out_pdb: Path,
                            ligand_chain: str = "Z", ligand_resname: str = "LIG", ligand_resseq: int = 1) -> Dict[int, int]:
    serial_max = 0
    kept: List[str] = []
    for line in _iter_clean_protein_structure_lines(protein_pdb):
        rec = line[:6].strip().upper()
        kept.append(line if line.endswith("\n") else (line + "\n"))
        if rec in {"ATOM", "HETATM"} and len(line) >= 11:
            try:
                serial_max = max(serial_max, int(line[6:11]))
            except Exception:
                pass

    conf = ligand_mol.GetConformer()
    lig_serial_to_atom_idx: Dict[int, int] = {}
    atom_serials: List[int] = []
    for atom in ligand_mol.GetAtoms():
        idx = int(atom.GetIdx())
        serial = serial_max + 1 + idx
        lig_serial_to_atom_idx[serial] = idx
        atom_serials.append(serial)
        p = conf.GetAtomPosition(idx)
        kept.append(_format_pdb_atom_line(
            serial=serial,
            atom_name=_pdb_atom_name(atom, idx + 1),
            resname=ligand_resname,
            chain=ligand_chain,
            resseq=ligand_resseq,
            x=float(p.x), y=float(p.y), z=float(p.z),
            element=atom.GetSymbol().upper(),
            record="HETATM",
        ))

    # PDB CONECT records for ligand help preserve small-molecule connectivity.
    nbrs: Dict[int, List[int]] = {s: [] for s in atom_serials}
    for bond in ligand_mol.GetBonds():
        i = atom_serials[bond.GetBeginAtomIdx()]
        j = atom_serials[bond.GetEndAtomIdx()]
        nbrs[i].append(j)
        nbrs[j].append(i)
    for s in atom_serials:
        js = sorted(set(nbrs[s]))
        if len(js) == 0:
            continue
        parts = [f"CONECT{s:>5d}"] + [f"{j:>5d}" for j in js[:4]]
        kept.append("".join(parts) + "\n")
        # continuation if >4 neighbors
        if len(js) > 4:
            rest = js[4:]
            for k in range(0, len(rest), 4):
                parts = [f"CONECT{s:>5d}"] + [f"{j:>5d}" for j in rest[k:k+4]]
                kept.append("".join(parts) + "\n")

    kept.append("END\n")
    out_pdb.write_text("".join(kept), encoding="utf-8")
    return lig_serial_to_atom_idx


# -----------------------------------------------------------------------------
# PLIP runner
# -----------------------------------------------------------------------------

def _which(cmd: str) -> Optional[str]:
    return shutil.which(cmd)


def _docker_available() -> bool:
    return _which("docker") is not None


def _plip_executable_available() -> bool:
    return _which("plip") is not None


def _run_cmd(cmd: Sequence[str], cwd: Optional[Path] = None, quiet: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        list(cmd),
        cwd=str(cwd) if cwd is not None else None,
        stdout=subprocess.PIPE if quiet else None,
        stderr=subprocess.PIPE if quiet else None,
        text=True,
        check=False,
    )


def _fmt_duration(sec: float) -> str:
    sec = max(0.0, float(sec))
    if sec < 90:
        return f"{sec:.1f}s"
    minutes, seconds = divmod(sec, 60.0)
    if minutes < 90:
        return f"{int(minutes)}m{int(seconds):02d}s"
    hours, minutes = divmod(minutes, 60.0)
    return f"{int(hours)}h{int(minutes):02d}m"


def _run_plip_on_complex(
    complex_pdb: Path,
    out_dir: Path,
    plip_mode: str,
    plip_cmd: str,
    keep_hydrogens: bool,
    allow_fix: bool,
    verbose: bool,
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)

    common_args = [
        "-f", str(complex_pdb),
        "-x",
        "-o", str(out_dir),
        "--name", "report",
        "--maxthreads", "1",
    ]
    if not allow_fix:
        common_args.append("--nofix")
    if not keep_hydrogens:
        # keep default PLIP protonation unless the input already has meaningful Hs.
        pass
    else:
        common_args.append("--nohydro")
    # critical for preserving our custom ligand atom serial numbering
    common_args.append("--nopdbcanmap")

    mode = str(plip_mode).lower().strip()
    tried: List[str] = []

    if mode in {"auto", "cmd"}:
        if plip_cmd.strip():
            base = shlex.split(plip_cmd.strip())
            tried.append("custom-cmd")
            cp = _run_cmd(base + common_args, cwd=out_dir, quiet=not verbose)
            if cp.returncode == 0:
                xmls = sorted(out_dir.rglob("*.xml"))
                if xmls:
                    return xmls[0]
                raise RuntimeError("PLIP finished but produced no XML report")
            if mode == "cmd":
                raise RuntimeError(f"PLIP command failed: {' '.join(base + common_args)}\nSTDERR:\n{cp.stderr}")
        elif _plip_executable_available():
            tried.append("plip")
            cp = _run_cmd(["plip"] + common_args, cwd=out_dir, quiet=not verbose)
            if cp.returncode == 0:
                xmls = sorted(out_dir.rglob("*.xml"))
                if xmls:
                    return xmls[0]
                raise RuntimeError("plip finished but produced no XML report")
            if mode == "cmd":
                raise RuntimeError(f"plip failed. STDERR:\n{cp.stderr}")

    if mode in {"auto", "docker"}:
        if _docker_available():
            tried.append("docker")
            work = out_dir.resolve()
            input_name = complex_pdb.name
            docker_cmd = [
                "docker", "run", "--rm",
                "-v", f"{work}:{work}",
                "-w", str(work),
                "pharmai/plip:latest",
                "-f", input_name,
                "-x",
                "-o", str(work),
                "--name", "report",
                "--maxthreads", "1",
                "--nopdbcanmap",
            ]
            if not allow_fix:
                docker_cmd.append("--nofix")
            if keep_hydrogens:
                docker_cmd.append("--nohydro")
            cp = _run_cmd(docker_cmd, cwd=out_dir, quiet=not verbose)
            if cp.returncode == 0:
                xmls = sorted(out_dir.rglob("*.xml"))
                if xmls:
                    return xmls[0]
                raise RuntimeError("docker PLIP finished but produced no XML report")
            if mode == "docker":
                raise RuntimeError(f"docker PLIP failed. STDERR:\n{cp.stderr}")

    raise RuntimeError(
        "Could not run PLIP. Tried modes: " + ", ".join(tried or [mode]) +
        ". Provide --plip_cmd, install `plip`, or use docker with pharmai/plip:latest."
    )


# -----------------------------------------------------------------------------
# Ligand/group helpers for fallback atom inference
# -----------------------------------------------------------------------------

def _ligand_aromatic_rings(mol: Chem.Mol) -> List[Tuple[List[int], np.ndarray]]:
    conf = mol.GetConformer()
    out: List[Tuple[List[int], np.ndarray]] = []
    for ring in Chem.GetSymmSSSR(mol):
        idxs = [int(i) for i in ring]
        if not idxs:
            continue
        if not all(bool(mol.GetAtomWithIdx(i).GetIsAromatic()) for i in idxs):
            continue
        pts = []
        for i in idxs:
            p = conf.GetAtomPosition(i)
            pts.append([p.x, p.y, p.z])
        cen = np.asarray(pts, dtype=np.float32).mean(axis=0)
        out.append((sorted(idxs), cen))
    return out


def _nearest_aromatic_ring_atoms(mol: Chem.Mol, center: Optional[np.ndarray]) -> List[int]:
    rings = _ligand_aromatic_rings(mol)
    if not rings:
        return []
    if center is None:
        return list(rings[0][0])
    best = None
    best_d = float("inf")
    for idxs, cen in rings:
        d = float(np.linalg.norm(cen - center))
        if d < best_d:
            best_d = d
            best = idxs
    return list(best or [])


def _charged_atom_candidates(mol: Chem.Mol, sign: int) -> List[int]:
    out: List[int] = []
    for a in mol.GetAtoms():
        q = int(a.GetFormalCharge())
        if sign > 0 and q > 0:
            out.append(int(a.GetIdx()))
        elif sign < 0 and q < 0:
            out.append(int(a.GetIdx()))
    return out


def _nearest_atoms_to_center(mol: Chem.Mol, atom_indices: Sequence[int], center: Optional[np.ndarray], k: int = 1) -> List[int]:
    xs = [int(i) for i in atom_indices]
    if len(xs) == 0:
        return []
    if center is None:
        return xs[:k]
    conf = mol.GetConformer()
    scored: List[Tuple[float, int]] = []
    for i in xs:
        p = conf.GetAtomPosition(int(i))
        d = float(np.linalg.norm(np.asarray([p.x, p.y, p.z], dtype=np.float32) - center))
        scored.append((d, int(i)))
    scored.sort()
    return [j for _, j in scored[:k]]


# -----------------------------------------------------------------------------
# XML parsing
# -----------------------------------------------------------------------------

def _collect_entry_elements(root: ET.Element, interaction_key: str) -> List[ET.Element]:
    want = ENTRY_TAGS[interaction_key]
    out: List[ET.Element] = []
    for elem in root.iter():
        if _norm_tag(elem.tag) in want:
            out.append(elem)
    return out


def _text_many(elem: ET.Element, names: Sequence[str]) -> List[str]:
    vals = _all_texts(elem, names)
    out: List[str] = []
    for v in vals:
        s = str(v).strip()
        if s != "":
            out.append(s)
    return out


def _pick_lig_serials(elem: ET.Element, candidate_names: Sequence[str]) -> List[int]:
    vals = _text_many(elem, candidate_names)
    out: List[int] = []
    for v in vals:
        out.extend(_parse_int_list(v))
    # unique keep order
    seen = set()
    uniq: List[int] = []
    for x in out:
        if x not in seen:
            uniq.append(int(x))
            seen.add(int(x))
    return uniq


def _extract_residue_and_geom(elem: ET.Element) -> Dict[str, object]:
    # PLIP XML is not fully uniform across interaction classes / versions.
    # We prefer a chemically meaningful heavy-atom distance when present:
    #   - H-bond / halogen / water bridge: donor-acceptor distance (dist_d-a) first
    #   - otherwise hydrogen-acceptor distance (dist_h-a)
    #   - hydrophobic / pi / saltbridge / generic: dist / distance / centdist
    # `_first_text` normalizes tag names, so both raw tags like "dist_d-a" and
    # normalized spellings like "distda" are accepted.
    dist = _first_text(elem, [
        "dist_d-a", "distda", "dist_da",
        "dist_h-a", "distha", "dist_ha",
        "dist", "distance", "centdist",
        "distad", "disthyd",
    ])
    return {
        "reschain": _first_text(elem, ["reschain", "chain", "chainid"]),
        "resnr": _as_int(_first_text(elem, ["resnr", "resnum", "resseq", "resid"]), None),
        "restype": _first_text(elem, ["restype", "resname"]),
        "icode": _first_text(elem, ["resicode", "icode", "inscode", "insertioncode"]),
        "distance": _as_float(dist, float("nan")),
        "angle": _as_float(_first_text(elem, ["angle", "donangle", "don_angle", "omega", "metalangle", "geometryangle"]), float("nan")),
        "angle2": _as_float(_first_text(elem, ["accangle", "acc_angle", "theta"]), float("nan")),
        "offset": _as_float(_first_text(elem, ["offset", "projectedoffset"]), float("nan")),
    }


@dataclass
class ParsedInstance:
    type_name: str
    res_idx: int
    lig_atom_indices: List[int]
    prot_atom_serials: List[int]
    lig_atom_serials: List[int]
    distance: float
    angle: float
    angle2: float
    offset: float


def _map_lig_serials_to_atom_indices(serials: Sequence[int], lig_serial_to_atom_idx: Dict[int, int]) -> List[int]:
    out: List[int] = []
    seen = set()
    for s in serials:
        idx = lig_serial_to_atom_idx.get(int(s), None)
        if idx is None:
            continue
        if idx not in seen:
            seen.add(idx)
            out.append(int(idx))
    return out


def _parse_instances_from_xml(xml_path: Path, mol: Chem.Mol, res_maps: ResidueMaps,
                              lig_serial_to_atom_idx: Dict[int, int]) -> List[ParsedInstance]:
    root = ET.parse(str(xml_path)).getroot()
    instances: List[ParsedInstance] = []

    def add_instance(type_name: str, elem: ET.Element,
                     lig_serials: Sequence[int], prot_serials: Sequence[int],
                     lig_atom_fallback: Optional[List[int]] = None) -> None:
        res_idx = _map_prot_residue(elem, res_maps)
        if res_idx is None:
            return
        lig_atom_indices = _map_lig_serials_to_atom_indices(lig_serials, lig_serial_to_atom_idx)
        if len(lig_atom_indices) == 0 and lig_atom_fallback is not None:
            lig_atom_indices = [int(x) for x in lig_atom_fallback]
        lig_atom_indices = sorted(set(int(x) for x in lig_atom_indices))
        if len(lig_atom_indices) == 0:
            return
        g = _extract_residue_and_geom(elem)
        instances.append(ParsedInstance(
            type_name=type_name,
            res_idx=int(res_idx),
            lig_atom_indices=lig_atom_indices,
            prot_atom_serials=sorted(set(int(x) for x in prot_serials if x is not None)),
            lig_atom_serials=sorted(set(int(x) for x in lig_serials if x is not None)),
            distance=float(g["distance"]),
            angle=float(g["angle"]),
            angle2=float(g["angle2"]),
            offset=float(g["offset"]),
        ))

    # ---------------- hydrophobic ----------------
    for elem in _collect_entry_elements(root, "hydrophobic"):
        lig_serials = _pick_lig_serials(elem, ["ligcarbonidx", "ligidx", "ligatomidx", "ligatomid", "ligatomserial"])
        prot_serials = _pick_lig_serials(elem, ["protcarbonidx", "protidx", "protatomidx", "protatomid", "protatomserial"])
        add_instance("hydrophobic", elem, lig_serials, prot_serials)

    # ---------------- hydrogen bonds ----------------
    for elem in _collect_entry_elements(root, "hbond"):
        donor_idx = _as_int(_first_text(elem, ["donoridx", "don_idx", "donoratomidx", "donoratomid"]), None)
        acceptor_idx = _as_int(_first_text(elem, ["acceptoridx", "acc_idx", "acceptoratomidx", "acceptoratomid"]), None)
        protisdon = _as_bool(_first_text(elem, ["protisdon", "proteinisdonor", "prot_donor"]), False)
        if protisdon:
            lig_serials = [acceptor_idx] if acceptor_idx is not None else []
            type_name = "hbond_ligand_acceptor"
            prot_serials = [donor_idx] if donor_idx is not None else []
        else:
            lig_serials = [donor_idx] if donor_idx is not None else []
            type_name = "hbond_ligand_donor"
            prot_serials = [acceptor_idx] if acceptor_idx is not None else []
        add_instance(type_name, elem, lig_serials, prot_serials)

    # ---------------- salt bridges ----------------
    for elem in _collect_entry_elements(root, "saltbridge"):
        protispos = _as_bool(_first_text(elem, ["protispos", "proteinispos", "protispositive"]), False)
        # PLIP often exposes grouped indices here.
        lig_serials = _pick_lig_serials(elem, [
            "lig_idx_list", "ligidxlist", "ligatomids", "lig_indices", "liggroupidx", "lig_idx"
        ])
        prot_serials = _pick_lig_serials(elem, [
            "prot_idx_list", "protidxlist", "protatomids", "prot_indices", "protgroupidx", "prot_idx"
        ])
        type_name = "saltbridge_ligand_anion" if protispos else "saltbridge_ligand_cation"
        fallback: Optional[List[int]] = None
        if len(lig_serials) == 0:
            sign = -1 if protispos else +1
            center = _parse_vec3(_first_text(elem, ["ligcoo", "ligcenter", "lig_center", "ligcentroid", "ligchargecenter"]))
            cands = _charged_atom_candidates(mol, sign=sign)
            fallback = _nearest_atoms_to_center(mol, cands if len(cands) > 0 else range(mol.GetNumAtoms()), center, k=max(1, len(cands) or 1))
        add_instance(type_name, elem, lig_serials, prot_serials, lig_atom_fallback=fallback)

    # ---------------- pi stacking ----------------
    for elem in _collect_entry_elements(root, "pistack"):
        typ = (_first_text(elem, ["type", "stacktype", "stackingtype"]) or "").strip().lower()
        if typ.startswith("p") or "parallel" in typ:
            type_name = "pistacking_parallel"
        else:
            type_name = "pistacking_tshape"
        lig_serials = _pick_lig_serials(elem, [
            "lig_idx_list", "ligidxlist", "ligatomids", "lig_indices", "ligringatoms", "ligringidx"
        ])
        prot_serials = _pick_lig_serials(elem, [
            "prot_idx_list", "protidxlist", "protatomids", "prot_indices", "protringatoms", "protringidx"
        ])
        fallback = None
        if len(lig_serials) == 0:
            center = _parse_vec3(_first_text(elem, ["ligcenter", "lig_center", "ligcentroid", "ligcoo", "centroidlig"]))
            fallback = _nearest_aromatic_ring_atoms(mol, center)
        add_instance(type_name, elem, lig_serials, prot_serials, lig_atom_fallback=fallback)

    # ---------------- pi-cation ----------------
    for elem in _collect_entry_elements(root, "pication"):
        protcharged = _as_bool(_first_text(elem, ["protcharged", "proteincharged", "protispos"]), False)
        lig_serials = _pick_lig_serials(elem, [
            "lig_idx_list", "ligidxlist", "ligatomids", "lig_indices", "ligringatoms", "ligringidx", "ligchargeatoms"
        ])
        prot_serials = _pick_lig_serials(elem, [
            "prot_idx_list", "protidxlist", "protatomids", "prot_indices", "protringatoms", "protchargeatoms"
        ])
        if protcharged:
            type_name = "pication_ligand_ring"
            fallback = None
            if len(lig_serials) == 0:
                center = _parse_vec3(_first_text(elem, ["ligcenter", "lig_center", "ligcentroid", "ligcoo", "centroidlig"]))
                fallback = _nearest_aromatic_ring_atoms(mol, center)
        else:
            type_name = "pication_ligand_cation"
            fallback = None
            if len(lig_serials) == 0:
                center = _parse_vec3(_first_text(elem, ["ligcenter", "lig_center", "ligcentroid", "ligcoo", "ligchargecenter"]))
                cands = _charged_atom_candidates(mol, sign=+1)
                fallback = _nearest_atoms_to_center(mol, cands if len(cands) > 0 else range(mol.GetNumAtoms()), center, k=max(1, len(cands) or 1))
        add_instance(type_name, elem, lig_serials, prot_serials, lig_atom_fallback=fallback)

    # ---------------- halogen bonds ----------------
    for elem in _collect_entry_elements(root, "halogen"):
        donor_idx = _as_int(_first_text(elem, ["don_idx", "donoridx", "donoratomidx", "donoratomid"]), None)
        acceptor_idx = _as_int(_first_text(elem, ["acc_idx", "acceptoridx", "acceptoratomidx", "acceptoratomid"]), None)
        protisdon = _as_bool(_first_text(elem, ["protisdon", "proteinisdonor", "prot_donor"]), False)
        if protisdon:
            type_name = "halogen_ligand_acceptor"
            lig_serials = [acceptor_idx] if acceptor_idx is not None else []
            prot_serials = [donor_idx] if donor_idx is not None else []
        else:
            type_name = "halogen_ligand_donor"
            lig_serials = [donor_idx] if donor_idx is not None else []
            prot_serials = [acceptor_idx] if acceptor_idx is not None else []
        # very rare fallback: if donor/acceptor tags absent, try generic ligand atom tags
        if len(lig_serials) == 0:
            lig_serials = _pick_lig_serials(elem, ["ligidx", "ligatomidx", "ligatomid", "ligatomserial"])
        add_instance(type_name, elem, lig_serials, prot_serials)

    # ---------------- water bridges ----------------
    for elem in _collect_entry_elements(root, "waterbridge"):
        donor_idx = _as_int(_first_text(elem, ["donor_idx", "donoridx", "donoratomidx", "donoratomid"]), None)
        acceptor_idx = _as_int(_first_text(elem, ["acceptor_idx", "acceptoridx", "acceptoratomidx", "acceptoratomid"]), None)
        protisdon = _as_bool(_first_text(elem, ["protisdon", "proteinisdonor", "prot_donor"]), False)
        if protisdon:
            type_name = "waterbridge_ligand_acceptor"
            lig_serials = [acceptor_idx] if acceptor_idx is not None else []
            prot_serials = [donor_idx] if donor_idx is not None else []
        else:
            type_name = "waterbridge_ligand_donor"
            lig_serials = [donor_idx] if donor_idx is not None else []
            prot_serials = [acceptor_idx] if acceptor_idx is not None else []
        add_instance(type_name, elem, lig_serials, prot_serials)

    # ---------------- metal complexes ----------------
    for elem in _collect_entry_elements(root, "metal"):
        metal_idx = _as_int(_first_text(elem, ["metal_idx", "metalidx", "metalatomidx", "metalatomid"]), None)
        target_idx = _as_int(_first_text(elem, ["target_idx", "targetidx", "targetatomidx", "targetatomid", "ligatomidx", "ligatomid"]), None)
        candidates = [x for x in [metal_idx, target_idx] if x is not None]
        lig_serials = [x for x in candidates if int(x) in lig_serial_to_atom_idx]
        prot_serials = [x for x in candidates if int(x) not in lig_serial_to_atom_idx]
        fallback = None
        if len(lig_serials) == 0:
            center = _parse_vec3(_first_text(elem, ["ligcoo", "ligcenter", "lig_center", "targetcoo"]))
            fallback = _nearest_atoms_to_center(mol, range(mol.GetNumAtoms()), center, k=1)
        add_instance("metal_complex", elem, lig_serials, prot_serials, lig_atom_fallback=fallback)

    return instances


# -----------------------------------------------------------------------------
# Build sidecar content from parsed instances
# -----------------------------------------------------------------------------

def _instances_to_sidecar(instances: Sequence[ParsedInstance], res_maps: ResidueMaps, lig_n_atom: int,
                          dtype: str = "fp16") -> dict:
    pair_map: Dict[Tuple[int, int], Dict[str, object]] = {}
    inst_pair_keys: List[List[Tuple[int, int]]] = []

    for inst in instances:
        if inst.type_name not in TYPE_TO_ID:
            continue
        t = int(TYPE_TO_ID[inst.type_name])
        this_keys: List[Tuple[int, int]] = []
        for a in inst.lig_atom_indices:
            key = (int(a), int(inst.res_idx))
            rec = pair_map.get(key)
            if rec is None:
                rec = {
                    "bits": 0,
                    "mask": np.zeros((len(TYPE_VOCAB),), dtype=np.uint8),
                    "min_dist": float(inst.distance) if math.isfinite(inst.distance) else float("inf"),
                    "conf": 1.0,
                }
                pair_map[key] = rec
            rec["bits"] = int(rec["bits"]) | (1 << t)
            rec["mask"][t] = 1
            d_old = float(rec["min_dist"])
            d_new = float(inst.distance) if math.isfinite(inst.distance) else d_old
            rec["min_dist"] = min(d_old, d_new)
            this_keys.append(key)
        inst_pair_keys.append(this_keys)

    pair_keys = sorted(pair_map.keys(), key=lambda x: (x[0], x[1]))
    key_to_pid = {k: i for i, k in enumerate(pair_keys)}

    E = len(pair_keys)
    T = len(TYPE_VOCAB)
    pair_index = np.zeros((2, E), dtype=np.int64)
    pair_type_bits = np.zeros((E,), dtype=np.int64)
    pair_type_mask = np.zeros((E, T), dtype=np.uint8)
    pair_min_dist = np.zeros((E,), dtype=np.float32)
    pair_conf = np.ones((E,), dtype=np.float32)

    for pid, k in enumerate(pair_keys):
        a, r = k
        rec = pair_map[k]
        pair_index[0, pid] = int(a)
        pair_index[1, pid] = int(r)
        pair_type_bits[pid] = int(rec["bits"])
        pair_type_mask[pid] = np.asarray(rec["mask"], dtype=np.uint8)
        d = float(rec["min_dist"])
        pair_min_dist[pid] = d if math.isfinite(d) else np.float32(np.nan)
        pair_conf[pid] = float(rec.get("conf", 1.0))

    M = len(instances)
    inst_type_id = np.zeros((M,), dtype=np.uint8)
    inst_res_index = np.zeros((M,), dtype=np.int64)
    inst_distance = np.zeros((M,), dtype=np.float32)
    inst_angle = np.zeros((M,), dtype=np.float32)
    inst_angle2 = np.zeros((M,), dtype=np.float32)
    inst_offset = np.zeros((M,), dtype=np.float32)
    inst_lig_atom_indices: List[List[int]] = []
    inst_pair_ids: List[List[int]] = []
    inst_prot_atom_serials: List[List[int]] = []
    inst_lig_atom_serials: List[List[int]] = []

    for i, inst in enumerate(instances):
        inst_type_id[i] = int(TYPE_TO_ID[inst.type_name])
        inst_res_index[i] = int(inst.res_idx)
        inst_distance[i] = float(inst.distance)
        inst_angle[i] = float(inst.angle)
        inst_angle2[i] = float(inst.angle2)
        inst_offset[i] = float(inst.offset)
        inst_lig_atom_indices.append([int(x) for x in inst.lig_atom_indices])
        inst_pair_ids.append([int(key_to_pid[k]) for k in inst_pair_keys[i] if k in key_to_pid])
        inst_prot_atom_serials.append([int(x) for x in inst.prot_atom_serials])
        inst_lig_atom_serials.append([int(x) for x in inst.lig_atom_serials])

    want_fp16 = str(dtype).lower().strip() in {"fp16", "float16", "half"}
    dist_arr = pair_min_dist.astype(np.float16) if want_fp16 else pair_min_dist.astype(np.float32)
    inst_distance_arr = inst_distance.astype(np.float16) if want_fp16 else inst_distance.astype(np.float32)
    inst_angle_arr = inst_angle.astype(np.float16) if want_fp16 else inst_angle.astype(np.float32)
    inst_angle2_arr = inst_angle2.astype(np.float16) if want_fp16 else inst_angle2.astype(np.float32)
    inst_offset_arr = inst_offset.astype(np.float16) if want_fp16 else inst_offset.astype(np.float32)
    pair_conf_arr = pair_conf.astype(np.float16) if want_fp16 else pair_conf.astype(np.float32)

    return {
        "interaction_version": INTERACTION_VERSION,
        "interaction_tool": "PLIP",
        "interaction_type_vocab": list(TYPE_VOCAB),
        "pair_index": torch.from_numpy(pair_index),
        "pair_type_bits": torch.from_numpy(pair_type_bits),
        "pair_type_mask": torch.from_numpy(pair_type_mask),
        "pair_min_dist": torch.from_numpy(dist_arr),
        "pair_conf": torch.from_numpy(pair_conf_arr),
        "inst_type_id": torch.from_numpy(inst_type_id),
        "inst_res_index": torch.from_numpy(inst_res_index),
        "inst_lig_atom_indices": inst_lig_atom_indices,
        "inst_pair_ids": inst_pair_ids,
        "inst_distance": torch.from_numpy(inst_distance_arr),
        "inst_angle": torch.from_numpy(inst_angle_arr),
        "inst_angle2": torch.from_numpy(inst_angle2_arr),
        "inst_offset": torch.from_numpy(inst_offset_arr),
        "inst_prot_atom_serials": inst_prot_atom_serials,
        "inst_lig_atom_serials": inst_lig_atom_serials,
        "prot_res_ids": list(res_maps.prot_res_ids),
        "prot_res_ids_sha1": str(res_maps.prot_res_ids_sha1),
        "lig_n_atom": int(lig_n_atom),
    }


# -----------------------------------------------------------------------------
# QC and builder
# -----------------------------------------------------------------------------
@dataclass
class BuildQC:
    ok: bool = False
    code: str = "UNKNOWN"
    message: str = ""
    interaction_version: str = INTERACTION_VERSION
    complex_id: str = ""
    n_lig_atom: int = 0
    n_res: int = 0
    n_pair: int = 0
    n_inst: int = 0
    n_type_nonzero: int = 0
    prot_res_ids_sha1: str = ""
    plip_xml_path: str = ""


def build_one(
    complex_dir: Path,
    out_name: str,
    overwrite: bool,
    dtype: str,
    plip_mode: str,
    plip_cmd: str,
    keep_hydrogens: bool,
    allow_fix: bool,
    keep_plip_artifacts: bool,
    tmp_root: Path,
    verbose: bool,
) -> Dict[str, object]:
    out_pt = complex_dir / out_name
    out_meta = complex_dir / (Path(out_name).stem + "_meta.json")
    out_qc = complex_dir / (Path(out_name).stem + "_qc.json")

    qc = BuildQC(complex_id=complex_dir.name)

    if out_pt.exists() and not overwrite:
        qc.ok = True
        qc.code = "SKIP"
        qc.message = f"{out_name} exists (use --overwrite to rebuild)"
        out_qc.write_text(json.dumps(asdict(qc), indent=2, ensure_ascii=False), encoding="utf-8")
        return asdict(qc)

    try:
        meta = _read_json(complex_dir / "meta.json")
        graph = _load_pt(complex_dir / "graph.pt")

        pdb_path = str(meta.get("interaction_protein_pdb", meta.get("input_protein_pdb", "")))
        sdf_path = str(meta.get("input_ligand_sdf", ""))
        if not pdb_path or not sdf_path:
            raise ValueError("meta.json lacks input_protein_pdb or input_ligand_sdf")
        if not Path(pdb_path).exists():
            raise FileNotFoundError(f"protein PDB not found: {pdb_path}")
        if not Path(sdf_path).exists():
            raise FileNotFoundError(f"ligand SDF not found: {sdf_path}")

        mol = read_ligand_sdf(sdf_path)
        _validate_graph_ligand_alignment(graph, mol)
        res_maps = _build_residue_maps_from_graph(graph)
        qc.n_res = len(res_maps.prot_res_ids)
        qc.prot_res_ids_sha1 = res_maps.prot_res_ids_sha1
        qc.n_lig_atom = int(mol.GetNumAtoms())

        tmp_root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"plip_{complex_dir.name}_", dir=str(tmp_root)) as tmpdir_s:
            tmpdir = Path(tmpdir_s)
            complex_pdb = tmpdir / f"{complex_dir.name}_plip_input.pdb"
            lig_serial_to_atom_idx = _write_temp_complex_pdb(pdb_path, mol, complex_pdb)
            plip_out = tmpdir / "plip_out"
            xml_path = _run_plip_on_complex(
                complex_pdb=complex_pdb,
                out_dir=plip_out,
                plip_mode=plip_mode,
                plip_cmd=plip_cmd,
                keep_hydrogens=keep_hydrogens,
                allow_fix=allow_fix,
                verbose=verbose,
            )
            qc.plip_xml_path = str(xml_path)
            instances = _parse_instances_from_xml(
                xml_path=xml_path,
                mol=mol,
                res_maps=res_maps,
                lig_serial_to_atom_idx=lig_serial_to_atom_idx,
            )
            sidecar = _instances_to_sidecar(instances, res_maps=res_maps, lig_n_atom=mol.GetNumAtoms(), dtype=dtype)
            _save_pt(sidecar, out_pt)

            if keep_plip_artifacts:
                art_dir = complex_dir / (Path(out_name).stem + "_plip")
                art_dir.mkdir(parents=True, exist_ok=True)
                shutil.copy2(complex_pdb, art_dir / complex_pdb.name)
                if xml_path.exists():
                    copied_xml = art_dir / xml_path.name
                    shutil.copy2(xml_path, copied_xml)
                    qc.plip_xml_path = str(copied_xml)
                txts = sorted(plip_out.rglob("*.txt"))
                for t in txts[:4]:
                    shutil.copy2(t, art_dir / t.name)

        qc.n_pair = int(sidecar["pair_index"].shape[1])
        qc.n_inst = int(sidecar["inst_type_id"].shape[0])
        qc.n_type_nonzero = int((sidecar["pair_type_mask"].sum(dim=0) > 0).sum().item()) if qc.n_pair > 0 else 0
        qc.ok = True
        qc.code = "OK"
        qc.message = ""

        meta_out = {
            "interaction_version": INTERACTION_VERSION,
            "complex_id": meta.get("complex_id", complex_dir.name),
            "graph_version": meta.get("graph_version", None),
            "interaction_tool": "PLIP",
            "input_protein_pdb": pdb_path,
            "input_ligand_sdf": sdf_path,
            "interaction_type_vocab": list(TYPE_VOCAB),
            "alignment": {
                "ligand_order": "pair_index[0] matches graph.lig_atom_* / RDKit SDF atom order",
                "protein_order": "pair_index[1] matches graph.prot_res_ids order",
                "prot_res_ids_sha1": res_maps.prot_res_ids_sha1,
            },
            "plip": {
                "mode": str(plip_mode),
                "plip_cmd": str(plip_cmd),
                "keep_hydrogens": bool(keep_hydrogens),
                "allow_fix": bool(allow_fix),
                "notes": [
                    "Temporary complex PDB is assembled from cleaned protein PDB plus ligand SDF converted to HETATM with CONECT.",
                    "PLIP is run with --nopdbcanmap so ligand serials remain directly tied to the generated PDB serial numbers.",
                ],
            },
            "schema_notes": [
                "pair_* fields are for direct sparse supervision.",
                "inst_* fields preserve richer interaction-instance semantics for later reuse.",
                "Same atom-residue pair can carry multiple interaction types; pair_type_mask is multi-hot and pair_type_bits is the compact bitmask.",
            ],
        }
        out_meta.write_text(json.dumps(meta_out, indent=2, ensure_ascii=False), encoding="utf-8")
        out_qc.write_text(json.dumps(asdict(qc), indent=2, ensure_ascii=False), encoding="utf-8")
        return asdict(qc)

    except Exception as e:
        qc.ok = False
        qc.code = "FAIL"
        qc.message = f"{type(e).__name__}: {e}"
        out_qc.write_text(json.dumps(asdict(qc), indent=2, ensure_ascii=False), encoding="utf-8")
        return asdict(qc)


def _build_one_worker(task: Dict[str, object]) -> Tuple[str, Dict[str, object]]:
    complex_dir = Path(str(task["complex_dir"]))
    qc = build_one(
        complex_dir=complex_dir,
        out_name=str(task["out_name"]),
        overwrite=bool(task["overwrite"]),
        dtype=str(task["dtype"]),
        plip_mode=str(task["plip_mode"]),
        plip_cmd=str(task["plip_cmd"]),
        keep_hydrogens=bool(task["keep_hydrogens"]),
        allow_fix=bool(task["allow_fix"]),
        keep_plip_artifacts=bool(task["keep_plip_artifacts"]),
        tmp_root=Path(str(task["tmp_root"])),
        verbose=bool(task["verbose"]),
    )
    return str(complex_dir), qc


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Build PLIP-based interaction sidecars for cached MultiFlowDock complexes."
    )
    ap.add_argument(
        "--graph_cache_root",
        "--cache_root",
        dest="graph_cache_root",
        required=True,
        help="Root of graph cache (contains <complex_id>/graph.pt). "
             "Supports both --graph_cache_root and --cache_root for compatibility.",
    )
    ap.add_argument("--out_name", default="interaction_sidecar.pt", help="Sidecar filename to write inside each complex dir")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--id_list", default=None, help="Optional text file with one complex_id per line")
    ap.add_argument("--max_complexes", type=int, default=0, help="If > 0, only process the first N complexes after filtering by --id_list")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"], help="Float dtype for stored distances")

    ap.add_argument("--plip_mode", default="auto", choices=["auto", "cmd", "docker"], help="How to invoke PLIP")
    ap.add_argument("--plip_cmd", default="", help="Custom PLIP command, e.g. 'python /path/to/plip/plipcmd.py' or 'plip'")
    ap.add_argument("--keep_hydrogens", action="store_true", help="Pass --nohydro to PLIP; use only if inputs already contain reliable hydrogens")
    ap.add_argument("--allow_fix", action="store_true", help="Allow PLIP automatic PDB fixing; default is off to preserve atom serials")
    ap.add_argument("--keep_plip_artifacts", action="store_true", help="Keep final PLIP input/XML artifacts beside each complex")
    ap.add_argument(
        "--tmp_dir",
        default="/home/dataset-local/data_local/wuzheyu/tmp",
        help="Directory used for ALL temporary files. Temporary PLIP inputs/outputs will only be created under this directory.",
    )

    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--log_every", type=int, default=50)
    ap.add_argument("--fail_fast", action="store_true")
    ap.add_argument("--n_jobs", type=int, default=1, help="Number of complexes to process in parallel. Each PLIP subprocess still uses --maxthreads 1.")

    args = ap.parse_args()

    cache_root = Path(args.graph_cache_root).expanduser().resolve()
    if not cache_root.exists():
        raise FileNotFoundError(cache_root)

    tmp_root = Path(args.tmp_dir).expanduser().resolve()
    tmp_root.mkdir(parents=True, exist_ok=True)

    dirs = _find_complex_dirs(cache_root)
    if args.id_list:
        keep = {x.strip() for x in Path(args.id_list).read_text(encoding="utf-8").splitlines() if x.strip()}
        dirs = [d for d in dirs if d.name in keep]
    if int(args.max_complexes) > 0:
        dirs = dirs[: int(args.max_complexes)]

    total = len(dirs)
    if total == 0:
        print("No complex directories found.", flush=True)
        return

    ok = 0
    fail = 0
    skip = 0
    t0 = time.time()
    print(
        f"[INTERACTION] start total={total} n_jobs={int(args.n_jobs)} "
        f"plip_mode={args.plip_mode} overwrite={bool(args.overwrite)} tmp_dir={tmp_root}",
        flush=True,
    )

    def record_result(i: int, d: Path, qc: Dict[str, object]) -> None:
        nonlocal ok, fail, skip
        code = str(qc.get("code", ""))
        if code == "OK":
            ok += 1
            if args.verbose:
                print(f"[OK] {d.name}: pairs={qc.get('n_pair', 0)} inst={qc.get('n_inst', 0)} msg={qc.get('message', '')}", flush=True)
        elif code == "SKIP":
            skip += 1
            if args.verbose:
                print(f"[SKIP] {d.name}: {qc.get('message', '')}", flush=True)
        else:
            fail += 1
            print(f"[FAIL] {d.name}: {code} {qc.get('message', '')}", flush=True)
            if args.fail_fast:
                print(json.dumps(qc, ensure_ascii=False, indent=2), flush=True)
                raise SystemExit(1)
        if args.verbose or (args.log_every > 0 and (i % args.log_every == 0 or i == total)):
            elapsed = time.time() - t0
            done = ok + skip + fail
            rate = done / max(1e-6, elapsed)
            eta = (total - done) / rate if rate > 0 else 0.0
            print(
                f"[PROGRESS] {done}/{total} ok={ok} skip={skip} fail={fail} "
                f"elapsed={_fmt_duration(elapsed)} rate={rate:.2f}/s eta={_fmt_duration(eta)}",
                flush=True,
            )

    def make_task(d: Path) -> Dict[str, object]:
        return {
            "complex_dir": str(d),
            "out_name": str(args.out_name),
            "overwrite": bool(args.overwrite),
            "dtype": str(args.dtype),
            "plip_mode": str(args.plip_mode),
            "plip_cmd": str(args.plip_cmd),
            "keep_hydrogens": bool(args.keep_hydrogens),
            "allow_fix": bool(args.allow_fix),
            "keep_plip_artifacts": bool(args.keep_plip_artifacts),
            "tmp_root": str(tmp_root),
            "verbose": bool(args.verbose),
        }

    def run_one(d: Path) -> Dict[str, object]:
        return build_one(
            complex_dir=d,
            out_name=args.out_name,
            overwrite=args.overwrite,
            dtype=args.dtype,
            plip_mode=args.plip_mode,
            plip_cmd=args.plip_cmd,
            keep_hydrogens=bool(args.keep_hydrogens),
            allow_fix=bool(args.allow_fix),
            keep_plip_artifacts=bool(args.keep_plip_artifacts),
            tmp_root=tmp_root,
            verbose=bool(args.verbose),
        )

    if int(args.n_jobs) <= 1:
        for i, d in enumerate(dirs, start=1):
            record_result(i, d, run_one(d))
    else:
        with ProcessPoolExecutor(max_workers=int(args.n_jobs)) as ex:
            fut_to_dir = {ex.submit(_build_one_worker, make_task(d)): d for d in dirs}
            for fut in as_completed(fut_to_dir):
                d = fut_to_dir[fut]
                try:
                    _, qc = fut.result()
                except Exception as e:
                    qc = {"code": "FAIL", "message": f"{type(e).__name__}: {e}"}
                record_result(ok + skip + fail + 1, d, qc)

    print(
        f"[DONE] total={total} ok={ok} skip={skip} fail={fail} "
        f"elapsed={_fmt_duration(time.time() - t0)} tmp_dir={tmp_root}",
        flush=True,
    )


if __name__ == "__main__":
    main()
