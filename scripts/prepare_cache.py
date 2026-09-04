#!/usr/bin/env python3
"""
prepare_cache.py

A single entrypoint to prepare MultiFlowDock cache for BOTH training and inference.

It supports two input modes:
  1) folder mode: your existing dataset folder (input_root/<cid>/...)
  2) csv mode: each row defines a protein-ligand pair (PDB path or sequence; ligand file path or SMILES)

It produces a reusable cache_root:
  cache_root/
    _inputs/<cid>/<cid>_protein.pdb
    _inputs/<cid>/<cid>_ligand.sdf
    _inputs/<cid>/pair.json
    <cid>/graph.pt meta.json qc.json
    <cid>/protein_esm_sidecar.pt (+meta/qc)          (optional)
    <cid>/energy_sidecar.pt (+meta/qc)               (optional)
    <cid>/rdkit_torsion_sidecar.pt (+meta/qc)       (optional)
    manifest.json
    index.csv                                        (csv mode only)

Design principles:
- For each complex: graph.pt must exist first. ESM/Energy/RDKit-torsion sidecars can be built in any order.
- Energy sidecar needs stable access to the input PDB/SDF paths; therefore csv mode materializes inputs under cache_root/_inputs.
- GPU usage is handled by launching one subprocess per selected GPU via CUDA_VISIBLE_DEVICES.
- Folding is implemented as a pluggable "external" backend (you provide a command template and params file).
  This keeps the pipeline stable while you iterate on folding quality later.

Examples
--------
(1) Folder mode (training-style):
python scripts/prepare_cache.py \
  --mode folder \
  --input_root /data1/wuzheyu/datasets/raw/CASF_2016 \
  --cache_root /data1/wuzheyu/datasets/cache/MultiFlowDock_CASF2016_anchor512_poolfps \
  --stages graph,esm,energy \
  --esm_model_path /data1/wuzheyu/software/esm/esm2_t33_650M_UR50D.pt \
  --gpus auto \
  --cpu_workers 8 \
  -- --seed_source input --anchor_max 512 --n_jobs 8

(2) CSV mode (inference-style):
python scripts/prepare_cache.py \
  --mode csv \
  --csv pairs.csv \
  --cache_root /data1/wuzheyu/datasets/cache/MultiFlowDock_infer_pairs \
  --protein_pdb_col protein_pdb --protein_seq_col protein_seq \
  --lig_path_col ligand_path --lig_smiles_col ligand_smiles \
  --esm_model_path /data1/wuzheyu/software/esm/esm2_t33_650M_UR50D.pt \
  --fold_backend external \
  --fold_params /data1/wuzheyu/models/fold/params.yaml \
  --fold_cmd "python /data1/wuzheyu/tools/fold/run.py --params {params} --fasta {fasta} --out {out_pdb}" \
  --stages inputs,graph,esm,energy \
  --gpus auto \
  --cpu_workers 8

Notes
-----
- Everything after `--` is forwarded to scripts/build_cache.py.
- This script assumes it is placed under <repo>/scripts/.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = Path(__file__).resolve().parent

DEFAULT_BUILD_CACHE = SCRIPTS_DIR / "build_cache.py"
DEFAULT_BUILD_ESM = SCRIPTS_DIR / "build_protein_esmembedding_sidecar_v2.py"
DEFAULT_BUILD_ENERGY = SCRIPTS_DIR / "build_energy_sidecar_v2.py"
DEFAULT_BUILD_INTERACTION = SCRIPTS_DIR / "build_interaction_sidecar_v1_preparecache_compatible_v1_2.py"
DEFAULT_BUILD_PROTATOM = SCRIPTS_DIR / "build_protein_atom_static.py"
DEFAULT_BUILD_PROTFLEX = SCRIPTS_DIR / "build_protein_flex_topology_sidecar.py"
DEFAULT_BUILD_RDKITTORSION = SCRIPTS_DIR / "build_rdkit_torsion_sidecar.py"


# ----------------------------- small utilities -----------------------------

def now_unix() -> int:
    return int(time.time())

def sha1_text(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8", errors="ignore")).hexdigest()

def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)

def atomic_write_json(path: Path, obj: dict) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False))

def run_cmd(cmd: List[str], env: Optional[Dict[str, str]] = None, cwd: Optional[Path] = None) -> None:
    p = subprocess.run(cmd, env=env, cwd=str(cwd) if cwd else None)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed (rc={p.returncode}): {' '.join(cmd)}")

def ensure_symlink_or_copy(src: Path, dst: Path, link: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if link:
        os.symlink(str(src), str(dst))
    else:
        shutil.copy2(str(src), str(dst))

def parse_stages(s: str) -> List[str]:
    parts = [x.strip().lower() for x in s.split(",") if x.strip()]
    allowed = {"inputs", "graph", "protatom", "protflex", "rdkittorsion", "esm", "energy", "interaction"}
    for p in parts:
        if p not in allowed:
            raise ValueError(f"Unknown stage: {p}. Allowed: {sorted(allowed)}")
    return parts

def list_cache_ids(cache_root: Path) -> List[str]:
    ids = []
    for d in cache_root.iterdir():
        if d.is_dir() and (d / "graph.pt").exists():
            ids.append(d.name)
    ids.sort()
    return ids

def load_qc_ok(cache_root: Path, cid: str) -> bool:
    qc_path = cache_root / cid / "qc.json"
    try:
        qc = json.loads(qc_path.read_text(encoding="utf-8"))
        return bool(qc.get("ok", False))
    except Exception:
        return False

def existing_sidecar_ids(cache_root: Path, cids: List[str], fname: str) -> List[str]:
    out = []
    for cid in cids:
        if (cache_root / cid / fname).exists():
            out.append(cid)
    return out

def missing_sidecar_ids(cache_root: Path, cids: List[str], fname: str) -> List[str]:
    out = []
    for cid in cids:
        if not (cache_root / cid / fname).exists():
            out.append(cid)
    return out

def partition(items: List[str], n: int) -> List[List[str]]:
    if n <= 1:
        return [items]
    out = [[] for _ in range(n)]
    for i, x in enumerate(items):
        out[i % n].append(x)
    return out

# ----------------------------- console + log control -----------------------------

_LOG_FH = None  # set in main()

def _ts() -> str:
    return time.strftime("%H:%M:%S", time.localtime())

def _log_line(msg: str) -> str:
    return f"[{_ts()}] {msg}"

def log(msg: str) -> None:
    line = _log_line(msg)
    print(line, flush=True)
    global _LOG_FH
    if _LOG_FH is not None:
        try:
            _LOG_FH.write(line + "\n")
            _LOG_FH.flush()
        except Exception:
            pass

def ensure_logs_dir(cache_root: Path) -> Path:
    d = cache_root / "logs"
    d.mkdir(parents=True, exist_ok=True)
    return d

def tail_lines(path: Path, n: int = 60) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        if len(lines) <= n:
            return "\n".join(lines)
        return "\n".join(lines[-n:])
    except Exception as e:
        return f"<failed to read log {path}: {type(e).__name__}: {e}>"

def disable_rdkit_logging() -> None:
    """Suppress noisy RDKit rdApp.* logs (e.g., SMARTS Parse Error) if RDKit is available."""
    try:
        from rdkit import RDLogger  # type: ignore
        RDLogger.DisableLog("rdApp.*")
    except Exception:
        return


# ----------------------------- GPU query / selection -----------------------------

def query_gpus() -> List[Tuple[int, int]]:
    """
    Return list of (gpu_index, free_mem_mb), descending by free mem.
    Uses `nvidia-smi`. If unavailable, returns [].
    """
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
        ).decode("utf-8", errors="ignore")
    except Exception:
        return []
    res = []
    for line in out.strip().splitlines():
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            idx = int(parts[0])
            free = int(parts[1])
            res.append((idx, free))
        except Exception:
            continue
    res.sort(key=lambda x: x[1], reverse=True)
    return res

def parse_gpu_ids(gpus: str) -> Optional[List[int]]:
    """
    gpus:
      - "auto" -> None (auto select)
      - "0,1,2" -> [0,1,2]
      - "" -> []
    """
    gpus = (gpus or "").strip().lower()
    if gpus == "auto":
        return None
    if gpus == "":
        return []
    return [int(x.strip()) for x in gpus.split(",") if x.strip()]

def select_gpus(
    gpu_ids: Optional[List[int]],
    min_free_mb: int,
    max_gpus: int,
    wait: bool,
    poll_sec: int,
) -> List[int]:
    """
    Select GPUs meeting free-mem threshold. If gpu_ids is None -> auto pick.
    If wait=True, poll until at least one GPU is available.
    """
    while True:
        info = query_gpus()
        if not info:
            return []  # no nvidia-smi / no GPUs
        if gpu_ids is not None:
            info = [x for x in info if x[0] in set(gpu_ids)]
        picked = [idx for idx, free in info if free >= min_free_mb][:max_gpus]
        if picked:
            return picked
        if not wait:
            return []
        time.sleep(max(1, int(poll_sec)))


# ----------------------------- CSV materialization -----------------------------

@dataclass
class PairSpec:
    cid: str
    protein_pdb: Optional[str] = None
    protein_seq: Optional[str] = None
    ligand_path: Optional[str] = None
    ligand_smiles: Optional[str] = None
    row_index: int = -1

def _rdkit_available() -> bool:
    try:
        import rdkit  # noqa: F401
        return True
    except Exception:
        return False

def smiles_to_sdf(smiles: str, out_sdf: Path, num_confs: int, seed: int, optimize: str) -> None:
    """
    Generate a 3D conformer for a SMILES and write to SDF.
    Requires RDKit.
    """
    if not _rdkit_available():
        raise RuntimeError("RDKit is required for SMILES->3D but is not available in this environment.")
    from rdkit import Chem
    from rdkit.Chem import AllChem

    # suppress RDKit C++ logging noise (SMARTS parse errors etc.)
    try:
        from rdkit import RDLogger  # type: ignore
        RDLogger.DisableLog("rdApp.*")
    except Exception:
        pass
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Failed to parse SMILES: {smiles}")
    mol = Chem.AddHs(mol)

    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed) & 0xFFFFFFFF
    params.numThreads = 0

    conf_ids = AllChem.EmbedMultipleConfs(mol, numConfs=int(max(1, num_confs)), params=params)
    if not conf_ids:
        raise RuntimeError("RDKit failed to generate any conformer (EmbedMultipleConfs returned empty).")

    best_id = int(conf_ids[0])
    best_e = None

    optimize = (optimize or "mmff").lower().strip()
    if optimize in {"mmff", "uff"}:
        for cid in conf_ids:
            try:
                if optimize == "mmff":
                    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
                    if props is None:
                        raise RuntimeError("MMFF properties unavailable for this molecule.")
                    ff = AllChem.MMFFGetMoleculeForceField(mol, props, confId=int(cid))
                else:
                    ff = AllChem.UFFGetMoleculeForceField(mol, confId=int(cid))
                ff.Minimize(maxIts=200)
                e = float(ff.CalcEnergy())
                if best_e is None or e < best_e:
                    best_e = e
                    best_id = int(cid)
            except Exception:
                # If one conformer fails optimization, ignore it.
                continue

    w = Chem.SDWriter(str(out_sdf))
    mol.SetProp("_Name", out_sdf.stem)
    # keep only best conformer
    conf = mol.GetConformer(best_id)
    outmol = Chem.Mol(mol)
    outmol.RemoveAllConformers()
    outmol.AddConformer(conf, assignId=True)
    w.write(outmol)
    w.close()

def write_pair_json(path: Path, obj: dict) -> None:
    atomic_write_json(path, obj)

def build_pair_specs_from_csv(
    csv_path: Path,
    id_col: Optional[str],
    protein_pdb_col: str,
    protein_seq_col: str,
    lig_path_col: str,
    lig_smiles_col: str,
    start_row: int,
    limit_rows: int,
) -> List[PairSpec]:
    rows: List[PairSpec] = []
    with csv_path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for i, r in enumerate(reader):
            row_idx = i + 1  # 1-based (excluding header)
            if row_idx < start_row:
                continue
            if limit_rows > 0 and len(rows) >= limit_rows:
                break
            cid = None
            if id_col and r.get(id_col, "").strip():
                cid = r[id_col].strip()
            # extract fields
            ppdb = (r.get(protein_pdb_col, "") or "").strip() if protein_pdb_col else ""
            pseq = (r.get(protein_seq_col, "") or "").strip() if protein_seq_col else ""
            lpath = (r.get(lig_path_col, "") or "").strip() if lig_path_col else ""
            lsmiles = (r.get(lig_smiles_col, "") or "").strip() if lig_smiles_col else ""

            if cid is None:
                key = f"pdb={ppdb}|seq={pseq}|ligpath={lpath}|smiles={lsmiles}"
                cid = f"pair_{sha1_text(key)[:12]}"
            rows.append(PairSpec(cid=cid, protein_pdb=ppdb or None, protein_seq=pseq or None,
                                 ligand_path=lpath or None, ligand_smiles=lsmiles or None, row_index=row_idx))
    # enforce uniqueness
    seen: Dict[str, int] = {}
    out: List[PairSpec] = []
    for ps in rows:
        if ps.cid not in seen:
            seen[ps.cid] = 1
            out.append(ps)
        else:
            k = seen[ps.cid]
            seen[ps.cid] += 1
            ps.cid = f"{ps.cid}_{k}"
            out.append(ps)
    return out

def materialize_inputs_csv(
    pair_specs: List[PairSpec],
    inputs_root: Path,
    link_inputs: bool,
    fold_backend: str,
    fold_params: Optional[str],
    fold_cmd: Optional[str],
    fold_gpus: List[int],
    fold_min_free_mb: int,
    fold_poll_sec: int,
    fold_wait: bool,
    lig_num_confs: int,
    lig_seed: int,
    lig_optimize: str,
) -> Tuple[List[str], List[dict]]:
    """
    Create cache_root/_inputs/<cid> with protein+ligand files.
    Returns (ok_cids, index_rows_for_csv).
    """
    inputs_root.mkdir(parents=True, exist_ok=True)

    index_rows = []
    ok_cids = []

    # 1) materialize PDB-path proteins immediately; collect seq proteins for folding
    seq_tasks: List[Tuple[str, str, Path]] = []  # (cid, seq, out_pdb)
    for ps in pair_specs:
        cid = ps.cid
        d = inputs_root / cid
        d.mkdir(parents=True, exist_ok=True)
        out_pdb = d / f"{cid}_protein.pdb"
        out_sdf = d / f"{cid}_ligand.sdf"
        pair_json = d / "pair.json"

        rec = {"cid": cid, "row_index": ps.row_index, "ok": False, "error": "", "created_at_unix": now_unix()}

        try:
            # protein
            if ps.protein_pdb:
                src = Path(ps.protein_pdb).expanduser()
                if not src.exists():
                    raise FileNotFoundError(f"protein_pdb not found: {src}")
                ensure_symlink_or_copy(src, out_pdb, link=link_inputs)
                rec["protein"] = {"source": "pdb_path", "src": str(src), "out_pdb": str(out_pdb), "fold": None}
            elif ps.protein_seq:
                if fold_backend.lower().strip() == "none":
                    raise RuntimeError("protein_seq provided but --fold_backend none. Provide PDB path or enable folding backend.")
                rec["protein"] = {"source": "sequence", "seq_len": len(ps.protein_seq), "out_pdb": str(out_pdb),
                                  "fold": {"backend": fold_backend, "params": fold_params, "cmd": fold_cmd}}
                seq_tasks.append((cid, ps.protein_seq, out_pdb))
            else:
                raise RuntimeError("No protein provided (need protein_pdb or protein_seq)")

            # ligand
            if ps.ligand_path:
                src = Path(ps.ligand_path).expanduser()
                if not src.exists():
                    raise FileNotFoundError(f"ligand_path not found: {src}")
                # if already .sdf, keep; else just copy as-is to .sdf name (downstream uses rdkit supplier)
                ensure_symlink_or_copy(src, out_sdf, link=link_inputs)
                rec["ligand"] = {"source": "path", "src": str(src), "out_sdf": str(out_sdf), "confgen": None}
            elif ps.ligand_smiles:
                smiles_to_sdf(ps.ligand_smiles, out_sdf, num_confs=lig_num_confs, seed=lig_seed + ps.row_index, optimize=lig_optimize)
                rec["ligand"] = {"source": "smiles", "smiles": ps.ligand_smiles, "out_sdf": str(out_sdf),
                                 "confgen": {"backend": "rdkit", "num_confs": int(lig_num_confs), "seed": int(lig_seed + ps.row_index), "optimize": lig_optimize}}
            else:
                raise RuntimeError("No ligand provided (need ligand_path or ligand_smiles)")

            # mark provisional ok (final ok will depend on folding tasks if any)
            rec["ok"] = True
        except Exception as e:
            rec["ok"] = False
            rec["error"] = f"{type(e).__name__}: {e}"

        write_pair_json(pair_json, rec)
        index_rows.append({
            "row_index": ps.row_index,
            "cid": cid,
            "ok": rec["ok"],
            "error": rec["error"],
        })

    # 2) run folding tasks (external backend)
    if seq_tasks:
        fb = fold_backend.lower().strip()
        if fb != "external":
            raise RuntimeError(f"Currently implemented fold backend: external. Got: {fold_backend}")

        if not fold_cmd:
            raise RuntimeError("--fold_cmd is required for --fold_backend external")
        if not fold_params:
            raise RuntimeError("--fold_params is required for --fold_backend external")

        # select GPUs for folding (may be empty -> run on CPU via external cmd if user prefers)
        if fold_gpus is None:
            fold_gpus = []
        if fold_gpus == []:
            # try auto-select if user passed auto in higher level
            pass

        # If user requested auto GPUs but none are available, still try running without CUDA_VISIBLE_DEVICES.
        # Many external folding tools also support CPU mode.
        if not fold_gpus:
            # attempt auto select once if possible
            auto = select_gpus(gpu_ids=None, min_free_mb=fold_min_free_mb, max_gpus=8, wait=fold_wait, poll_sec=fold_poll_sec)
            fold_gpus = auto or []

        groups = partition([t[0] for t in seq_tasks], max(1, len(fold_gpus) if fold_gpus else 1))
        cid_to_seq = {cid: seq for cid, seq, _ in seq_tasks}
        cid_to_out = {cid: out for cid, seq, out in seq_tasks}

        procs = []
        # We run "external folding" by per-GPU worker processes.
        # Each worker processes its assigned CIDs sequentially (model stays warm inside the external tool only if tool supports it).
        # This is the best we can do without re-implementing the folding model in Python here.
        for wi, cids in enumerate(groups):
            if not cids:
                continue
            gpu = fold_gpus[wi] if fold_gpus and wi < len(fold_gpus) else None

            # create a small worker script inline (python -c) to avoid OS-specific shell pitfalls
            worker_py = []
            worker_py.append("import os,subprocess,sys,hashlib,time")
            worker_py.append("from pathlib import Path")
            worker_py.append("def run(cmd):\n p=subprocess.run(cmd,shell=True)\n if p.returncode!=0: raise SystemExit(p.returncode)")
            worker_py.append(f"params={json.dumps(str(fold_params))}")
            worker_py.append(f"fold_cmd={json.dumps(str(fold_cmd))}")
            worker_py.append(f"cids={json.dumps(cids)}")
            worker_py.append(f"cid_to_seq={json.dumps({cid: cid_to_seq[cid] for cid in cids})}")
            worker_py.append(f"cid_to_out={json.dumps({cid: str(cid_to_out[cid]) for cid in cids})}")
            worker_py.append("for cid in cids:\n seq=cid_to_seq[cid]\n out_pdb=cid_to_out[cid]\n d=str(Path(out_pdb).parent)\n fasta=str(Path(d)/f\"{cid}.fasta\")\n open(fasta,'w',encoding='utf-8').write(f\">{cid}\\n{seq}\\n\")\n cmd=fold_cmd.format(params=params,fasta=fasta,out_pdb=out_pdb)\n run(cmd)")
            pycode = ";".join(worker_py)

            env = os.environ.copy()
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(gpu)

            # redirect folding worker output to logs to keep console clean
            logs_dir = (inputs_root.parent / "logs")
            logs_dir.mkdir(parents=True, exist_ok=True)
            log_path = logs_dir / f"fold_external_w{wi}.log"
            logf = log_path.open("w", encoding="utf-8")
            procs.append((subprocess.Popen([sys.executable, "-c", pycode], env=env, stdout=logf, stderr=subprocess.STDOUT), logf))

        # wait
        for p, logf in procs:
            rc = p.wait()
            try:
                logf.close()
            except Exception:
                pass
            if rc != 0:
                raise RuntimeError(f"External folding worker failed with rc={rc}. See logs under {inputs_root.parent / 'logs'}")

        # update pair.json status after folding
        for cid, seq, out_pdb in seq_tasks:
            d = inputs_root / cid
            pair_json = d / "pair.json"
            rec = json.loads(pair_json.read_text(encoding="utf-8"))
            if not Path(out_pdb).exists():
                rec["ok"] = False
                rec["error"] = "FOLD_FAIL: folded pdb not produced"
            rec["protein"]["fold"]["done_at_unix"] = now_unix()
            write_pair_json(pair_json, rec)

    # 3) final ok_cids from pair.json
    for ps in pair_specs:
        cid = ps.cid
        rec = json.loads((inputs_root / cid / "pair.json").read_text(encoding="utf-8"))
        if bool(rec.get("ok", False)):
            ok_cids.append(cid)

    return ok_cids, index_rows


# ----------------------------- progress parsing -----------------------------

_PROGRESS_RE = re.compile(r"\[PROGRESS\]\s+(?P<done>\d+)\/(?P<total>\d+)\s+ok=(?P<ok>\d+)\s+skip=(?P<skip>\d+)\s+fail=(?P<fail>\d+)")
_DONE_RE = re.compile(r"(?:\[DONE\]|DONE)\s+total=(?P<total>\d+)\s+ok=(?P<ok>\d+)\s+skip=(?P<skip>\d+)\s+fail=(?P<fail>\d+)")
_GRAPH_LINE_RE = re.compile(r"^\[(?P<cid>.+?)\]\s+ok=(?P<ok>True|False)\s+code=(?P<code>[^\s]+)")

@dataclass
class WorkerHandle:
    proc: subprocess.Popen
    log_path: Path
    logf: object
    total: int


def _read_lines(path: Path) -> List[str]:
    try:
        return path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except Exception:
        return []


def _parse_sidecar_worker_log(log_path: Path, fallback_total: int) -> Dict[str, int]:
    lines = _read_lines(log_path)
    done = ok = skip = fail = 0
    total = fallback_total
    for line in lines:
        m = _PROGRESS_RE.search(line)
        if m:
            done = int(m.group('done'))
            total = int(m.group('total'))
            ok = int(m.group('ok'))
            skip = int(m.group('skip'))
            fail = int(m.group('fail'))
        m2 = _DONE_RE.search(line)
        if m2:
            total = int(m2.group('total'))
            ok = int(m2.group('ok'))
            skip = int(m2.group('skip'))
            fail = int(m2.group('fail'))
            done = ok + skip + fail
    # if no explicit progress line was found, infer from per-item tags
    if done == 0 and lines:
        ok = sum(1 for line in lines if '[OK]' in line)
        skip = sum(1 for line in lines if '[SKIP]' in line)
        fail = sum(1 for line in lines if '[FAIL]' in line)
        done = ok + skip + fail
        total = fallback_total
    return {'done': done, 'total': total, 'ok': ok, 'skip': skip, 'fail': fail}


def _count_graph_done(cache_root: Path) -> int:
    done = 0
    try:
        for d in cache_root.iterdir():
            if not d.is_dir() or d.name in {"_inputs", "logs"}:
                continue
            if (d / "graph.pt").exists() and (d / "meta.json").exists() and (d / "qc.json").exists():
                done += 1
    except Exception:
        return 0
    return done


def _parse_graph_log(log_path: Path, fallback_total: int) -> Dict[str, int]:
    lines = _read_lines(log_path)
    done = ok = fail = 0
    seen = set()
    for line in lines:
        m = _GRAPH_LINE_RE.match(line.strip())
        if not m:
            continue
        cid = m.group('cid')
        if cid in seen:
            continue
        seen.add(cid)
        done += 1
        if m.group('ok') == 'True':
            ok += 1
        else:
            fail += 1
    return {'done': done, 'total': fallback_total, 'ok': ok, 'skip': 0, 'fail': fail}


def _graph_progress_stats(cache_root: Path, total: int, log_path: Path) -> Dict[str, int]:
    done = _count_graph_done(cache_root)
    parsed = _parse_graph_log(log_path, total)
    fail = int(parsed.get('fail', 0))
    ok = int(parsed.get('ok', 0))
    if ok + fail < done:
        ok = max(ok, done - fail)
    elif ok + fail > done:
        done = ok + fail
    return {'done': done, 'total': total, 'ok': ok, 'skip': 0, 'fail': fail}


def _log_stage_progress(stage_tag: str, stats: Dict[str, int]) -> None:
    total = max(0, int(stats.get('total', 0)))
    done = max(0, int(stats.get('done', 0)))
    ok = max(0, int(stats.get('ok', 0)))
    skip = max(0, int(stats.get('skip', 0)))
    fail = max(0, int(stats.get('fail', 0)))
    pct = (100.0 * done / total) if total > 0 else 0.0
    log(f"[{stage_tag}] progress | done={done}/{total} ({pct:.1f}%) | ok={ok} skip={skip} fail={fail}")


def wait_for_graph_with_progress(proc: subprocess.Popen, cache_root: Path, log_path: Path, total: int, poll_sec: int = 5) -> None:
    last = None
    while True:
        rc = proc.poll()
        stats = _graph_progress_stats(cache_root, total, log_path)
        current = (stats['done'], stats['ok'], stats['fail'])
        if current != last:
            _log_stage_progress('graph', stats)
            last = current
        if rc is not None:
            break
        time.sleep(max(1, int(poll_sec)))
    if proc.returncode != 0:
        raise RuntimeError(f"build_cache failed (rc={proc.returncode}). See log: {log_path}")
    stats = _graph_progress_stats(cache_root, total, log_path)
    _log_stage_progress('graph', stats)


def launch_sidecar_workers(
    script: Path,
    base_args: List[str],
    id_groups: List[List[str]],
    env_groups: List[Optional[Dict[str, str]]],
    cwd: Path,
    logs_dir: Path,
    stage_tag: str,
    worker_extra_args: Optional[List[List[str]]] = None,
) -> List[WorkerHandle]:
    handles: List[WorkerHandle] = []
    tmp_dir = logs_dir / '.prepare_cache_tmp'
    tmp_dir.mkdir(parents=True, exist_ok=True)
    for i, ids in enumerate(id_groups):
        if not ids:
            continue
        id_list_path = tmp_dir / f'id_list_{script.stem}_{i}.txt'
        atomic_write_text(id_list_path, '\n'.join(ids) + '\n')
        log_path = logs_dir / f'{stage_tag}_{script.stem}_w{i}.log'
        logf = log_path.open('w', encoding='utf-8')
        cmd = [sys.executable, str(script)] + list(base_args)
        if worker_extra_args and i < len(worker_extra_args):
            cmd.extend(worker_extra_args[i])
        cmd.extend(['--id_list', str(id_list_path)])
        env = env_groups[i] if i < len(env_groups) else None
        p = subprocess.Popen(cmd, env=env, cwd=str(cwd), stdout=logf, stderr=subprocess.STDOUT)
        handles.append(WorkerHandle(proc=p, log_path=log_path, logf=logf, total=len(ids)))
    return handles


def monitor_sidecar_workers(stage_tag: str, handles: List[WorkerHandle], poll_sec: int = 5) -> List[Path]:
    last = None
    log_paths = [h.log_path for h in handles]
    while True:
        alive = False
        agg = {'done': 0, 'total': 0, 'ok': 0, 'skip': 0, 'fail': 0}
        for h in handles:
            if h.proc.poll() is None:
                alive = True
            stats = _parse_sidecar_worker_log(h.log_path, h.total)
            for k in agg:
                agg[k] += int(stats.get(k, 0))
        current = (agg['done'], agg['ok'], agg['skip'], agg['fail'])
        if current != last:
            _log_stage_progress(stage_tag, agg)
            last = current
        if not alive:
            break
        time.sleep(max(1, int(poll_sec)))

    failed = []
    for h in handles:
        rc = h.proc.wait()
        try:
            h.logf.close()
        except Exception:
            pass
        if rc != 0:
            failed.append((h.log_path, rc))
    agg = {'done': 0, 'total': 0, 'ok': 0, 'skip': 0, 'fail': 0}
    for h in handles:
        stats = _parse_sidecar_worker_log(h.log_path, h.total)
        for k in agg:
            agg[k] += int(stats.get(k, 0))
    _log_stage_progress(stage_tag, agg)
    if failed:
        for lp, rc in failed:
            log(f"[{stage_tag}] worker failed rc={rc}. log={lp}")
            log(tail_lines(lp, n=60))
        raise RuntimeError(f"{stage_tag} stage failed: {len(failed)} worker(s) non-zero exit.")
    return log_paths


def run_sidecar_workers(
    script: Path,
    base_args: List[str],
    id_groups: List[List[str]],
    env_groups: List[Optional[Dict[str, str]]],
    cwd: Path,
    logs_dir: Path,
    stage_tag: str,
    worker_extra_args: Optional[List[List[str]]] = None,
    poll_sec: int = 5,
) -> List[Path]:
    handles = launch_sidecar_workers(script, base_args, id_groups, env_groups, cwd, logs_dir, stage_tag, worker_extra_args=worker_extra_args)
    return monitor_sidecar_workers(stage_tag, handles, poll_sec=poll_sec)


def run_stage_groups_concurrently(stage_defs: List[Dict], poll_sec: int = 5) -> None:
    active = []
    for sd in stage_defs:
        handles = launch_sidecar_workers(
            script=sd['script'],
            base_args=sd['base_args'],
            id_groups=sd['id_groups'],
            env_groups=sd['env_groups'],
            cwd=sd['cwd'],
            logs_dir=sd['logs_dir'],
            stage_tag=sd['stage_tag'],
            worker_extra_args=sd.get('worker_extra_args'),
        )
        active.append({'stage_tag': sd['stage_tag'], 'handles': handles})

    last = {}
    while True:
        any_alive = False
        for sd in active:
            agg = {'done': 0, 'total': 0, 'ok': 0, 'skip': 0, 'fail': 0}
            for h in sd['handles']:
                if h.proc.poll() is None:
                    any_alive = True
                stats = _parse_sidecar_worker_log(h.log_path, h.total)
                for k in agg:
                    agg[k] += int(stats.get(k, 0))
            current = (agg['done'], agg['ok'], agg['skip'], agg['fail'])
            if last.get(sd['stage_tag']) != current:
                _log_stage_progress(sd['stage_tag'], agg)
                last[sd['stage_tag']] = current
        if not any_alive:
            break
        time.sleep(max(1, int(poll_sec)))

    failed = []
    for sd in active:
        for h in sd['handles']:
            rc = h.proc.wait()
            try:
                h.logf.close()
            except Exception:
                pass
            if rc != 0:
                failed.append((sd['stage_tag'], h.log_path, rc))
        agg = {'done': 0, 'total': 0, 'ok': 0, 'skip': 0, 'fail': 0}
        for h in sd['handles']:
            stats = _parse_sidecar_worker_log(h.log_path, h.total)
            for k in agg:
                agg[k] += int(stats.get(k, 0))
        _log_stage_progress(sd['stage_tag'], agg)

    if failed:
        for stage_tag, lp, rc in failed:
            log(f"[{stage_tag}] worker failed rc={rc}. log={lp}")
            log(tail_lines(lp, n=60))
        raise RuntimeError(f"Concurrent stages failed: {len(failed)} worker(s) non-zero exit.")


# ----------------------------- orchestration -----------------------------

def call_build_cache(
    build_cache_script: Path,
    input_root: Path,
    cache_root: Path,
    forwarded_args: List[str],
    log_path: Path,
    total: int = 0,
    poll_sec: int = 5,
) -> None:
    cmd = [sys.executable, str(build_cache_script), "--input_root", str(input_root), "--output_root", str(cache_root)]
    cmd.extend(forwarded_args or [])
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdout=f, stderr=subprocess.STDOUT)
        wait_for_graph_with_progress(proc, cache_root=cache_root, log_path=log_path, total=int(total), poll_sec=int(poll_sec))

def main() -> None:
    ap = argparse.ArgumentParser(description="Unified cache preparation for MultiFlowDock (training + inference).")
    ap.add_argument("--mode", required=True, choices=["folder", "csv"], help="Input mode.")
    ap.add_argument("--cache_root", required=True, type=str, help="Output cache root.")
    ap.add_argument("--input_root", default=None, type=str, help="(folder mode) dataset root with <cid>/ subfolders.")
    ap.add_argument("--csv", dest="csv_path", default=None, type=str, help="(csv mode) path to CSV file.")

    # CSV schema
    ap.add_argument("--id_col", default=None, type=str, help="Optional CSV column for complex_id (else auto-hash).")
    ap.add_argument("--protein_pdb_col", default="protein_pdb", type=str)
    ap.add_argument("--protein_seq_col", default="protein_seq", type=str)
    ap.add_argument("--lig_path_col", default="ligand_path", type=str)
    ap.add_argument("--lig_smiles_col", default="ligand_smiles", type=str)
    ap.add_argument("--start_row", type=int, default=1, help="(csv) 1-based start row (excluding header).")
    ap.add_argument("--limit_rows", type=int, default=0, help="(csv) process at most N rows (0=all).")

    # stages
    ap.add_argument("--stages", default="inputs,graph,esm,energy", type=str,
                    help="Comma-separated stages: inputs,graph,protatom,protflex,rdkittorsion,esm,energy,interaction")
    ap.add_argument("--link_inputs", action="store_true",
                    help="Materialize inputs by symlink instead of copy (faster, but paths must stay valid).")

    # folding
    ap.add_argument("--fold_backend", default="none", choices=["none", "external"],
                    help="Protein folding backend for sequence input (csv mode).")
    ap.add_argument("--fold_params", default=None, type=str, help="Folding model params/config file path.")
    ap.add_argument("--fold_cmd", default=None, type=str,
                    help="External folding command template. Placeholders: {params} {fasta} {out_pdb}")
    ap.add_argument("--fold_min_free_mem_mb", type=int, default=24000)
    ap.add_argument("--fold_wait_for_gpu", action="store_true")
    ap.add_argument("--fold_poll_sec", type=int, default=30)

    # ligand conformer generation
    ap.add_argument("--lig_num_confs", type=int, default=1)
    ap.add_argument("--lig_seed", type=int, default=0)
    ap.add_argument("--lig_optimize", type=str, default="mmff", choices=["mmff", "uff", "none"])

    # build scripts
    ap.add_argument("--build_cache_script", type=str, default=str(DEFAULT_BUILD_CACHE))
    ap.add_argument("--build_esm_script", type=str, default=str(DEFAULT_BUILD_ESM))
    ap.add_argument("--build_energy_script", type=str, default=str(DEFAULT_BUILD_ENERGY))
    ap.add_argument("--build_interaction_script", type=str, default=str(DEFAULT_BUILD_INTERACTION))
    ap.add_argument("--build_protatom_script", type=str, default=str(DEFAULT_BUILD_PROTATOM))
    ap.add_argument("--build_protflex_script", type=str, default=str(DEFAULT_BUILD_PROTFLEX))
    ap.add_argument("--build_rdkittorsion_script", type=str, default=str(DEFAULT_BUILD_RDKITTORSION))

    # ESM options
    ap.add_argument("--esm_model_path", default=None, type=str, help="Local ESM2 checkpoint path.")
    ap.add_argument("--esm_layer", type=int, default=-1)
    ap.add_argument("--esm_dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--esm_sidecar_name", default="protein_esm_sidecar.pt", type=str)
    ap.add_argument("--esm_overwrite", action="store_true")
    ap.add_argument("--esm_min_free_mem_mb", type=int, default=20000)

    # energy options
    ap.add_argument("--energy_out_name", default="energy_sidecar.pt", type=str)
    ap.add_argument("--energy_dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--energy_overwrite", action="store_true")
    ap.add_argument("--cpu_workers", type=int, default=4, help="Parallel workers for CPU sidecar generation.")
    ap.add_argument("--interaction_out_name", default="interaction_sidecar.pt", type=str)
    ap.add_argument("--interaction_dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--interaction_overwrite", action="store_true")
    ap.add_argument("--interaction_workers", type=int, default=0, help="Parallel workers for interaction sidecar generation (0 => cpu_workers).")
    ap.add_argument("--interaction_plip_mode", default="auto", choices=["auto", "cmd", "docker"])
    ap.add_argument("--interaction_plip_cmd", default="", type=str)
    ap.add_argument("--interaction_keep_hydrogens", action="store_true")
    ap.add_argument("--interaction_allow_fix", action="store_true")
    ap.add_argument("--interaction_keep_plip_artifacts", action="store_true")
    ap.add_argument("--interaction_tmp_dir", default="/home/dataset-local/data_local/wuzheyu/tmp", type=str)
    ap.add_argument("--interaction_log_every", type=int, default=50)
    ap.add_argument("--interaction_fail_fast", action="store_true")

    # protein atom static options
    ap.add_argument("--protatom_out_name", default="protein_atom_static.pt", type=str)
    ap.add_argument("--protatom_overwrite", action="store_true")
    ap.add_argument("--protatom_keep_h", action="store_true")
    ap.add_argument("--protatom_workers", type=int, default=0, help="Parallel workers for protein atom static generation (0 => cpu_workers).")
    ap.add_argument("--protatom_log_every", type=int, default=50)
    ap.add_argument("--protatom_fail_fast", action="store_true")

    # protein flex topology sidecar options
    ap.add_argument("--protflex_static_name", default="protein_atom_static.pt", type=str)
    ap.add_argument("--protflex_out_name", default="protein_flex_topology_sidecar.pt", type=str)
    ap.add_argument("--protflex_overwrite", action="store_true")
    ap.add_argument("--protflex_workers", type=int, default=0, help="Parallel workers for protein flex topology sidecar generation (0 => cpu_workers).")
    ap.add_argument("--protflex_dist_core", type=float, default=3.5)
    ap.add_argument("--protflex_dist_outer", type=float, default=5.0)
    ap.add_argument("--protflex_top_k", type=int, default=0)
    ap.add_argument("--protflex_selection_mode", type=str, default="all_valid", choices=["seed_distance", "all_valid", "protein_only", "topology"], help="Default no-leak: all_valid/protein_only/topology builds protein-only movable chi topology for forward; ligand-derived masks remain labels/diagnostics. seed_distance is blocked unless --protflex_allow_legacy_seed_distance is set.")
    ap.add_argument("--protflex_allow_legacy_seed_distance", action="store_true", help="Dangerous ablation only: allow old ligand-distance-selected flex action-space construction.")
    ap.add_argument("--protflex_exclude_pro", action="store_true")
    ap.add_argument("--protflex_exclude_disulfide_cys", action="store_true")
    ap.add_argument("--protflex_log_every", type=int, default=50)
    ap.add_argument("--protflex_fail_fast", action="store_true")

    # RDKit torsion sidecar options
    ap.add_argument("--rdkittorsion_out_name", default="rdkit_torsion_sidecar.pt", type=str)
    ap.add_argument("--rdkit_min_energy_out_name", default="ligand_rdkit_min_energy_sidecar.pt", type=str)
    ap.add_argument("--rdkittorsion_overwrite", action="store_true")
    ap.add_argument("--rdkittorsion_workers", type=int, default=0, help="Parallel workers for RDKit torsion sidecar generation (0 => cpu_workers).")
    ap.add_argument("--rdkittorsion_n_confs", type=int, default=32)
    ap.add_argument("--rdkittorsion_keep_top_k", type=int, default=8)
    ap.add_argument("--rdkittorsion_prune_rms_thresh", type=float, default=0.5)
    ap.add_argument("--rdkittorsion_ff", default="mmff", choices=["mmff", "uff", "none"])
    ap.add_argument("--rdkittorsion_max_ff_iters", type=int, default=200)
    ap.add_argument("--rdkittorsion_seed", type=int, default=0)
    ap.add_argument("--rdkittorsion_atom_order_rmsd_tol", type=float, default=0.5)
    ap.add_argument("--rdkittorsion_energy_temperature", type=float, default=1.0)
    ap.add_argument("--rdkittorsion_log_every", type=int, default=50)
    ap.add_argument("--rdkittorsion_fail_fast", action="store_true")

    # GPU selection (shared for ESM; folding uses same pool by default)
    ap.add_argument("--gpus", default="auto", type=str, help="auto or comma-separated GPU ids, e.g., 0,1,2")
    ap.add_argument("--max_gpus", type=int, default=8)
    ap.add_argument("--wait_for_gpu", action="store_true", help="Wait until at least one GPU meets mem threshold.")
    ap.add_argument("--gpu_poll_sec", type=int, default=30)

    ap.add_argument("--require_graph_ok", action="store_true", help="Only build sidecars for complexes with qc.ok=true.")

    # Forward everything after '--' to build_cache.py
    ap.add_argument("build_cache_args", nargs=argparse.REMAINDER)

    args = ap.parse_args()

    cache_root = Path(args.cache_root).expanduser().resolve()
    cache_root.mkdir(parents=True, exist_ok=True)
    logs_dir = ensure_logs_dir(cache_root)

    global _LOG_FH
    run_log = logs_dir / f"prepare_cache_{time.strftime('%Y%m%d_%H%M%S')}.log"
    _LOG_FH = run_log.open("w", encoding="utf-8")

    log(f"prepare_cache start | mode={args.mode} | cache_root={cache_root}")
    log(f"logs_dir={logs_dir}")

    # suppress RDKit noisy logs if RDKit exists (useful for SMILES->3D etc.)
    disable_rdkit_logging()

    inputs_root = cache_root / "_inputs"

    stages = parse_stages(args.stages)

    # Build manifest skeleton early
    manifest = {
        "created_at_unix": now_unix(),
        "repo_root": str(REPO_ROOT),
        "mode": args.mode,
        "stages": stages,
        "cache_root": str(cache_root),
        "inputs_root": str(inputs_root),
        "scripts": {
            "build_cache": str(Path(args.build_cache_script)),
            "build_esm": str(Path(args.build_esm_script)),
            "build_energy": str(Path(args.build_energy_script)),
            "build_interaction": str(Path(args.build_interaction_script)),
            "build_protatom": str(Path(args.build_protatom_script)),
            "build_protflex": str(Path(args.build_protflex_script)),
            "build_rdkittorsion": str(Path(args.build_rdkittorsion_script)),
        },
        "gpu_policy": {
            "gpus": args.gpus,
            "max_gpus": int(args.max_gpus),
            "esm_min_free_mem_mb": int(args.esm_min_free_mem_mb),
            "wait_for_gpu": bool(args.wait_for_gpu),
        },
    }

    # 0) inputs
    ok_input_cids: Optional[List[str]] = None
    index_rows: List[dict] = []

    if "inputs" in stages:
        log("[inputs] stage start")
        if args.mode == "folder":
            if not args.input_root:
                raise SystemExit("--input_root is required for --mode folder")
            # In folder mode, we do NOT automatically copy everything; we just remember input_root.
            # If you want full materialization under cache_root/_inputs, run a separate rsync/cp or extend this script later.
            manifest["input_root"] = str(Path(args.input_root).expanduser().resolve())
            log(f"[inputs] folder mode: input_root={manifest['input_root']}")
        else:
            if not args.csv_path:
                raise SystemExit("--csv is required for --mode csv")
            csv_path = Path(args.csv_path).expanduser().resolve()
            if not csv_path.exists():
                raise SystemExit(f"CSV not found: {csv_path}")

            pair_specs = build_pair_specs_from_csv(
                csv_path=csv_path,
                id_col=args.id_col,
                protein_pdb_col=args.protein_pdb_col,
                protein_seq_col=args.protein_seq_col,
                lig_path_col=args.lig_path_col,
                lig_smiles_col=args.lig_smiles_col,
                start_row=int(args.start_row),
                limit_rows=int(args.limit_rows),
            )

            # GPU pool for folding (may be empty; external tool may still run on CPU)
            gpu_ids = parse_gpu_ids(args.gpus)
            fold_gpu_list = select_gpus(
                gpu_ids=gpu_ids,
                min_free_mb=int(args.fold_min_free_mem_mb),
                max_gpus=int(args.max_gpus),
                wait=bool(args.fold_wait_for_gpu),
                poll_sec=int(args.fold_poll_sec),
            )

            ok_input_cids, index_rows = materialize_inputs_csv(
                pair_specs=pair_specs,
                inputs_root=inputs_root,
                link_inputs=bool(args.link_inputs),
                fold_backend=str(args.fold_backend),
                fold_params=str(args.fold_params) if args.fold_params else None,
                fold_cmd=str(args.fold_cmd) if args.fold_cmd else None,
                fold_gpus=fold_gpu_list,
                fold_min_free_mb=int(args.fold_min_free_mem_mb),
                fold_poll_sec=int(args.fold_poll_sec),
                fold_wait=bool(args.fold_wait_for_gpu),
                lig_num_confs=int(args.lig_num_confs),
                lig_seed=int(args.lig_seed),
                lig_optimize=str(args.lig_optimize),
            )

            # write index.csv
            index_csv = cache_root / "index.csv"
            with index_csv.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["row_index", "cid", "ok", "error"])
                w.writeheader()
                for r in index_rows:
                    w.writerow(r)

            manifest["csv"] = str(csv_path)
            manifest["csv_schema"] = {
                "id_col": args.id_col,
                "protein_pdb_col": args.protein_pdb_col,
                "protein_seq_col": args.protein_seq_col,
                "lig_path_col": args.lig_path_col,
                "lig_smiles_col": args.lig_smiles_col,
            }
            manifest["inputs_ok"] = len(ok_input_cids)
            log(f"[inputs] stage done | ok={len(ok_input_cids)} / total={len(pair_specs)}")

    # 1) graph
    if "graph" in stages:
        build_cache_script = Path(args.build_cache_script).resolve()
        if not build_cache_script.exists():
            raise SystemExit(f"build_cache_script not found: {build_cache_script}")

        if args.mode == "folder":
            input_root = Path(args.input_root).expanduser().resolve()
        else:
            input_root = inputs_root

        forwarded = args.build_cache_args
        if forwarded and forwarded[0] == "--":
            forwarded = forwarded[1:]  # argparse quirk when user writes "... -- --seed_source ..."
        graph_log = logs_dir / "graph_build_cache.log"
        log(f"[graph] stage start | input_root={input_root} | log={graph_log}")
        call_build_cache(build_cache_script, input_root=input_root, cache_root=cache_root, forwarded_args=forwarded, log_path=graph_log, total=len([d for d in input_root.iterdir() if d.is_dir()]), poll_sec=max(2, int(args.gpu_poll_sec)))
        log("[graph] stage done")
        manifest["graph_built_at_unix"] = now_unix()

    # Determine which CIDs we will build sidecars for
    cids = list_cache_ids(cache_root)
    if args.mode == "csv" and ok_input_cids is not None:
        # Only those inputs that successfully materialized
        okset = set(ok_input_cids)
        cids = [cid for cid in cids if cid in okset]
    if args.require_graph_ok or args.require_graph_ok:
        cids = [cid for cid in cids if load_qc_ok(cache_root, cid)]

    # dependency checks for newly added stages
    if "protatom" in stages and "protflex" in stages and str(args.protatom_out_name) != str(args.protflex_static_name):
        raise SystemExit("When stages include both protatom and protflex, --protatom_out_name must equal --protflex_static_name.")
    if "protflex" in stages and "protatom" not in stages:
        missing_static = missing_sidecar_ids(cache_root, cids, str(args.protflex_static_name))
        if missing_static:
            preview = ", ".join(missing_static[:10])
            raise SystemExit(
                f"protflex depends on existing {args.protflex_static_name}. Missing for {len(missing_static)} complexes. "
                f"Examples: {preview}. Run protatom first or include protatom stage in the same call."
            )

    # 2) Phase-2 sidecars (run concurrently by default; esm on GPU, protatom on CPU)
    stage_defs = []

    if "esm" in stages:
        if not args.esm_model_path:
            raise SystemExit("--esm_model_path is required when stage includes esm")
        esm_script = Path(args.build_esm_script).resolve()
        if not esm_script.exists():
            raise SystemExit(f"ESM script not found: {esm_script}")

        gpu_ids_user = parse_gpu_ids(args.gpus)
        esm_gpus = select_gpus(
            gpu_ids=gpu_ids_user,
            min_free_mb=int(args.esm_min_free_mem_mb),
            max_gpus=int(args.max_gpus),
            wait=bool(args.wait_for_gpu),
            poll_sec=int(args.gpu_poll_sec),
        )
        if not esm_gpus:
            esm_gpus = []

        if esm_gpus:
            groups = partition(cids, len(esm_gpus))
            envs = []
            for g in esm_gpus:
                e = os.environ.copy()
                e["CUDA_VISIBLE_DEVICES"] = str(g)
                envs.append(e)
            base_args = [
                "--cache_root", str(cache_root),
                "--backend", "esm2",
                "--esm_model_path", str(args.esm_model_path),
                "--layer", str(int(args.esm_layer)),
                "--device", "cuda",
                "--dtype", str(args.esm_dtype),
                "--sidecar_name", str(args.esm_sidecar_name),
            ]
            if args.esm_overwrite:
                base_args.append("--overwrite")
            log(f"[esm] launching {len([g for g in groups if g])} worker(s) on GPUs={esm_gpus} | logs_dir={logs_dir}")
            stage_defs.append({
                'script': esm_script,
                'base_args': base_args,
                'id_groups': groups,
                'env_groups': envs,
                'cwd': REPO_ROOT,
                'logs_dir': logs_dir,
                'stage_tag': 'esm',
            })
        else:
            base_args = [
                "--cache_root", str(cache_root),
                "--backend", "esm2",
                "--esm_model_path", str(args.esm_model_path),
                "--layer", str(int(args.esm_layer)),
                "--device", "cpu",
                "--dtype", str(args.esm_dtype),
                "--sidecar_name", str(args.esm_sidecar_name),
            ]
            if args.esm_overwrite:
                base_args.append("--overwrite")
            log(f"[esm] launching CPU worker | logs_dir={logs_dir}")
            stage_defs.append({
                'script': esm_script,
                'base_args': base_args,
                'id_groups': [cids],
                'env_groups': [None],
                'cwd': REPO_ROOT,
                'logs_dir': logs_dir,
                'stage_tag': 'esm',
            })

        manifest["esm"] = {
            "model_path": str(args.esm_model_path),
            "layer": int(args.esm_layer),
            "dtype": str(args.esm_dtype),
            "sidecar_name": str(args.esm_sidecar_name),
            "gpus_used": esm_gpus,
            "built_at_unix": now_unix(),
        }

    if "rdkittorsion" in stages:
        rdkittorsion_script = Path(args.build_rdkittorsion_script).resolve()
        if not rdkittorsion_script.exists():
            raise SystemExit(f"RDKit torsion sidecar script not found: {rdkittorsion_script}")
        n_rdkittorsion = max(1, int(args.rdkittorsion_workers) if int(args.rdkittorsion_workers) > 0 else int(args.cpu_workers))
        groups = partition(cids, n_rdkittorsion)
        envs = [None] * len(groups)
        base_args = [
            "--graph_cache_root", str(cache_root),
            "--out_name", str(args.rdkittorsion_out_name),
            "--canonical_out_name", str(args.rdkit_min_energy_out_name),
            "--n_confs", str(int(args.rdkittorsion_n_confs)),
            "--keep_top_k", str(int(args.rdkittorsion_keep_top_k)),
            "--prune_rms_thresh", str(float(args.rdkittorsion_prune_rms_thresh)),
            "--ff", str(args.rdkittorsion_ff),
            "--max_ff_iters", str(int(args.rdkittorsion_max_ff_iters)),
            "--seed", str(int(args.rdkittorsion_seed)),
            "--atom_order_rmsd_tol", str(float(args.rdkittorsion_atom_order_rmsd_tol)),
            "--energy_temperature", str(float(args.rdkittorsion_energy_temperature)),
            "--log_every", str(int(args.rdkittorsion_log_every)),
        ]
        if args.rdkittorsion_overwrite:
            base_args.append("--overwrite")
        if args.rdkittorsion_fail_fast:
            base_args.append("--fail_fast")
        log(f"[rdkittorsion] launching {len([g for g in groups if g])} worker(s) on CPU | logs_dir={logs_dir}")
        stage_defs.append({
            'script': rdkittorsion_script,
            'base_args': base_args,
            'id_groups': groups,
            'env_groups': envs,
            'cwd': REPO_ROOT,
            'logs_dir': logs_dir,
            'stage_tag': 'rdkittorsion',
        })
        manifest["rdkittorsion"] = {
            "out_name": str(args.rdkittorsion_out_name),
            "canonical_out_name": str(args.rdkit_min_energy_out_name),
            "workers": n_rdkittorsion,
            "n_confs": int(args.rdkittorsion_n_confs),
            "keep_top_k": int(args.rdkittorsion_keep_top_k),
            "prune_rms_thresh": float(args.rdkittorsion_prune_rms_thresh),
            "ff": str(args.rdkittorsion_ff),
            "max_ff_iters": int(args.rdkittorsion_max_ff_iters),
            "seed": int(args.rdkittorsion_seed),
            "atom_order_rmsd_tol": float(args.rdkittorsion_atom_order_rmsd_tol),
            "energy_temperature": float(args.rdkittorsion_energy_temperature),
            "built_at_unix": now_unix(),
        }

    if "protatom" in stages:
        protatom_script = Path(args.build_protatom_script).resolve()
        if not protatom_script.exists():
            raise SystemExit(f"Protein atom static script not found: {protatom_script}")
        n_protatom = max(1, int(args.protatom_workers) if int(args.protatom_workers) > 0 else int(args.cpu_workers))
        groups = partition(cids, n_protatom)
        envs = [None] * len(groups)
        base_args = [
            "--graph_cache_root", str(cache_root),
            "--out_name", str(args.protatom_out_name),
            "--log_every", str(int(args.protatom_log_every)),
        ]
        if args.protatom_overwrite:
            base_args.append("--overwrite")
        if args.protatom_keep_h:
            base_args.append("--keep_h")
        if args.protatom_fail_fast:
            base_args.append("--fail_fast")
        log(f"[protatom] launching {len([g for g in groups if g])} worker(s) on CPU | logs_dir={logs_dir}")
        stage_defs.append({
            'script': protatom_script,
            'base_args': base_args,
            'id_groups': groups,
            'env_groups': envs,
            'cwd': REPO_ROOT,
            'logs_dir': logs_dir,
            'stage_tag': 'protatom',
        })
        manifest["protatom"] = {
            "out_name": str(args.protatom_out_name),
            "keep_h": bool(args.protatom_keep_h),
            "workers": n_protatom,
            "built_at_unix": now_unix(),
        }

    if stage_defs:
        run_stage_groups_concurrently(stage_defs, poll_sec=max(2, int(args.gpu_poll_sec)))
        for sd in stage_defs:
            log(f"[{sd['stage_tag']}] stage done")

    # 3) Protein flex topology sidecar (CPU, depends on protatom)
    if "protflex" in stages:
        protflex_script = Path(args.build_protflex_script).resolve()
        if not protflex_script.exists():
            raise SystemExit(f"Protein flex train script not found: {protflex_script}")

        # post-phase dependency check in case protatom stage was requested but partially failed
        missing_static = missing_sidecar_ids(cache_root, cids, str(args.protflex_static_name))
        if missing_static:
            preview = ", ".join(missing_static[:10])
            raise SystemExit(
                f"protflex cannot start because {args.protflex_static_name} is still missing for {len(missing_static)} complexes. "
                f"Examples: {preview}"
            )

        n_protflex = max(1, int(args.protflex_workers) if int(args.protflex_workers) > 0 else int(args.cpu_workers))
        groups = partition(cids, n_protflex)
        envs = [None] * len(groups)
        base_args = [
            "--graph_cache_root", str(cache_root),
            "--static_name", str(args.protflex_static_name),
            "--out_name", str(args.protflex_out_name),
            "--dist_core", str(float(args.protflex_dist_core)),
            "--dist_outer", str(float(args.protflex_dist_outer)),
            "--top_k", str(int(args.protflex_top_k)),
            "--selection_mode", str(args.protflex_selection_mode),
            "--log_every", str(int(args.protflex_log_every)),
        ]
        if args.protflex_overwrite:
            base_args.append("--overwrite")
        if bool(getattr(args, "protflex_allow_legacy_seed_distance", False)):
            base_args.append("--allow_legacy_seed_distance")
        if args.protflex_exclude_pro:
            base_args.append("--exclude_pro")
        if args.protflex_exclude_disulfide_cys:
            base_args.append("--exclude_disulfide_cys")
        if args.protflex_fail_fast:
            base_args.append("--fail_fast")
        log(f"[protflex] launching {len([g for g in groups if g])} worker(s) on CPU | logs_dir={logs_dir}")
        run_sidecar_workers(protflex_script, base_args=base_args, id_groups=groups, env_groups=envs, cwd=REPO_ROOT, logs_dir=logs_dir, stage_tag="protflex", poll_sec=max(2, int(args.gpu_poll_sec)))
        log("[protflex] stage done")
        manifest["protflex"] = {
            "static_name": str(args.protflex_static_name),
            "out_name": str(args.protflex_out_name),
            "workers": n_protflex,
            "dist_core": float(args.protflex_dist_core),
            "dist_outer": float(args.protflex_dist_outer),
            "top_k": int(args.protflex_top_k),
            "selection_mode": str(args.protflex_selection_mode),
            "allow_legacy_seed_distance": bool(getattr(args, "protflex_allow_legacy_seed_distance", False)),
            "exclude_pro": bool(args.protflex_exclude_pro),
            "exclude_disulfide_cys": bool(args.protflex_exclude_disulfide_cys),
            "built_at_unix": now_unix(),
        }

    # 4) Interaction sidecar (CPU-parallel; after protflex by default to reduce CPU+IO contention)
    if "interaction" in stages:
        interaction_script = Path(args.build_interaction_script).resolve()
        if not interaction_script.exists():
            raise SystemExit(f"Interaction script not found: {interaction_script}")
        n_inter = max(1, int(args.interaction_workers) if int(args.interaction_workers) > 0 else int(args.cpu_workers))
        groups = partition(cids, n_inter)
        envs = [None] * len(groups)
        base_args = [
            "--graph_cache_root", str(cache_root),
            "--out_name", str(args.interaction_out_name),
            "--dtype", str(args.interaction_dtype),
            "--plip_mode", str(args.interaction_plip_mode),
            "--tmp_dir", str(Path(args.interaction_tmp_dir).expanduser().resolve()),
            "--log_every", str(int(args.interaction_log_every)),
        ]
        if args.interaction_plip_cmd:
            base_args.extend(["--plip_cmd", str(args.interaction_plip_cmd)])
        if args.interaction_overwrite:
            base_args.append("--overwrite")
        if args.interaction_keep_hydrogens:
            base_args.append("--keep_hydrogens")
        if args.interaction_allow_fix:
            base_args.append("--allow_fix")
        if args.interaction_keep_plip_artifacts:
            base_args.append("--keep_plip_artifacts")
        if args.interaction_fail_fast:
            base_args.append("--fail_fast")
        worker_extra_args = []
        tmp_root = Path(args.interaction_tmp_dir).expanduser().resolve()
        for i, grp in enumerate(groups):
            worker_tmp = tmp_root / f"w{i}"
            worker_extra_args.append(["--tmp_dir", str(worker_tmp)])
        log(f"[interaction] launching {len([g for g in groups if g])} worker(s) on CPU | logs_dir={logs_dir} | tmp_root={Path(args.interaction_tmp_dir).expanduser().resolve()}")
        run_sidecar_workers(interaction_script, base_args=base_args, id_groups=groups, env_groups=envs, cwd=REPO_ROOT, logs_dir=logs_dir, stage_tag="interaction", worker_extra_args=worker_extra_args, poll_sec=max(2, int(args.gpu_poll_sec)))
        log("[interaction] stage done")
        manifest["interaction"] = {
            "out_name": str(args.interaction_out_name),
            "dtype": str(args.interaction_dtype),
            "workers": n_inter,
            "plip_mode": str(args.interaction_plip_mode),
            "tmp_dir": str(Path(args.interaction_tmp_dir).expanduser().resolve()),
            "built_at_unix": now_unix(),
        }

    # 5) Energy sidecar (CPU-parallel, scheduled after interaction to reduce CPU+IO contention by default)
    if "energy" in stages:
        energy_script = Path(args.build_energy_script).resolve()
        if not energy_script.exists():
            raise SystemExit(f"Energy script not found: {energy_script}")

        n = max(1, int(args.cpu_workers))
        groups = partition(cids, n)
        envs = [None] * len(groups)

        base_args = [
            "--graph_cache_root", str(cache_root),
            "--out_name", str(args.energy_out_name),
            "--dtype", str(args.energy_dtype),
            "--log_every", "50",
        ]
        if args.energy_overwrite:
            base_args.append("--overwrite")

        log(f"[energy] launching {len([g for g in groups if g])} worker(s) on CPU | logs_dir={logs_dir}")
        run_sidecar_workers(energy_script, base_args=base_args, id_groups=groups, env_groups=envs, cwd=REPO_ROOT, logs_dir=logs_dir, stage_tag="energy", poll_sec=max(2, int(args.gpu_poll_sec)))
        log("[energy] stage done")

        manifest["energy"] = {
            "out_name": str(args.energy_out_name),
            "dtype": str(args.energy_dtype),
            "cpu_workers": int(args.cpu_workers),
            "built_at_unix": now_unix(),
        }

    # finalize manifest
    manifest["final_cids"] = len(cids)
    atomic_write_json(cache_root / "manifest.json", manifest)

    # ---------- concise console summary ----------
    def _read_ok(path: Path) -> Optional[bool]:
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            return bool(obj.get("ok", False))
        except Exception:
            return None

    n_total = len(cids)
    graph_present = sum(1 for cid in cids if (cache_root / cid / "graph.pt").exists())
    graph_ok = sum(1 for cid in cids if _read_ok(cache_root / cid / "qc.json") is True)

    esm_name = str(args.esm_sidecar_name)
    esm_qc_name = f"{Path(esm_name).stem}_qc.json"
    esm_present = sum(1 for cid in cids if (cache_root / cid / esm_name).exists())
    esm_ok = sum(1 for cid in cids if _read_ok(cache_root / cid / esm_qc_name) is True)
    esm_missing = n_total - esm_present

    energy_name = str(args.energy_out_name)
    energy_qc_name = f"{Path(energy_name).stem}_qc.json"
    energy_present = sum(1 for cid in cids if (cache_root / cid / energy_name).exists())
    energy_ok = sum(1 for cid in cids if _read_ok(cache_root / cid / energy_qc_name) is True)
    energy_missing = n_total - energy_present

    interaction_name = str(args.interaction_out_name)
    interaction_qc_name = f"{Path(interaction_name).stem}_qc.json"
    interaction_present = sum(1 for cid in cids if (cache_root / cid / interaction_name).exists())
    interaction_ok = sum(1 for cid in cids if _read_ok(cache_root / cid / interaction_qc_name) is True)
    interaction_missing = n_total - interaction_present

    protatom_name = str(args.protatom_out_name)
    protatom_qc_name = f"{Path(protatom_name).stem}_qc.json"
    protatom_present = sum(1 for cid in cids if (cache_root / cid / protatom_name).exists())
    protatom_ok = sum(1 for cid in cids if _read_ok(cache_root / cid / protatom_qc_name) is True)
    protatom_missing = n_total - protatom_present

    rdkittorsion_name = str(args.rdkittorsion_out_name)
    rdkittorsion_qc_name = f"{Path(rdkittorsion_name).stem}_qc.json"
    rdkit_min_name = str(args.rdkit_min_energy_out_name)
    rdkit_min_qc_name = f"{Path(rdkit_min_name).stem}_qc.json"
    rdkittorsion_present = sum(1 for cid in cids if (cache_root / cid / rdkittorsion_name).exists())
    rdkittorsion_ok = sum(1 for cid in cids if _read_ok(cache_root / cid / rdkittorsion_qc_name) is True)
    rdkit_min_present = sum(1 for cid in cids if (cache_root / cid / rdkit_min_name).exists())
    rdkit_min_ok = sum(1 for cid in cids if _read_ok(cache_root / cid / rdkit_min_qc_name) is True)
    rdkittorsion_missing = n_total - rdkittorsion_present
    rdkit_min_missing = n_total - rdkit_min_present

    protflex_name = str(args.protflex_out_name)
    protflex_qc_name = f"{Path(protflex_name).stem}_qc.json"
    protflex_present = sum(1 for cid in cids if (cache_root / cid / protflex_name).exists())
    protflex_ok = sum(1 for cid in cids if _read_ok(cache_root / cid / protflex_qc_name) is True)
    protflex_missing = n_total - protflex_present

    log(f"[SUMMARY] complexes={n_total} | graph_ok={graph_ok}/{graph_present} | protatom_ok={protatom_ok}/{protatom_present} (missing={protatom_missing}) | protflex_ok={protflex_ok}/{protflex_present} (missing={protflex_missing}) | rdkittorsion_ok={rdkittorsion_ok}/{rdkittorsion_present} (missing={rdkittorsion_missing}) | rdkit_min_seed_ok={rdkit_min_ok}/{rdkit_min_present} (missing={rdkit_min_missing}) | esm_ok={esm_ok}/{esm_present} (missing={esm_missing}) | interaction_ok={interaction_ok}/{interaction_present} (missing={interaction_missing}) | energy_ok={energy_ok}/{energy_present} (missing={energy_missing})")
    log(f"[DONE] manifest={cache_root / 'manifest.json'} | run_log={run_log}")

    try:
        _LOG_FH.close()
    except Exception:
        pass




if __name__ == "__main__":
    main()
