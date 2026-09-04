#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Count how many samples in the four CoFlowDock cache roots can be matched
to PDBbind INDEX_general_PL_data.2020 by inferred PDB ID.

Design:
1) First inspect naming patterns in each dataset root.
2) Infer PDB IDs from sample directory/file names and, if available, small local files.
3) Join against PDBbind index.
4) Report per-root counts and write CSV/JSON outputs.

Safe default:
- Does NOT recursively load big .pt tensors.
- Does NOT change any dataset file.
- Only reads names and small text headers.

Usage on server:

python count_pdbbind_labels_for_coflowdock_roots.py \
  --cache-base /home/dataset-local/data_local/wuzheyu/datasets/cache \
  --pdbbind-index /home/dataset-local/data_local/wuzheyu/datasets/cache/INDEX_general_PL_data.2020 \
  --out /home/dataset-local/data_local/wuzheyu/outputs/pdbbind_affinity_label_audit_stageA3

Optional:
  --try-load-pt-metadata 1 --max-pt-load 100
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Any


DEFAULT_ROOTS = [
    "CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02",
    "CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02",
    "CoFlowDock_Apo2Mol_clean_obabel_v05_training_read_recovered_torsion_v02",
    "CoFlowDock_APObind_v3_clean_obabel_v05_training_read_recovered_torsion_v02",
]

# Conservative PDB ID pattern: most PDB IDs begin with a digit and are 4 chars.
# We use token-based extraction to avoid false positives inside long hashes.
PDB_TOKEN_RE = re.compile(r"^[0-9][A-Za-z0-9]{3}$")
PDB_BOUNDARY_RE = re.compile(r"(?<![A-Za-z0-9])([0-9][A-Za-z0-9]{3})(?![A-Za-z0-9])")
HEADER_PDB_RE = re.compile(r"\b([0-9][A-Za-z0-9]{3})\b")


def parse_pdbbind_index(index_path: Path) -> Dict[str, Dict[str, str]]:
    """
    Parse PDBbind INDEX_general_PL_data.2020.

    Expected non-comment line format, e.g.
      3zzf  2.20  2012   0.40  Ki=400mM      // 3zzf.pdf (NLG)

    Returns:
      pdb_id_lower -> fields
    """
    if not index_path.exists():
        raise FileNotFoundError(f"PDBbind index not found: {index_path}")

    out: Dict[str, Dict[str, str]] = {}
    n_lines = 0
    with index_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            raw_line = line.rstrip("\n")
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            n_lines += 1
            parts = line.split()
            if len(parts) < 5:
                continue
            pdb_id = parts[0].lower()
            if not PDB_TOKEN_RE.match(pdb_id):
                continue

            # Split comment/reference part.
            left, sep, right = raw_line.partition("//")
            left_parts = left.split()
            if len(left_parts) < 5:
                continue

            resolution = left_parts[1]
            release_year = left_parts[2]
            p_affinity = left_parts[3]
            raw_affinity = left_parts[4]

            ligand_name = ""
            m_lig = re.search(r"\(([^()]+)\)\s*$", right)
            if m_lig:
                ligand_name = m_lig.group(1).strip()

            reference = right.strip()

            out[pdb_id] = {
                "pdb_id": pdb_id,
                "resolution": resolution,
                "release_year": release_year,
                "pAffinity": p_affinity,
                "raw_affinity": raw_affinity,
                "reference": reference,
                "ligand_name": ligand_name,
                "source_line": raw_line,
            }

    print(f"[PDBbind] parsed {len(out):,} PDB IDs from {index_path} ({n_lines:,} data lines)")
    return out


def tokenize_for_pdb_ids(text: str) -> List[str]:
    """
    Extract candidate PDB IDs from a string using conservative token/boundary rules.
    """
    text = text.strip()
    if not text:
        return []

    cands: List[str] = []

    # Boundary extraction handles names like 1abc_xxx, xxx-1abc-yyy.
    for m in PDB_BOUNDARY_RE.finditer(text):
        cands.append(m.group(1).lower())

    # Token extraction handles mixed delimiters.
    tokens = re.split(r"[^A-Za-z0-9]+", text)
    for tok in tokens:
        if PDB_TOKEN_RE.match(tok):
            cands.append(tok.lower())

    # Deduplicate preserving order.
    seen = set()
    uniq = []
    for x in cands:
        if x not in seen:
            uniq.append(x)
            seen.add(x)
    return uniq


def read_small_text_head(path: Path, max_bytes: int = 8192) -> str:
    try:
        with path.open("rb") as f:
            data = f.read(max_bytes)
        return data.decode("utf-8", errors="ignore")
    except Exception:
        return ""


def extract_pdb_from_pdb_header(pdb_path: Path) -> List[str]:
    """
    Best-effort extraction from PDB HEADER/TITLE/REMARK lines.
    This is only fallback; many generated/processed PDBs do not preserve source ID.
    """
    text = read_small_text_head(pdb_path, max_bytes=16384)
    cands: List[str] = []
    for line in text.splitlines()[:200]:
        if line.startswith(("HEADER", "TITLE", "REMARK", "COMPND", "SOURCE")):
            for m in HEADER_PDB_RE.finditer(line):
                cands.append(m.group(1).lower())

    # Deduplicate.
    seen = set()
    out = []
    for c in cands:
        if c not in seen:
            out.append(c)
            seen.add(c)
    return out


def safe_listdir(path: Path) -> List[Path]:
    try:
        return sorted(list(path.iterdir()), key=lambda p: p.name)
    except Exception as e:
        print(f"[WARN] cannot list {path}: {e}", file=sys.stderr)
        return []


def looks_like_sample_dir(d: Path) -> bool:
    """
    Heuristic: either directly contains common per-complex files,
    or is simply an immediate child directory of a cache root.
    """
    if not d.is_dir():
        return False
    names = {x.name.lower() for x in safe_listdir(d)[:500]}
    markers = {
        "apo.pdb", "holo.pdb", "ligand.sdf", "ligand.mol2",
        "complex.pdb", "protein.pdb", "receptor.pdb",
    }
    return bool(names & markers)


def discover_entries(root: Path, recursive_sample_dirs: bool = False, max_depth: int = 2) -> List[Path]:
    """
    Discover likely sample entries.

    Default:
      - If root has immediate dirs, treat immediate dirs as samples.
      - If root has immediate files, treat common data files as samples.
      - If recursive_sample_dirs=True, also search shallow sample dirs containing apo/holo/ligand markers.
    """
    children = safe_listdir(root)
    if not children:
        return []

    dirs = [p for p in children if p.is_dir()]
    files = [p for p in children if p.is_file()]

    entries: List[Path] = []

    if dirs:
        # In most cache roots, each immediate child dir is one complex/sample.
        entries.extend(dirs)

    # Include common file-based cache entries.
    sample_exts = {".pt", ".pth", ".pkl", ".pickle", ".json", ".jsonl", ".npz"}
    for f in files:
        if f.suffix.lower() in sample_exts:
            # Avoid treating global metadata files as samples where possible.
            low = f.name.lower()
            if any(x in low for x in ["index", "split", "summary", "metadata", "params", "readme"]):
                continue
            entries.append(f)

    if recursive_sample_dirs:
        found = []
        for d in dirs:
            # shallow recursion only
            stack: List[Tuple[Path, int]] = [(d, 1)]
            while stack:
                cur, depth = stack.pop()
                if looks_like_sample_dir(cur):
                    found.append(cur)
                    continue
                if depth < max_depth:
                    for ch in safe_listdir(cur):
                        if ch.is_dir():
                            stack.append((ch, depth + 1))
        if found:
            # Prefer marker-containing sample dirs if present.
            entries = sorted(set(found), key=lambda p: str(p))

    # Deduplicate.
    seen = set()
    out = []
    for e in entries:
        s = str(e)
        if s not in seen:
            out.append(e)
            seen.add(s)
    return out


def infer_pdb_candidates_from_entry(entry: Path, pdbbind: Dict[str, Dict[str, str]]) -> Tuple[List[str], str]:
    """
    Infer candidate PDB IDs from an entry.
    Returns (candidate_list, evidence_string).
    """
    evidence_parts = []

    # 1) Entry name/stem.
    names_to_check = [entry.name, entry.stem]
    for txt in names_to_check:
        c = tokenize_for_pdb_ids(txt)
        if c:
            evidence_parts.append(f"name:{txt}")
            return c, ";".join(evidence_parts)

    # 2) If directory, inspect immediate common files and PDB headers.
    if entry.is_dir():
        children = safe_listdir(entry)
        # file names
        for ch in children[:1000]:
            c = tokenize_for_pdb_ids(ch.name)
            if c:
                evidence_parts.append(f"child_name:{ch.name}")
                return c, ";".join(evidence_parts)

        # PDB headers fallback
        for fname in ["holo.pdb", "apo.pdb", "protein.pdb", "receptor.pdb", "complex.pdb"]:
            p = entry / fname
            if p.exists():
                c = extract_pdb_from_pdb_header(p)
                if c:
                    evidence_parts.append(f"pdb_header:{fname}")
                    return c, ";".join(evidence_parts)

        # SDF title fallback
        for fname in ["ligand.sdf", "ligand.mol2"]:
            p = entry / fname
            if p.exists():
                text = read_small_text_head(p, max_bytes=2048)
                first = text.splitlines()[0] if text.splitlines() else ""
                c = tokenize_for_pdb_ids(first)
                if c:
                    evidence_parts.append(f"ligand_title:{fname}")
                    return c, ";".join(evidence_parts)

    return [], ""


def try_load_pt_metadata(entry: Path) -> Dict[str, Any]:
    """
    Optional, dangerous-ish but useful: load a .pt/.pth file only to inspect small metadata keys.
    Use only when --try-load-pt-metadata 1.
    """
    if entry.suffix.lower() not in {".pt", ".pth"}:
        return {}

    try:
        import torch  # type: ignore
    except Exception as e:
        return {"_pt_error": f"torch import failed: {e}"}

    try:
        obj = torch.load(str(entry), map_location="cpu")
    except Exception as e:
        return {"_pt_error": f"torch.load failed: {e}"}

    meta: Dict[str, Any] = {}
    if isinstance(obj, dict):
        for key in [
            "pdb_id", "pdb", "pdb_code", "pdbid",
            "holo_pdb_id", "apo_pdb_id",
            "complex_id", "sample_id", "id", "name",
            "ligand_name", "ligand_resname",
        ]:
            if key in obj:
                val = obj[key]
                if isinstance(val, (str, int, float)):
                    meta[key] = str(val)
    return meta


def inspect_naming(root: Path, entries: List[Path], max_examples: int = 30) -> Dict[str, Any]:
    children = safe_listdir(root)
    ext_counter = Counter([p.suffix.lower() if p.is_file() else "<DIR>" for p in children])
    prefix_counter = Counter()
    token_counter = Counter()
    examples = []
    for e in entries[:max_examples]:
        examples.append(str(e.relative_to(root)))
    for e in entries:
        name = e.name
        # prefix before first delimiter
        prefix = re.split(r"[_\-.]", name)[0]
        if prefix:
            prefix_counter[prefix[:32]] += 1
        for tok in re.split(r"[^A-Za-z0-9]+", name):
            if tok:
                token_counter[tok[:32]] += 1

    return {
        "root": str(root),
        "exists": root.exists(),
        "n_immediate_children": len(children),
        "n_entries": len(entries),
        "immediate_child_type_counts": dict(ext_counter.most_common(20)),
        "sample_entry_examples": examples,
        "common_prefix_examples": prefix_counter.most_common(20),
        "common_token_examples": token_counter.most_common(20),
    }


def audit_root(
    root: Path,
    pdbbind: Dict[str, Dict[str, str]],
    args: argparse.Namespace,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    entries = discover_entries(root, recursive_sample_dirs=args.recursive_sample_dirs, max_depth=args.max_depth)
    naming = inspect_naming(root, entries, max_examples=args.max_examples)

    rows: List[Dict[str, Any]] = []
    n_pt_loaded = 0

    for entry in entries:
        cands, evidence = infer_pdb_candidates_from_entry(entry, pdbbind)

        pt_meta: Dict[str, Any] = {}
        if args.try_load_pt_metadata and n_pt_loaded < args.max_pt_load and entry.is_file() and entry.suffix.lower() in {".pt", ".pth"}:
            pt_meta = try_load_pt_metadata(entry)
            n_pt_loaded += 1
            # Add candidate PDB IDs from metadata strings.
            for val in pt_meta.values():
                if isinstance(val, str):
                    for c in tokenize_for_pdb_ids(val):
                        if c not in cands:
                            cands.append(c)
                            evidence = (evidence + ";" if evidence else "") + "pt_metadata"

        # Choose inferred PDB ID:
        # Prefer the first candidate that exists in PDBbind; otherwise first candidate.
        matched_pdb = ""
        for c in cands:
            if c in pdbbind:
                matched_pdb = c
                break
        inferred_pdb = matched_pdb or (cands[0] if cands else "")

        hit = bool(inferred_pdb and inferred_pdb in pdbbind)
        label = pdbbind.get(inferred_pdb, {}) if hit else {}

        row = {
            "root_name": root.name,
            "root_path": str(root),
            "entry_name": entry.name,
            "entry_relpath": str(entry.relative_to(root)),
            "entry_type": "dir" if entry.is_dir() else entry.suffix.lower(),
            "pdb_candidates": "|".join(cands),
            "inferred_pdb_id": inferred_pdb,
            "pdb_in_pdbbind": int(hit),
            "pdb_evidence": evidence,
            "pAffinity": label.get("pAffinity", ""),
            "raw_affinity": label.get("raw_affinity", ""),
            "affinity_ligand_name": label.get("ligand_name", ""),
            "resolution": label.get("resolution", ""),
            "release_year": label.get("release_year", ""),
            "pdbbind_reference": label.get("reference", ""),
        }
        # Keep pt metadata only as compact JSON string if used.
        if pt_meta:
            row["pt_metadata_probe"] = json.dumps(pt_meta, ensure_ascii=False)[:2000]
        else:
            row["pt_metadata_probe"] = ""
        rows.append(row)

    # Summary.
    total = len(rows)
    with_pdb_id = sum(1 for r in rows if r["inferred_pdb_id"])
    matched = sum(int(r["pdb_in_pdbbind"]) for r in rows)
    unique_pdb = {r["inferred_pdb_id"] for r in rows if r["inferred_pdb_id"]}
    unique_matched = {r["inferred_pdb_id"] for r in rows if int(r["pdb_in_pdbbind"])}

    # Examples.
    matched_examples = [r for r in rows if int(r["pdb_in_pdbbind"])][: args.max_examples]
    no_pdb_examples = [r for r in rows if not r["inferred_pdb_id"]][: args.max_examples]
    unmatched_examples = [r for r in rows if r["inferred_pdb_id"] and not int(r["pdb_in_pdbbind"])][: args.max_examples]

    summary = {
        "root_name": root.name,
        "root_path": str(root),
        "exists": root.exists(),
        "n_entries": total,
        "n_with_inferred_pdb_id": with_pdb_id,
        "n_matched_samples_by_pdb_id": matched,
        "n_unmatched_or_no_pdb": total - matched,
        "n_unique_inferred_pdb_ids": len(unique_pdb),
        "n_unique_matched_pdb_ids": len(unique_matched),
        "match_rate_total": matched / total if total else 0.0,
        "match_rate_among_with_pdb_id": matched / with_pdb_id if with_pdb_id else 0.0,
        "naming": naming,
        "matched_examples": [
            {
                "entry": r["entry_relpath"],
                "pdb": r["inferred_pdb_id"],
                "pAffinity": r["pAffinity"],
                "raw_affinity": r["raw_affinity"],
                "ligand": r["affinity_ligand_name"],
            }
            for r in matched_examples
        ],
        "no_pdb_examples": [r["entry_relpath"] for r in no_pdb_examples],
        "unmatched_examples": [
            {"entry": r["entry_relpath"], "pdb": r["inferred_pdb_id"]}
            for r in unmatched_examples
        ],
    }

    return summary, rows


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    # Stable order: collect all keys.
    keys = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache-base",
        type=str,
        default="/home/dataset-local/data_local/wuzheyu/datasets/cache",
        help="Directory containing the four CoFlowDock cache roots.",
    )
    ap.add_argument(
        "--pdbbind-index",
        type=str,
        default="/home/dataset-local/data_local/wuzheyu/datasets/cache/INDEX_general_PL_data.2020",
        help="Path to PDBbind INDEX_general_PL_data.2020.",
    )
    ap.add_argument(
        "--roots",
        nargs="*",
        default=DEFAULT_ROOTS,
        help="Root directory names under --cache-base, or absolute paths.",
    )
    ap.add_argument(
        "--out",
        type=str,
        default="./pdbbind_affinity_label_audit",
        help="Output directory for CSV/JSON reports.",
    )
    ap.add_argument("--max-examples", type=int, default=30)
    ap.add_argument("--recursive-sample-dirs", type=int, default=0)
    ap.add_argument("--max-depth", type=int, default=2)
    ap.add_argument("--try-load-pt-metadata", type=int, default=0)
    ap.add_argument("--max-pt-load", type=int, default=100)
    args = ap.parse_args()

    cache_base = Path(args.cache_base)
    index_path = Path(args.pdbbind_index)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    pdbbind = parse_pdbbind_index(index_path)

    all_summaries: List[Dict[str, Any]] = []
    all_rows: List[Dict[str, Any]] = []

    for root_arg in args.roots:
        root = Path(root_arg)
        if not root.is_absolute():
            root = cache_base / root_arg

        print("\n" + "=" * 100)
        print(f"[ROOT] {root}")
        print("=" * 100)

        if not root.exists():
            print(f"[WARN] root does not exist: {root}", file=sys.stderr)
            summary = {
                "root_name": root.name,
                "root_path": str(root),
                "exists": False,
                "n_entries": 0,
                "n_with_inferred_pdb_id": 0,
                "n_matched_samples_by_pdb_id": 0,
                "n_unmatched_or_no_pdb": 0,
                "n_unique_inferred_pdb_ids": 0,
                "n_unique_matched_pdb_ids": 0,
                "match_rate_total": 0.0,
                "match_rate_among_with_pdb_id": 0.0,
            }
            all_summaries.append(summary)
            continue

        summary, rows = audit_root(root, pdbbind, args)
        all_summaries.append(summary)
        all_rows.extend(rows)

        print(f"entries:                {summary['n_entries']:,}")
        print(f"with inferred PDB ID:   {summary['n_with_inferred_pdb_id']:,}")
        print(f"matched samples:        {summary['n_matched_samples_by_pdb_id']:,}")
        print(f"unique inferred PDBs:   {summary['n_unique_inferred_pdb_ids']:,}")
        print(f"unique matched PDBs:    {summary['n_unique_matched_pdb_ids']:,}")
        print(f"match rate / total:     {summary['match_rate_total']:.2%}")
        print(f"match rate / with PDB:  {summary['match_rate_among_with_pdb_id']:.2%}")

        print("\n[NAMING examples]")
        for ex in summary["naming"]["sample_entry_examples"][: args.max_examples]:
            print(f"  {ex}")

        print("\n[MATCHED examples]")
        for ex in summary["matched_examples"][:10]:
            print(f"  {ex['entry']} -> {ex['pdb']}  p={ex['pAffinity']}  {ex['raw_affinity']}  ligand={ex['ligand']}")

        if summary["no_pdb_examples"]:
            print("\n[NO PDB-ID examples]")
            for ex in summary["no_pdb_examples"][:10]:
                print(f"  {ex}")

        if summary["unmatched_examples"]:
            print("\n[PDB-ID not in PDBbind examples]")
            for ex in summary["unmatched_examples"][:10]:
                print(f"  {ex['entry']} -> {ex['pdb']}")

        per_root_csv = out_dir / f"{root.name}.pdbbind_match_rows.csv"
        write_csv(per_root_csv, rows)
        print(f"\n[wrote] {per_root_csv}")

    # Overall summary.
    write_csv(out_dir / "all_roots.pdbbind_match_rows.csv", all_rows)

    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(all_summaries, f, ensure_ascii=False, indent=2)

    # Human-readable summary.
    lines = []
    lines.append("# PDBbind affinity label audit summary\n")
    lines.append(f"PDBbind index: {index_path}\n")
    lines.append("")
    header = [
        "root",
        "entries",
        "with_pdb",
        "matched_samples",
        "unique_pdb",
        "unique_matched_pdb",
        "match_rate_total",
        "match_rate_with_pdb",
    ]
    lines.append("\t".join(header))
    for s in all_summaries:
        lines.append(
            "\t".join(
                [
                    s["root_name"],
                    str(s["n_entries"]),
                    str(s["n_with_inferred_pdb_id"]),
                    str(s["n_matched_samples_by_pdb_id"]),
                    str(s["n_unique_inferred_pdb_ids"]),
                    str(s["n_unique_matched_pdb_ids"]),
                    f"{s['match_rate_total']:.4f}",
                    f"{s['match_rate_among_with_pdb_id']:.4f}",
                ]
            )
        )
    (out_dir / "summary.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n" + "=" * 100)
    print("[DONE]")
    print(f"summary JSON: {out_dir / 'summary.json'}")
    print(f"summary TSV:  {out_dir / 'summary.tsv'}")
    print(f"all rows CSV: {out_dir / 'all_roots.pdbbind_match_rows.csv'}")
    print("=" * 100)


if __name__ == "__main__":
    main()
