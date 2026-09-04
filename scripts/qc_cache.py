#!/usr/bin/env python
from __future__ import annotations
import argparse
from pathlib import Path
import json

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_root", required=True)
    args = ap.parse_args()
    root = Path(args.cache_root)
    qcs = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        qc_path = d/"qc.json"
        if qc_path.exists():
            qc = json.loads(qc_path.read_text())
            qcs.append((d.name, qc.get("ok", False), qc.get("proj_rmsd", None), qc.get("code",""), qc.get("message","")))
    ok = [x for x in qcs if x[1]]
    fail = [x for x in qcs if not x[1]]
    print(f"Total: {len(qcs)} ok: {len(ok)} fail: {len(fail)}")
    if fail:
        print("Failures:")
        for cid, _, _, code, msg in fail[:30]:
            print(cid, code, msg)

if __name__ == "__main__":
    main()
