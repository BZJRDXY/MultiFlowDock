#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiflowdock.models.terminal_affinity_scorer import TerminalAffinityScorerConfig, TerminalAffinityValueScorer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single-dim", type=int, default=352)
    ap.add_argument("--pair-dim", type=int, default=352)
    ap.add_argument("--ffn-dim", type=int, default=672)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--atom-site-dim", type=int, default=192)
    ap.add_argument("--ligand-strain-dim", type=int, default=192)
    args = ap.parse_args()
    model = TerminalAffinityValueScorer(
        TerminalAffinityScorerConfig(
            single_dim=args.single_dim,
            pair_dim=args.pair_dim,
            ffn_dim=args.ffn_dim,
            n_layers=args.layers,
            atom_site_dim=args.atom_site_dim,
            ligand_strain_dim=args.ligand_strain_dim,
        )
    )
    rows = []
    for name, mod in model.named_children():
        n = sum(p.numel() for p in mod.parameters())
        rows.append((name, n))
    total = sum(p.numel() for p in model.parameters())
    print("[TERMINAL_AFFINITY_PARAMS]")
    for name, n in rows:
        print(f"{name:24s} {n:12d} {n/1e6:8.3f}M")
    print(f"{'total':24s} {total:12d} {total/1e6:8.3f}M")


if __name__ == "__main__":
    main()
