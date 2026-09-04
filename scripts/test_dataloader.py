#!/usr/bin/env python
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from multiflowdock.data import CacheGraphDataset, collate_packed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_root", type=str, required=True)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--max_batches", type=int, default=2)
    args = ap.parse_args()

    ds = CacheGraphDataset(args.cache_root, require_ok=True)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_packed)

    for bi, batch in enumerate(dl):
        print(f"\n=== Batch {bi} ===")
        print("B =", len(batch.complex_id), "sumA =", int(batch.lig_atom_feat.shape[0]), "sumR =", int(batch.prot_res_feat.shape[0]), "sumK =", int(batch.anchor_feat.shape[0]))
        print("atom_feat:", tuple(batch.lig_atom_feat.shape), "res_feat:", tuple(batch.prot_res_feat.shape), "anchor_feat:", tuple(batch.anchor_feat.shape))
        print("bond_edges:", tuple(batch.lig_bond_edge_index.shape), "res_edges:", tuple(batch.prot_res_edge_index.shape), "anchor_res_edges:", tuple(batch.edge_anchor_res_index.shape))
        print("torsion: sumT =", int(batch.rotatable_bonds.shape[0]), "sumM =", int(batch.torsion_group_index.shape[0]))
        # basic bounds checks
        assert int(batch.lig_bond_edge_index.max()) < int(batch.lig_atom_feat.shape[0])
        assert int(batch.prot_res_edge_index.max()) < int(batch.prot_res_feat.shape[0])
        if batch.edge_anchor_res_index.numel() > 0:
            assert int(batch.edge_anchor_res_index[0].max()) < int(batch.anchor_feat.shape[0])
            assert int(batch.edge_anchor_res_index[1].max()) < int(batch.prot_res_feat.shape[0])
        if bi + 1 >= args.max_batches:
            break


if __name__ == "__main__":
    main()
