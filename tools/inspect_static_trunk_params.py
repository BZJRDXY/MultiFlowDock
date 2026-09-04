#!/usr/bin/env python3
from __future__ import annotations

"""Print parameter counts for the complete Static Constraint subsystem."""

import argparse
from collections import defaultdict
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiflowdock.models.static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk
from multiflowdock.models.static_trunk_fusion import StaticTrunkFusion
from check_static_trunk_contract import _fixture

import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--static_fusion_hidden", type=int, default=384)
    parser.add_argument("--run-forward", type=int, default=0, choices=[0, 1], help="Also run the full static forward after parameter materialization.")
    args = parser.parse_args()
    device = torch.device(args.device)
    trunk = StaticApoLigandPriorTrunk().eval()
    # Materialize LazyLinear dimensions before reporting.
    with torch.no_grad():
        fixture = _fixture(device)
        trunk.to(device)
        trunk.protein_input(fixture["prot_res_feat"][:1])
        trunk.ligand_input(fixture["lig_atom_feat"][:1])
        trunk.esm_input(fixture["sidecar_esm_res_emb"][:1])
        if int(args.run_forward):
            trunk(**fixture)
    fusion = StaticTrunkFusion(
        dynamic_hidden=128,
        decoder_hidden=256,
        static_hidden=256,
        static_pair_hidden=160,
        fusion_hidden=int(args.static_fusion_hidden),
    ).eval()
    groups = defaultdict(int)
    for name, param in trunk.named_parameters():
        groups[name.split(".", 1)[0]] += param.numel()
    print("[STATIC_TRUNK_PARAMS]")
    for name, count in sorted(groups.items()):
        print(f"{name:24s} {count:12d}  {count / 1e6:7.3f}M")
    trunk_n = sum(p.numel() for p in trunk.parameters())
    fusion_n = sum(p.numel() for p in fusion.parameters())
    print(f"static_trunk             {trunk_n:12d}  {trunk_n / 1e6:7.3f}M")
    print(f"static_fusion_hidden     {int(args.static_fusion_hidden):12d}")
    print(f"static_fusion            {fusion_n:12d}  {fusion_n / 1e6:7.3f}M")
    print(f"new_subsystem_total      {trunk_n + fusion_n:12d}  {(trunk_n + fusion_n) / 1e6:7.3f}M")


if __name__ == "__main__":
    main()
