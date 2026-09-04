#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.check_terminal_nci_contract import make_prior
from multiflowdock.models.terminal_nci_interaction_scorer import TerminalEquivariantNCIConfig, TerminalEquivariantNCIInteractionScorer


def _random_rotation(device: torch.device) -> torch.Tensor:
    q = torch.randn(4, device=device)
    q = q / q.norm().clamp_min(1e-8)
    w, x, y, z = q
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)]),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)]),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]),
    ])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--candidate_mode", default="sparse", choices=["sparse", "full_lig_res", "full_ligres_compact"])
    ap.add_argument("--atol", type=float, default=2e-3)
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and str(args.device).startswith("cuda") else "cpu")
    torch.manual_seed(19)
    n_atom, n_res, n_prot_atom = 8, 24, 96
    prior = make_prior(device, n_atom=n_atom, n_res=n_res, n_anchor=8, n_edge=96)
    lig_pos = torch.randn(n_atom, 3, device=device)
    res_pos = torch.randn(n_res, 3, device=device) * 4.0
    prot_atom_res = torch.arange(n_res, device=device).repeat_interleave(4)
    prot_atom_pos = res_pos[prot_atom_res] + 0.35 * torch.randn(n_prot_atom, 3, device=device)
    common = dict(
        static_prior=prior,
        atom_batch=torch.zeros(n_atom, dtype=torch.long, device=device),
        res_batch=torch.zeros(n_res, dtype=torch.long, device=device),
        prot_atom_res_index=prot_atom_res,
        prot_atom_batch=torch.zeros(n_prot_atom, dtype=torch.long, device=device),
        prot_atom_valid=torch.ones(n_prot_atom, dtype=torch.uint8, device=device),
        prot_atom_feat=torch.randn(n_prot_atom, 16, device=device),
        prot_atom_is_sidechain=(torch.arange(n_prot_atom, device=device) % 4 >= 2).to(torch.uint8),
        prot_atom_is_backbone=(torch.arange(n_prot_atom, device=device) % 4 < 2).to(torch.uint8),
        return_aux=False,
    )
    model = TerminalEquivariantNCIInteractionScorer(TerminalEquivariantNCIConfig(dropout=0.0, candidate_mode=str(args.candidate_mode))).to(device).eval()
    with torch.no_grad():
        out_a = model(candidate_lig_pos=lig_pos, candidate_res_pos=res_pos, candidate_prot_atom_pos=prot_atom_pos, **common)
        R = _random_rotation(device)
        t = torch.randn(1, 3, device=device) * 10.0
        out_b = model(
            candidate_lig_pos=lig_pos @ R.T + t,
            candidate_res_pos=res_pos @ R.T + t,
            candidate_prot_atom_pos=prot_atom_pos @ R.T + t,
            **common,
        )
    # Edge construction should be stable because it depends on distances and
    # fixed static priors only.
    assert torch.equal(out_a["edge_lig_atom_index"], out_b["edge_lig_atom_index"])
    assert torch.equal(out_a["edge_res_index"], out_b["edge_res_index"])
    diffs = {}
    for key in (
        "interaction_exist_logit",
        "interaction_type_logits",
        "interaction_geom_pred",
        "ligand_site_type_logits",
        "residue_site_type_logits",
    ):
        da = out_a[key].to(torch.float32)
        db = out_b[key].to(torch.float32)
        diffs[key] = float((da - db).abs().max().detach().cpu().item()) if da.numel() else 0.0
    worst = max(diffs.values())
    if worst > float(args.atol):
        raise SystemExit(f"[TERMINAL_NCI_EQ_FAIL] worst={worst:.4e} diffs={diffs}")
    print(f"[TERMINAL_NCI_EQ_OK] mode={args.candidate_mode} worst={worst:.4e} diffs={diffs}")


if __name__ == "__main__":
    main()
