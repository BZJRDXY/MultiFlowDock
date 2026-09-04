#!/usr/bin/env python
from __future__ import annotations

import argparse
import math
from pathlib import Path

import torch

from multiflowdock.data import CacheGraphDataset, collate_packed
from multiflowdock.fm import SE3TorsionFMConfig, SE3TorsionFlowMatching
from multiflowdock.models.se3torsion_field import SE3TorsionField, SE3TorsionFieldConfig


def rand_rotation(device: torch.device) -> torch.Tensor:
    # random unit quaternion -> rotation matrix
    u1 = torch.rand((), device=device)
    u2 = torch.rand((), device=device)
    u3 = torch.rand((), device=device)
    q = torch.stack(
        [
            torch.sqrt(1 - u1) * torch.sin(2 * math.pi * u2),
            torch.sqrt(1 - u1) * torch.cos(2 * math.pi * u2),
            torch.sqrt(u1) * torch.sin(2 * math.pi * u3),
            torch.sqrt(u1) * torch.cos(2 * math.pi * u3),
        ],
        dim=-1,
    )
    x, y, z, w = q
    R = torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)]),
            torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)]),
            torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]),
        ],
        dim=0,
    )
    return R


def apply_global_se3(batch, R: torch.Tensor, t: torch.Tensor):
    # rotate/translate all coordinate tensors in batch that are in R^3
    def _rt(x):
        return (x @ R.T) + t

    batch = batch  # PackedBatch
    batch.lig_atom_pos = _rt(batch.lig_atom_pos)
    batch.lig_atom_pos_seed = _rt(batch.lig_atom_pos_seed)
    batch.lig_atom_pos_proj = _rt(batch.lig_atom_pos_proj)
    batch.anchor_pos = _rt(batch.anchor_pos)
    batch.prot_res_pos = _rt(batch.prot_res_pos)
    return batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache_root", required=True)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--device", type=str, default="cuda")
    ap.add_argument("--max_batches", type=int, default=3)
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    ds = CacheGraphDataset(args.cache_root)
    dl = torch.utils.data.DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_packed,
        drop_last=True,
    )

    model = SE3TorsionField(SE3TorsionFieldConfig()).to(device)
    fm = SE3TorsionFlowMatching(SE3TorsionFMConfig())
    model.eval()

    errs = []
    norms = []
    tors_errs = []
    tors_norms = []

    for bi, batch in enumerate(dl):
        if bi >= args.max_batches:
            break
        batch = batch.to(device)

        # Generate a valid x_t using our SE3+torsion FM init
        x_t, (tB, v_t_gt, w_gt, dth_gt) = fm.sample(batch, batch.lig_atom_pos_proj)
        out = model(
            lig_pos=x_t,
            lig_atom_feat=batch.lig_atom_feat,
            lig_bond_edges=batch.lig_bond_edges,
            lig_bond_attr=batch.lig_bond_attr,
            atom_batch=batch.atom_batch,
            anchor_pos=batch.anchor_pos,
            anchor_feat=batch.anchor_feat,
            anchor_batch=batch.anchor_batch,
            torsion_bonds=batch.torsion_bonds,
            torsion_group_index=batch.torsion_group_index,
            torsion_group_tid=batch.torsion_group_tid,
            torsion_batch=batch.torsion_batch,
            t=tB,
        )
        v_t = out.v_trans
        w = out.w_rot
        dth = out.dtheta

        # apply a random global SE(3) to inputs
        R = rand_rotation(device)
        t = torch.randn((3,), device=device)
        batch2 = apply_global_se3(batch, R, t)

        x_t2, (tB2, v_t_gt2, w_gt2, dth_gt2) = fm.sample(batch2, batch2.lig_atom_pos_proj)
        out2 = model(
            lig_pos=x_t2,
            lig_atom_feat=batch2.lig_atom_feat,
            lig_bond_edges=batch2.lig_bond_edges,
            lig_bond_attr=batch2.lig_bond_attr,
            atom_batch=batch2.atom_batch,
            anchor_pos=batch2.anchor_pos,
            anchor_feat=batch2.anchor_feat,
            anchor_batch=batch2.anchor_batch,
            torsion_bonds=batch2.torsion_bonds,
            torsion_group_index=batch2.torsion_group_index,
            torsion_group_tid=batch2.torsion_group_tid,
            torsion_batch=batch2.torsion_batch,
            t=tB2,
        )

        # equivariance: v_trans and w_rot should rotate by R; dtheta invariant
        v_ref = v_t @ R.T
        w_ref = w @ R.T
        dv = (out2.v_trans - v_ref).abs().mean()
        dw = (out2.w_rot - w_ref).abs().mean()

        errs.append((dv + dw).detach().cpu())
        norms.append((v_ref.norm(dim=-1).mean() + w_ref.norm(dim=-1).mean()).detach().cpu())

        if dth.numel() > 0:
            tors_errs.append((out2.dtheta - dth).abs().mean().detach().cpu())
            tors_norms.append((dth.abs().mean()).detach().cpu())

    mean_err = torch.stack(errs).mean().item()
    mean_norm = torch.stack(norms).mean().item() if len(norms) else 1.0
    rel = mean_err / (mean_norm + 1e-12)
    print(f"Mean abs error: {mean_err:.6e}")
    print(f"Mean ref norm : {mean_norm:.6e}")
    print(f"Relative err  : {rel:.6e}")
    if tors_errs:
        te = torch.stack(tors_errs).mean().item()
        tn = torch.stack(tors_norms).mean().item()
        tr = te / (tn + 1e-12)
        print(f"Torsion abs err: {te:.6e}  mean|ref|: {tn:.6e}  rel: {tr:.6e}")
    print("OK if relative err is ~1e-4 to 1e-2 (depends on float + topk ties).")


if __name__ == "__main__":
    main()
