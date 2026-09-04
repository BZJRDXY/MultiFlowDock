#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from multiflowdock.data import CacheGraphDataset, MultiCacheGraphDataset, collate_packed, list_complex_ids
from multiflowdock.models.terminal_nci_interaction_scorer import TerminalEquivariantNCIConfig, TerminalEquivariantNCIInteractionScorer, terminal_nci_interaction_loss
from scripts.train_terminal_affinity_scorer import (
    DEFAULT_OPTIONAL_SIDECARS,
    DEFAULT_SIDECARS,
    _candidate_lig_pos,
    _candidate_prot_atom_inputs,
    _candidate_res_pos,
    _optional_batch_tensor,
    _static_kwargs,
    build_static_trunk,
    load_static_weights,
)


def _interaction_ids_by_root(cache_roots: list[str], limit_per_root: int = 0) -> Dict[str, list[str]]:
    out: Dict[str, list[str]] = {}
    for root in cache_roots:
        r = Path(root)
        ids = [cid for cid in list_complex_ids(r) if (r / cid / "interaction_sidecar.pt").exists()]
        if int(limit_per_root) > 0:
            ids = ids[: int(limit_per_root)]
        out[str(r)] = ids
    return out


def _mean(rows: list[dict[str, float]], key: str) -> float:
    vals = [float(r[key]) for r in rows if key in r]
    return sum(vals) / max(len(vals), 1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit terminal NCI scorer candidate edge recall without training.")
    ap.add_argument("--cache_roots", nargs="+", required=True)
    ap.add_argument("--static_ckpt", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--limit_per_root", type=int, default=200)
    ap.add_argument("--trust_cold_prot_atom_feature_order", type=int, default=0, choices=[0, 1])
    ap.add_argument("--candidate_mode", default="sparse", choices=["sparse", "full_lig_res", "full_ligres_compact"])
    args = ap.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() and str(args.device).startswith("cuda") else "cpu")
    ids_by_root = _interaction_ids_by_root([str(x) for x in args.cache_roots], int(args.limit_per_root))
    if len(args.cache_roots) == 1:
        ds = CacheGraphDataset(args.cache_roots[0], sidecar_names=DEFAULT_SIDECARS, optional_sidecar_names=DEFAULT_OPTIONAL_SIDECARS, strict_sidecars=False, ids=ids_by_root.get(str(Path(args.cache_roots[0])), None))
    else:
        ds = MultiCacheGraphDataset(args.cache_roots, sidecar_names=DEFAULT_SIDECARS, optional_sidecar_names=DEFAULT_OPTIONAL_SIDECARS, strict_sidecars=False, ids_by_root=ids_by_root)
    dl = DataLoader(ds, batch_size=int(args.batch_size), shuffle=False, num_workers=int(args.num_workers), pin_memory=True, collate_fn=collate_packed, drop_last=False)
    class A:
        pass
    a = A()
    for k, v in dict(
        static_trunk_hidden=256,
        static_trunk_pair_hidden=160,
        static_trunk_context_hidden=224,
        static_trunk_protein_layers=8,
        static_trunk_ligand_layers=6,
        static_trunk_cross_layers=8,
        static_trunk_recycle_steps=3,
        static_trunk_global_recycle_steps=0,
        static_trunk_recycle_detach=1,
        static_trunk_max_refined_edges=768,
        static_global_distance_bin_centers="2,3,4,5,6,7,8,9,10,11,12,14,16,18,20,22,24,26,28,30,32,36,40,48",
        static_global_distogram_rank=24,
        static_global_distogram_chunk_size=128,
        static_global_route_topm=4,
        static_global_route_sigma=8.0,
        static_global_route_residue_quota=0.30,
        static_trunk_checkpoint_cross_blocks=0,
        static_trunk_checkpoint_protein_tail=0,
    ).items():
        setattr(a, k, v)
    static_trunk = build_static_trunk(a, checkpoint_path=str(args.static_ckpt)).to(device).eval()
    warm = next(iter(dl))
    with torch.no_grad():
        _ = static_trunk(**_static_kwargs(static_trunk, warm, device, use_esm=True))
    print(f"[NCI_AUDIT] static_load_report={load_static_weights(static_trunk, args.static_ckpt)}", flush=True)
    for p in static_trunk.parameters():
        p.requires_grad_(False)
    scorer = TerminalEquivariantNCIInteractionScorer(TerminalEquivariantNCIConfig(candidate_mode=str(args.candidate_mode), dense_loss_enable=True)).to(device).eval()
    rows: list[dict[str, float]] = []
    with torch.no_grad():
        for i, batch in enumerate(dl, start=1):
            static_prior = static_trunk(**_static_kwargs(static_trunk, batch, device, use_esm=True))
            prot_atom_kwargs = _candidate_prot_atom_inputs(batch, device, trust_cold_feature_order=bool(args.trust_cold_prot_atom_feature_order))
            prot_aux = prot_atom_kwargs.pop("_aux_stats", {})
            out = scorer(
                static_prior=static_prior,
                candidate_lig_pos=_candidate_lig_pos(batch, device),
                candidate_res_pos=_candidate_res_pos(batch, device),
                atom_batch=batch.atom_batch.to(device=device, dtype=torch.long),
                res_batch=batch.res_batch.to(device=device, dtype=torch.long),
                **prot_atom_kwargs,
                lig_partial_charge=_optional_batch_tensor(batch, "sidecar_lig_partial_charge", device, dtype=torch.float32),
                lig_is_hbond_donor=_optional_batch_tensor(batch, "sidecar_lig_is_hbond_donor", device),
                lig_is_hbond_acceptor=_optional_batch_tensor(batch, "sidecar_lig_is_hbond_acceptor", device),
                lig_is_aromatic=_optional_batch_tensor(batch, "sidecar_lig_is_aromatic", device),
                lig_is_hydrophobe=_optional_batch_tensor(batch, "sidecar_lig_is_hydrophobe", device),
                label_lig_atom_index=_optional_batch_tensor(batch, "inter_pair_lig_atom_index", device, dtype=torch.long),
                label_res_index=_optional_batch_tensor(batch, "inter_pair_res_index", device, dtype=torch.long),
                label_type_mask=_optional_batch_tensor(batch, "inter_pair_type_mask", device, dtype=torch.float32),
                label_pair_valid_mask=_optional_batch_tensor(batch, "terminal_nci_pair_valid_mask", device),
                return_aux=True,
            )
            _, stats = terminal_nci_interaction_loss(out, batch, candidate_mode=str(args.candidate_mode), dense_loss_enable=(str(args.candidate_mode) in {"full_lig_res", "full_ligres_compact"}))
            aux = out.get("aux", {})
            row = {k: float(v) for k, v in stats.items() if isinstance(v, (int, float))}
            if isinstance(aux, dict):
                for k, v in aux.items():
                    if torch.is_tensor(v) and int(v.numel()) > 0:
                        row[k] = float(v.detach().float().mean().cpu().item())
            for k, v in prot_aux.items():
                row[k] = float(v)
            rows.append(row)
            if i % 50 == 0:
                print(f"[NCI_AUDIT][progress] {i}/{len(dl)} pair_recall={_mean(rows, 'positive_pair_candidate_recall'):.3f} res_recall={_mean(rows, 'positive_res_candidate_recall'):.3f}", flush=True)
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r.keys()})
    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[NCI_AUDIT_DONE] n={len(rows)} pair_recall={_mean(rows, 'positive_pair_candidate_recall'):.3f} res_recall={_mean(rows, 'positive_res_candidate_recall'):.3f} type_recall={_mean(rows, 'positive_type_candidate_recall'):.3f} out={out_path}", flush=True)


if __name__ == "__main__":
    main()
