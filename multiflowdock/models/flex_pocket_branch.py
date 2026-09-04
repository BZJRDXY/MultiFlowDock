from __future__ import annotations

"""Local coupled refiner for protein side-chain flexibility.

This branch keeps the global coarse search path untouched and only strengthens
late local refinement. Compared with the earlier lightweight branch it adds:

- chi tokens built from residue / ligand / protein-atom context
- tri-partite local refinement between ligand atoms, protein atoms and chi
- iterative chi velocity decoding (multi-step, still training-compatible)
- richer local pose context returned to the main SE(3)+torsion heads
- stronger interaction pathway: candidate-pair head + instance geometry head
"""

import os
import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from .local_refine_blocks import (
    TriPartiteRefineBlock,
    HierarchicalChiDecoder,
)


def _scatter_mean(x: torch.Tensor, index: torch.Tensor, dim_size: int, eps: float = 1e-8) -> torch.Tensor:
    if x.numel() == 0:
        return x.new_zeros((dim_size,) + x.shape[1:])
    out = x.new_zeros((dim_size,) + x.shape[1:])
    out.index_add_(0, index.long(), x)
    cnt = x.new_zeros((dim_size, 1))
    cnt.index_add_(0, index.long(), torch.ones((x.shape[0], 1), device=x.device, dtype=x.dtype))
    return out / cnt.clamp_min(eps)


def _batch_soft_context(
    src_h: torch.Tensor,
    src_pos: torch.Tensor,
    src_batch: torch.Tensor,
    dst_pos: torch.Tensor,
    dst_batch: torch.Tensor,
    hidden: int,
) -> torch.Tensor:
    if int(dst_pos.shape[0]) == 0:
        return dst_pos.new_zeros((0, hidden))
    if src_h.numel() == 0:
        return dst_pos.new_zeros((dst_pos.shape[0], hidden))
    out = src_h.new_zeros((dst_pos.shape[0], hidden))
    uniq = torch.unique(dst_batch)
    for b in uniq.tolist():
        dm = (dst_batch == b)
        sm = (src_batch == b)
        if not bool(dm.any()) or not bool(sm.any()):
            continue
        d_idx = torch.nonzero(dm, as_tuple=False).squeeze(-1)
        s_idx = torch.nonzero(sm, as_tuple=False).squeeze(-1)
        dpos = dst_pos[d_idx].to(torch.float32)
        spos = src_pos[s_idx].to(torch.float32)
        dist = torch.cdist(dpos, spos)
        w = torch.softmax(-0.5 * dist, dim=-1)
        out[d_idx] = (w @ src_h[s_idx].to(torch.float32)).to(out.dtype)
    return out


def _group_softmax_temperature(logits: torch.Tensor, batch: torch.Tensor, n_groups: int, tau_hi: float, tau_lo: float, beta_group: Optional[torch.Tensor] = None) -> torch.Tensor:
    if logits.numel() == 0:
        return logits.new_zeros(logits.shape)
    out = logits.new_zeros(logits.shape)
    tau_hi = float(max(tau_hi, 1e-3))
    tau_lo = float(max(tau_lo, 1e-3))
    for g in range(int(n_groups)):
        m = batch == g
        if not bool(m.any()):
            continue
        tau = tau_hi
        if beta_group is not None and beta_group.numel() > g:
            bg = float(beta_group[g].item())
            tau = tau_hi - (tau_hi - tau_lo) * max(0.0, min(1.0, bg))
        out[m] = torch.softmax(logits[m] / max(tau, 1e-3), dim=0)
    return out


def _group_uniform(batch: torch.Tensor, n_groups: int, dtype: torch.dtype) -> torch.Tensor:
    if batch.numel() == 0:
        return batch.new_zeros((0,), dtype=dtype)
    out = torch.zeros((int(batch.numel()),), device=batch.device, dtype=dtype)
    for g in range(int(n_groups)):
        m = batch == g
        c = int(m.sum().item())
        if c > 0:
            out[m] = 1.0 / float(c)
    return out


def _rbf_encode(dist: torch.Tensor, n_rbf: int = 8, dmax: float = 8.0) -> torch.Tensor:
    if dist.numel() == 0:
        return dist.new_zeros((0, n_rbf))
    centers = torch.linspace(0.0, float(dmax), steps=int(n_rbf), device=dist.device, dtype=dist.dtype)
    gamma = 1.0 / max((float(dmax) / max(int(n_rbf) - 1, 1)) ** 2, 1e-6)
    return torch.exp(-gamma * (dist - centers.view(1, -1)) ** 2)


def _truncate_pair_vectors(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    n = min(int(a.numel()), int(b.numel()))
    if int(a.numel()) != n:
        a = a[:n]
    if int(b.numel()) != n:
        b = b[:n]
    return a, b


def _sanitize_pair_lookup_indices(
    pair_idx: torch.Tensor,
    inter_pair_res_index: Optional[torch.Tensor],
    inter_pair_lig_atom_index: Optional[torch.Tensor],
    *,
    lig_hidden_n: Optional[int] = None,
    lig_pos_n: Optional[int] = None,
    res_hidden_n: Optional[int] = None,
    res_pos_n: Optional[int] = None,
    debug_tag: str = "inter_pair",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if pair_idx.numel() == 0 or inter_pair_res_index is None or inter_pair_lig_atom_index is None:
        z = pair_idx.new_zeros((0,), dtype=torch.long)
        return z, z, z
    pair_idx = pair_idx.long().view(-1)
    pair_cap = min(int(inter_pair_res_index.numel()), int(inter_pair_lig_atom_index.numel()))
    valid_pair = (pair_idx >= 0) & (pair_idx < pair_cap)
    pair_idx = pair_idx[valid_pair]
    if pair_idx.numel() == 0:
        z = inter_pair_res_index.new_zeros((0,), dtype=torch.long)
        return z, z, z
    pair_res = inter_pair_res_index[pair_idx].long()
    pair_lig = inter_pair_lig_atom_index[pair_idx].long()
    valid_ent = torch.ones_like(pair_lig, dtype=torch.bool)
    if lig_hidden_n is not None:
        valid_ent &= (pair_lig >= 0) & (pair_lig < int(lig_hidden_n))
    if lig_pos_n is not None:
        valid_ent &= (pair_lig >= 0) & (pair_lig < int(lig_pos_n))
    if res_hidden_n is not None:
        valid_ent &= (pair_res >= 0) & (pair_res < int(res_hidden_n))
    if res_pos_n is not None:
        valid_ent &= (pair_res >= 0) & (pair_res < int(res_pos_n))
    pair_idx = pair_idx[valid_ent]
    pair_res = pair_res[valid_ent]
    pair_lig = pair_lig[valid_ent]
    if os.environ.get("MFD_DEBUG_INTER_INDEX", "0") == "1" and pair_idx.numel() > 0:
        assert int(pair_idx.min()) >= 0, f"{debug_tag}: negative pair_idx"
        assert int(pair_idx.max()) < pair_cap, f"{debug_tag}: pair_idx out of range"
        if lig_hidden_n is not None:
            assert int(pair_lig.max()) < int(lig_hidden_n), f"{debug_tag}: pair_lig>=lig_hidden_n"
        if lig_pos_n is not None:
            assert int(pair_lig.max()) < int(lig_pos_n), f"{debug_tag}: pair_lig>=lig_pos_n"
        if res_hidden_n is not None:
            assert int(pair_res.max()) < int(res_hidden_n), f"{debug_tag}: pair_res>=res_hidden_n"
        if res_pos_n is not None:
            assert int(pair_res.max()) < int(res_pos_n), f"{debug_tag}: pair_res>=res_pos_n"
    return pair_idx, pair_res, pair_lig


def _sanitize_candidate_pairs(
    pair_lig: torch.Tensor,
    pair_res: torch.Tensor,
    *,
    lig_hidden_n: Optional[int] = None,
    lig_pos_n: Optional[int] = None,
    res_hidden_n: Optional[int] = None,
    res_pos_n: Optional[int] = None,
    debug_tag: str = "candidate_pair",
) -> tuple[torch.Tensor, torch.Tensor]:
    pair_lig, pair_res = _truncate_pair_vectors(pair_lig.long().view(-1), pair_res.long().view(-1))
    if pair_lig.numel() == 0:
        z = pair_lig.new_zeros((0,), dtype=torch.long)
        return z, z
    valid = torch.ones_like(pair_lig, dtype=torch.bool)
    if lig_hidden_n is not None:
        valid &= (pair_lig >= 0) & (pair_lig < int(lig_hidden_n))
    if lig_pos_n is not None:
        valid &= (pair_lig >= 0) & (pair_lig < int(lig_pos_n))
    if res_hidden_n is not None:
        valid &= (pair_res >= 0) & (pair_res < int(res_hidden_n))
    if res_pos_n is not None:
        valid &= (pair_res >= 0) & (pair_res < int(res_pos_n))
    pair_lig = pair_lig[valid]
    pair_res = pair_res[valid]
    if os.environ.get("MFD_DEBUG_INTER_INDEX", "0") == "1" and pair_lig.numel() > 0:
        if lig_hidden_n is not None:
            assert int(pair_lig.max()) < int(lig_hidden_n), f"{debug_tag}: pair_lig>=lig_hidden_n"
        if lig_pos_n is not None:
            assert int(pair_lig.max()) < int(lig_pos_n), f"{debug_tag}: pair_lig>=lig_pos_n"
        if res_hidden_n is not None:
            assert int(pair_res.max()) < int(res_hidden_n), f"{debug_tag}: pair_res>=res_hidden_n"
        if res_pos_n is not None:
            assert int(pair_res.max()) < int(res_pos_n), f"{debug_tag}: pair_res>=res_pos_n"
    return pair_lig, pair_res


_TYPE_IMPORTANCE = torch.tensor([
    1.00, 1.75, 1.75, 1.60, 1.60, 1.35, 1.35, 1.45, 1.45, 1.45, 1.45, 1.15, 1.15, 1.75
], dtype=torch.float32)


@dataclass
class LocalFlexBranchOutput:
    chi_hidden: torch.Tensor
    chi_dot: torch.Tensor
    chi_dot_raw: torch.Tensor
    chi_dot_direct: torch.Tensor
    chi_dot_residual: torch.Tensor
    inter_pair_logits: torch.Tensor
    inter_pair_dist_pred: torch.Tensor
    inter_pair_lig_index: torch.Tensor
    inter_pair_res_index: torch.Tensor
    inter_pair_geom_dist_pred: torch.Tensor
    inter_pair_geom_angle_pred: torch.Tensor
    inter_pair_geom_angle2_pred: torch.Tensor
    inter_pair_geom_offset_pred: torch.Tensor
    inter_inst_index: torch.Tensor
    inter_inst_dist_pred: torch.Tensor
    inter_inst_angle_pred: torch.Tensor
    inter_inst_angle2_pred: torch.Tensor
    inter_inst_offset_pred: torch.Tensor
    local_pose_ctx: torch.Tensor
    local_physchem_ctx: torch.Tensor
    local_force_vec: torch.Tensor
    chi_step_dots: tuple[torch.Tensor, ...]
    chi_step_dots_raw: tuple[torch.Tensor, ...]
    n_local_res: int
    n_local_atoms: int
    n_active_chi: int
    n_inter_pairs: int
    n_inter_instances: int
    chi_response_gate: torch.Tensor
    res_response_gate: torch.Tensor
    res_activation_gate: torch.Tensor
    res_responsibility: torch.Tensor
    pair_response_gate: torch.Tensor
    flex_atom_response_gate: torch.Tensor


class LocalFlexPocketBranch(nn.Module):
    def __init__(
        self,
        hidden: int,
        max_interaction_types: int = 16,
        prot_atom_feat_dim: int = 0,
        refine_steps: int = 2,
        refine_blocks: int = 2,
        branch_expansion: int = 12,
        gate_expansion: int | None = None,
        interaction_expansion: int | None = None,
        coflow_chi_residual_hidden: int | None = None,
        coflow_chi_residual_zero_init: bool = True,
        legacy_chi_decoder_gate_floor: float = 0.20,
        legacy_chi_decoder_direct_mix: float = 1.0,
        legacy_chi_decoder_max_step_rad: float = math.pi,
        legacy_chi_decoder_direct_zero_init: bool = True,
    ):
        super().__init__()
        self.hidden = int(hidden)
        self.max_interaction_types = int(max_interaction_types)
        self.prot_atom_feat_dim = int(prot_atom_feat_dim or 0)
        self.refine_steps = int(max(refine_steps, 1))
        self.refine_blocks = int(max(refine_blocks, 1))

        H = self.hidden
        E = int(max(4, round(float(branch_expansion) / 3.0)))
        E_aux = max(2, E - 2)
        E_gate = int(max(2, round(float(gate_expansion if gate_expansion is not None else E_aux))))
        E_inter = int(max(2, round(float(interaction_expansion if interaction_expansion is not None else E))))
        E_inter_aux = max(2, E_inter - 2)

        self.register_buffer("type_importance", self._build_type_importance(self.max_interaction_types), persistent=False)

        self.prot_atom_proj = nn.Linear(self.prot_atom_feat_dim, H) if self.prot_atom_feat_dim > 0 else None
        self.res_ctx_proj = nn.Sequential(
            nn.LayerNorm(H),
            nn.Linear(H, H * E_aux),
            nn.SiLU(),
            nn.Linear(H * E_aux, H),
        )
        self.lig_ctx_proj = nn.Sequential(
            nn.LayerNorm(H),
            nn.Linear(H, H * E_aux),
            nn.SiLU(),
            nn.Linear(H * E_aux, H),
        )
        self.prot_ctx_proj = nn.Sequential(
            nn.LayerNorm(H),
            nn.Linear(H, H * E_aux),
            nn.SiLU(),
            nn.Linear(H * E_aux, H),
        )
        self.flex_geom_proj = nn.Sequential(
            nn.Linear(8, H * 2),
            nn.SiLU(),
            nn.Linear(H * 2, H),
        )
        self.chi_torque_proj = nn.Sequential(
            nn.LayerNorm(10),
            nn.Linear(10, H * 2),
            nn.SiLU(),
            nn.Linear(H * 2, H),
        )
        self.chi_init = nn.Sequential(
            nn.LayerNorm(H * 6),
            nn.Linear(H * 6, H * E),
            nn.SiLU(),
            nn.Linear(H * E, H * E),
            nn.SiLU(),
            nn.Linear(H * E, H),
        )
        self.interaction_bias = nn.Sequential(
            nn.LayerNorm(H + 4 + self.max_interaction_types),
            nn.Linear(H + 4 + self.max_interaction_types, H * E_inter_aux),
            nn.SiLU(),
            nn.Linear(H * E_inter_aux, H),
        )
        self.res_cond_proj = nn.Sequential(
            nn.LayerNorm(7),
            nn.Linear(7, H),
            nn.SiLU(),
            nn.Linear(H, H),
        )
        self.res_physchem_proj = nn.Sequential(
            nn.LayerNorm(11),
            nn.Linear(11, H),
            nn.SiLU(),
            nn.Linear(H, H),
        )
        self.res_activation_gate = nn.Sequential(
            nn.LayerNorm(H * 5),
            nn.Linear(H * 5, H * E_gate),
            nn.SiLU(),
            nn.Linear(H * E_gate, H),
            nn.SiLU(),
            nn.Linear(H, 1),
        )
        self.res_responsibility_head = nn.Sequential(
            nn.LayerNorm(H * 5),
            nn.Linear(H * 5, H * E_gate),
            nn.SiLU(),
            nn.Linear(H * E_gate, H),
            nn.SiLU(),
            nn.Linear(H, 1),
        )
        self.refine_blocks_mod = nn.ModuleList([
            TriPartiteRefineBlock(H, expansion=E, temperature=2.0) for _ in range(self.refine_blocks)
        ])
        self.chi_decoder = HierarchicalChiDecoder(
            H,
            n_steps=self.refine_steps,
            expansion=max(6, E // 2),
            gate_floor=float(legacy_chi_decoder_gate_floor),
            direct_mix=float(legacy_chi_decoder_direct_mix),
            max_step_rad=float(legacy_chi_decoder_max_step_rad),
            direct_zero_init=bool(legacy_chi_decoder_direct_zero_init),
        )
        h_res = int(max(32, coflow_chi_residual_hidden or H))
        self.coflow_chi_residual = nn.Sequential(
            nn.LayerNorm(H * 2 + 4),
            nn.Linear(H * 2 + 4, h_res),
            nn.SiLU(),
            nn.Linear(h_res, h_res),
            nn.SiLU(),
            nn.Linear(h_res, 1),
        )
        if bool(coflow_chi_residual_zero_init):
            last = self.coflow_chi_residual[-1]
            if isinstance(last, nn.Linear):
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)
        self.local_pose_proj = nn.Sequential(
            nn.LayerNorm(H * 4),
            nn.Linear(H * 4, H * E_aux),
            nn.SiLU(),
            nn.Linear(H * E_aux, H * 2),
            nn.SiLU(),
            nn.Linear(H * 2, H),
        )

        pair_in = H * 5 + 3 + 1 + 8 + 1
        self.pair_mlp = nn.Sequential(
            nn.LayerNorm(pair_in),
            nn.Linear(pair_in, H * E_inter),
            nn.SiLU(),
            nn.Linear(H * E_inter, H * E_inter_aux),
            nn.SiLU(),
            nn.Linear(H * E_inter_aux, H),
            nn.SiLU(),
        )
        self.pair_type_head = nn.Sequential(
            nn.LayerNorm(H),
            nn.Linear(H, H * E_inter_aux),
            nn.SiLU(),
            nn.Linear(H * E_inter_aux, self.max_interaction_types),
        )
        self.pair_dist_head = nn.Sequential(
            nn.LayerNorm(H),
            nn.Linear(H, H * E_inter_aux),
            nn.SiLU(),
            nn.Linear(H * E_inter_aux, H),
            nn.SiLU(),
            nn.Linear(H, 1),
        )
        # No-leak geometry head: predicts geometry for online candidate pairs only.
        # GT interaction instances are matched in the loss, never passed through forward.
        self.pair_geom_head = nn.Sequential(
            nn.LayerNorm(H),
            nn.Linear(H, H * E_inter_aux),
            nn.SiLU(),
            nn.Linear(H * E_inter_aux, H),
            nn.SiLU(),
            nn.Linear(H, 4),
        )
        self.inst_type_emb = nn.Embedding(self.max_interaction_types, H)
        self.inst_geom_head = nn.Sequential(
            nn.LayerNorm(H * 2),
            nn.Linear(H * 2, H * E_inter_aux),
            nn.SiLU(),
            nn.Linear(H * E_inter_aux, H),
            nn.SiLU(),
            nn.Linear(H, 4),
        )

        # dual soft leadership mechanism: keep all PT-flex residues in the chain
        # while letting a few residues dominate late refinement.
        self.res_gate_floor = 0.05
        self.res_resp_tau_hi = 1.60
        self.res_resp_tau_lo = 0.55
        self.res_focus_logratio_tau = 0.80

    @staticmethod
    def _build_type_importance(max_interaction_types: int) -> torch.Tensor:
        base = _TYPE_IMPORTANCE.clone()
        if int(base.numel()) >= int(max_interaction_types):
            return base[:max_interaction_types]
        pad = torch.ones((int(max_interaction_types) - int(base.numel()),), dtype=base.dtype)
        return torch.cat([base, pad], dim=0)

    def _project_prot_feat(self, prot_atom_feat: torch.Tensor) -> torch.Tensor:
        if self.prot_atom_proj is None or prot_atom_feat.numel() == 0:
            return prot_atom_feat.new_zeros((prot_atom_feat.shape[0], self.hidden))
        feat = prot_atom_feat.to(torch.float32)
        d_in = self.prot_atom_feat_dim
        if int(feat.shape[-1]) > d_in:
            feat = feat[:, :d_in]
        elif int(feat.shape[-1]) < d_in:
            feat = torch.cat([
                feat,
                torch.zeros((int(feat.shape[0]), d_in - int(feat.shape[-1])), device=feat.device, dtype=feat.dtype),
            ], dim=-1)
        return self.prot_atom_proj(feat)

    @staticmethod
    def _gather_chi_pos(
        chi_index: torch.Tensor,
        chi_axis_bond_index: torch.Tensor,
        flex_atom_pos_t: torch.Tensor,
        chi_atom_index: torch.Tensor,
        chi_atom_ptr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = flex_atom_pos_t.device
        dtype = flex_atom_pos_t.dtype
        if chi_index.numel() == 0:
            z = flex_atom_pos_t.new_zeros((0, 3))
            return z, z
        centers = []
        axis_vecs = []
        for gi in chi_index.tolist():
            gi = int(gi)
            s = int(chi_atom_ptr[gi].item())
            e = int(chi_atom_ptr[gi + 1].item()) if (gi + 1) < int(chi_atom_ptr.numel()) else s
            if e > s:
                a_idx = chi_atom_index[s:e].long()
                pos = flex_atom_pos_t[a_idx]
                center = pos.mean(dim=0)
            else:
                center = flex_atom_pos_t.new_zeros((3,))
            bond = chi_axis_bond_index[gi].long()
            if bond.numel() >= 2:
                axis = (flex_atom_pos_t[bond[1]] - flex_atom_pos_t[bond[0]]).to(dtype)
            else:
                axis = flex_atom_pos_t.new_zeros((3,))
            centers.append(center)
            axis_vecs.append(axis)
        return torch.stack(centers, dim=0).to(device=device, dtype=dtype), torch.stack(axis_vecs, dim=0).to(device=device, dtype=dtype)

    def _residue_interaction_bias(
        self,
        chi_res_local: torch.Tensor,
        inter_pair_lig_atom_index: Optional[torch.Tensor],
        inter_pair_res_index: Optional[torch.Tensor],
        inter_pair_type_mask: Optional[torch.Tensor],
        local_inter_pair_index: torch.Tensor,
        lig_atom_hidden: torch.Tensor,
        lig_atom_pos_t: torch.Tensor,
        prot_res_pos: torch.Tensor,
    ) -> torch.Tensor:
        H = self.hidden
        if local_inter_pair_index.numel() == 0 or inter_pair_lig_atom_index is None or inter_pair_res_index is None:
            return lig_atom_hidden.new_zeros((chi_res_local.shape[0], H))
        pair_idx, pair_res, pair_lig = _sanitize_pair_lookup_indices(
            local_inter_pair_index.long(),
            inter_pair_res_index,
            inter_pair_lig_atom_index,
            lig_hidden_n=int(lig_atom_hidden.shape[0]),
            lig_pos_n=int(lig_atom_pos_t.shape[0]),
            res_pos_n=int(prot_res_pos.shape[0]),
            debug_tag="residue_interaction_bias",
        )
        if pair_idx.numel() == 0:
            return lig_atom_hidden.new_zeros((chi_res_local.shape[0], H))
        dvec = (lig_atom_pos_t[pair_lig] - prot_res_pos[pair_res]).to(lig_atom_hidden.dtype)
        dnorm = dvec.norm(dim=-1, keepdim=True)
        if inter_pair_type_mask is not None and inter_pair_type_mask.numel() > 0:
            tmask = inter_pair_type_mask[pair_idx].to(lig_atom_hidden.dtype)
            nt = min(int(tmask.shape[-1]), int(self.type_importance.numel()))
            if nt > 0:
                weight = self.type_importance[:nt].to(lig_atom_hidden.device, dtype=lig_atom_hidden.dtype)
                tmask = tmask[:, :nt] * weight.view(1, -1)
            if int(tmask.shape[-1]) < self.max_interaction_types:
                tmask = torch.cat([tmask, tmask.new_zeros((tmask.shape[0], self.max_interaction_types - int(tmask.shape[-1])) )], dim=-1)
            else:
                tmask = tmask[:, : self.max_interaction_types]
        else:
            tmask = lig_atom_hidden.new_zeros((pair_lig.shape[0], self.max_interaction_types))
        pair_emb = self.interaction_bias(torch.cat([lig_atom_hidden[pair_lig], dvec, dnorm, tmask], dim=-1))
        uniq_res, inv = torch.unique(pair_res, return_inverse=True)
        pooled = _scatter_mean(pair_emb, inv, int(uniq_res.shape[0]))
        res2slot = {int(r.item()): i for i, r in enumerate(uniq_res)}
        out = lig_atom_hidden.new_zeros((chi_res_local.shape[0], H))
        for i, rr in enumerate(chi_res_local.tolist()):
            j = res2slot.get(int(rr), None)
            if j is not None:
                out[i] = pooled[j]
        return out

    def _gather_res_contexts(
        self,
        pair_res: torch.Tensor,
        res_hidden: Optional[torch.Tensor],
        prot_res_local: torch.Tensor,
        prot_h: torch.Tensor,
        chi_res_local: torch.Tensor,
        chi_h: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        H = self.hidden
        if res_hidden is not None and res_hidden.numel() > 0:
            pair_res_h = res_hidden[pair_res].to(dtype)
        else:
            pair_res_h = prot_h.new_zeros((pair_res.shape[0], H), dtype=dtype)
        if prot_h.numel() > 0 and prot_res_local.numel() == prot_h.shape[0]:
            uniq_res_p, inv_p = torch.unique(prot_res_local.long(), return_inverse=True)
            prot_by_res = _scatter_mean(prot_h.to(dtype), inv_p, int(uniq_res_p.shape[0]))
            res2slot_p = {int(r.item()): int(i) for i, r in enumerate(uniq_res_p)}
            pair_res_prot = pair_res_h.new_zeros((pair_res.shape[0], H))
            for i, rr in enumerate(pair_res.tolist()):
                j = res2slot_p.get(int(rr), None)
                if j is not None:
                    pair_res_prot[i] = prot_by_res[j]
        else:
            pair_res_prot = pair_res_h.new_zeros((pair_res.shape[0], H))
        if chi_h.numel() > 0 and chi_res_local.numel() == chi_h.shape[0]:
            uniq_res_c, inv_c = torch.unique(chi_res_local.long(), return_inverse=True)
            chi_by_res = _scatter_mean(chi_h.to(dtype), inv_c, int(uniq_res_c.shape[0]))
            res2slot_c = {int(r.item()): int(i) for i, r in enumerate(uniq_res_c)}
            pair_res_chi = pair_res_h.new_zeros((pair_res.shape[0], H))
            for i, rr in enumerate(pair_res.tolist()):
                j = res2slot_c.get(int(rr), None)
                if j is not None:
                    pair_res_chi[i] = chi_by_res[j]
        else:
            pair_res_chi = pair_res_h.new_zeros((pair_res.shape[0], H))
        return pair_res_h, pair_res_prot, pair_res_chi

    def _build_pair_embeddings(
        self,
        *,
        pair_lig: torch.Tensor,
        pair_res: torch.Tensor,
        lig_atom_hidden: torch.Tensor,
        lig_atom_pos_t: torch.Tensor,
        res_hidden: Optional[torch.Tensor],
        prot_res_pos: Optional[torch.Tensor],
        prot_res_local: torch.Tensor,
        prot_h: torch.Tensor,
        chi_res_local: torch.Tensor,
        chi_h: torch.Tensor,
        pair_res_phys: torch.Tensor,
        pair_force_vec: torch.Tensor,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        H = self.hidden
        if pair_lig.numel() == 0:
            return lig_atom_hidden.new_zeros((0, H), dtype=dtype), lig_atom_hidden.new_zeros((0,), dtype=dtype)
        pair_lig_h = lig_atom_hidden[pair_lig].to(dtype)
        pair_res_h, pair_res_prot, pair_res_chi = self._gather_res_contexts(pair_res, res_hidden, prot_res_local, prot_h, chi_res_local, chi_h, dtype)
        if pair_res_phys.numel() == 0:
            pair_res_phys = pair_res_h.new_zeros((pair_res.shape[0], H), dtype=dtype)
        if pair_force_vec.numel() == 0:
            pair_force_vec = pair_res_h.new_zeros((pair_res.shape[0], 3), dtype=dtype)
        if prot_res_pos is not None and prot_res_pos.numel() > 0:
            dvec = (lig_atom_pos_t[pair_lig] - prot_res_pos[pair_res]).to(dtype)
        else:
            dvec = pair_lig_h.new_zeros((pair_lig_h.shape[0], 3))
        dnorm = dvec.norm(dim=-1, keepdim=True)
        rbf = _rbf_encode(dnorm, n_rbf=8, dmax=8.0).to(dtype)
        pair_force_u = pair_force_vec / pair_force_vec.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        dvec_u = dvec / dnorm.clamp_min(1e-6)
        force_align = (pair_force_u * dvec_u).sum(dim=-1, keepdim=True)
        pair_feat = torch.cat([pair_lig_h, pair_res_h, pair_res_prot, pair_res_chi, pair_res_phys, dvec, dnorm, rbf, force_align], dim=-1)
        pair_h = self.pair_mlp(pair_feat)
        return pair_h, dnorm.squeeze(-1)

    def forward(
        self,
        *,
        lig_atom_pos_t: torch.Tensor,
        lig_atom_hidden: torch.Tensor,
        atom_batch: torch.Tensor,
        prot_atom_pos: Optional[torch.Tensor],
        prot_atom_feat: Optional[torch.Tensor],
        prot_atom_res_index: Optional[torch.Tensor],
        prot_atom_batch: Optional[torch.Tensor],
        flex_atom_pos_t: Optional[torch.Tensor],
        flex_atom_batch: Optional[torch.Tensor],
        chi_res_index: Optional[torch.Tensor],
        chi_axis_bond_index: Optional[torch.Tensor],
        chi_atom_index: Optional[torch.Tensor],
        chi_atom_ptr: Optional[torch.Tensor],
        chi_t: Optional[torch.Tensor],
        chi_batch: Optional[torch.Tensor],
        res_hidden: Optional[torch.Tensor],
        res_batch: Optional[torch.Tensor],
        flex_atom_parent_res_index: Optional[torch.Tensor],
        inter_pair_lig_atom_index: Optional[torch.Tensor],
        inter_pair_res_index: Optional[torch.Tensor],
        inter_pair_type_bits: Optional[torch.Tensor],
        inter_pair_type_mask: Optional[torch.Tensor] = None,
        inter_pair_batch: Optional[torch.Tensor] = None,
        inter_inst_type_id: Optional[torch.Tensor] = None,
        inter_inst_pair_index_flat: Optional[torch.Tensor] = None,
        inter_inst_pair_ptr: Optional[torch.Tensor] = None,
        local_lig_atom_index: torch.Tensor = None,
        local_prot_atom_index: torch.Tensor = None,
        local_flex_atom_index: torch.Tensor = None,
        local_chi_index: torch.Tensor = None,
        local_inter_pair_index: torch.Tensor = None,
        local_inter_inst_index: torch.Tensor = None,
        local_candidate_pair_lig_index: torch.Tensor = None,
        local_candidate_pair_res_index: torch.Tensor = None,
        local_res_index: Optional[torch.Tensor] = None,
        prot_res_pos: Optional[torch.Tensor] = None,
        local_res_pocket_score: Optional[torch.Tensor] = None,
        local_res_min_dist: Optional[torch.Tensor] = None,
        local_res_contact_score: Optional[torch.Tensor] = None,
        local_res_interaction_score: Optional[torch.Tensor] = None,
        local_res_chi_count: Optional[torch.Tensor] = None,
        local_res_core_flag: Optional[torch.Tensor] = None,
        local_res_outer_flag: Optional[torch.Tensor] = None,
        local_res_physchem_feat: Optional[torch.Tensor] = None,
        local_res_force_vec: Optional[torch.Tensor] = None,
        local_refine_gate: Optional[torch.Tensor] = None,
        coflow_chi_residual_mix: float = 0.0,
        coflow_chi_residual_max_step_rad: float = math.pi,
    ) -> LocalFlexBranchOutput:
        device = lig_atom_pos_t.device
        dtype = lig_atom_pos_t.dtype
        H = self.hidden
        B = int(atom_batch.max().item()) + 1 if atom_batch.numel() > 0 else 0

        local_lig_atom_index = local_lig_atom_index if local_lig_atom_index is not None else atom_batch.new_zeros((0,), dtype=torch.long)
        local_prot_atom_index = local_prot_atom_index if local_prot_atom_index is not None else atom_batch.new_zeros((0,), dtype=torch.long)
        local_flex_atom_index = local_flex_atom_index if local_flex_atom_index is not None else atom_batch.new_zeros((0,), dtype=torch.long)
        local_chi_index = local_chi_index if local_chi_index is not None else atom_batch.new_zeros((0,), dtype=torch.long)
        local_inter_pair_index = local_inter_pair_index if local_inter_pair_index is not None else atom_batch.new_zeros((0,), dtype=torch.long)
        local_inter_inst_index = local_inter_inst_index if local_inter_inst_index is not None else atom_batch.new_zeros((0,), dtype=torch.long)
        local_candidate_pair_lig_index = local_candidate_pair_lig_index if local_candidate_pair_lig_index is not None else atom_batch.new_zeros((0,), dtype=torch.long)
        local_candidate_pair_res_index = local_candidate_pair_res_index if local_candidate_pair_res_index is not None else atom_batch.new_zeros((0,), dtype=torch.long)

        z_pose = lig_atom_hidden.new_zeros((B, H))
        if local_chi_index.numel() == 0 and local_candidate_pair_lig_index.numel() == 0:
            zf = lig_atom_hidden.new_zeros((0, H))
            return LocalFlexBranchOutput(
                chi_hidden=zf,
                chi_dot=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                chi_dot_raw=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                chi_dot_direct=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                chi_dot_residual=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                inter_pair_logits=lig_atom_hidden.new_zeros((0, self.max_interaction_types), dtype=dtype),
                inter_pair_dist_pred=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                inter_pair_lig_index=lig_atom_hidden.new_zeros((0,), dtype=torch.long),
                inter_pair_res_index=lig_atom_hidden.new_zeros((0,), dtype=torch.long),
                inter_pair_geom_dist_pred=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                inter_pair_geom_angle_pred=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                inter_pair_geom_angle2_pred=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                inter_pair_geom_offset_pred=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                inter_inst_index=lig_atom_hidden.new_zeros((0,), dtype=torch.long),
                inter_inst_dist_pred=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                inter_inst_angle_pred=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                inter_inst_angle2_pred=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                inter_inst_offset_pred=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                local_pose_ctx=z_pose,
                local_physchem_ctx=z_pose,
                local_force_vec=lig_atom_hidden.new_zeros((B, 3), dtype=dtype),
                chi_step_dots=tuple(),
                chi_step_dots_raw=tuple(),
                n_local_res=0,
                n_local_atoms=int(local_prot_atom_index.numel() + local_flex_atom_index.numel()),
                n_active_chi=0,
                n_inter_pairs=0,
                n_inter_instances=0,
                chi_response_gate=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                res_response_gate=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                res_activation_gate=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                res_responsibility=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                pair_response_gate=lig_atom_hidden.new_zeros((0,), dtype=dtype),
                flex_atom_response_gate=lig_atom_hidden.new_zeros((0,), dtype=dtype),
            )

        lig_idx = local_lig_atom_index.long()
        lig_h = lig_atom_hidden[lig_idx] if lig_idx.numel() > 0 else lig_atom_hidden.new_zeros((0, H))
        lig_pos = lig_atom_pos_t[lig_idx] if lig_idx.numel() > 0 else lig_atom_pos_t.new_zeros((0, 3))
        lig_b = atom_batch[lig_idx].long() if lig_idx.numel() > 0 else atom_batch.new_zeros((0,), dtype=torch.long)

        if prot_atom_pos is None or prot_atom_feat is None or prot_atom_res_index is None or prot_atom_batch is None:
            prot_idx = lig_idx.new_zeros((0,), dtype=torch.long)
            prot_h = lig_h.new_zeros((0, H))
            prot_pos_local = lig_pos.new_zeros((0, 3))
            prot_b = lig_b.new_zeros((0,), dtype=torch.long)
            prot_res_local = lig_b.new_zeros((0,), dtype=torch.long)
        else:
            prot_idx = local_prot_atom_index.long()
            prot_feat_local = prot_atom_feat[prot_idx] if prot_idx.numel() > 0 else prot_atom_feat.new_zeros((0, max(int(prot_atom_feat.shape[-1]), 1)))
            prot_h = self._project_prot_feat(prot_feat_local).to(dtype)
            prot_pos_local = prot_atom_pos[prot_idx] if prot_idx.numel() > 0 else lig_pos.new_zeros((0, 3))
            prot_b = prot_atom_batch[prot_idx].long() if prot_idx.numel() > 0 else lig_b.new_zeros((0,), dtype=torch.long)
            prot_res_local = prot_atom_res_index[prot_idx].long() if prot_idx.numel() > 0 else lig_b.new_zeros((0,), dtype=torch.long)

        lig_ctx = self.lig_ctx_proj(_batch_soft_context(prot_h, prot_pos_local, prot_b, lig_pos, lig_b, H)) if lig_h.numel() > 0 else lig_h
        prot_ctx = self.prot_ctx_proj(_batch_soft_context(lig_h, lig_pos, lig_b, prot_pos_local, prot_b, H)) if prot_h.numel() > 0 else prot_h
        lig_h = lig_h + lig_ctx
        prot_h = prot_h + prot_ctx

        local_res_index = local_res_index if local_res_index is not None else atom_batch.new_zeros((0,), dtype=torch.long)
        local_res_score = local_res_pocket_score if local_res_pocket_score is not None else lig_atom_hidden.new_zeros((int(local_res_index.numel()),), dtype=dtype)
        local_res_dmin = local_res_min_dist if local_res_min_dist is not None else lig_atom_hidden.new_full((int(local_res_index.numel()),), 8.0, dtype=dtype)
        local_res_contact = local_res_contact_score if local_res_contact_score is not None else lig_atom_hidden.new_zeros((int(local_res_index.numel()),), dtype=dtype)
        local_res_inter = local_res_interaction_score if local_res_interaction_score is not None else lig_atom_hidden.new_zeros((int(local_res_index.numel()),), dtype=dtype)
        local_res_chi = local_res_chi_count if local_res_chi_count is not None else lig_atom_hidden.new_zeros((int(local_res_index.numel()),), dtype=dtype)
        local_res_core = local_res_core_flag if local_res_core_flag is not None else lig_atom_hidden.new_zeros((int(local_res_index.numel()),), dtype=dtype)
        local_res_outer = local_res_outer_flag if local_res_outer_flag is not None else lig_atom_hidden.new_zeros((int(local_res_index.numel()),), dtype=dtype)
        local_res_phys = local_res_physchem_feat if local_res_physchem_feat is not None else lig_atom_hidden.new_zeros((int(local_res_index.numel()), 8), dtype=dtype)
        local_res_force = local_res_force_vec if local_res_force_vec is not None else lig_atom_hidden.new_zeros((int(local_res_index.numel()), 3), dtype=dtype)
        local_res_phys_h = self.res_physchem_proj(torch.cat([local_res_phys.to(dtype), local_res_force.to(dtype)], dim=-1)) if local_res_index.numel() > 0 else lig_atom_hidden.new_zeros((0, H), dtype=dtype)
        local_res_pos = prot_res_pos[local_res_index].to(dtype) if (prot_res_pos is not None and local_res_index.numel() > 0) else lig_atom_pos_t.new_zeros((int(local_res_index.numel()), 3), dtype=dtype)
        if res_batch is not None and local_res_index.numel() > 0:
            local_res_batch = res_batch[local_res_index].long()
        else:
            local_res_batch = atom_batch.new_zeros((int(local_res_index.numel()),), dtype=torch.long)
        local_res_h0 = res_hidden[local_res_index].to(dtype) if (res_hidden is not None and local_res_index.numel() > 0) else lig_atom_hidden.new_zeros((int(local_res_index.numel()), H), dtype=dtype)
        if local_res_phys_h.numel() > 0 and lig_h.numel() > 0:
            lig_h = lig_h + 0.25 * _batch_soft_context(local_res_phys_h, local_res_pos, local_res_batch, lig_pos, lig_b, H)
        if local_res_phys_h.numel() > 0 and prot_h.numel() > 0:
            prot_h = prot_h + 0.25 * _batch_soft_context(local_res_phys_h, local_res_pos, local_res_batch, prot_pos_local, prot_b, H)
        local_res_lig_ctx = _batch_soft_context(lig_h, lig_pos, lig_b, local_res_pos, local_res_batch, H)
        local_res_prot_ctx = _batch_soft_context(prot_h, prot_pos_local, prot_b, local_res_pos, local_res_batch, H)
        d_feat = torch.exp(-local_res_dmin.to(dtype).clamp_min(0.0).unsqueeze(-1) / 8.0)
        cond_vec = torch.cat([
            local_res_score.to(dtype).unsqueeze(-1),
            d_feat,
            local_res_contact.to(dtype).clamp(0.0, 1.5).unsqueeze(-1),
            local_res_inter.to(dtype).clamp(0.0, 1.5).unsqueeze(-1),
            local_res_chi.to(dtype).clamp(0.0, 1.0).unsqueeze(-1),
            local_res_core.to(dtype).clamp(0.0, 1.0).unsqueeze(-1),
            local_res_outer.to(dtype).clamp(0.0, 1.0).unsqueeze(-1),
        ], dim=-1) if local_res_index.numel() > 0 else lig_atom_hidden.new_zeros((0, 7), dtype=dtype)
        local_res_cond = self.res_cond_proj(cond_vec) if cond_vec.numel() > 0 else lig_atom_hidden.new_zeros((0, H), dtype=dtype)
        if local_res_index.numel() > 0:
            res_gate_in = torch.cat([local_res_h0, local_res_lig_ctx, local_res_prot_ctx, local_res_cond, local_res_phys_h], dim=-1)
            act_logits = self.res_activation_gate(res_gate_in).squeeze(-1)
            res_activation = torch.sigmoid(act_logits)
            resp_logits = self.res_responsibility_head(res_gate_in).squeeze(-1)
            beta_group = local_refine_gate.to(dtype=torch.float32) if torch.is_tensor(local_refine_gate) and local_refine_gate.numel() == B else None
            res_responsibility = _group_softmax_temperature(
                resp_logits.to(torch.float32),
                local_res_batch,
                B,
                tau_hi=self.res_resp_tau_hi,
                tau_lo=self.res_resp_tau_lo,
                beta_group=beta_group,
            ).to(dtype)
            uniform_resp = _group_uniform(local_res_batch, B, dtype=torch.float32).to(dtype)
            log_ratio = (res_responsibility.clamp_min(1e-8).log() - uniform_resp.clamp_min(1e-8).log())
            resp_focus = torch.sigmoid(log_ratio / max(float(self.res_focus_logratio_tau), 1e-3))
            if beta_group is not None and local_res_batch.numel() == res_activation.numel():
                beta_local = beta_group[local_res_batch].to(dtype)
            else:
                beta_local = res_activation.new_zeros((int(res_activation.numel()),), dtype=dtype)
            leadership = (1.0 - 0.5 * beta_local) + beta_local * resp_focus
            res_gate = self.res_gate_floor + (1.0 - self.res_gate_floor) * (res_activation * leadership).clamp(0.0, 1.0)
        else:
            res_activation = lig_atom_hidden.new_zeros((0,), dtype=dtype)
            res_responsibility = lig_atom_hidden.new_zeros((0,), dtype=dtype)
            res_gate = lig_atom_hidden.new_zeros((0,), dtype=dtype)

        def _lookup_res_gate(query_res: torch.Tensor, default: float = 0.0) -> torch.Tensor:
            if query_res is None:
                return lig_atom_hidden.new_zeros((0,), dtype=dtype)
            q = query_res.long().view(-1)
            if q.numel() == 0:
                return lig_atom_hidden.new_zeros((0,), dtype=dtype)
            if local_res_index.numel() == 0 or res_gate.numel() == 0:
                return lig_atom_hidden.new_full((int(q.numel()),), float(default), dtype=dtype)
            src = local_res_index.long()
            order = torch.argsort(src)
            src_s = src[order]
            gate_s = res_gate[order]
            pos = torch.searchsorted(src_s, q)
            out = lig_atom_hidden.new_full((int(q.numel()),), float(default), dtype=dtype)
            valid = (pos >= 0) & (pos < int(src_s.numel()))
            if bool(valid.any()):
                pos_valid = pos[valid]
                match = src_s[pos_valid] == q[valid]
                if bool(match.any()):
                    out_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)[match]
                    out[out_idx] = gate_s[pos_valid[match]].to(out.dtype)
            return out

        def _lookup_res_tensor(query_res: torch.Tensor, src_tensor: torch.Tensor, default_zero: float = 0.0) -> torch.Tensor:
            q = query_res.long().view(-1)
            if q.numel() == 0:
                shape = (0,) + tuple(src_tensor.shape[1:])
                return src_tensor.new_zeros(shape)
            if local_res_index.numel() == 0 or src_tensor.numel() == 0:
                if src_tensor.dim() == 1:
                    return src_tensor.new_full((int(q.numel()),), float(default_zero))
                return src_tensor.new_zeros((int(q.numel()),) + tuple(src_tensor.shape[1:]))
            src = local_res_index.long()
            order = torch.argsort(src)
            src_s = src[order]
            ten_s = src_tensor[order]
            pos = torch.searchsorted(src_s, q)
            if src_tensor.dim() == 1:
                out = src_tensor.new_full((int(q.numel()),), float(default_zero))
            else:
                out = src_tensor.new_zeros((int(q.numel()),) + tuple(src_tensor.shape[1:]))
            valid = (pos >= 0) & (pos < int(src_s.numel()))
            if bool(valid.any()):
                pos_valid = pos[valid]
                match = src_s[pos_valid] == q[valid]
                if bool(match.any()):
                    out_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)[match]
                    out[out_idx] = ten_s[pos_valid[match]].to(out.dtype)
            return out

        chi_idx = local_chi_index.long()
        if chi_idx.numel() == 0 or chi_res_index is None or chi_t is None or chi_axis_bond_index is None or chi_atom_index is None or chi_atom_ptr is None or flex_atom_pos_t is None:
            chi_h = lig_h.new_zeros((0, H))
            chi_dot = lig_h.new_zeros((0,), dtype=dtype)
            chi_dot_raw = lig_h.new_zeros((0,), dtype=dtype)
            chi_dot_direct = lig_h.new_zeros((0,), dtype=dtype)
            chi_dot_residual = lig_h.new_zeros((0,), dtype=dtype)
            step_dots = []
            step_dots_raw = []
            chi_b = lig_b.new_zeros((0,), dtype=torch.long)
            chi_pos = lig_pos.new_zeros((0, 3))
            chi_res_local = lig_b.new_zeros((0,), dtype=torch.long)
        else:
            chi_res_local = chi_res_index[chi_idx].long()
            chi_b = chi_batch[chi_idx].long() if chi_batch is not None and chi_batch.numel() == chi_res_index.numel() else atom_batch.new_zeros((chi_idx.shape[0],), dtype=torch.long)
            chi_angle = chi_t[chi_idx].to(dtype)
            chi_pos, chi_axis = self._gather_chi_pos(chi_idx, chi_axis_bond_index, flex_atom_pos_t, chi_atom_index, chi_atom_ptr)
            chi_axis_norm = chi_axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            chi_axis_u = chi_axis / chi_axis_norm
            chi_lig_ctx = _batch_soft_context(lig_h, lig_pos, lig_b, chi_pos, chi_b, H)
            chi_prot_ctx = _batch_soft_context(prot_h, prot_pos_local, prot_b, chi_pos, chi_b, H)
            if res_hidden is not None and res_hidden.numel() > 0:
                chi_res_h = self.res_ctx_proj(res_hidden[chi_res_local].to(dtype))
            else:
                chi_res_h = chi_lig_ctx.new_zeros((chi_idx.shape[0], H))
            chi_res_gate = _lookup_res_gate(chi_res_local, default=1.0) if chi_res_local.numel() > 0 else chi_lig_ctx.new_zeros((0,), dtype=dtype)
            chi_res_cond = _lookup_res_tensor(chi_res_local, local_res_cond)
            chi_res_phys = _lookup_res_tensor(chi_res_local, local_res_phys_h)
            chi_res_force = _lookup_res_tensor(chi_res_local, local_res_force.to(dtype), default_zero=0.0)
            chi_res_h = (chi_res_h + chi_res_cond + chi_res_phys) * chi_res_gate.unsqueeze(-1)
            if prot_res_pos is not None and prot_res_pos.numel() > 0:
                res_pos = prot_res_pos[chi_res_local].to(dtype)
            else:
                res_pos = chi_pos.new_zeros(chi_pos.shape)
            res_to_chi = (chi_pos - res_pos).to(dtype)
            geom = torch.cat([
                torch.sin(chi_angle).unsqueeze(-1),
                torch.cos(chi_angle).unsqueeze(-1),
                chi_axis_norm.to(dtype),
                chi_axis_u.to(dtype),
                res_to_chi.norm(dim=-1, keepdim=True).to(dtype),
                res_to_chi.sum(dim=-1, keepdim=True).to(dtype),
            ], dim=-1)
            chi_geom = self.flex_geom_proj(geom)
            force_align = (chi_axis_u.to(dtype) * chi_res_force).sum(dim=-1, keepdim=True)
            force_perp = chi_res_force - force_align * chi_axis_u.to(dtype)
            force_perp_norm = force_perp.norm(dim=-1, keepdim=True)
            cross_axis_force = torch.cross(chi_axis_u.to(dtype), chi_res_force, dim=-1)
            torque_axis = (torch.cross(res_to_chi, chi_res_force, dim=-1) * chi_axis_u.to(dtype)).sum(dim=-1, keepdim=True)
            chi_torque_feat = torch.cat([
                chi_res_force,
                cross_axis_force,
                torque_axis,
                force_align,
                res_to_chi.norm(dim=-1, keepdim=True),
                force_perp_norm,
            ], dim=-1)
            chi_torque_h = self.chi_torque_proj(chi_torque_feat) * chi_res_gate.unsqueeze(-1)
            inter_bias = self._residue_interaction_bias(
                chi_res_local=chi_res_local,
                inter_pair_lig_atom_index=inter_pair_lig_atom_index,
                inter_pair_res_index=inter_pair_res_index,
                inter_pair_type_mask=inter_pair_type_mask,
                local_inter_pair_index=local_inter_pair_index,
                lig_atom_hidden=lig_atom_hidden.to(dtype),
                lig_atom_pos_t=lig_atom_pos_t,
                prot_res_pos=(prot_res_pos if prot_res_pos is not None else lig_atom_pos_t.new_zeros((max(int(chi_res_local.max().item()) + 1, 1), 3))).to(dtype),
            )
            chi_h = self.chi_init(torch.cat([chi_res_h, chi_lig_ctx, chi_prot_ctx, chi_geom + inter_bias, chi_res_phys, chi_torque_h], dim=-1))
            for blk in self.refine_blocks_mod:
                lig_h, prot_h, chi_h = blk(lig_h, lig_pos, lig_b, prot_h, prot_pos_local, prot_b, chi_h, chi_pos, chi_b)
            chi_dot_raw, step_dots_raw, chi_dot_direct = self.chi_decoder(
                chi_h,
                chi_res_h + chi_geom + inter_bias + chi_torque_h,
                chi_b,
                chi_res_local,
                chi_angle,
            )
            chi_dot = chi_dot_raw * chi_res_gate.to(chi_dot_raw.dtype)
            chi_dot_residual = chi_dot_raw.new_zeros(chi_dot_raw.shape)
            residual_mix = float(max(0.0, coflow_chi_residual_mix))
            if residual_mix > 0.0:
                residual_ctx = torch.cat([
                    chi_h,
                    chi_res_h + chi_geom + inter_bias + chi_torque_h,
                    torch.sin(chi_angle).unsqueeze(-1),
                    torch.cos(chi_angle).unsqueeze(-1),
                    chi_angle.unsqueeze(-1),
                    chi_res_gate.to(dtype).unsqueeze(-1),
                ], dim=-1)
                residual_raw = self.coflow_chi_residual(residual_ctx).squeeze(-1).to(chi_dot_raw.dtype)
                max_step = float(max(1e-6, coflow_chi_residual_max_step_rad))
                chi_dot_residual = torch.tanh(residual_raw) * max_step
                chi_dot = chi_dot + residual_mix * chi_dot_residual
            step_dots = tuple(sd * chi_res_gate.to(sd.dtype) for sd in step_dots_raw)

        local_pose_ctx = z_pose.clone()
        local_physchem_ctx = z_pose.clone()
        local_force_vec = lig_atom_hidden.new_zeros((B, 3), dtype=dtype)
        if B > 0:
            lig_pool = _scatter_mean(lig_h, lig_b, B) if lig_h.numel() > 0 else z_pose
            prot_pool = _scatter_mean(prot_h, prot_b, B) if prot_h.numel() > 0 else z_pose
            chi_pool = _scatter_mean(chi_h, chi_b, B) if chi_h.numel() > 0 else z_pose
            if chi_h.numel() > 0 and 'chi_res_gate' in locals() and chi_res_gate.numel() == chi_h.shape[0]:
                chi_pool = _scatter_mean(chi_h * chi_res_gate.unsqueeze(-1), chi_b, B)
            if local_res_phys_h.numel() > 0 and local_res_batch.numel() == local_res_phys_h.shape[0]:
                local_physchem_ctx = _scatter_mean(local_res_phys_h * res_gate.unsqueeze(-1), local_res_batch, B)
            if local_res_force.numel() > 0 and local_res_batch.numel() == local_res_force.shape[0]:
                local_force_vec = _scatter_mean(local_res_force.to(dtype) * res_gate.unsqueeze(-1), local_res_batch, B)
            local_pose_ctx = self.local_pose_proj(torch.cat([lig_pool, prot_pool, chi_pool, local_physchem_ctx], dim=-1))

        # candidate pair heads (positives + online negatives)
        pair_lig, pair_res = _sanitize_candidate_pairs(
            local_candidate_pair_lig_index.long(),
            local_candidate_pair_res_index.long(),
            lig_hidden_n=int(lig_atom_hidden.shape[0]),
            lig_pos_n=int(lig_atom_pos_t.shape[0]),
            res_hidden_n=(int(res_hidden.shape[0]) if res_hidden is not None and res_hidden.numel() > 0 else None),
            res_pos_n=(int(prot_res_pos.shape[0]) if prot_res_pos is not None and prot_res_pos.numel() > 0 else None),
            debug_tag="candidate_pair_head",
        )
        if pair_lig.numel() == 0:
            pair_logits = lig_atom_hidden.new_zeros((0, self.max_interaction_types), dtype=dtype)
            pair_dist = lig_atom_hidden.new_zeros((0,), dtype=dtype)
            pair_geom_dist = lig_atom_hidden.new_zeros((0,), dtype=dtype)
            pair_geom_angle = lig_atom_hidden.new_zeros((0,), dtype=dtype)
            pair_geom_angle2 = lig_atom_hidden.new_zeros((0,), dtype=dtype)
            pair_geom_offset = lig_atom_hidden.new_zeros((0,), dtype=dtype)
            pair_h_candidate = lig_atom_hidden.new_zeros((0, H), dtype=dtype)
            pair_gate = lig_atom_hidden.new_zeros((0,), dtype=dtype)
        else:
            pair_h_candidate, pair_dist_geom = self._build_pair_embeddings(
                pair_lig=pair_lig,
                pair_res=pair_res,
                lig_atom_hidden=lig_atom_hidden,
                lig_atom_pos_t=lig_atom_pos_t,
                res_hidden=res_hidden,
                prot_res_pos=prot_res_pos,
                prot_res_local=prot_res_local,
                prot_h=prot_h,
                chi_res_local=chi_res_local,
                chi_h=chi_h,
                pair_res_phys=_lookup_res_tensor(pair_res, local_res_phys_h),
                pair_force_vec=_lookup_res_tensor(pair_res, local_res_force.to(dtype)),
                dtype=dtype,
            )
            pair_gate = _lookup_res_gate(pair_res, default=1.0) if pair_res.numel() > 0 else lig_atom_hidden.new_zeros((0,), dtype=dtype)
            pair_h_candidate = pair_h_candidate * pair_gate.unsqueeze(-1)
            pair_logits = self.pair_type_head(pair_h_candidate).to(dtype)
            pair_dist = self.pair_dist_head(pair_h_candidate).squeeze(-1).to(dtype)
            pair_geom = self.pair_geom_head(pair_h_candidate).to(dtype)
            pair_geom_dist = pair_geom[:, 0]
            pair_geom_angle = pair_geom[:, 1]
            pair_geom_angle2 = pair_geom[:, 2]
            pair_geom_offset = pair_geom[:, 3]

        # local positive-pair embeddings for instance pooling
        pos_pair_h = lig_atom_hidden.new_zeros((0, H), dtype=dtype)
        pos_pair_global, pos_res, pos_lig = _sanitize_pair_lookup_indices(
            local_inter_pair_index.long(),
            inter_pair_res_index,
            inter_pair_lig_atom_index,
            lig_hidden_n=int(lig_atom_hidden.shape[0]),
            lig_pos_n=int(lig_atom_pos_t.shape[0]),
            res_hidden_n=(int(res_hidden.shape[0]) if res_hidden is not None and res_hidden.numel() > 0 else None),
            res_pos_n=(int(prot_res_pos.shape[0]) if prot_res_pos is not None and prot_res_pos.numel() > 0 else None),
            debug_tag="positive_pair_head",
        )
        if pos_pair_global.numel() > 0:
            pos_pair_h, _ = self._build_pair_embeddings(
                pair_lig=pos_lig,
                pair_res=pos_res,
                lig_atom_hidden=lig_atom_hidden,
                lig_atom_pos_t=lig_atom_pos_t,
                res_hidden=res_hidden,
                prot_res_pos=prot_res_pos,
                prot_res_local=prot_res_local,
                prot_h=prot_h,
                chi_res_local=chi_res_local,
                chi_h=chi_h,
                pair_res_phys=_lookup_res_tensor(pos_res, local_res_phys_h),
                pair_force_vec=_lookup_res_tensor(pos_res, local_res_force.to(dtype)),
                dtype=dtype,
            )
            pos_pair_gate = _lookup_res_gate(pos_res, default=1.0) if pos_res.numel() > 0 else lig_atom_hidden.new_zeros((0,), dtype=dtype)
            pos_pair_h = pos_pair_h * pos_pair_gate.unsqueeze(-1)

        inst_index_pred = lig_atom_hidden.new_zeros((0,), dtype=torch.long)
        inst_dist_pred = lig_atom_hidden.new_zeros((0,), dtype=dtype)
        inst_angle_pred = lig_atom_hidden.new_zeros((0,), dtype=dtype)
        inst_angle2_pred = lig_atom_hidden.new_zeros((0,), dtype=dtype)
        inst_offset_pred = lig_atom_hidden.new_zeros((0,), dtype=dtype)
        if (
            local_inter_inst_index.numel() > 0
            and inter_inst_type_id is not None and inter_inst_type_id.numel() > 0
            and inter_inst_pair_index_flat is not None and inter_inst_pair_index_flat.numel() >= 0
            and inter_inst_pair_ptr is not None and inter_inst_pair_ptr.numel() > 0
            and pos_pair_h.numel() > 0 and pos_pair_global.numel() > 0
        ):
            pid_to_slot = {int(pid.item()): i for i, pid in enumerate(pos_pair_global)}
            inst_embed = []
            inst_type = []
            inst_keep = []
            for inst_idx in local_inter_inst_index.tolist():
                inst_idx = int(inst_idx)
                if inst_idx + 1 >= int(inter_inst_pair_ptr.numel()):
                    continue
                s = int(inter_inst_pair_ptr[inst_idx].item())
                e = int(inter_inst_pair_ptr[inst_idx + 1].item())
                if e <= s:
                    continue
                pids = inter_inst_pair_index_flat[s:e].long().tolist()
                slots = [pid_to_slot[p] for p in pids if p in pid_to_slot]
                if len(slots) == 0:
                    continue
                inst_embed.append(pos_pair_h[torch.as_tensor(slots, device=pos_pair_h.device, dtype=torch.long)].mean(dim=0))
                inst_type.append(int(inter_inst_type_id[inst_idx].item()))
                inst_keep.append(inst_idx)
            if inst_embed:
                inst_index_pred = torch.as_tensor(inst_keep, device=device, dtype=torch.long)
                inst_embed_t = torch.stack(inst_embed, dim=0)
                inst_type_t = torch.as_tensor(inst_type, device=inst_embed_t.device, dtype=torch.long).clamp(0, self.max_interaction_types - 1)
                type_emb = self.inst_type_emb(inst_type_t)
                geom = self.inst_geom_head(torch.cat([inst_embed_t, type_emb], dim=-1)).to(dtype)
                inst_dist_pred = geom[:, 0]
                inst_angle_pred = geom[:, 1]
                inst_angle2_pred = geom[:, 2]
                inst_offset_pred = geom[:, 3]

        n_local_res = int(local_res_index.numel()) if local_res_index is not None else int(torch.unique(chi_res_local).numel())
        return LocalFlexBranchOutput(
            chi_hidden=chi_h,
            chi_dot=chi_dot.to(dtype),
            chi_dot_raw=chi_dot_raw.to(dtype),
            chi_dot_direct=chi_dot_direct.to(dtype),
            chi_dot_residual=chi_dot_residual.to(dtype),
            inter_pair_logits=pair_logits,
            inter_pair_dist_pred=pair_dist,
            inter_pair_lig_index=pair_lig,
            inter_pair_res_index=pair_res,
            inter_pair_geom_dist_pred=pair_geom_dist,
            inter_pair_geom_angle_pred=pair_geom_angle,
            inter_pair_geom_angle2_pred=pair_geom_angle2,
            inter_pair_geom_offset_pred=pair_geom_offset,
            inter_inst_index=inst_index_pred,
            inter_inst_dist_pred=inst_dist_pred,
            inter_inst_angle_pred=inst_angle_pred,
            inter_inst_angle2_pred=inst_angle2_pred,
            inter_inst_offset_pred=inst_offset_pred,
            local_pose_ctx=local_pose_ctx.to(dtype),
            local_physchem_ctx=local_physchem_ctx.to(dtype),
            local_force_vec=local_force_vec.to(dtype),
            chi_step_dots=tuple(sd.to(dtype) for sd in step_dots),
            chi_step_dots_raw=tuple(sd.to(dtype) for sd in step_dots_raw),
            n_local_res=n_local_res,
            n_local_atoms=int(local_prot_atom_index.numel() + local_flex_atom_index.numel()),
            n_active_chi=int(local_chi_index.numel()),
            n_inter_pairs=int(pair_lig.numel()),
            n_inter_instances=int(inst_dist_pred.numel()),
            chi_response_gate=(chi_res_gate.to(dtype) if 'chi_res_gate' in locals() else lig_atom_hidden.new_zeros((0,), dtype=dtype)),
            res_response_gate=res_gate.to(dtype),
            res_activation_gate=res_activation.to(dtype),
            res_responsibility=res_responsibility.to(dtype),
            pair_response_gate=pair_gate.to(dtype) if 'pair_gate' in locals() else lig_atom_hidden.new_zeros((0,), dtype=dtype),
            flex_atom_response_gate=(_lookup_res_gate(flex_atom_parent_res_index[local_flex_atom_index].long(), default=1.0).to(dtype) if (flex_atom_parent_res_index is not None and local_flex_atom_index.numel() > 0) else lig_atom_hidden.new_zeros((0,), dtype=dtype)),
        )
