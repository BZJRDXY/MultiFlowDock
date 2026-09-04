from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn


def wrap_angle_rad(x: torch.Tensor) -> torch.Tensor:
    pi = torch.pi
    return torch.remainder(x + pi, 2.0 * pi) - pi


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
    temperature: float = 1.0,
) -> torch.Tensor:
    if dst_pos.numel() == 0:
        return dst_pos.new_zeros((0, hidden))
    if src_h.numel() == 0:
        return dst_pos.new_zeros((dst_pos.shape[0], hidden))
    out = src_h.new_zeros((dst_pos.shape[0], hidden))
    uniq = torch.unique(dst_batch)
    t = float(max(temperature, 1e-4))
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
        w = torch.softmax(-dist / t, dim=-1)
        out[d_idx] = (w @ src_h[s_idx].to(torch.float32)).to(out.dtype)
    return out


class ResidualMLP(nn.Module):
    def __init__(self, dim: int, expansion: int = 8, dropout: float = 0.0):
        super().__init__()
        inner = max(int(dim * expansion), dim)
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(
            nn.Linear(dim, inner),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(inner, inner),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(inner, dim),
        )
        self.gate = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.ff(self.norm(x))
        g = torch.sigmoid(self.gate(self.norm(x)))
        return x + g * y


class TriPartiteRefineBlock(nn.Module):
    def __init__(self, hidden: int, expansion: int = 8, temperature: float = 2.0):
        super().__init__()
        self.hidden = int(hidden)
        self.temperature = float(temperature)

        self.lig_msg = nn.Sequential(
            nn.LayerNorm(hidden * 3),
            nn.Linear(hidden * 3, hidden * expansion),
            nn.SiLU(),
            nn.Linear(hidden * expansion, hidden * expansion),
            nn.SiLU(),
            nn.Linear(hidden * expansion, hidden),
        )
        self.prot_msg = nn.Sequential(
            nn.LayerNorm(hidden * 3),
            nn.Linear(hidden * 3, hidden * expansion),
            nn.SiLU(),
            nn.Linear(hidden * expansion, hidden * expansion),
            nn.SiLU(),
            nn.Linear(hidden * expansion, hidden),
        )
        self.chi_msg = nn.Sequential(
            nn.LayerNorm(hidden * 4),
            nn.Linear(hidden * 4, hidden * expansion),
            nn.SiLU(),
            nn.Linear(hidden * expansion, hidden * expansion),
            nn.SiLU(),
            nn.Linear(hidden * expansion, hidden),
        )
        self.lig_post = ResidualMLP(hidden, expansion=max(2, expansion // 2))
        self.prot_post = ResidualMLP(hidden, expansion=max(2, expansion // 2))
        self.chi_post = ResidualMLP(hidden, expansion=max(2, expansion // 2))

    def forward(
        self,
        lig_h: torch.Tensor,
        lig_pos: torch.Tensor,
        lig_batch: torch.Tensor,
        prot_h: torch.Tensor,
        prot_pos: torch.Tensor,
        prot_batch: torch.Tensor,
        chi_h: torch.Tensor,
        chi_pos: torch.Tensor,
        chi_batch: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        H = self.hidden
        lig_from_prot = _batch_soft_context(prot_h, prot_pos, prot_batch, lig_pos, lig_batch, H, self.temperature)
        lig_from_chi = _batch_soft_context(chi_h, chi_pos, chi_batch, lig_pos, lig_batch, H, self.temperature)
        prot_from_lig = _batch_soft_context(lig_h, lig_pos, lig_batch, prot_pos, prot_batch, H, self.temperature)
        prot_from_chi = _batch_soft_context(chi_h, chi_pos, chi_batch, prot_pos, prot_batch, H, self.temperature)
        chi_from_lig = _batch_soft_context(lig_h, lig_pos, lig_batch, chi_pos, chi_batch, H, self.temperature)
        chi_from_prot = _batch_soft_context(prot_h, prot_pos, prot_batch, chi_pos, chi_batch, H, self.temperature)

        if lig_h.numel() > 0:
            lig_h = lig_h + self.lig_msg(torch.cat([lig_h, lig_from_prot, lig_from_chi], dim=-1))
            lig_h = self.lig_post(lig_h)
        if prot_h.numel() > 0:
            prot_h = prot_h + self.prot_msg(torch.cat([prot_h, prot_from_lig, prot_from_chi], dim=-1))
            prot_h = self.prot_post(prot_h)
        if chi_h.numel() > 0:
            chi_global = _scatter_mean(chi_h, chi_batch.long(), int(chi_batch.max().item()) + 1 if chi_batch.numel() > 0 else 0)
            chi_g = chi_global[chi_batch.long()] if chi_batch.numel() > 0 and chi_global.numel() > 0 else chi_h.new_zeros(chi_h.shape)
            chi_h = chi_h + self.chi_msg(torch.cat([chi_h, chi_from_lig, chi_from_prot, chi_g], dim=-1))
            chi_h = self.chi_post(chi_h)
        return lig_h, prot_h, chi_h


class HierarchicalChiDecoder(nn.Module):
    def __init__(
        self,
        hidden: int,
        n_steps: int = 2,
        expansion: int = 8,
        gate_floor: float = 0.20,
        direct_mix: float = 1.0,
        max_step_rad: float = math.pi,
        direct_zero_init: bool = True,
    ):
        super().__init__()
        self.hidden = int(hidden)
        self.n_steps = int(max(n_steps, 1))
        self.gate_floor = float(max(0.0, min(0.95, gate_floor)))
        self.direct_mix = float(max(0.0, direct_mix))
        self.max_step_rad = float(max(1e-6, max_step_rad))
        self.state_proj = nn.Linear(hidden + 4, hidden)
        self.direct_head = nn.Sequential(
            nn.LayerNorm(hidden * 2 + 4),
            nn.Linear(hidden * 2 + 4, hidden * expansion),
            nn.SiLU(),
            nn.Linear(hidden * expansion, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 1),
        )
        if bool(direct_zero_init):
            last = self.direct_head[-1]
            if isinstance(last, nn.Linear):
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)
        self.step_blocks = nn.ModuleList([ResidualMLP(hidden, expansion=expansion) for _ in range(self.n_steps)])
        self.step_out = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(hidden * 2 + 4),
                nn.Linear(hidden * 2 + 4, hidden * expansion),
                nn.SiLU(),
                nn.Linear(hidden * expansion, hidden),
                nn.SiLU(),
            )
            for _ in range(self.n_steps)
        ])
        self.delta_head = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(self.n_steps)])
        self.gate_head = nn.ModuleList([nn.Linear(hidden, 1) for _ in range(self.n_steps)])
        self.residue_mix = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Linear(hidden * 2, hidden * expansion),
            nn.SiLU(),
            nn.Linear(hidden * expansion, hidden),
        )

    def forward(
        self,
        chi_token: torch.Tensor,
        chi_base: torch.Tensor,
        chi_batch: torch.Tensor,
        chi_res_index: torch.Tensor,
        chi_t: torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
        if chi_token.numel() == 0:
            z = chi_t.new_zeros((0,), dtype=chi_t.dtype)
            return z, [], z
        vel = chi_t.new_zeros((chi_t.shape[0],), dtype=chi_t.dtype)
        step_vels: list[torch.Tensor] = []
        base_state = torch.cat([
            chi_base,
            torch.sin(chi_t).unsqueeze(-1),
            torch.cos(chi_t).unsqueeze(-1),
            chi_t.unsqueeze(-1),
            vel.unsqueeze(-1),
        ], dim=-1)
        token = chi_token + self.state_proj(base_state)
        direct_raw = self.direct_head(torch.cat([
            chi_token,
            chi_base,
            torch.sin(chi_t).unsqueeze(-1),
            torch.cos(chi_t).unsqueeze(-1),
            chi_t.unsqueeze(-1),
            vel.unsqueeze(-1),
        ], dim=-1)).squeeze(-1)
        direct_vel = torch.tanh(direct_raw / self.max_step_rad) * self.max_step_rad * self.direct_mix
        vel = vel + direct_vel
        if self.direct_mix > 0.0:
            step_vels.append(direct_vel)
        for k in range(self.n_steps):
            cur_angle = wrap_angle_rad(chi_t + vel)
            cur_feat = torch.cat([
                token,
                chi_base,
                torch.sin(cur_angle).unsqueeze(-1),
                torch.cos(cur_angle).unsqueeze(-1),
                cur_angle.unsqueeze(-1),
                vel.unsqueeze(-1),
            ], dim=-1)
            h = self.step_out[k](cur_feat)
            per_step_cap = self.max_step_rad / float(max(self.n_steps, 1))
            delta_raw = self.delta_head[k](h).squeeze(-1)
            delta = torch.tanh(delta_raw / max(per_step_cap, 1e-6)) * per_step_cap
            gate_prob = torch.sigmoid(self.gate_head[k](h).squeeze(-1))
            gate = self.gate_floor + (1.0 - self.gate_floor) * gate_prob
            step_vel = gate * delta
            vel = vel + step_vel
            step_vels.append(step_vel)
            token = token + h
            if chi_res_index.numel() == token.shape[0]:
                uniq_res, inv = torch.unique(chi_res_index.long(), return_inverse=True)
                res_ctx = _scatter_mean(token, inv, int(uniq_res.shape[0]))
                token = token + self.residue_mix(torch.cat([token, res_ctx[inv]], dim=-1))
            if chi_batch.numel() == token.shape[0]:
                batch_ctx = _scatter_mean(token, chi_batch.long(), int(chi_batch.max().item()) + 1)
                token = token + batch_ctx[chi_batch.long()]
            token = self.step_blocks[k](token)
        vel = torch.tanh(vel / self.max_step_rad) * self.max_step_rad
        return vel, step_vels, direct_vel


class PoseRefineContext(nn.Module):
    def __init__(self, hidden: int, expansion: int = 10, out_mult: int = 2, n_streams: int = 4):
        super().__init__()
        self.hidden = int(hidden)
        self.n_streams = int(max(n_streams, 3))
        out_dim = int(hidden * out_mult)
        # Keep pose_ctx moderately larger than the light trans/rot heads so it can
        # serve as a shared pose-level context, while still remaining smaller than
        # the dedicated torsion refiner.
        inner = max(hidden * (int(expansion) + 1), out_dim)
        in_dim = hidden * self.n_streams
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, inner),
            nn.SiLU(),
            nn.Linear(inner, inner),
            nn.SiLU(),
            nn.Linear(inner, out_dim),
            nn.SiLU(),
        )
        self.out_dim = out_dim

    def forward(
        self,
        h_pool: torch.Tensor,
        pocket_pose: torch.Tensor,
        local_pose: torch.Tensor,
        physchem_pose: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if physchem_pose is None:
            physchem_pose = torch.zeros_like(local_pose)
        return self.net(torch.cat([h_pool, pocket_pose, local_pose, physchem_pose], dim=-1))


class BasisVectorHead(nn.Module):
    def __init__(self, ctx_dim: int, n_basis: int, hidden: int, expansion: int = 8):
        super().__init__()
        inner = max(hidden * expansion, ctx_dim)
        self.n_basis = int(n_basis)
        self.weight_head = nn.Sequential(
            nn.LayerNorm(ctx_dim),
            nn.Linear(ctx_dim, inner),
            nn.SiLU(),
            nn.Linear(inner, inner),
            nn.SiLU(),
            nn.Linear(inner, self.n_basis),
        )
        self.scale = nn.Sequential(
            nn.LayerNorm(ctx_dim),
            nn.Linear(ctx_dim, inner),
            nn.SiLU(),
            nn.Linear(inner, 1),
        )

    def forward(self, ctx: torch.Tensor, bases: torch.Tensor) -> torch.Tensor:
        w = self.weight_head(ctx)
        s = self.scale(ctx)
        return s * (w.unsqueeze(-1) * bases).sum(dim=1)


class BondLocalRefiner(nn.Module):
    def __init__(self, in_dim: int, hidden: int, expansion: int = 10):
        super().__init__()
        # Give torsion the extra capacity: deeper than trans/rot, but still local.
        inner = max(hidden * (int(expansion) + 1), in_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, inner),
            nn.SiLU(),
            nn.Linear(inner, inner),
            nn.SiLU(),
            nn.Linear(inner, inner),
            nn.SiLU(),
            nn.Linear(inner, hidden),
            nn.SiLU(),
        )
        self.out = nn.Linear(hidden, 1)
        self.conf = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.net(x)
        delta = self.out(h).squeeze(-1)
        conf = torch.sigmoid(self.conf(h).squeeze(-1))
        return delta, conf, h
