#!/usr/bin/env python3
from __future__ import annotations

"""Executable contracts for final-capacity Static Trunk V5.

The filename is retained as a compatibility entry point; V5 acceptance uses
``check_static_trunk_v5_contracts.py``.
"""

import argparse
from contextlib import nullcontext
import inspect
import math
from pathlib import Path
import sys

import torch
from torch.nn.parameter import UninitializedParameter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from multiflowdock.models.egnn_field import select_diverse_weighted_pairs
from multiflowdock.models.static_apo_ligand_prior_trunk import StaticApoLigandPriorTrunk
from multiflowdock.models.static_local_pairformer import ligand_seed_geometry_reliability
from multiflowdock.models.static_trunk_types import static_nci_probability


def _rotation(dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    angle = torch.tensor(0.73, dtype=dtype, device=device)
    c, s = torch.cos(angle), torch.sin(angle)
    return torch.stack(
        [
            torch.stack([c, -s, c.new_zeros(())]),
            torch.stack([s, c, c.new_zeros(())]),
            torch.stack([c.new_zeros(()), c.new_zeros(()), c.new_ones(())]),
        ]
    )


def _inputs(device: torch.device) -> dict[str, torch.Tensor]:
    torch.manual_seed(23)
    atom_n, res_n = 5, 8
    bond = torch.tensor(
        [[0, 1, 1, 2, 2, 3, 3, 4], [1, 0, 2, 1, 3, 2, 4, 3]],
        dtype=torch.long,
        device=device,
    )
    bond_attr = torch.zeros((bond.shape[1], 7), device=device)
    bond_attr[:, 0] = 1.0
    res_edge = torch.stack(
        [
            torch.arange(res_n - 1, device=device),
            torch.arange(1, res_n, device=device),
        ],
        dim=0,
    )
    res_edge = torch.cat([res_edge, res_edge.flip(0)], dim=1)
    anchor_res = torch.stack(
        [torch.arange(res_n, device=device) % 3, torch.arange(res_n, device=device)], dim=0
    )
    return {
        "lig_atom_feat": torch.randn((atom_n, 12), device=device),
        "lig_atom_pos_seed": torch.randn((atom_n, 3), device=device),
        "lig_bond_edge_index": bond,
        "lig_bond_edge_attr": bond_attr,
        "atom_batch": torch.zeros((atom_n,), dtype=torch.long, device=device),
        "n_atom": torch.tensor([atom_n], dtype=torch.long, device=device),
        "prot_res_feat": torch.randn((res_n, 20), device=device),
        "prot_res_pos": torch.randn((res_n, 3), device=device) * 4.0,
        "res_batch": torch.zeros((res_n,), dtype=torch.long, device=device),
        "prot_res_edge_index": res_edge,
        "edge_anchor_res_index": anchor_res,
        "edge_anchor_res_weight": torch.ones((res_n,), device=device),
        "anchor_batch": torch.zeros((3,), dtype=torch.long, device=device),
        "sidecar_esm_res_emb": torch.randn((res_n, 13), device=device),
        "rotatable_bonds": torch.tensor([[1, 2], [2, 3]], dtype=torch.long, device=device),
    }


def _model(device: torch.device) -> StaticApoLigandPriorTrunk:
    return StaticApoLigandPriorTrunk(
        hidden=32,
        pair_hidden=16,
        context_hidden=24,
        protein_layers=1,
        ligand_layers=1,
        cross_layers=1,
        max_refined_edges=24,
        recycle_steps=3,
        intra_recycle_steps=3,
        global_recycle_steps=3,
        sparse_recycle_steps=3,
        checkpoint_cross_blocks=False,
        global_pair_mixer_layers=2,
        global_pair_mixer_hidden=8,
        global_pair_mixer_transition_mult=2,
        global_pair_mixer_checkpointing=True,
        global_pair_mixer_token_chunk_size=2,
        global_pair_mixer_edge_chunk_size=8,
        pairformer_layers=6,
        pairformer_heads=4,
        pairformer_triangle_hidden=8,
        pairformer_attention_chunk_size=2,
        pairformer_broad_min_res=3,
        pairformer_broad_max_res=4,
        pairformer_broad_res_fraction=0.50,
        ligand_geometry_dropout=0.0,
        ligand_torsion_path_decay=0.70,
        pairformer_activation_checkpointing=True,
    ).to(device)


def _assert_nonzero_finite_grad(
    model: StaticApoLigandPriorTrunk, prefixes: tuple[str, ...], label: str
) -> float:
    matches = [(name, parameter) for name, parameter in model.named_parameters() if name.startswith(prefixes)]
    assert matches, f"missing gradient contract module: {label} prefixes={prefixes}"
    total = 0.0
    for name, parameter in matches:
        assert parameter.grad is not None, f"missing gradient: {label}:{name}"
        assert bool(torch.isfinite(parameter.grad).all()), f"nonfinite gradient: {label}:{name}"
        total += float(parameter.grad.detach().abs().sum().item())
    assert total > 0.0, f"zero gradient group: {label}"
    return total


def check_forward_contract(device: torch.device) -> tuple[int, int, dict[str, float]]:
    allowed = {
        "self",
        "lig_atom_feat",
        "lig_atom_pos_seed",
        "lig_bond_edge_index",
        "lig_bond_edge_attr",
        "atom_batch",
        "n_atom",
        "prot_res_feat",
        "prot_res_pos",
        "res_batch",
        "prot_res_edge_index",
        "edge_anchor_res_index",
        "edge_anchor_res_weight",
        "anchor_batch",
        "sidecar_esm_res_emb",
        "rotatable_bonds",
        "torsion_group_tid",
        "torsion_group_index",
        "sidecar_lig_partial_charge",
        "sidecar_lig_is_hbond_donor",
        "sidecar_lig_is_hbond_acceptor",
        "sidecar_lig_is_aromatic",
        "sidecar_lig_is_hydrophobe",
        "return_recycle_diagnostics",
    }
    parameters = set(inspect.signature(StaticApoLigandPriorTrunk.forward).parameters)
    assert parameters <= allowed, parameters - allowed
    forward_source = inspect.getsource(StaticApoLigandPriorTrunk.forward)
    assert forward_source.index("self._global_distogram_block(") < forward_source.index(
        "self._select_broad_residues("
    )
    assert forward_source.index("self.global_pair_mixer(") < forward_source.index(
        "self._select_broad_residues("
    )

    model = _model(device).eval()
    inputs = _inputs(device)
    with torch.no_grad():
        out = model(**inputs, return_recycle_diagnostics=True)
        transformed = dict(inputs)
        rotation = _rotation(inputs["lig_atom_pos_seed"].dtype, device)
        transformed["lig_atom_pos_seed"] = inputs["lig_atom_pos_seed"] @ rotation.T + 17.0
        out_transformed = model(**transformed)
        protein_transformed = dict(inputs)
        protein_transformed["prot_res_pos"] = inputs["prot_res_pos"] @ rotation.T - 11.0
        out_protein_transformed = model(**protein_transformed)

    atom_n = int(inputs["lig_atom_feat"].shape[0])
    res_n = int(inputs["prot_res_feat"].shape[0])
    assert int(out.global_distance_logits.shape[0]) == atom_n * res_n
    assert int(out.global_base_distance_logits.shape[0]) == atom_n * res_n
    assert bool(out.global_distogram_stats["global_supervision_pre_route"])
    assert bool(out.global_distogram_stats["global_pair_mixer_pre_route"])
    assert not torch.equal(out.global_distance_logits, out.global_base_distance_logits)
    assert int(out.pairformer_distance_logits.shape[0]) == atom_n * 4
    assert int(out.pairformer_stats["broad_res_max"]) <= 4
    assert torch.equal(out.pairformer_edge_lig_index, out_transformed.pairformer_edge_lig_index)
    assert torch.equal(out.pairformer_edge_res_index, out_transformed.pairformer_edge_res_index)
    torch.testing.assert_close(out.global_distance_logits, out_transformed.global_distance_logits)
    torch.testing.assert_close(out.pairformer_distance_logits, out_transformed.pairformer_distance_logits)
    torch.testing.assert_close(out.route_logits_res, out_transformed.route_logits_res)
    torch.testing.assert_close(out.global_distance_logits, out_protein_transformed.global_distance_logits)
    torch.testing.assert_close(out.pairformer_distance_logits, out_protein_transformed.pairformer_distance_logits)
    torch.testing.assert_close(out.route_logits_res, out_protein_transformed.route_logits_res)
    assert out.nci_available is False
    assert float(static_nci_probability(out.nci_logits, available=out.nci_available).abs().sum()) == 0.0
    assert not isinstance(
        model.esm_input[0].weight,
        UninitializedParameter,
    ), "esm_input LazyLinear was not materialized"

    reliability = ligand_seed_geometry_reliability(
        atom_n,
        inputs["lig_bond_edge_index"],
        inputs["rotatable_bonds"],
        device=device,
        torsion_path_decay=0.70,
    )
    assert float(reliability[0, 4]) < float(reliability[0, 1])
    assert int(out.recycle_stats["intra_recycle_steps"]) == 3
    assert int(out.recycle_stats["global_recycle_steps"]) == 3
    assert int(out.recycle_stats["sparse_recycle_steps"]) == 3
    assert len(out.recycle_stats["debug_global_distance_logits_by_pass"]) == 3
    assert len(out.recycle_stats["debug_route_logits_res_by_pass"]) == 3
    assert all(
        tensor.dtype == torch.bfloat16
        for tensor in out.recycle_stats["debug_global_distance_logits_by_pass"]
    )

    # Zero feedback must recover the V4 canonical computation even when the
    # V5 loop still executes three passes.
    with torch.no_grad():
        saved_scales = (
            model.global_recycle_pair_scale.detach().clone(),
            model.global_recycle_distance_scale.detach().clone(),
            model.global_recycle_route_scale.detach().clone(),
        )
        model.global_recycle_pair_scale.zero_()
        model.global_recycle_distance_scale.zero_()
        model.global_recycle_route_scale.zero_()
        model.global_recycle_steps = 3
        zero_feedback = model(**inputs)
        model.global_recycle_steps = 1
        one_pass = model(**inputs)
        torch.testing.assert_close(zero_feedback.global_distance_logits, one_pass.global_distance_logits)
        torch.testing.assert_close(zero_feedback.route_logits_res, one_pass.route_logits_res)
        assert torch.equal(zero_feedback.edge_lig_index, one_pass.edge_lig_index)
        assert torch.equal(zero_feedback.edge_res_index, one_pass.edge_res_index)
        model.global_recycle_steps = 3
        model.global_recycle_pair_scale.copy_(saved_scales[0])
        model.global_recycle_distance_scale.copy_(saved_scales[1])
        model.global_recycle_route_scale.copy_(saved_scales[2])

    try:
        StaticApoLigandPriorTrunk(
            hidden=16,
            pair_hidden=8,
            context_hidden=12,
            protein_layers=1,
            ligand_layers=1,
            cross_layers=1,
            global_recycle_full_grad=False,
            global_recycle_detach=False,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("full_grad=0 and detach=0 must fail fast")

    model.train()
    model.zero_grad(set_to_none=True)
    autocast_context = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else nullcontext()
    )
    with autocast_context:
        train_out = model(**inputs)
        loss = train_out.global_distance_logits.to(torch.float32).square().mean()
        loss = loss + train_out.pairformer_distance_logits.to(torch.float32).square().mean()
        loss = loss + train_out.selected_global_distance_logits.to(torch.float32).square().mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
    assert grads and all(bool(torch.isfinite(g).all()) for g in grads)
    gradient_groups = {
        "ligand_bond_geometry": _assert_nonzero_finite_grad(
            model, ("ligand_bond_attr_adapter.",), "ligand_bond_geometry"
        ),
        "ligand_spatial_geometry": _assert_nonzero_finite_grad(
            model,
            (
                "ligand_spatial_edge_init.",
                "ligand_geometry_single_update.",
                "ligand_geometry_residual_scale",
            ),
            "ligand_spatial_geometry",
        ),
        "pairformer_triangle": _assert_nonzero_finite_grad(
            model, ("local_pairformer.blocks.0.triangle_mul.",), "pairformer_triangle"
        ),
        "pairformer_attention": _assert_nonzero_finite_grad(
            model, ("local_pairformer.blocks.0.triangle_attn.",), "pairformer_attention"
        ),
        "pairformer_distance_residual": _assert_nonzero_finite_grad(
            model, ("local_pairformer.distance_residual.",), "pairformer_distance_residual"
        ),
        "sparse_distance_residual": _assert_nonzero_finite_grad(
            model, ("sparse_distance_residual.",), "sparse_distance_residual"
        ),
        "pairformer_bridge_scale": _assert_nonzero_finite_grad(
            model, ("local_pairformer_bridge_scale",), "pairformer_bridge_scale"
        ),
        "global_pair_mixer": _assert_nonzero_finite_grad(
            model, ("global_pair_mixer.",), "global_pair_mixer"
        ),
        "pairformer_tail_5": _assert_nonzero_finite_grad(
            model, ("local_pairformer.blocks.4.",), "pairformer_tail_5"
        ),
        "pairformer_tail_6": _assert_nonzero_finite_grad(
            model, ("local_pairformer.blocks.5.",), "pairformer_tail_6"
        ),
        "global_recycle_pair_adapter": _assert_nonzero_finite_grad(
            model, ("global_recycle_pair_adapter.",), "global_recycle_pair_adapter"
        ),
        "global_recycle_distance_adapter": _assert_nonzero_finite_grad(
            model, ("global_recycle_distance_adapter.",), "global_recycle_distance_adapter"
        ),
        "global_recycle_route_adapter": _assert_nonzero_finite_grad(
            model, ("global_recycle_route_adapter.",), "global_recycle_route_adapter"
        ),
        "global_recycle_scales": _assert_nonzero_finite_grad(
            model,
            (
                "global_recycle_pair_scale",
                "global_recycle_distance_scale",
                "global_recycle_route_scale",
            ),
            "global_recycle_scales",
        ),
    }
    return sum(p.numel() for p in model.parameters()), sum(
        p.numel() for name, p in model.named_parameters()
        if name.startswith((
            "local_pairformer.",
            "local_pairformer_bridge_scale",
            "ligand_bond_attr_adapter.",
            "ligand_spatial_edge_init.",
            "ligand_geometry_single_update.",
            "ligand_geometry_residual_scale",
        ))
    ), gradient_groups


def count_default_capacity_parameters() -> tuple[int, int, int, int]:
    model = StaticApoLigandPriorTrunk()
    mixer = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.startswith("global_pair_mixer.")
    )
    tail = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.startswith(("local_pairformer.blocks.4.", "local_pairformer.blocks.5."))
    )
    recycle = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name.startswith((
            "global_recycle_pair_adapter.",
            "global_recycle_distance_adapter.",
            "global_recycle_route_adapter.",
            "global_recycle_pair_scale",
            "global_recycle_distance_scale",
            "global_recycle_route_scale",
        ))
    )
    return mixer, tail, recycle, mixer + tail + recycle


def check_pair_confidence_contract() -> None:
    ligand = torch.tensor([0, 0, 1, 1, 2, 2])
    residue = torch.tensor([0, 1, 0, 2, 2, 3])
    score = torch.tensor([0.10, 0.95, 0.90, 0.20, 0.80, 0.70])
    keep = select_diverse_weighted_pairs(ligand, residue, score, quota=4)
    assert int(keep.numel()) == 4
    assert 1 in keep.tolist(), "highest-confidence edge must survive"
    assert len(torch.unique(ligand[keep])) >= 2
    assert len(torch.unique(residue[keep])) >= 2


def check_knn_message_direction_contract(device: torch.device) -> None:
    """Verify exact nearest-neighbor -> center edge semantics."""
    model = _model(device).eval()

    def edge_set(edge_index: torch.Tensor) -> set[tuple[int, int]]:
        return {
            tuple(map(int, edge))
            for edge in edge_index.t().detach().cpu().tolist()
        }

    # Use a non-complete KNN graph and nonuniform coordinates. Reversing these
    # edges changes the exact set, so this catches source/destination mistakes.
    model.global_pair_mixer_residue_k = 2
    residue_x = torch.tensor(
        [0.0, 0.7, 2.1, 4.8, 8.5, 13.7, 20.5],
        device=device,
        dtype=torch.float32,
    )
    residue_pos = torch.stack(
        [
            residue_x,
            torch.zeros_like(residue_x),
            torch.zeros_like(residue_x),
        ],
        dim=-1,
    )
    residue_edge, _ = model._global_mixer_residue_edges(residue_pos)
    residue_distance = torch.cdist(residue_pos, residue_pos)
    residue_distance.fill_diagonal_(float("inf"))
    residue_neighbor = torch.topk(
        residue_distance, k=2, dim=1, largest=False
    ).indices
    residue_center = torch.arange(
        residue_pos.shape[0], device=device
    )[:, None].expand_as(residue_neighbor)
    expected_residue_edge = torch.stack(
        [residue_neighbor.reshape(-1), residue_center.reshape(-1)], dim=0
    )
    assert edge_set(residue_edge) == edge_set(expected_residue_edge), (
        "residue KNN must be exact neighbor->center edges",
        sorted(edge_set(residue_edge)),
        sorted(edge_set(expected_residue_edge)),
    )

    # Spatial reliability is graph based. A connected covalent chain gives
    # nonzero reliability, while k=2 and covalent exclusion keep the spatial
    # graph non-complete and direction-sensitive.
    model.ligand_spatial_k = 2
    model.ligand_spatial_radius = 100.0
    ligand_x = torch.tensor(
        [0.0, 0.7, 2.1, 4.8, 8.5, 13.7],
        device=device,
        dtype=torch.float32,
    )
    ligand_pos = torch.stack(
        [
            ligand_x,
            torch.zeros_like(ligand_x),
            torch.zeros_like(ligand_x),
        ],
        dim=-1,
    )
    bond_edge = torch.tensor(
        [[0, 1, 2, 3, 4], [1, 2, 3, 4, 5]],
        device=device,
        dtype=torch.long,
    )
    ligand_edge, ligand_feature = model._global_mixer_ligand_edges(
        ligand_pos, bond_edge, None
    )
    spatial_mask = ligand_feature[:, model.rbf_n] < 0.5
    spatial_edge = ligand_edge[:, spatial_mask]

    ligand_n = int(ligand_pos.shape[0])
    ligand_distance = torch.cdist(ligand_pos, ligand_pos)
    covalent = torch.zeros(
        (ligand_n, ligand_n), device=device, dtype=torch.bool
    )
    covalent[bond_edge[0], bond_edge[1]] = True
    covalent[bond_edge[1], bond_edge[0]] = True
    candidate = (
        (~covalent)
        & (~torch.eye(ligand_n, device=device, dtype=torch.bool))
    )
    ranked = ligand_distance.masked_fill(~candidate, float("inf"))
    values, ligand_neighbor = torch.topk(
        ranked, k=2, dim=1, largest=False
    )
    valid = torch.isfinite(values)
    ligand_center = torch.arange(
        ligand_n, device=device
    )[:, None].expand_as(ligand_neighbor)
    expected_spatial_edge = torch.stack(
        [ligand_neighbor[valid], ligand_center[valid]], dim=0
    )
    assert edge_set(spatial_edge) == edge_set(expected_spatial_edge), (
        "ligand spatial KNN must be exact neighbor->center edges",
        sorted(edge_set(spatial_edge)),
        sorted(edge_set(expected_spatial_edge)),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    total, new, gradient_groups = check_forward_contract(device)
    check_pair_confidence_contract()
    check_knn_message_direction_contract(device)
    mixer_params, pairformer_tail_params, recycle_params, new_capacity_params = count_default_capacity_parameters()
    assert 2_800_000 <= mixer_params <= 3_400_000, mixer_params
    assert 2_500_000 <= pairformer_tail_params <= 3_500_000, pairformer_tail_params
    assert 120_000 <= recycle_params <= 250_000, recycle_params
    peak_mb = 0.0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_mb = float(torch.cuda.max_memory_allocated(device) / (1024.0 ** 2))
    print(
        "[PASS] static-v5 no-leak/invariance/global-belief-recycle3/internal-zero-feedback-equivalence/"
        "global-mixer-pre-route/Pairformer6/backward/"
        f"pair-confidence/KNN-direction/NCI-zero tiny_total_params={total} tiny_new_params={new} "
        f"mixer_params={mixer_params} pairformer_tail_params={pairformer_tail_params} recycle_params={recycle_params} "
        f"new_capacity_params={new_capacity_params} gradient_groups={gradient_groups} peak_alloc_mb={peak_mb:.1f}"
    )


if __name__ == "__main__":
    main()
