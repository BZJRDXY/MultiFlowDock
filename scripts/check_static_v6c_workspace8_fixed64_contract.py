#!/usr/bin/env python3
from __future__ import annotations

"""Executable contracts for the fixed64 Workspace8 A/B diagnostic."""

import importlib.util
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch


PROJECT = Path(__file__).resolve().parents[1]
CONFIG = PROJECT / "configs/train_coflowdock_static_trunk_v6c_workspace8_fixed64_overfit.yaml"
HEAD_C_CONFIG = PROJECT / "configs/train_coflowdock_static_trunk_v6c_workspace8_fixed64_headc.yaml"
HEAD_C_PF_JOINT_CONFIG = PROJECT / "configs/train_coflowdock_static_trunk_v6c_workspace8_fixed64_headc_pf_joint.yaml"
TRAIN_ENTRY = PROJECT / "scripts/train_se3torsion_fm.py"
sys.path.insert(0, str(PROJECT))

from multiflowdock.train.static_workspace8 import (  # noqa: E402
    StaticWorkspace8Targets,
    compute_static_workspace8_loss,
)
from multiflowdock.train.static_workspace8_stage import (  # noqa: E402
    StaticWorkspace8StageState,
    configure_workspace8_optimizer_stage,
)
from multiflowdock.train.trainer_se3torsion_fm import (  # noqa: E402
    _checkpoint_cfg_payload,
    _configure_static_trunk_only_mode,
    _materialize_ddp_selection_manifest,
    _resolve_training_checkpoint_scope,
    _static_uses_global_ddp_weighting,
    _training_checkpoint_model_state,
)
from multiflowdock.models.static_apo_ligand_prior_trunk import (  # noqa: E402
    StaticApoLigandPriorTrunk,
)
from multiflowdock.models.se3torsion_field import SE3TorsionFieldConfig  # noqa: E402
from multiflowdock.train.checkpoint_components import (  # noqa: E402
    load_component_states_into_model,
)


def _load_entry():
    spec = importlib.util.spec_from_file_location("mfd_fixed64_contract_entry", TRAIN_ENTRY)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {TRAIN_ENTRY}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_overlay() -> None:
    module = _load_entry()
    mapping, warnings = module._load_config_mapping(str(CONFIG))
    assert not warnings, warnings
    expected = {
        "static_training_objective_id": "v6c_workspace8_fixed64_dropoutfree_overfit_v2_global_ddp",
        "static_workspace8_stage": "A1",
        "static_workspace8_auto_transition": 0,
        "static_ligand_geometry_dropout": 0.0,
        "static_trunk_global_recycle_feedback_dropout": 0.0,
        "static_global_pair_mixer_dropout": 0.0,
        "w_static_distance": 0.0,
        "w_static_pocket_retrieval": 0.0,
        "w_static_pf_selector_rank": 0.0,
        "w_static_workspace8": 1.0,
        "w_static_workspace8_rank": 0.0,
        "checkpoint_model_scope": "trunk-only",
        "steps_per_epoch": 0,
    }
    actual = {key: mapping.get(key) for key in expected}
    assert actual == expected, {"expected": expected, "actual": actual}
    parser = module.build_argparser()
    effective, _, config_warnings = module._expand_config_argv(
        parser,
        [
            "--cache_root", "unused",
            "--outdir", "unused",
            "--config", str(CONFIG),
        ],
    )
    assert not config_warnings, config_warnings
    parsed = parser.parse_args(effective)
    _configure_static_trunk_only_mode(parsed)
    assert _static_uses_global_ddp_weighting(parsed)
    assert parsed.static_workspace8_enabled == 1
    assert parsed.static_training_objective_id == expected["static_training_objective_id"]
    merged = module_for_launcher()._drop_overlay_option(
        ["python", "train.py", "--amp", "--amp_dtype", "bf16"],
        "--amp",
        module,
    )
    assert merged == ["python", "train.py", "--amp_dtype", "bf16"], merged


def check_checkpoint_and_legacy_audit_dropout_metadata() -> None:
    cfg = SimpleNamespace(
        static_ligand_geometry_dropout=0.0,
        static_trunk_global_recycle_feedback_dropout=0.0,
        static_global_pair_mixer_dropout=0.0,
    )
    checkpoint_cfg = _checkpoint_cfg_payload(cfg)
    assert checkpoint_cfg["static_ligand_geometry_dropout"] == 0.0

    audit_path = PROJECT / "scripts/audit_static_v6c_workspace8_fixed64_ab.py"
    spec = importlib.util.spec_from_file_location("mfd_fixed64_contract_audit", audit_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {audit_path}")
    audit = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = audit
    spec.loader.exec_module(audit)

    with tempfile.TemporaryDirectory(prefix="mfd_fixed64_dropout_metadata_") as tmp:
        arm_root = Path(tmp)
        (arm_root / "args.json").write_text(
            json.dumps(
                {
                    "static_ligand_geometry_dropout": 0.0,
                    "static_trunk_global_recycle_feedback_dropout": 0.0,
                    "static_global_pair_mixer_dropout": 0.0,
                }
            ),
            encoding="utf-8",
        )
        values, sources = audit._effective_static_feature_dropouts(
            arm_root,
            {
                "static_trunk_global_recycle_feedback_dropout": 0.0,
                "static_global_pair_mixer_dropout": 0.0,
            },
        )
        assert values == {
            "static_ligand_geometry_dropout": 0.0,
            "static_trunk_global_recycle_feedback_dropout": 0.0,
            "static_global_pair_mixer_dropout": 0.0,
        }
        assert sources["static_ligand_geometry_dropout"] == (
            "args_json_legacy_checkpoint_fallback"
        )
        try:
            audit._effective_static_feature_dropouts(
                arm_root,
                {
                    "static_ligand_geometry_dropout": 0.2,
                    "static_trunk_global_recycle_feedback_dropout": 0.0,
                    "static_global_pair_mixer_dropout": 0.0,
                },
            )
        except RuntimeError as exc:
            assert str(exc).startswith("FIXED64_DROPOUT_METADATA_MISMATCH:")
        else:
            raise AssertionError("dropout metadata mismatch must fail closed")


def check_head_c_overlay_architecture_and_shape_migration() -> None:
    module = _load_entry()
    mapping, warnings = module._load_config_mapping(str(HEAD_C_CONFIG))
    assert not warnings, warnings
    assert mapping["static_workspace8_head_variant"] == "capacity_upper_bound_v1"
    assert mapping["resume_static_workspace8_head_shape_migration"] == 1
    assert mapping["w_static_workspace8_rank"] == 0.0
    parser = module.build_argparser()
    effective, _, config_warnings = module._expand_config_argv(
        parser,
        [
            "--cache_root", "unused",
            "--outdir", "unused",
            "--config", str(HEAD_C_CONFIG),
        ],
    )
    assert not config_warnings, config_warnings
    parsed = parser.parse_args(effective)
    _configure_static_trunk_only_mode(parsed)

    # The trainer filters model kwargs against SE3TorsionFieldConfig before
    # constructing the integrated model.  Keep the variant in that dataclass or
    # a valid Head C config would silently instantiate the legacy small head.
    field_cfg = SE3TorsionFieldConfig(
        atom_feat_dim=1,
        anchor_feat_dim=1,
        res_feat_dim=1,
        static_workspace8_head_variant="capacity_upper_bound_v1",
    )
    assert field_cfg.static_workspace8_head_variant == "capacity_upper_bound_v1"

    common = {
        "protein_layers": 1,
        "ligand_layers": 1,
        "cross_layers": 1,
        "pairformer_layers": 1,
        "global_pair_mixer_layers": 1,
        "global_recycle_steps": 1,
        "recycle_steps": 1,
        "workspace8_enabled": True,
    }
    small_trunk = StaticApoLigandPriorTrunk(
        **common,
        workspace8_head_variant="small_v1",
    )
    large_trunk = StaticApoLigandPriorTrunk(
        **common,
        workspace8_head_variant="capacity_upper_bound_v1",
    )
    assert sum(p.numel() for p in small_trunk.workspace8_pair_head.parameters()) == 13_281
    assert sum(p.numel() for p in large_trunk.workspace8_pair_head.parameters()) == 247_105


def check_head_c_pairformer_joint_overlay() -> None:
    module = _load_entry()
    mapping, warnings = module._load_config_mapping(str(HEAD_C_PF_JOINT_CONFIG))
    assert not warnings, warnings
    expected = {
        "static_training_objective_id": "v6c_workspace8_fixed64_headc_pairformer_joint_probe_v1_global_ddp",
        "static_workspace8_stage": "FRONT",
        "static_workspace8_head_variant": "capacity_upper_bound_v1",
        "resume_static_workspace8_head_shape_migration": 1,
        "w_static_workspace8": 1.0,
        "w_static_workspace8_rank": 0.0,
        "lr_mult_static_trunk_reused_pairformer": 1.0 / 30.0,
        "lr_mult_static_workspace8_head": 1.0,
        "lr_mult_static_trunk_new_pairformer_tail": 1.0 / 30.0,
        "lr_mult_static_trunk_reused_intra": 0.0,
        "lr_mult_static_trunk_reused_global": 0.0,
        "lr_mult_static_trunk_reused_sparse": 0.0,
    }
    for key, value in expected.items():
        assert mapping[key] == value, (key, mapping[key], value)
    parser = module.build_argparser()
    effective, _, config_warnings = module._expand_config_argv(
        parser,
        [
            "--cache_root", "unused",
            "--outdir", "unused",
            "--config", str(HEAD_C_PF_JOINT_CONFIG),
        ],
    )
    assert not config_warnings, config_warnings
    parsed = parser.parse_args(effective)
    _configure_static_trunk_only_mode(parsed)

    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [parameter],
                "group_name": "static_workspace8_head",
                "lr": 3e-4,
                "target_lr": 3e-4,
            },
            {
                "params": [torch.nn.Parameter(torch.ones(()))],
                "group_name": "static_trunk_reused_pairformer",
                "lr": 1e-5,
                "target_lr": 1e-5,
            },
            {
                "params": [torch.nn.Parameter(torch.ones(()))],
                "group_name": "static_trunk_new_pairformer_tail",
                "lr": 1e-5,
                "target_lr": 1e-5,
            },
            {
                "params": [torch.nn.Parameter(torch.ones(()))],
                "group_name": "static_trunk_reused_sparse",
                "lr": 0.0,
                "target_lr": 0.0,
            },
        ]
    )
    report = configure_workspace8_optimizer_stage(
        optimizer, StaticWorkspace8StageState(stage="FRONT")
    )
    assert report == {
        "static_workspace8_head": 3e-4,
        "static_trunk_reused_pairformer": 1e-5,
        "static_trunk_new_pairformer_tail": 1e-5,
        "static_trunk_reused_sparse": 0.0,
    }

    class Holder(torch.nn.Module):
        def __init__(self, large_head: bool) -> None:
            super().__init__()
            self.static_trunk = torch.nn.Module()
            self.static_trunk.backbone = torch.nn.Linear(2, 2)
            if large_head:
                self.static_trunk.workspace8_pair_head = torch.nn.Sequential(
                    torch.nn.LayerNorm(160),
                    torch.nn.Linear(160, 512),
                    torch.nn.SiLU(),
                    torch.nn.Linear(512, 256),
                    torch.nn.SiLU(),
                    torch.nn.Linear(256, 128),
                    torch.nn.SiLU(),
                    torch.nn.Linear(128, 1),
                )
            else:
                self.static_trunk.workspace8_pair_head = torch.nn.Sequential(
                    torch.nn.LayerNorm(160),
                    torch.nn.Linear(160, 80),
                    torch.nn.SiLU(),
                    torch.nn.Linear(80, 1),
                )

    small = Holder(False)
    large = Holder(True)
    source = small.state_dict()
    report = load_component_states_into_model(
        large,
        source,
        components={"static_trunk"},
        allow_prefix_migration=("static_trunk.workspace8_pair_head.",),
    )
    assert not report["exact_component_coverage"]
    assert report["migration_shape_mismatch"]
    assert report["migration_missing"]
    try:
        load_component_states_into_model(
            large,
            source,
            components={"static_trunk"},
        )
    except RuntimeError as exc:
        assert str(exc).startswith("COMPONENT_CHECKPOINT_EXACT_LOAD_FAILED:")
    else:
        raise AssertionError("Head C shape migration must remain explicit")


def module_for_launcher():
    path = PROJECT / "scripts/launch_static_v6c_workspace8_fixed64_ab.py"
    spec = importlib.util.spec_from_file_location("mfd_fixed64_contract_launcher", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def module_for_replay():
    path = PROJECT / "scripts/evaluate_static_v6c_phase2_routing_replay.py"
    spec = importlib.util.spec_from_file_location("mfd_fixed64_contract_replay", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def check_a1_optimizer_freeze() -> None:
    names = (
        "static_trunk_reused_global",
        "static_trunk_reused_pairformer",
        "static_workspace8_head",
        "static_trunk_reused_sparse",
    )
    params = [torch.nn.Parameter(torch.ones(())) for _ in names]
    optimizer = torch.optim.AdamW(
        [
            {
                "params": [parameter],
                "group_name": name,
                "lr": 3.0e-4,
                "target_lr": 3.0e-4,
            }
            for name, parameter in zip(names, params)
        ]
    )
    report = configure_workspace8_optimizer_stage(
        optimizer, StaticWorkspace8StageState(stage="A1")
    )
    assert report["static_workspace8_head"] > 0.0
    assert report["static_trunk_reused_global"] == 0.0
    assert report["static_trunk_reused_pairformer"] == 0.0
    assert report["static_trunk_reused_sparse"] == 0.0


def check_rank_gradient() -> None:
    logits = torch.tensor([-2.0, 2.0], requires_grad=True)
    static = SimpleNamespace(
        s_lig=logits.new_zeros((1, 1)),
        workspace8_pair_logits=logits,
        workspace8_residue_logits=logits.clone(),
        workspace8_pair_shadow_keep=torch.tensor([False, True]),
        workspace8_residue_shadow_keep=torch.tensor([False, True]),
        pairformer_edge_batch=torch.tensor([0, 0]),
        pairformer_edge_lig_index=torch.tensor([0, 0]),
        pairformer_edge_res_index=torch.tensor([0, 1]),
        workspace8_pair_candidate_valid=torch.tensor([True, True]),
        edge_batch=torch.zeros((0,), dtype=torch.long),
        edge_lig_index=torch.zeros((0,), dtype=torch.long),
        edge_res_index=torch.zeros((0,), dtype=torch.long),
        workspace8_stage="A1",
    )
    targets = StaticWorkspace8Targets(
        pair_distance=torch.tensor([5.0, 12.0]),
        pair_target=torch.tensor([True, False]),
        pair_target_valid=torch.tensor([True, True]),
        residue_distance=torch.tensor([5.0, 12.0]),
        residue_target=torch.tensor([True, False]),
        residue_target_valid=torch.tensor([True, True]),
        complex_valid=torch.tensor([True]),
    )
    endpoint = SimpleNamespace(
        res_batch=torch.tensor([0, 0]),
        ligand_complex_valid=torch.tensor([True]),
    )
    output = compute_static_workspace8_loss(
        static=static,
        targets=targets,
        endpoint=endpoint,
        complex_eligible=torch.tensor([True]),
        max_edges=768,
        rank_enabled=True,
        rank_margin=1.0,
        rank_far_cutoff=10.0,
    )
    rank = 0.5 * (
        output["rank_pair_numerator"] / output["rank_pair_denominator"]
        + output["rank_res_numerator"] / output["rank_res_denominator"]
    )
    rank.backward()
    assert logits.grad is not None
    assert logits.grad[0] < 0.0 and logits.grad[1] > 0.0


def check_trunk_only_checkpoint_scope() -> None:
    class Tiny(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.static_trunk = torch.nn.Linear(2, 2)
            self.denoiser = torch.nn.Linear(2, 2)

    model = Tiny()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.static_trunk.parameters():
        parameter.requires_grad_(True)
    cfg = SimpleNamespace(checkpoint_model_scope="trunk-only")
    assert _resolve_training_checkpoint_scope(model, cfg) == "trunk-only"
    state = _training_checkpoint_model_state(model, scope="trunk-only")
    assert state and all(key.startswith("static_trunk.") for key in state)


def check_explicit_manifest_ddp_materialization() -> None:
    ids_by_root = {
        "/cache/a": ["sample_a", "sample_b"],
        "/cache/b": ["sample_c"],
    }
    selection_info = {
        "policy": "curated_core",
        "stage": "manual_fixed64",
        "source": "manifest_in",
        "n_selected": 3,
    }
    with tempfile.TemporaryDirectory(prefix="mfd_fixed64_ddp_manifest_") as tmp:
        target = Path(tmp) / "data_selection" / "selected_ids_manifest.json"
        wrote = _materialize_ddp_selection_manifest(
            target,
            ids_by_root,
            selection_info,
            fallback_stage="auto",
        )
        assert wrote and target.is_file()
        payload = json.loads(target.read_text(encoding="utf-8"))
        assert payload["stage"] == "manual_fixed64"
        assert payload["summary"] == {"n_selected": 3}
        assert payload["ids_by_root"] == ids_by_root


def check_threshold_free_ranking_diagnostics() -> None:
    replay = module_for_replay()
    diagnostics = replay._score_ranking_diagnostics(
        score=torch.tensor([[3.0, 2.0, -1.0, -2.0]]),
        valid=torch.ones((1, 4), dtype=torch.bool),
        broad_mask=torch.ones((4,), dtype=torch.bool),
        geom={
            "pair_eval": torch.ones((1, 4), dtype=torch.bool),
            "pair_d": torch.tensor([[4.0, 7.0, 10.0, 12.0]]),
        },
        top_cap=4,
        hard_k=2,
        margin=1.0,
    )
    assert diagnostics["pair_average_precision"] == 1.0
    assert diagnostics["top1024_positive_hit_n"] == 2
    assert diagnostics["oracle_count_positive_hit_n"] == 2
    assert diagnostics["hard_margin_violation_n"] == 0
    summary = replay._aggregate_score_ranking_diagnostics(
        [{"status": "OK", "score_ranking_diagnostics": diagnostics}]
    )
    assert summary["pair_average_precision_macro"] == 1.0
    assert summary["score_only_oracle_count_u8_recall"] == 1.0
    assert summary["u8_vs_ge10_logit_gap"] == 4.0


def main() -> int:
    check_overlay()
    check_checkpoint_and_legacy_audit_dropout_metadata()
    check_head_c_overlay_architecture_and_shape_migration()
    check_head_c_pairformer_joint_overlay()
    check_a1_optimizer_freeze()
    check_rank_gradient()
    check_trunk_only_checkpoint_scope()
    check_explicit_manifest_ddp_materialization()
    check_threshold_free_ranking_diagnostics()
    print("[PASS] Static V6C Workspace8 fixed64 A/B/C contracts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
