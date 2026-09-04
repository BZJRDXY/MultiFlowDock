#!/usr/bin/env bash
set -uo pipefail

cd /home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock || exit 1

export PROJECT=$PWD
export PYTHON=/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=2,3

export CACHE=/home/dataset-local/data_local/wuzheyu/datasets/cache
export OUTPUTS=/home/dataset-local/data_local/wuzheyu/outputs

ROOTS=(
  "$CACHE/CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02"
  "$CACHE/CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02"
  "$CACHE/CoFlowDock_Apo2Mol_clean_obabel_v05_training_read_recovered_torsion_v02"
  "$CACHE/CoFlowDock_APObind_v3_clean_obabel_v05_training_read_recovered_torsion_v02"
)

# Override CKPT if the run9 checkpoint has a different filename on the server.
export CKPT=${CKPT:-"$OUTPUTS/static_trunk_globalDistogramV2_allOn_continue500_from_run8_2gpu23_run9/ckpt_latest.pt"}
export OUTDIR=${OUTDIR:-"$OUTPUTS/static_trunk_v3_pairformer_migration_smoke500_from_run9_2gpu23_$(date +%Y%m%d_%H%M%S)"}

for root in "${ROOTS[@]}"; do
  [[ -d "$root" ]] || { echo "[FAIL] cache root missing: $root"; exit 1; }
done
[[ -f "$CKPT" ]] || { echo "[FAIL] checkpoint missing: $CKPT"; exit 1; }
[[ ! -e "$OUTDIR" ]] || { echo "[FAIL] OUTDIR already exists: $OUTDIR"; exit 1; }

"$PYTHON" -m compileall -q multiflowdock scripts || exit 1
"$PYTHON" scripts/check_static_trunk_training_contracts.py || exit 1
"$PYTHON" scripts/check_static_trunk_v3_contracts.py --device cuda || exit 1
"$PYTHON" scripts/check_static_ddp_contract.py || exit 1
"$PYTHON" scripts/check_static_only_logging_contract.py || exit 1

mkdir -p "$OUTDIR" || { echo "[FAIL] cannot create OUTDIR: $OUTDIR"; exit 1; }

"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=2 \
  scripts/train_se3torsion_fm.py --ddp \
  --ddp_timeout_sec 600 \
  --config configs/train_coflowdock_apo2mol.yaml \
  --config configs/train_coflowdock_static_trunk.yaml \
  --config configs/train_coflowdock_torsion_stateflow_v3.yaml \
  --config configs/train_coflowdock_static_trunk_only.yaml \
  --config configs/train_coflowdock_static_trunk_global_distogram.yaml \
  --config configs/train_coflowdock_static_trunk_v2_migration.yaml \
  --cache_roots "${ROOTS[@]}" --sample_policy all --overfit 0 \
  --outdir "$OUTDIR" --resume "$CKPT" \
  --load_backbone_only 0 --resume_shape_safe 1 \
  --resume_force_decoder_cold_start 0 \
  --resume_force_static_trunk_cold_start 0 \
  --static_arch_migration 1 \
  --static_architecture_id global_distogram_v3_broad_pairformer_endpoint_contract_v3 \
  --static_arch_migration_min_reuse_ratio 0.95 \
  --static_arch_migration_min_module_reuse_ratio 1.0 \
  --resume_load_optimizer 0 --resume_load_scaler 0 \
  --resume_reset_epoch_counter 1 --resume_keep_step_counters 0 \
  --epochs 1 --steps_per_epoch 500 \
  --batch_size 1 --grad_accum_steps 5 --num_workers 4 \
  --lr 1e-5 \
  --lr_mult_static_trunk 1.0 \
  --lr_mult_static_trunk_reused_intra 0.50 \
  --lr_mult_static_trunk_reused_global 1.00 \
  --lr_mult_static_trunk_reused_sparse 1.00 \
  --lr_mult_static_trunk_new 2.00 \
  --weight_decay 0 --grad_clip 1.0 \
  --static_trunk_enabled 1 --static_trunk_trainable 1 \
  --static_trunk_only 1 --static_trunk_only_fast_path 1 \
  --static_trunk_use_cache 0 \
  --static_ddp_sampler_mode cost_balanced \
  --static_ddp_fail_fast 1 --static_ddp_stage_trace 1 \
  --skip_oom 0 \
  --static_ligand_spatial_k 12 \
  --static_ligand_spatial_radius 8.0 \
  --static_ligand_geometry_dropout 0.20 \
  --static_ligand_torsion_path_decay 0.70 \
  --static_pairformer_layers 4 \
  --static_pairformer_heads 4 \
  --static_pairformer_triangle_hidden 32 \
  --static_pairformer_attention_chunk_size 16 \
  --static_pairformer_broad_min_res 96 \
  --static_pairformer_broad_max_res 192 \
  --static_pairformer_broad_res_fraction 0.30 \
  --static_pairformer_activation_checkpointing 1 \
  --static_require_complete_ligand_endpoint 1 \
  --static_min_holo_res_valid_frac 0.50 \
  --static_min_holo_res_valid_n 16 \
  --static_min_valid_pair_n 128 \
  --static_coverage_full_frac 0.90 \
  --static_coverage_weight_floor 0.25 \
  --w_static_distance 1.0 \
  --static_distance_pairformer_refine_weight 0.25 \
  --static_distance_pairformer_refine_warmup_updates 0 \
  --static_distance_pairformer_refine_ramp_updates 0 \
  --static_distance_sparse_refine_weight 0.25 \
  --static_distance_sparse_refine_warmup_updates 0 \
  --static_distance_sparse_refine_ramp_updates 0 \
  --w_static_anchor_route 0.08 \
  --w_static_center 0.03 --w_static_rank 0.05 \
  --enable_torsion_stateflow_v3 1 \
  --torsion_v3_schedule_enable 0 --torsion_pair_aug_prob 0 \
  --dof_schedule_enable 0 \
  --pocket_locator_joint 0 --pocket_refine_joint 0 \
  --use_coflow_online_decoy 0 --enable_cb_coflow_bridge 0 \
  --amp --amp_dtype bf16 \
  --memory_probe 1 --memory_probe_sync 0 \
  --save_every_epoch 0 --save_every_steps 500 \
  --save_latest_every_steps 1 --save_safe_latest_every_steps 1 \
  --save_optimizer_in_step_ckpt 1 --save_scaler_in_step_ckpt 1 \
  --log_every 1 --detail_log_every 10 \
  --seed 20260721 \
  2>&1 | tee "$OUTDIR/run.log"

rc=${PIPESTATUS[0]}
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader > "$OUTDIR/nvidia_smi_final.csv" 2>&1 || true
echo "[TRAIN RETURN] rc=$rc"
echo "[OUTDIR] $OUTDIR"
exit "$rc"
