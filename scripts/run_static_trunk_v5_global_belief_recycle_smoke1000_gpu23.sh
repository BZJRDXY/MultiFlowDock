#!/usr/bin/env bash
set -uo pipefail

cd /home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock || exit 1

export PROJECT=$PWD
export PYTHON=${PYTHON:-/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python}
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2,3}
export NPROC_PER_NODE=${NPROC_PER_NODE:-2}

[[ "$NPROC_PER_NODE" =~ ^[1-9][0-9]*$ ]] || {
  echo "[FAIL] NPROC_PER_NODE must be a positive integer: $NPROC_PER_NODE"
  exit 1
}
IFS=',' read -r -a VISIBLE_GPU_IDS <<< "$CUDA_VISIBLE_DEVICES"
[[ "${#VISIBLE_GPU_IDS[@]}" -eq "$NPROC_PER_NODE" ]] || {
  echo "[FAIL] CUDA_VISIBLE_DEVICES has ${#VISIBLE_GPU_IDS[@]} GPUs but NPROC_PER_NODE=$NPROC_PER_NODE"
  exit 1
}

export CACHE=/home/dataset-local/data_local/wuzheyu/datasets/cache
export OUTPUTS=/home/dataset-local/data_local/wuzheyu/outputs
: "${V4_CKPT:?Set V4_CKPT to the immutable trained V4 ckpt_step15000.pt}"

ROOTS=(
  "$CACHE/CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02"
  "$CACHE/CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02"
  "$CACHE/CoFlowDock_Apo2Mol_clean_obabel_v05_training_read_recovered_torsion_v02"
  "$CACHE/CoFlowDock_APObind_v3_clean_obabel_v05_training_read_recovered_torsion_v02"
)

STAMP=$(date +%Y%m%d_%H%M%S)
GPU_TAG=${CUDA_VISIBLE_DEVICES//,/}
export OUTDIR=${OUTDIR:-"$OUTPUTS/static_trunk_v5_globalBeliefRecycle_smoke1000_from_v4step15000_${NPROC_PER_NODE}gpu${GPU_TAG}_$STAMP"}
export AUDIT_DIR=${AUDIT_DIR:-"$OUTDIR/preflight"}
export MIGRATION_MANIFEST=${MIGRATION_MANIFEST:-"$OUTPUTS/static_trunk_v5_internal_equivalence_coststratified32_seed20260722.jsonl"}

[[ -x "$PYTHON" ]] || { echo "[FAIL] Python missing: $PYTHON"; exit 1; }
[[ -f "$V4_CKPT" ]] || { echo "[FAIL] V4 checkpoint missing: $V4_CKPT"; exit 1; }
[[ ! -e "$OUTDIR" ]] || { echo "[FAIL] OUTDIR already exists: $OUTDIR"; exit 1; }
for root in "${ROOTS[@]}"; do
  [[ -d "$root" ]] || { echo "[FAIL] cache root missing: $root"; exit 1; }
done

"$PYTHON" - <<'PY' || exit 1
import os
import torch

path = os.environ["V4_CKPT"]
checkpoint = torch.load(path, map_location="cpu")
cfg = checkpoint.get("cfg", {}) if isinstance(checkpoint.get("cfg", {}), dict) else {}
architecture = checkpoint.get("static_architecture_id") or cfg.get("static_architecture_id")
expected = "global_distogram_v4_factorized_pairmixer_pairformer6_endpoint_contract_v4"
print(f"[V4_SOURCE] path={path}")
print(f"[V4_SOURCE] architecture={architecture}")
print(f"[V4_SOURCE] global_step={checkpoint.get('global_step')} optimizer_step={checkpoint.get('optimizer_step')}")
if architecture != expected:
    raise RuntimeError(f"V5 migration requires {expected}, got {architecture!r}")
PY

"$PYTHON" -m compileall -q multiflowdock scripts || exit 1
"$PYTHON" scripts/check_static_trunk_training_contracts.py || exit 1
"$PYTHON" scripts/check_static_trunk_v5_contracts.py --device cuda || exit 1
"$PYTHON" scripts/check_terminal_static_architecture_contract.py || exit 1
"$PYTHON" scripts/check_static_ddp_contract.py || exit 1
"$PYTHON" scripts/check_static_only_logging_contract.py || exit 1

mkdir -p "$AUDIT_DIR" || exit 1
AUDIT_ARGS=()
for root in "${ROOTS[@]}"; do
  AUDIT_ARGS+=(--cache_root "$root")
done
CUBLAS_WORKSPACE_CONFIG=:4096:8 "$PYTHON" scripts/audit_static_trunk_v5_migration_equivalence.py \
  --v4_checkpoint "$V4_CKPT" \
  "${AUDIT_ARGS[@]}" \
  --manifest "$MIGRATION_MANIFEST" \
  --create_manifest_if_missing 1 \
  --manifest_size 32 \
  --manifest_strategy cost_stratified \
  --deterministic 1 \
  --device cuda \
  --output "$AUDIT_DIR/v5_internal_zero_feedback_equivalence.json" \
  2>&1 | tee "$AUDIT_DIR/v5_internal_zero_feedback_equivalence.log"
rc=${PIPESTATUS[0]}
[[ "$rc" -eq 0 ]] || exit "$rc"

"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NPROC_PER_NODE" \
  scripts/train_se3torsion_fm.py --ddp \
  --ddp_timeout_sec 600 \
  --config configs/train_coflowdock_apo2mol.yaml \
  --config configs/train_coflowdock_static_trunk.yaml \
  --config configs/train_coflowdock_torsion_stateflow_v3.yaml \
  --config configs/train_coflowdock_static_trunk_only.yaml \
  --config configs/train_coflowdock_static_trunk_global_distogram.yaml \
  --config configs/train_coflowdock_static_trunk_v5_migration.yaml \
  --cache_roots "${ROOTS[@]}" --sample_policy all --overfit 0 \
  --outdir "$OUTDIR" --resume "$V4_CKPT" \
  --load_backbone_only 0 --resume_shape_safe 1 \
  --resume_force_decoder_cold_start 0 \
  --resume_force_static_trunk_cold_start 0 \
  --static_arch_migration 1 \
  --static_architecture_id global_distogram_v5_global_belief_recycle3_pairformer6_endpoint_contract_v5 \
  --static_arch_migration_min_reuse_ratio 0.99 \
  --static_arch_migration_min_module_reuse_ratio 1.0 \
  --static_arch_migration_reset_epoch_counter 1 \
  --static_arch_migration_reset_all_counters 1 \
  --resume_load_optimizer 0 --resume_load_scaler 0 \
  --resume_reset_epoch_counter 1 --resume_keep_step_counters 0 \
  --epochs 1 --steps_per_epoch 1000 \
  --batch_size 1 --grad_accum_steps 5 --num_workers 4 \
  --lr 1e-5 \
  --lr_mult_static_trunk 1.0 \
  --lr_mult_static_trunk_reused_intra 0.50 \
  --lr_mult_static_trunk_reused_global 1.00 \
  --lr_mult_static_trunk_reused_sparse 1.00 \
  --lr_mult_static_trunk_reused_pairformer 1.00 \
  --lr_mult_static_trunk_new 1.00 \
  --lr_mult_static_trunk_new_global_mixer 1.00 \
  --lr_mult_static_trunk_new_pairformer_tail 1.00 \
  --lr_mult_static_trunk_new_global_recycle 2.00 \
  --static_v5_new_module_warmup_updates 200 \
  --weight_decay 0 --grad_clip 1.0 \
  --static_trunk_enabled 1 --static_trunk_trainable 1 \
  --static_trunk_only 1 --static_trunk_only_fast_path 1 \
  --static_trunk_use_cache 0 \
  --static_ddp_sampler_mode cost_balanced \
  --static_ddp_fail_fast 1 --static_ddp_stage_trace 1 \
  --skip_oom 0 \
  --static_trunk_intra_recycle_steps 3 \
  --static_trunk_global_recycle_steps 3 \
  --static_trunk_sparse_recycle_steps 3 \
  --static_trunk_global_recycle_detach 1 \
  --static_trunk_global_recycle_full_grad 0 \
  --static_trunk_global_recycle_feedback_hidden 320 \
  --static_trunk_global_recycle_feedback_dropout 0.10 \
  --static_trunk_global_recycle_feedback_chunk_size 4096 \
  --static_trunk_global_recycle_pair_scale 0.01 \
  --static_trunk_global_recycle_distance_scale 0.01 \
  --static_trunk_global_recycle_route_scale 0.01 \
  --static_trunk_global_recycle_diagnostics 0 \
  --static_global_pair_mixer_layers 4 \
  --static_pairformer_layers 6 \
  --static_trunk_cross_layers 8 \
  --static_trunk_max_refined_edges 768 \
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
  --save_rng_state_in_ckpt 1 \
  --log_every 1 --detail_log_every 10 \
  --seed 20260722 \
  2>&1 | tee "$OUTDIR/run.log"

rc=${PIPESTATUS[0]}
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader > "$OUTDIR/nvidia_smi_final.csv" 2>&1 || true
echo "[TRAIN RETURN] rc=$rc"
echo "[OUTDIR] $OUTDIR"
exit "$rc"
