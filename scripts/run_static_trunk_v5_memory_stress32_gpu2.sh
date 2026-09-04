#!/usr/bin/env bash
set -uo pipefail

cd /home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock || exit 1

export PROJECT=$PWD
export PYTHON=${PYTHON:-/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python}
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-2}

export CACHE=/home/dataset-local/data_local/wuzheyu/datasets/cache
export OUTPUTS=/home/dataset-local/data_local/wuzheyu/outputs
: "${V4_CKPT:?Set V4_CKPT to the immutable V4 ckpt_step15000.pt}"
: "${V5_CKPT:?Set V5_CKPT to the completed V5 smoke ckpt_step1000.pt}"

ROOTS=(
  "$CACHE/CoFlowDock_Apo2Mol_clean_obabel_v05_fullpt_all_torsion_v02"
  "$CACHE/CoFlowDock_APObind_v3_clean_obabel_v05_fullpt_all_torsion_v02"
  "$CACHE/CoFlowDock_Apo2Mol_clean_obabel_v05_training_read_recovered_torsion_v02"
  "$CACHE/CoFlowDock_APObind_v3_clean_obabel_v05_training_read_recovered_torsion_v02"
)

STAMP=$(date +%Y%m%d_%H%M%S)
export MANIFEST=${STRESS_MANIFEST:-"$OUTPUTS/static_trunk_v5_highcost32_manifest_seed20260722.jsonl"}
export AUDIT_OUT=${STRESS_OUT:-"$OUTPUTS/static_trunk_v5_highcost32_audit_$STAMP"}

[[ -f "$V4_CKPT" ]] || { echo "[FAIL] V4 checkpoint missing: $V4_CKPT"; exit 1; }
[[ -f "$V5_CKPT" ]] || { echo "[FAIL] V5 checkpoint missing: $V5_CKPT"; exit 1; }
[[ ! -e "$AUDIT_OUT" ]] || { echo "[FAIL] STRESS_OUT exists: $AUDIT_OUT"; exit 1; }
for root in "${ROOTS[@]}"; do
  [[ -d "$root" ]] || { echo "[FAIL] cache root missing: $root"; exit 1; }
done

AUDIT_ARGS=()
for root in "${ROOTS[@]}"; do
  AUDIT_ARGS+=(--cache_root "$root")
done
if [[ -n "${OOM_BLACKLIST:-}" ]]; then
  [[ -f "$OOM_BLACKLIST" ]] || { echo "[FAIL] OOM_BLACKLIST missing: $OOM_BLACKLIST"; exit 1; }
  AUDIT_ARGS+=(--exclude_id_file "$OOM_BLACKLIST")
fi

mkdir -p "$AUDIT_OUT" || exit 1
"$PYTHON" scripts/audit_static_trunk_v5_fixed_matched.py \
  --v4_checkpoint "$V4_CKPT" \
  --v5_checkpoint "$V5_CKPT" \
  "${AUDIT_ARGS[@]}" \
  --manifest "$MANIFEST" \
  --create_manifest_if_missing 1 \
  --manifest_size 32 \
  --manifest_strategy high_cost \
  --device cuda \
  --output_dir "$AUDIT_OUT" \
  --progress_every 1 \
  2>&1 | tee "$AUDIT_OUT/audit.log"
rc=${PIPESTATUS[0]}
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu \
  --format=csv,noheader > "$AUDIT_OUT/nvidia_smi_final.csv" 2>&1 || true
echo "[STRESS RETURN] rc=$rc"
echo "[STRESS OUT] $AUDIT_OUT"
exit "$rc"
