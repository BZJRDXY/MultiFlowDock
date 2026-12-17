#!/usr/bin/env bash
set -euo pipefail
BASE=${BASE:-/home/dataset-local/data_local/wuzheyu}
PROJECT="$BASE/projects/MultiFlowDock"
PYTHON="$BASE/envs/docking/bin/python"
CHECKPOINT=${CHECKPOINT:-$BASE/outputs/ckpt/trunk/static_trunk_v6c_phase2_recall_safety_cap2048_3epoch_4gpu0123_from_original_E9_20260831_162305/trunk__trunk-only__ckpt_epoch2.pt}
SOURCES=${SOURCES:-$BASE/datasets/cache/static_trunk_eval427_successful_v1/evaluation_sources.json}
GPUS=${GPUS:-2,3}
MODE=${MODE:-head}
: "${EPOCHS:?Set EPOCHS explicitly; each epoch covers the whole selected dataset}"
STAMP=${STAMP:-$(date +%Y%m%d_%H%M%S)_$$}
RUN=${RUN:-$BASE/outputs/static_center_${MODE}_${STAMP}}
CKPT_DIR=${CKPT_DIR:-$BASE/outputs/ckpt/trunk/static_center_${MODE}_${STAMP}}
[[ "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo '[INVALID_GPUS]'; exit 2; }
IFS=',' read -r -a DEVICES <<< "$GPUS"
declare -A SEEN=()
for gpu in "${DEVICES[@]}"; do
    [[ ! ${SEEN[$gpu]+set} ]] || { echo '[DUPLICATE_GPU]'; exit 2; }
    SEEN[$gpu]=1
done
cd "$PROJECT"
test -f "$CHECKPOINT"
test -f "$SOURCES"
RESUME=${RESUME:-0}
if [[ "$RESUME" != 1 ]]; then
    test ! -e "$RUN"
    test ! -e "$CKPT_DIR"
fi
export PYTHONPATH="$PROJECT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export LD_LIBRARY_PATH="$BASE/envs/docking/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_VISIBLE_DEVICES="$GPUS"
EXTRA=()
if [[ "$RESUME" == 1 ]]; then EXTRA+=(--resume); fi
if [[ -n "${STATIC_SCHEDULE_STEP:-}" ]]; then EXTRA+=(--static-schedule-step "$STATIC_SCHEDULE_STEP"); fi
echo "[CENTER_TRAIN] mode=$MODE GPUs=$GPUS epochs=$EPOCHS resume=$RESUME; batch=1/rank; accumulation=${GRAD_ACCUM_STEPS:-1}"
echo "[RUN] $RUN"
echo "[CHECKPOINT_DIR] $CKPT_DIR"
echo '[BOUNDARY] No Dynamic training/PT rebuild; periodic full recovery every 50 updates and each epoch; errors stop; graceful_stop.request saves at an update boundary'
"$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="${#DEVICES[@]}" \
    scripts/train_static_center.py --checkpoint "$CHECKPOINT" --sources "$SOURCES" \
    --output-dir "$RUN" --checkpoint-dir "$CKPT_DIR" --epochs "$EPOCHS" --mode "$MODE" \
    --lr "${CENTER_LR:-0.0001}" --trunk-lr "${TRUNK_LR:-0.00001}" --grad-accum-steps "${GRAD_ACCUM_STEPS:-1}" "${EXTRA[@]}"
echo "[TRAINING_COMPLETE] $CKPT_DIR/center_latest.pt"
echo '[NEXT] Frozen evaluation; no claim of docking improvement from training loss alone'
