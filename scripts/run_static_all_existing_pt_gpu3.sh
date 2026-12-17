#!/usr/bin/env bash
# New-population weights-only continuation; existing PT/checkpoints remain untouched.
set -Eeuo pipefail
trap 'echo "[ERROR] line=$LINENO command=$BASH_COMMAND" >&2' ERR

BASE=/data/fast2/users/wuzheyu
EXP=/data/exp/users/wuzheyu
PYTHON="$BASE/envs/docking/bin/python"
PROJECT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
BUNDLE=${BUNDLE:?new task bundle required}
WORKSPACE=${WORKSPACE:?new durable dataset workspace required}
OLD_RUN="$EXP/outputs/static_all_pt_joint_gpu3_10epoch_20260923_233935"
INIT="$EXP/outputs/ckpt/trunk/static_all_pt_joint_gpu3_10epoch_20260923_233935/center_latest.pt"
OLD_SOURCES="$BASE/datasets/cache/static_trunk_all_pt_20260922/training_sources.json"
RUN="$BUNDLE/training"
CKPT="$EXP/outputs/ckpt/trunk/$(basename -- "$BUNDLE")"

test ! -e "$BUNDLE"
test ! -e "$WORKSPACE"
test ! -e "$CKPT"
used=$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
(( used <= 1000 )) || { echo "[GPU3_BUSY] $used MiB"; exit 2; }
mkdir -p -- "$BUNDLE"
export CUDA_VISIBLE_DEVICES=3 PYTHONUNBUFFERED=1
export PYTHONPATH="$PROJECT${PYTHONPATH:+:$PYTHONPATH}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export LD_LIBRARY_PATH="$BASE/envs/docking/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd "$PROJECT"
"$PYTHON" -m py_compile scripts/train_static_center.py scripts/prepare_static_all_existing_pt.py

echo "[PREPARE] $(date -Is) bundle=$BUNDLE workspace=$WORKSPACE"
"$PYTHON" scripts/prepare_static_all_existing_pt.py \
  --workspace "$WORKSPACE" --old-sources "$OLD_SOURCES" \
  --checkpoint "$INIT" --preflight-dir "$BUNDLE/preflight"

cp -- "${OLD_RUN}.auto_oom_blacklist.txt" "${RUN}.auto_oom_blacklist.txt"
echo "[TRAIN_START] $(date -Is)"
echo '[MODE] Static V6C Phase-B + center/support; Dynamic/Affinity unchanged'
echo '[RESUME] latest stopped Trunk+center weights; fresh AdamW/counters for expanded population'
echo '[BUDGET] 20 new natural epochs; GPU3; batch/rank1 accumulation1 global_batch1'
echo '[OBJECTIVE] inherited original Static objectives; trunk_lr1e-5 center_lr1e-4; center/support1'
echo "[DATA] $WORKSPACE/training_sources.json; includes official test/evaluation PT by user authorization"
echo '[OOM] inherit four UID quarantine entries; localized OOM recovery; skip-ineligible original Static labels logged'
echo "[SAVE] $CKPT; every50 updates and epoch/stop boundary; old run retained"

"$PYTHON" scripts/run_static_center_auto_oom.py \
  --output-dir "$RUN" --checkpoint-dir "$CKPT" --sleep-after-oom-sec 10 -- \
  "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=1 \
  scripts/train_static_center.py --checkpoint "$INIT" \
  --sources "$WORKSPACE/training_sources.json" \
  --output-dir "$RUN" --checkpoint-dir "$CKPT" --epochs 20 --mode joint \
  --lr 0.0001 --trunk-lr 0.00001 --center-weight 1 --support-weight 1 \
  --grad-accum-steps 1 --save-every-steps 50 --skip-ineligible-static-labels
