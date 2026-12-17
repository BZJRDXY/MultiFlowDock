#!/usr/bin/env bash
# Weights-only continuation of the completed two-GPU all-PT Static run.
set -Eeuo pipefail

BASE=/data/fast2/users/wuzheyu
EXP=/data/exp/users/wuzheyu
PROJECT="$BASE/projects/MultiFlowDock"
PYTHON="$BASE/envs/docking/bin/python"
INIT_CKPT="$EXP/outputs/ckpt/trunk/static_all_pt_joint_resume_2gpu_20260923_1227/center_latest.pt"
OLD_OOM="$EXP/outputs/static_all_pt_joint_resume_2gpu_20260923_1227.auto_oom_blacklist.txt"
SOURCES="$BASE/datasets/cache/static_trunk_all_pt_20260922/training_sources.json"
RUN=${RUN:?set RUN to a new output directory, or the same directory to resume}
CKPT_DIR=${CKPT_DIR:-$EXP/outputs/ckpt/trunk/$(basename "$RUN")}
LOG=${LOG:-${RUN}.launcher.log}

for path in "$PYTHON" "$INIT_CKPT" "$OLD_OOM" "$SOURCES" \
    "$PROJECT/scripts/train_static_center.py" \
    "$PROJECT/scripts/run_static_center_auto_oom.py"; do
    test -f "$path" || { echo "[MISSING] $path" >&2; exit 1; }
done
used=$(nvidia-smi -i 3 --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
echo "[GPU3_USED_MIB] $used"
(( used <= 1000 )) || { echo '[GPU3_BUSY]' >&2; exit 2; }

"$PYTHON" - "$SOURCES" <<'PY'
import json, sys
from pathlib import Path
sources=json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
assert sources['total']==35252
assert [row['source'] for row in sources['sources']]==[
    'apobind_v3','apo2mol','pdbbind_original','pdbbind_repair','posebusters']
assert sum(row['count'] for row in sources['sources'])==35252
print('[PT_TOTAL] 35252 manifest rows; no cross-dataset deduplication claim')
PY

cd "$PROJECT"
"$PYTHON" -m py_compile scripts/train_static_center.py scripts/run_static_center_auto_oom.py
if [[ ! -f "$CKPT_DIR/training_state_latest.pt" ]]; then
    test ! -e "$RUN" || { echo "[RUN_EXISTS_WITHOUT_RECOVERY] $RUN" >&2; exit 3; }
    test ! -e "$CKPT_DIR" || { echo "[CHECKPOINT_DIR_EXISTS_WITHOUT_RECOVERY] $CKPT_DIR" >&2; exit 3; }
    cp "$OLD_OOM" "${RUN}.auto_oom_blacklist.txt"
fi

export CUDA_VISIBLE_DEVICES=3
export PYTHONPATH="$PROJECT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export LD_LIBRARY_PATH="$BASE/envs/docking/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "[START] $(date -Is)"
echo "[RUN] $RUN"
echo "[CHECKPOINT_DIR] $CKPT_DIR"
echo "[INIT] $INIT_CKPT; model weights preserved; fresh AdamW because world size 2 -> 1"
echo '[BUDGET] 10 natural full epochs x 35252 manifest rows; batch/rank=1; accumulation=1; global batch=1'
echo '[OBJECTIVE] joint Static Phase-B + center head; center_lr=1e-4 trunk_lr=1e-5; center/support weights=1'
echo '[OOM] inherit four quarantined UIDs; wrapper checkpoints and resumes localized sample OOM'

"$PYTHON" scripts/run_static_center_auto_oom.py \
    --output-dir "$RUN" --checkpoint-dir "$CKPT_DIR" --sleep-after-oom-sec 10 -- \
    "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=1 \
    scripts/train_static_center.py --checkpoint "$INIT_CKPT" --sources "$SOURCES" \
    --output-dir "$RUN" --checkpoint-dir "$CKPT_DIR" --epochs 10 --mode joint \
    --lr 0.0001 --trunk-lr 0.00001 --center-weight 1 --support-weight 1 \
    --grad-accum-steps 1 --save-every-steps 50 \
    --sample-exclude-ids-file "${RUN}.auto_oom_blacklist.txt" \
    --skip-ineligible-static-labels >> "$LOG" 2>&1 < /dev/null
