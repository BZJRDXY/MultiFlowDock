#!/usr/bin/env bash
# Continue Static Trunk + center training for two natural full-data epochs.
set -Eeuo pipefail

BASE=${BASE:-/data/fast2/users/wuzheyu}
EXP=${EXP:-/data/exp/users/wuzheyu}
PROJECT=${PROJECT:-$BASE/projects/MultiFlowDock}
PYTHON=${PYTHON:-$BASE/envs/docking/bin/python}
GPUS=${GPUS:-3,4}
EPOCHS=${EPOCHS:-2}
STAMP=${STAMP:-$(date +%Y%m%d_%H%M%S)_$$}
RUN_NAME=${RUN_NAME:-static_all_pt_joint_resume_2gpu_${STAMP}}
RUN=${RUN:-$EXP/outputs/$RUN_NAME}
CKPT_DIR=${CKPT_DIR:-$EXP/outputs/ckpt/trunk/$RUN_NAME}
INIT_CKPT=${INIT_CKPT:-$EXP/outputs/ckpt/trunk/static_all_pt_joint_20260922_2045/center_latest.pt}
OLD_OOM=${OLD_OOM:-$EXP/outputs/static_all_pt_joint_20260922_2045.auto_oom_blacklist.txt}
MANIFEST_DIR=$BASE/datasets/cache/static_trunk_all_pt_20260922
SOURCES=${SOURCES:-$MANIFEST_DIR/training_sources.json}
LAUNCH_LOG=${LAUNCH_LOG:-$RUN.launcher.log}

mkdir -p "$EXP/outputs" "$EXP/outputs/ckpt/trunk" "$MANIFEST_DIR"
trap 'rc=$?; printf "[PREFLIGHT_FAILED] line=%s exit=%s command=%s\n" "$LINENO" "$rc" "$BASH_COMMAND"; exit "$rc"' ERR

require_file() { [[ -f "$1" ]] || { echo "[MISSING_FILE] $1"; return 1; }; }
require_file "$PYTHON"
require_file "$INIT_CKPT"
require_file "$PROJECT/scripts/train_static_center.py"
require_file "$PROJECT/scripts/run_static_center_auto_oom.py"

IFS=, read -ra DEVICES <<< "$GPUS"
[[ ${#DEVICES[@]} -eq 2 ]] || { echo '[GPU_COUNT_MUST_BE_2]'; exit 2; }
[[ ${DEVICES[0]} == 3 && ${DEVICES[1]} == 4 ]] || {
  echo '[GPU_ASSIGNMENT_MUST_BE_3_4]'; exit 2;
}
for gpu in "${DEVICES[@]}"; do
  USED=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
  echo "[GPU] physical=$gpu used_MiB=$USED"
  (( USED <= 1000 )) || { echo "[GPU_BUSY] physical=$gpu"; exit 3; }
done

require_file "$SOURCES"
export ROOT_LIST=$(printf '%s\n' \
  "$BASE/datasets/cache/CoFlowDock_APObind_v3_PT_V2_manifest5_fullflex_20260902/pt_v2" \
  "$BASE/datasets/cache/CoFlowDock_Apo2Mol_PT_V2_manifest5_fullflex_20260902/pt_v2" \
  "$BASE/datasets/cache/static_trunk_eval427_successful_v1/pdbbind_original" \
  "$BASE/datasets/cache/static_trunk_eval427_successful_v1/pdbbind_repair" \
  "$BASE/datasets/cache/static_trunk_eval427_successful_v1/posebusters")
export SOURCES
"$PYTHON" - <<'PY'
import json, os
from pathlib import Path
roots = [Path(value) for value in os.environ['ROOT_LIST'].splitlines() if value]
names = ('apobind_v3', 'apo2mol', 'pdbbind_original', 'pdbbind_repair', 'posebusters')
sources, total = [], 0
for name, root in zip(names, roots, strict=True):
    manifest = json.loads((root / 'root_manifest.json').read_text(encoding='utf-8'))
    count = len(manifest['samples'])
    if count < 1:
        raise RuntimeError(f'EMPTY_PT_ROOT:{root}')
    sources.append({'source': name, 'root': str(root), 'count': count})
    total += count
if total != 35252:
    raise RuntimeError(f'STATIC_ALL_PT_COUNT_CHANGED:{total}:expected=35252')
payload = {'format': 'coflowdock-static-training-sources-v1', 'sources': sources, 'total': total}
path = Path(os.environ['SOURCES'])
encoded = json.dumps(payload, indent=2, sort_keys=True) + '\n'
if path.read_text(encoding='utf-8') != encoded:
    raise RuntimeError(f'STATIC_ALL_PT_MANIFEST_CONFLICT:{path}')
print(f'[PT_TOTAL] {total} manifest rows; no cross-dataset deduplication claim')
PY

if [[ -f "$OLD_OOM" && ! -f "${RUN}.auto_oom_blacklist.txt" ]]; then
  cp "$OLD_OOM" "${RUN}.auto_oom_blacklist.txt"
fi

cd "$PROJECT"
"$PYTHON" -m py_compile scripts/train_static_center.py scripts/run_static_center_auto_oom.py
export CUDA_VISIBLE_DEVICES="$GPUS"
export PYTHONPATH="$PROJECT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export LD_LIBRARY_PATH="$BASE/envs/docking/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

echo "[START] $(date -Is)"
echo "[RUN] $RUN"
echo "[CHECKPOINT_DIR] $CKPT_DIR"
echo "[INIT] $INIT_CKPT; weights only; fresh AdamW; source run was 3-GPU and is not exact-resumed"
echo "[BUDGET] natural full epochs=$EPOCHS; batch/rank=1; accumulation=1; effective_global_batch=2"
echo '[OBJECTIVE] joint center + existing Static Phase-B objectives; low-coverage samples skip only the legacy Static loss'
echo '[OOM] inherited OOM UIDs remain zero-weight placeholders; new OOM UIDs are appended by the wrapper'
echo '[LEDGER] sample_status/rank_*.jsonl plus merged sample_status.jsonl, untrained_samples.jsonl, static_ineligible_samples.jsonl, oom_skipped_samples.jsonl'

nohup "$PYTHON" scripts/run_static_center_auto_oom.py \
  --output-dir "$RUN" --checkpoint-dir "$CKPT_DIR" --sleep-after-oom-sec 10 -- \
  "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node=2 \
  scripts/train_static_center.py --checkpoint "$INIT_CKPT" --sources "$SOURCES" \
  --output-dir "$RUN" --checkpoint-dir "$CKPT_DIR" --epochs "$EPOCHS" --mode joint \
  --lr 0.0001 --trunk-lr 0.00001 --center-weight 1 --support-weight 1 \
  --grad-accum-steps 1 --save-every-steps 50 \
  --sample-exclude-ids-file "${RUN}.auto_oom_blacklist.txt" \
  --skip-ineligible-static-labels \
  >> "$LAUNCH_LOG" 2>&1 < /dev/null &
PID=$!
echo "[PID] $PID"
echo "[WATCH] tail -n 80 -f '$LAUNCH_LOG'"
echo "[STOP] kill -TERM $PID"
echo "[LATEST_RECOVERY] $CKPT_DIR/training_state_latest.pt"
echo "[LATEST_COMPONENT] $CKPT_DIR/center_latest.pt"
