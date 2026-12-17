#!/usr/bin/env bash
# New population / weights-only initialization; smoke must pass before formal training.
set -Eeuo pipefail
BASE=${BASE:-/home/dataset-local/data_local/wuzheyu}
PROJECT="$BASE/projects/MultiFlowDock"
PYTHON="$BASE/envs/docking/bin/python"
SOURCE_RUN="$BASE/outputs/dynamic_all_pt_20260922_143428_1712823"
NEW_SOURCES="$BASE/datasets/cache/New_PT_transfer_20261009_113045/all_new_pt_sources.json"
STAMP=$(date +%Y%m%d_%H%M%S)_$$
TASK="$BASE/datasets/cache/Dynamic_Expanded_A100_$STAMP"
SMOKE="$BASE/outputs/evaluations/dynamic_expanded_smoke_$STAMP"
RUN="$BASE/outputs/dynamic_expanded20_$STAMP"
cd "$PROJECT"
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES=2,3
"$PYTHON" tools/prepare_a100_dynamic_expansion.py --base "$BASE" \
  --source-run "$SOURCE_RUN" --new-sources "$NEW_SOURCES" --workspace "$TASK"
INIT_CKPT="$BASE/outputs/ckpt/denoiser/$(basename "$TASK")/denoiser_expansion_init.pt"
echo "[SMOKE] Four source families, 2 updates only; GPU2/3, global batch4"
env BASE="$BASE" RUN="$SMOKE" GPUS=2,3 EPOCHS=2 MAX_STEPS=2 FOREGROUND=1 \
  INIT_CKPT="$INIT_CKPT" TRAINING_SUBSET="$TASK/smoke_population.json" \
  INHERIT_OOM_STATE_FROM="$TASK" bash scripts/run_dynamic_all_pt.sh
"$PYTHON" - "$SMOKE" <<'PY'
import json, sys, torch
from pathlib import Path
run = Path(sys.argv[1])
status = json.loads((run/'auto_oom_state.json').read_text())
state = torch.load(run/'recovery/training_state_latest.pt', map_location='cpu', weights_only=False)
assert status['status'] == 'finished' and status['return_code'] == 0, status
assert state['save_reason'] == 'budget_complete' and state['global_step'] == 2
assert state['training_contract']['dataset_sample_n'] == 4
assert state['training_contract']['world_size'] == 2
print('[FOUR_SOURCE_CUDA_SMOKE_PASS]', flush=True)
PY
echo '[TRAINING] new population, fresh AdamW/RNG/counters; 20 full natural epochs; no Trunk training'
env BASE="$BASE" RUN="$RUN" GPUS=2,3 EPOCHS=20 MAX_STEPS=0 FOREGROUND=0 \
  INIT_CKPT="$INIT_CKPT" TRAINING_SUBSET="$TASK/population.json" \
  INHERIT_OOM_STATE_FROM="$SMOKE" bash scripts/run_dynamic_all_pt.sh
echo "[POPULATION] $TASK/population.json"
echo "[RUN] $RUN"
echo "[WATCH] tail -n 40 -f '$RUN/auto_oom.log'"
echo "[RESUME] RUN='$RUN' GPUS='2,3' EPOCHS=20 INIT_CKPT='$INIT_CKPT' TRAINING_SUBSET='$TASK/population.json' bash scripts/run_dynamic_all_pt.sh"
