#!/usr/bin/env bash
# Full current PT population. Run again with the same RUN to resume.
set -Eeuo pipefail
BASE=${BASE:-/home/dataset-local/data_local/wuzheyu}
PROJECT="$BASE/projects/MultiFlowDock"
PYTHON="$BASE/envs/docking/bin/python"
GPUS=${GPUS:-2,3}
EPOCHS=${EPOCHS:-100}
ALLOW_WORLD_SIZE_TRANSITION=${ALLOW_WORLD_SIZE_TRANSITION:-0}
ALLOW_GLOBAL_BATCH_CHANGE=${ALLOW_GLOBAL_BATCH_CHANGE:-0}
STOP_AT=${STOP_AT:-}
RUN=${RUN:-"$BASE/outputs/dynamic_all_pt_$(date +%Y%m%d_%H%M%S)_$$"}
for name in launcher.log auto_oom.log auto_oom_state.json auto_oom_attempts \
  oom_quarantine_sample_uids.txt activation_cpu_offload_sample_uids.txt \
  oom_quarantine_events.jsonl; do
  if [[ -e "${RUN}.${name}" || -L "${RUN}.${name}" ]]; then
    echo "[LEGACY_SIDECAR_NOT_MIGRATED] ${RUN}.${name}; stop and migrate this run before resuming" >&2
    exit 1
  fi
done
mkdir -p "$BASE/outputs"
mkdir -p "$RUN"
LOG="$RUN/launcher.log"
exec > >(tee -a "$LOG") 2>&1
trap 'rc=$?; printf "[PREFLIGHT_FAILED] line=%s exit=%s command=%s\n[LOG] %s\n" "$LINENO" "$rc" "$BASH_COMMAND" "$LOG"; exit "$rc"' ERR
echo "[START] $(date -Is)"
echo "[RUN] $RUN"
echo "[LOG] $LOG"
require_file() { if [[ ! -f "$1" ]]; then echo "[MISSING_FILE] $1"; return 1; fi; }
require_file "$PYTHON"
require_file "$PROJECT/scripts/train_dynamic_v2.py"
require_file "$PROJECT/scripts/run_dynamic_v2_auto_oom.py"
cd "$PROJECT"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$PROJECT:$BASE/software/equiformer_v3_python_deps/pyg_2_6_1:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$BASE/envs/docking/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export CUDA_VISIBLE_DEVICES="$GPUS"
export BASE RUN EPOCHS

INIT_CKPT=${INIT_CKPT:-"$BASE/outputs/ckpt/denoiser/independent427_20260919_trunk01_dynamic23_dynamic/denoiser__denoiser-only__interrupt__step8328.pt"}
require_file "$INIT_CKPT"
ROOTS=(
  "$BASE/datasets/cache/CoFlowDock_APObind_v3_PT_V2_manifest5_fullflex_20260902/pt_v2"
  "$BASE/datasets/cache/CoFlowDock_Apo2Mol_PT_V2_manifest5_fullflex_20260902/pt_v2"
  "$BASE/datasets/cache/static_trunk_eval427_successful_v1/pdbbind_original"
  "$BASE/datasets/cache/static_trunk_eval427_successful_v1/pdbbind_repair"
  "$BASE/datasets/cache/static_trunk_eval427_successful_v1/posebusters"
)
TRAINING_SUBSET=${TRAINING_SUBSET:-}
MAX_STEPS=${MAX_STEPS:-0}
INHERIT_OOM_STATE_FROM=${INHERIT_OOM_STATE_FROM:-}
if [[ -n "$TRAINING_SUBSET" ]]; then
  require_file "$TRAINING_SUBSET"
  mapfile -t ROOTS < <("$PYTHON" - "$TRAINING_SUBSET" <<'PY'
import json, sys
for root in json.load(open(sys.argv[1]))['roots']:
    print(root['path'])
PY
  )
  (( ${#ROOTS[@]} > 0 ))
fi
export TRAINING_SUBSET
for root in "${ROOTS[@]}"; do
  echo "[CHECK_PT] $root"
  require_file "$root/root_manifest.json"
done

# Discover only the installed pinned upstream checkout, never guess a new path.
EQUIFORMER_ROOT=$("$PYTHON" - <<'PY'
import json, os, sys
from pathlib import Path
from scripts.train_dynamic_v2 import _activate_upstream
base = Path(os.environ['BASE'])
explicit = os.environ.get('EQUIFORMER_ROOT')
candidates = []
if explicit:
    candidates.append(Path(explicit))
for config in (
    base/'outputs/independent427_20260919_trunk01_dynamic23_dynamic/run_config.json',
    base/'outputs/newserver_dynamic_train_smoke_20260921_215733/run_config.json',
):
    if config.is_file():
        try:
            value = json.loads(config.read_text()).get('args', {}).get('equiformer_root')
        except (OSError, ValueError):
            value = None
        if value:
            candidates.append(Path(value))
software = base/'software'
candidates.append(software/'equiformer_v3_upstream')
if software.is_dir():
    candidates.extend(marker.parent for marker in software.rglob('PINNED_UPSTREAM_COMMIT.txt'))
    candidates.extend(path.parents[2] for path in software.rglob('experimental/models/equiformer_v3'))
seen, errors = set(), []
for path in candidates:
    path = path.resolve()
    if path in seen:
        continue
    seen.add(path)
    if not (path/'experimental/models/equiformer_v3').is_dir():
        continue
    try:
        _activate_upstream(path)
    except RuntimeError as exc:
        errors.append(f'{path}: {exc}')
        continue
    print(path.resolve())
    break
else:
    print('[EQUIFORMER_CANDIDATES_REJECTED] ' + ' | '.join(errors), file=sys.stderr)
    raise RuntimeError('PINNED_EQUIFORMER_NOT_FOUND: set EQUIFORMER_ROOT to the verified installed checkout')
PY
)
echo "[EQUIFORMER] $EQUIFORMER_ROOT"

"$PYTHON" - "${ROOTS[@]}" <<'PY'
import json, os, sys
from pathlib import Path
total = 0
for root in map(Path, sys.argv[1:]):
    data = json.loads((root/'root_manifest.json').read_text())
    n = len(data['samples'])
    if not n:
        raise RuntimeError(f'EMPTY_PT_ROOT:{root}')
    total += n
    print(f'[PT_COUNT] {n} {root}', flush=True)
if os.environ['TRAINING_SUBSET']:
    from multiflowdock.dynamic_v2.subset import load_subset
    selected = load_subset(os.environ['TRAINING_SUBSET'], sys.argv[1:], 'train')
    print(f'[PT_TOTAL] selected={len(selected)} physical_rows={total}; root-bound full training selection', flush=True)
else:
    print(f'[PT_TOTAL] {total}; reference inventory=35252; counts are manifest rows, not cross-dataset deduplication', flush=True)
if int(os.environ['EPOCHS']) < 1:
    raise ValueError('EPOCHS_MUST_BE_POSITIVE')
PY

IFS=, read -ra DEVICES <<< "$GPUS"
WORLD=${#DEVICES[@]}
if (( WORLD != 2 && WORLD != 3 && WORLD != 4 )); then echo '[ERROR] Expected 2, 3 or 4 GPUs'; exit 1; fi
if (( $(printf '%s\n' "${DEVICES[@]}" | sort -u | wc -l) != WORLD )); then echo '[ERROR] Duplicate GPU'; exit 1; fi
if [[ "$ALLOW_WORLD_SIZE_TRANSITION" != 0 && "$ALLOW_WORLD_SIZE_TRANSITION" != 1 ]]; then
  echo '[ERROR] ALLOW_WORLD_SIZE_TRANSITION must be 0 or 1'; exit 1
fi
if [[ "$ALLOW_GLOBAL_BATCH_CHANGE" != 0 && "$ALLOW_GLOBAL_BATCH_CHANGE" != 1 ]]; then
  echo '[ERROR] ALLOW_GLOBAL_BATCH_CHANGE must be 0 or 1'; exit 1
fi
if (( WORLD == 3 && ALLOW_GLOBAL_BATCH_CHANGE != 1 )); then
  echo '[ERROR] Three GPUs use global batch 3; explicitly set ALLOW_GLOBAL_BATCH_CHANGE=1'; exit 1
fi
ACCUM=$((4 / WORLD))
GLOBAL_BATCH=$((WORLD * ACCUM))
for gpu in "${DEVICES[@]}"; do
  USED=$(nvidia-smi -i "$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
  echo "[GPU] $gpu used_MiB=$USED"
  if (( USED > 1000 )); then echo "[GPU_BUSY] $gpu; no training started"; exit 1; fi
done
"$PYTHON" -m py_compile scripts/train_dynamic_v2.py scripts/run_dynamic_v2_auto_oom.py
ARGS=()
for root in "${ROOTS[@]}"; do ARGS+=(--pt-root "$root"); done
if [[ -n "$TRAINING_SUBSET" ]]; then ARGS+=(--subset-file "$TRAINING_SUBSET"); fi
WRAPPER_ARGS=()
if [[ -n "$INHERIT_OOM_STATE_FROM" ]]; then
  WRAPPER_ARGS+=(--inherit-oom-state-from "$INHERIT_OOM_STATE_FROM")
fi
STOP_ARGS=()
if [[ -n "$STOP_AT" ]]; then STOP_ARGS+=(--stop-at "$STOP_AT"); fi
echo "[MODE] Dynamic only, true pocket, six FM losses=1; auxiliary losses=0; BF16; checkpointing=1"
echo "[BUDGET] epochs=$EPOCHS natural full passes, max_steps=$MAX_STEPS (positive=smoke only); GPUs=$GPUS; batch/rank=1; accumulation=$ACCUM; global_batch=$GLOBAL_BATCH"
echo "[WORLD_TRANSITION] allowed=$ALLOW_WORLD_SIZE_TRANSITION; global_batch_change_allowed=$ALLOW_GLOBAL_BATCH_CHANGE; stop_at=${STOP_AT:-none}"
echo "[POLICY] startup_mixture_v1; apo_near_v1; best_legal_reachable_v1; seed=20260912"
if [[ -f "$RUN/recovery/training_state_latest.pt" ]]; then
  echo "[RESUME_STATE] $RUN/recovery/training_state_latest.pt; model and optimizer restored; position converted only on an explicitly allowed world-size transition"
else
  echo "[INIT] $INIT_CKPT; fresh optimizer for new population"
fi
echo "[OOM] localized sample offload first; repeated sample OOM logged and temporarily quarantined"

COMMAND=("$PYTHON" scripts/run_dynamic_v2_auto_oom.py \
  --outdir "$RUN" --resume-existing 1 --sidecars-inside-run 1 --recovery-save-every-steps 100 "${WRAPPER_ARGS[@]}" -- \
  "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$WORLD" \
  scripts/train_dynamic_v2.py "${ARGS[@]}" \
  --equiformer-root "$EQUIFORMER_ROOT" \
  --outdir "$RUN" --allow-precreated-run 1 --component-checkpoint-root "$BASE/outputs/ckpt" \
  --init-checkpoint "$INIT_CKPT" --epochs "$EPOCHS" --max-steps "$MAX_STEPS" \
  --batch-size 1 --grad-accum-steps "$ACCUM" --allow-world-size-transition "$ALLOW_WORLD_SIZE_TRANSITION" \
  --allow-global-batch-change "$ALLOW_GLOBAL_BATCH_CHANGE" \
  "${STOP_ARGS[@]}" \
  --num-workers 2 --prefetch-factor 2 --cpu-threads 4 \
  --activation-checkpointing 1 --activation-cpu-offload 0 \
  --lr 0.0001 --weight-decay 0.01 --grad-clip 1.0 --coordinate-aux-weight 0.0 \
  --time-sampling-policy startup_mixture_v1 --protein-source-policy apo_near_v1 \
  --ligand-endpoint-target-policy best_legal_reachable_v1 --seed 20260912 \
  --save-every-steps 10000 --recovery-save-every-steps 100)
if [[ "${FOREGROUND:-0}" == 1 ]]; then
  "${COMMAND[@]}"
  exit $?
fi
nohup "${COMMAND[@]}" >> "$LOG" 2>&1 < /dev/null &
PID=$!
echo "[PID] $PID"
echo "[WATCH] tail -n 40 -f $LOG"
echo "[STOP] kill -TERM $PID"
echo "[RESUME] RUN='$RUN' GPUS='$GPUS' EPOCHS='$EPOCHS' INIT_CKPT='$INIT_CKPT' TRAINING_SUBSET='$TRAINING_SUBSET' MAX_STEPS='$MAX_STEPS' ALLOW_WORLD_SIZE_TRANSITION='$ALLOW_WORLD_SIZE_TRANSITION' ALLOW_GLOBAL_BATCH_CHANGE='$ALLOW_GLOBAL_BATCH_CHANGE' bash scripts/run_dynamic_all_pt.sh"
echo "[CHECKPOINTS] $BASE/outputs/ckpt/denoiser/$(basename "$RUN")"
