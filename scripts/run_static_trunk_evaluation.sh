#!/usr/bin/env bash
set -euo pipefail
BASE=${BASE:-/home/dataset-local/data_local/wuzheyu}
PROJECT="$BASE/projects/MultiFlowDock"
PYTHON="$BASE/envs/docking/bin/python"
CHECKPOINT=${CHECKPOINT:-$BASE/outputs/ckpt/trunk/static_trunk_v6c_phase2_recall_safety_cap2048_3epoch_4gpu0123_from_original_E9_20260831_162305/trunk__trunk-only__ckpt_epoch2.pt}
SUBSET_ROOT=${SUBSET_ROOT:-$BASE/datasets/cache/static_trunk_eval427_successful_v1}
RUN=${RUN:-$BASE/outputs/evaluations/static_trunk_eval_$(date +%Y%m%d_%H%M%S)_$$}
GPUS=${GPUS:-0,1,2,3}
CENTER_COMPARISON=${CENTER_COMPARISON:-0}
EXTRA_ARGS=()
if [[ "$CENTER_COMPARISON" == 1 ]]; then EXTRA_ARGS+=(--compare-centers); fi
if [[ ! "$GPUS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then echo '[INVALID_GPUS] use comma-separated GPU indices'; exit 2; fi
IFS=',' read -r -a GPU_IDS <<< "$GPUS"
WORLD_SIZE=${#GPU_IDS[@]}
cd "$PROJECT"
export PYTHONPATH="$PROJECT${PYTHONPATH:+:$PYTHONPATH}" PYTHONUNBUFFERED=1
export LD_LIBRARY_PATH="$BASE/envs/docking/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
test -f "$CHECKPOINT"
mkdir -p "$RUN"
echo "[RUN] $RUN"
echo "[MODE] frozen Trunk; 3 source roots; INPUT_ONLY forward; targets after prediction; GPUs $GPUS; shards=$WORLD_SIZE"
echo "[PT_SUBSET] $SUBSET_ROOT (source PT files must remain available)"
"$PYTHON" tools/publish_successful_pt_subset.py --base "$BASE" --output-root "$SUBSET_ROOT" 2>&1 | tee "$RUN/publication.log"
SOURCES="$SUBSET_ROOT/evaluation_sources.json"
PIDS=()
cleanup() { for pid in "${PIDS[@]}"; do kill -TERM "$pid" 2>/dev/null || true; done; }
trap 'cleanup; exit 143' TERM INT
for rank in "${!GPU_IDS[@]}"; do
    CUDA_VISIBLE_DEVICES=${GPU_IDS[$rank]} "$PYTHON" scripts/evaluate_static_trunk_dynamic_init.py \
        --checkpoint "$CHECKPOINT" --sources "$SOURCES" --output-dir "$RUN" \
        --rank "$rank" --world-size "$WORLD_SIZE" "${EXTRA_ARGS[@]}" > "$RUN/rank_${rank}.log" 2>&1 &
    PIDS+=("$!")
done
failed=0
for pid in "${PIDS[@]}"; do if wait "$pid"; then :; else failed=1; fi; done
merge_rc=0
"$PYTHON" scripts/merge_static_trunk_eval_results.py --output-dir "$RUN" --sources "$SOURCES" || merge_rc=$?
echo "[SUMMARY] $RUN/summary.json"
echo "[FAILURES] $RUN/failures.jsonl"
echo "[RESUME] CENTER_COMPARISON=$CENTER_COMPARISON GPUS=$GPUS RUN=$RUN bash scripts/run_static_trunk_evaluation.sh"
if [[ "$CENTER_COMPARISON" == 1 ]]; then
    tar -czf "${RUN}_evidence.tar.gz" -C "$(dirname "$RUN")" "$(basename "$RUN")"
    echo "[EVIDENCE] ${RUN}_evidence.tar.gz"
fi
if (( failed || merge_rc )); then echo '[EVALUATION_INCOMPLETE_OR_FAILED] inspect summary and rank logs'; exit 2; fi
echo '[EVALUATION_COMPLETE] all expected samples evaluated'
