#!/usr/bin/env bash
set -euo pipefail
BASE=/home/dataset-local/data_local/wuzheyu
PROJECT="$BASE/projects/MultiFlowDock"
ENV_DIR="$BASE/envs/docking"
ROOT="$BASE/datasets/raw/test/PoseBustersV2/experimental_apo_holo"
DISCOVERY="$ROOT/discovery_20260916_110254_1054974"
STAMP=$(date +%Y%m%d_%H%M%S)_$$
RUN="$ROOT/validation_$STAMP"
LOG="$BASE/outputs/posebusters_apo_validation_$STAMP.launcher.log"
EVIDENCE="$BASE/outputs/posebusters_apo_validation_${STAMP}_evidence.tar.gz"
mkdir -p "$BASE/outputs"
exec > >(tee "$LOG") 2>&1
finish() {
    rc=$?
    trap - EXIT
    if [[ -d "$RUN" ]]; then
        tar --exclude='candidate_mmcif' -czf "$EVIDENCE" -C "$ROOT" "$(basename "$RUN")" || true
        echo "[EVIDENCE] $EVIDENCE"
    fi
    echo "[EXIT_CODE] $rc"
    echo "[LOG] $LOG"
    exit "$rc"
}
trap finish EXIT
cd "$PROJECT"
test -f "$DISCOVERY/posebusters_targets.jsonl"
test -f "$DISCOVERY/discovery/apo_candidates.jsonl"
export PYTHONPATH="$PROJECT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
REUSE=()
# Only completed prior 363 cache, never the active expansion's directory.
CACHE="$BASE/datasets/raw/test/PDBbind_2020_timesplit/experimental_apo_holo/selection_repair_20260916_091802_1052953/candidate_mmcif"
if [[ -d "$CACHE" ]]; then REUSE+=(--reuse-mmcif-dir "$CACHE"); fi
echo "[RUN] $RUN"
echo '[MODE] PB308 only; 4 CPU/network workers; no GPU/Boltz; <=20 new entries per target'
LD_LIBRARY_PATH="$ENV_DIR/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
"$ENV_DIR/bin/python" tools/run_posebusters_apo_validation.py \
    --discovery-dir "$DISCOVERY" --output-dir "$RUN" \
    --workers 4 --max-entries-per-target 20 "${REUSE[@]}"
