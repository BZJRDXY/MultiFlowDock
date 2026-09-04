#!/usr/bin/env bash
set -euo pipefail

# Resume the current two-dataset RAW -> AIDocking V2 production publication.
# Historical paths stay explicit inputs only while creating a new APObind
# workspace.  Once frozen, all continuation inputs come from that workspace;
# this script performs no repair11/full2936 discovery or basename guessing.

: "${APO2MOL_WORKSPACE:?set APO2MOL_WORKSPACE to the frozen Apo2Mol workspace}"
: "${APOBIND_WORKSPACE:?set APOBIND_WORKSPACE to the new or already frozen APObind workspace}"

MFD_BASE=${MFD_BASE:-/home/dataset-local/data_local/wuzheyu}
PROJECT=${PROJECT:-$MFD_BASE/projects/MultiFlowDock}
PYTHON=${PYTHON:-$MFD_BASE/envs/docking/bin/python}
RAW_APO2MOL=${RAW_APO2MOL:-$MFD_BASE/datasets/raw/Apo2Mo}
RAW_APOBIND=${RAW_APOBIND:-$MFD_BASE/datasets/raw/apobind_v3/v2019-other-PL}
APO2MOL_RELEASE=${APO2MOL_RELEASE:-Apo2Mo_LOCAL_RAW_SNAPSHOT_20260804_CANDIDATE}
APOBIND_RELEASE=${APOBIND_RELEASE:-APObind_v3_v2019-other-PL_RAW_SNAPSHOT_20260804}
MFD_CPU_WORKERS=${MFD_CPU_WORKERS:-24}
MFD_PROGRESS_EVERY=${MFD_PROGRESS_EVERY:-250}
MFD_SAMPLE_TIMEOUT_SEC=${MFD_SAMPLE_TIMEOUT_SEC:-900}
MFD_RECOVER_INCOMPLETE=${MFD_RECOVER_INCOMPLETE:-1}

STAMP=$(date +%Y%m%d_%H%M%S)
AUTHORITY_BUNDLE=${AUTHORITY_BUNDLE:-$MFD_BASE/outputs/apobind_authority_materialized_$STAMP}
RUN_LOG=${RUN_LOG:-$MFD_BASE/datasets/aigen_doocking/raw_to_aidocking_resume_$STAMP.log}

export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export OMP_THREAD_LIMIT=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "$PROJECT"
exec > >(tee "$RUN_LOG") 2>&1

echo "========== PREFLIGHT =========="
date -Is
printf '[PROJECT] %s\n' "$PROJECT"
printf '[PYTHON] %s\n' "$PYTHON"
printf '[APO2MOL_WORKSPACE] %s\n' "$APO2MOL_WORKSPACE"
printf '[APOBIND_WORKSPACE] %s\n' "$APOBIND_WORKSPACE"
printf '[AUTHORITY_SOURCE] %s\n' "${APOBIND_AUTHORITY_SOURCE_DIR:-<frozen-workspace>}"
printf '[AUTHORITY_EXPECTED_SHA256] %s\n' "${APOBIND_AUTHORITY_SOURCE_SHA256:-<frozen-workspace>}"
printf '[AUTHORITY_BUNDLE] %s\n' "$AUTHORITY_BUNDLE"
printf '[WORKERS] %s\n' "$MFD_CPU_WORKERS"
printf '[RECOVER_INCOMPLETE] %s\n' "$MFD_RECOVER_INCOMPLETE"

test -x "$PYTHON"
test -d "$RAW_APO2MOL"
test -d "$RAW_APOBIND"
test -f "$APO2MOL_WORKSPACE/production_workspace_manifest.json"
if [ "$MFD_RECOVER_INCOMPLETE" != 0 ] && [ "$MFD_RECOVER_INCOMPLETE" != 1 ]; then
    echo "[FATAL] MFD_RECOVER_INCOMPLETE must be 0 or 1"
    exit 20
fi

"$PYTHON" -m compileall -q multiflowdock scripts tools
echo "[COMPILE_PASS]"

if [ -f "$APOBIND_WORKSPACE/production_workspace_manifest.json" ]; then
    test -f "$APOBIND_WORKSPACE/provenance/selection/production_samples.jsonl"
    test -f "$APOBIND_WORKSPACE/provenance/authority/authority_manifest.jsonl"
"$PYTHON" - "$APOBIND_WORKSPACE" <<'PY'
import json
import sys
from pathlib import Path

from multiflowdock.data_v2.production_workspace import (
    PRODUCTION_SELECTION_PROTOCOL,
)

root = Path(sys.argv[1]).resolve()
manifest = json.loads(
    (root / "production_workspace_manifest.json").read_text(encoding="utf-8")
)
if manifest.get("status") != "FROZEN" or manifest.get("dataset") != "apobind":
    raise RuntimeError(f"APOBIND_WORKSPACE_NOT_FROZEN:{root}")
if manifest.get("selection_protocol") != PRODUCTION_SELECTION_PROTOCOL:
    raise RuntimeError(
        "APOBIND_WORKSPACE_SELECTION_PROTOCOL_STALE:"
        f"actual={manifest.get('selection_protocol', '<missing>')}:"
        f"expected={PRODUCTION_SELECTION_PROTOCOL}. "
        "Run tools/revise_data_v2_production_selection.py before resuming."
    )
print(
    "[APOBIND_FROZEN_WORKSPACE_REUSED] "
    f"selected={manifest.get('n_selected')} root={root}",
    flush=True,
)
PY
else
    if [ -e "$APOBIND_WORKSPACE" ]; then
        echo "[FATAL] APObind path exists but is not a frozen workspace: $APOBIND_WORKSPACE"
        exit 21
    fi
    : "${APOBIND_AUTHORITY_SOURCE_DIR:?required when creating a new APObind workspace}"
    : "${APOBIND_AUTHORITY_SOURCE_SHA256:?required when creating a new APObind workspace}"
    : "${APOBIND_RELOCATION_ROOTS:?required when creating a new APObind workspace}"
    test -f "$APOBIND_AUTHORITY_SOURCE_DIR/authority_manifest.jsonl"
    test -f "$APOBIND_AUTHORITY_SOURCE_DIR/summary.json"
    test -f "$APOBIND_AUTHORITY_SOURCE_DIR/evidence_hashes.json"
    if [ -e "$AUTHORITY_BUNDLE" ]; then
        echo "[FATAL] authority bundle target already exists: $AUTHORITY_BUNDLE"
        exit 22
    fi

    IFS=':' read -r -a relocation_roots <<< "$APOBIND_RELOCATION_ROOTS"
    relocation_args=()
    for root in "${relocation_roots[@]}"; do
        if [ -z "$root" ] || [ ! -d "$root" ]; then
            echo "[FATAL] invalid relocation root: $root"
            exit 23
        fi
        relocation_args+=(--relocation-root "$root")
    done

    echo "========== MATERIALIZE APOBIND AUTHORITY =========="
    "$PYTHON" tools/materialize_data_v2_authority_bundle.py \
        --authority-manifest \
            "$APOBIND_AUTHORITY_SOURCE_DIR/authority_manifest.jsonl" \
        --summary "$APOBIND_AUTHORITY_SOURCE_DIR/summary.json" \
        --evidence-hashes "$APOBIND_AUTHORITY_SOURCE_DIR/evidence_hashes.json" \
        --expected-authority-sha256 "$APOBIND_AUTHORITY_SOURCE_SHA256" \
        --output-root "$AUTHORITY_BUNDLE" \
        --raw-root "$RAW_APOBIND" \
        --progress-every 100 \
        "${relocation_args[@]}"

    echo "========== PREPARE APOBIND WORKSPACE =========="
    "$PYTHON" tools/prepare_data_v2_production_workspace.py \
        --dataset apobind \
        --release "$APOBIND_RELEASE" \
        --raw-root "$RAW_APOBIND" \
        --dataset-root "$APOBIND_WORKSPACE" \
        --authority-manifest "$AUTHORITY_BUNDLE/authority_manifest.jsonl" \
        --authority-trust-manifest \
            "$AUTHORITY_BUNDLE/authority_merge_manifest.json" \
        --move-evidence-source "apobind_authority=$AUTHORITY_BUNDLE" \
        --workers "$MFD_CPU_WORKERS" \
        --progress-every 500 \
        --expected-discovered 17652 \
        --expected-authority-selected 2883
fi

recover_args=()
if [ "$MFD_RECOVER_INCOMPLETE" = 1 ]; then
    recover_args+=(--recover-incomplete)
fi

echo "========== BUILD/RESUME APO2MOL AIDOCKING V2 =========="
"$PYTHON" scripts/build_coflowdock_data_v2.py build-aidocking \
    --publication-scope production \
    --raw-root "$RAW_APO2MOL" \
    --dataset apo2mol \
    --release "$APO2MOL_RELEASE" \
    --output-root "$APO2MOL_WORKSPACE" \
    --aidocking-root "$APO2MOL_WORKSPACE/aidocking_v2" \
    --fixed-sample-manifest \
        "$APO2MOL_WORKSPACE/provenance/selection/production_samples.jsonl" \
    --workers "$MFD_CPU_WORKERS" \
    --progress-every "$MFD_PROGRESS_EVERY" \
    --sample-timeout-sec "$MFD_SAMPLE_TIMEOUT_SEC" \
    --supervisor-poll-sec 2 \
    --terminate-grace-sec 10 \
    --max-tasks-per-worker 250 \
    "${recover_args[@]}"

echo "========== BUILD/RESUME APOBIND AIDOCKING V2 =========="
"$PYTHON" scripts/build_coflowdock_data_v2.py build-aidocking \
    --publication-scope production \
    --raw-root "$RAW_APOBIND" \
    --dataset apobind \
    --release "$APOBIND_RELEASE" \
    --output-root "$APOBIND_WORKSPACE" \
    --aidocking-root "$APOBIND_WORKSPACE/aidocking_v2" \
    --fixed-sample-manifest \
        "$APOBIND_WORKSPACE/provenance/selection/production_samples.jsonl" \
    --ligand-authority-manifest \
        "$APOBIND_WORKSPACE/provenance/authority/authority_manifest.jsonl" \
    --workers "$MFD_CPU_WORKERS" \
    --progress-every "$MFD_PROGRESS_EVERY" \
    --sample-timeout-sec "$MFD_SAMPLE_TIMEOUT_SEC" \
    --supervisor-poll-sec 2 \
    --terminate-grace-sec 10 \
    --max-tasks-per-worker 250 \
    "${recover_args[@]}"

echo "========== VERIFY =========="
"$PYTHON" scripts/build_coflowdock_data_v2.py verify \
    --publication-scope production \
    --output-root "$APO2MOL_WORKSPACE" \
    --aidocking-root "$APO2MOL_WORKSPACE/aidocking_v2"
"$PYTHON" scripts/build_coflowdock_data_v2.py verify \
    --publication-scope production \
    --output-root "$APOBIND_WORKSPACE" \
    --aidocking-root "$APOBIND_WORKSPACE/aidocking_v2"

mkdir -p "$APO2MOL_WORKSPACE/provenance/run_logs"
mkdir -p "$APOBIND_WORKSPACE/provenance/run_logs"
cp -- "$RUN_LOG" \
    "$APO2MOL_WORKSPACE/provenance/run_logs/raw_to_aidocking_resume.log"
cp -- "$RUN_LOG" \
    "$APOBIND_WORKSPACE/provenance/run_logs/raw_to_aidocking_resume.log"

echo "========== RAW_TO_AIDOCKING_FULL_PASS =========="
printf '[APO2MOL_ROOT] %s\n' "$APO2MOL_WORKSPACE"
printf '[APOBIND_ROOT] %s\n' "$APOBIND_WORKSPACE"
printf '[RUN_LOG] %s\n' "$RUN_LOG"
sha256sum \
    "$APO2MOL_WORKSPACE/aidocking_v2/root_manifest.json" \
    "$APOBIND_WORKSPACE/aidocking_v2/root_manifest.json"
