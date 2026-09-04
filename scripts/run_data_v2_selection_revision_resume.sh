#!/usr/bin/env bash
set -euo pipefail

# Generic recovery for a frozen Data V2 workspace whose unpublished AIDocking
# build exposed samples rejected by a newer, stricter production admission gate.
# The revision must be a strict subset and must remove exactly the failed IDs in
# the preserved build report. Existing valid sample directories are reused.

: "${WORKSPACE:?set WORKSPACE to the frozen dataset workspace}"
: "${RAW_ROOT:?set RAW_ROOT to the immutable RAW dataset root}"
: "${DATASET:?set DATASET to the registered dataset adapter name}"
: "${RELEASE:?set RELEASE to the frozen dataset release string}"
: "${EXPECTED_SELECTED:?set EXPECTED_SELECTED after the strict-subset revision}"
: "${EXPECTED_EXCLUDED:?set EXPECTED_EXCLUDED after the strict-subset revision}"

MFD_BASE=${MFD_BASE:-/home/dataset-local/data_local/wuzheyu}
PROJECT=${PROJECT:-$MFD_BASE/projects/MultiFlowDock}
PYTHON=${PYTHON:-$MFD_BASE/envs/docking/bin/python}
MFD_CPU_WORKERS=${MFD_CPU_WORKERS:-24}
MFD_PROGRESS_EVERY=${MFD_PROGRESS_EVERY:-250}
MFD_SAMPLE_TIMEOUT_SEC=${MFD_SAMPLE_TIMEOUT_SEC:-900}
FAILED_BUILD_REPORT=${FAILED_BUILD_REPORT:-$WORKSPACE/aidocking_v2/build_report.json}
AUTHORITY_MANIFEST=${AUTHORITY_MANIFEST:-$WORKSPACE/provenance/authority/authority_manifest.jsonl}
STAMP=$(date +%Y%m%d_%H%M%S)
RUN_LOG=${RUN_LOG:-$WORKSPACE/provenance/run_logs/selection_revision_resume_$STAMP.log}

mkdir -p "$(dirname "$RUN_LOG")"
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
printf '[WORKSPACE] %s\n' "$WORKSPACE"
printf '[RAW_ROOT] %s\n' "$RAW_ROOT"
printf '[DATASET] %s\n' "$DATASET"
printf '[EXPECTED_SELECTED] %s\n' "$EXPECTED_SELECTED"
printf '[EXPECTED_EXCLUDED] %s\n' "$EXPECTED_EXCLUDED"
printf '[FAILED_BUILD_REPORT] %s\n' "$FAILED_BUILD_REPORT"
printf '[WORKERS] %s\n' "$MFD_CPU_WORKERS"

test -x "$PYTHON"
test -d "$RAW_ROOT"
test -f "$WORKSPACE/production_workspace_manifest.json"
"$PYTHON" -m compileall -q multiflowdock scripts tools
echo "[COMPILE_PASS]"

STATE=$("$PYTHON" - "$WORKSPACE" "$EXPECTED_SELECTED" "$EXPECTED_EXCLUDED" <<'PY'
import json
import sys
from pathlib import Path

from multiflowdock.data_v2.production_workspace import PRODUCTION_SELECTION_PROTOCOL

root = Path(sys.argv[1]).resolve()
expected_selected = int(sys.argv[2])
expected_excluded = int(sys.argv[3])
manifest = json.loads(
    (root / "production_workspace_manifest.json").read_text(encoding="utf-8")
)
published = (root / "aidocking_v2" / "root_manifest.json").is_file()
current = (
    manifest.get("selection_protocol") == PRODUCTION_SELECTION_PROTOCOL
    and int(manifest.get("n_selected", -1)) == expected_selected
    and int(manifest.get("n_excluded", -1)) == expected_excluded
)
if published:
    if not current:
        raise RuntimeError("PUBLISHED_ROOT_HAS_NONCURRENT_SELECTION_CONTRACT")
    print("PUBLISHED")
elif current:
    print("CURRENT_UNPUBLISHED")
else:
    print("REVISION_REQUIRED")
PY
)
printf '[WORKSPACE_STATE] %s\n' "$STATE"

if [ "$STATE" = "REVISION_REQUIRED" ]; then
    test -f "$FAILED_BUILD_REPORT"
    echo "========== FREEZE STRICT-SUBSET SELECTION REVISION =========="
    "$PYTHON" tools/revise_data_v2_production_selection.py \
        --dataset-root "$WORKSPACE" \
        --reason \
            "publisher-exposed-lossy-identity-sdf-rows-after-stale-workspace-freeze" \
        --workers "$MFD_CPU_WORKERS" \
        --progress-every 500 \
        --expected-selected "$EXPECTED_SELECTED" \
        --expected-excluded "$EXPECTED_EXCLUDED" \
        --expected-removed-ids-from-build-report "$FAILED_BUILD_REPORT"
fi

SELECTION_MANIFEST=$("$PYTHON" - "$WORKSPACE" <<'PY'
import json
import sys
from pathlib import Path

root = Path(sys.argv[1]).resolve()
manifest = json.loads(
    (root / "production_workspace_manifest.json").read_text(encoding="utf-8")
)
print(root / str(manifest["selection_manifest"]))
PY
)

if [ "$STATE" != "PUBLISHED" ]; then
    echo "========== BUILD/RESUME AIDOCKING V2 =========="
    authority_args=()
    if [ -f "$AUTHORITY_MANIFEST" ]; then
        authority_args+=(--ligand-authority-manifest "$AUTHORITY_MANIFEST")
    fi
    "$PYTHON" scripts/build_coflowdock_data_v2.py build-aidocking \
        --publication-scope production \
        --raw-root "$RAW_ROOT" \
        --dataset "$DATASET" \
        --release "$RELEASE" \
        --output-root "$WORKSPACE" \
        --aidocking-root "$WORKSPACE/aidocking_v2" \
        --fixed-sample-manifest "$SELECTION_MANIFEST" \
        "${authority_args[@]}" \
        --workers "$MFD_CPU_WORKERS" \
        --progress-every "$MFD_PROGRESS_EVERY" \
        --sample-timeout-sec "$MFD_SAMPLE_TIMEOUT_SEC" \
        --supervisor-poll-sec 2 \
        --terminate-grace-sec 10 \
        --max-tasks-per-worker 250 \
        --recover-incomplete
fi

echo "========== FINAL CONTRACT =========="
"$PYTHON" - \
    "$WORKSPACE" \
    "$EXPECTED_SELECTED" \
    "$EXPECTED_EXCLUDED" \
    "$RUN_LOG" <<'PY'
import json
import sys
from pathlib import Path

from multiflowdock.data_v2.production_workspace import (
    PRODUCTION_SELECTION_PROTOCOL,
    load_production_workspace_manifest,
)
from multiflowdock.data_v2_candidate.identity import sha256_file

root = Path(sys.argv[1]).resolve()
expected_selected = int(sys.argv[2])
expected_excluded = int(sys.argv[3])
run_log = Path(sys.argv[4]).resolve()
workspace = load_production_workspace_manifest(root)
aidocking_manifest_path = root / "aidocking_v2" / "root_manifest.json"
aidocking = json.loads(aidocking_manifest_path.read_text(encoding="utf-8"))
selection_path = root / str(workspace["selection_manifest"])
samples_root = root / "aidocking_v2" / "samples"
sample_dir_n = sum(path.is_dir() for path in samples_root.iterdir())
supervisor = dict(aidocking.get("execution_supervisor", {}))

checks = {
    "workspace_selection_protocol_current": (
        workspace.get("selection_protocol") == PRODUCTION_SELECTION_PROTOCOL
    ),
    "workspace_selected_count": int(workspace.get("n_selected", -1))
        == expected_selected,
    "workspace_excluded_count": int(workspace.get("n_excluded", -1))
        == expected_excluded,
    "root_selected_count": int(aidocking.get("n_selected", -1))
        == expected_selected,
    "root_published_count": int(aidocking.get("n_published", -1))
        == expected_selected,
    "root_failed_zero": int(aidocking.get("n_failed", -1)) == 0,
    "sample_directory_count": sample_dir_n == expected_selected,
    "selection_sha256_bound": (
        aidocking.get("fixed_sample_manifest_sha256") == sha256_file(selection_path)
    ),
    "worker_timeouts_zero": int(supervisor.get("timeout_n", -1)) == 0,
    "worker_crashes_zero": int(supervisor.get("worker_crash_n", -1)) == 0,
}
if not all(checks.values()):
    raise RuntimeError(f"FINAL_AIDOCKING_CONTRACT_FAILED:{checks}")
summary = {
    "status": "AIDOCKING_V2_SELECTION_REVISION_RESUME_PASS",
    "dataset": workspace.get("dataset"),
    "selection_revision": workspace.get("selection_revision"),
    "selection_protocol": workspace.get("selection_protocol"),
    "n_selected": expected_selected,
    "n_excluded": expected_excluded,
    "n_published": int(aidocking["n_published"]),
    "root_manifest": str(aidocking_manifest_path),
    "root_manifest_sha256": sha256_file(aidocking_manifest_path),
    "selection_manifest": str(selection_path),
    "selection_manifest_sha256": sha256_file(selection_path),
    "run_log": str(run_log),
    "checks": checks,
}
summary_path = root / "provenance" / "final_aidocking_publication_summary.json"
summary_path.write_text(
    json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
print(f"[SUMMARY] {summary_path}")
PY

echo "========== SELECTION_REVISION_RESUME_PASS =========="
printf '[RUN_LOG] %s\n' "$RUN_LOG"
sha256sum \
    "$WORKSPACE/production_workspace_manifest.json" \
    "$WORKSPACE/aidocking_v2/root_manifest.json" \
    "$WORKSPACE/provenance/final_aidocking_publication_summary.json"
