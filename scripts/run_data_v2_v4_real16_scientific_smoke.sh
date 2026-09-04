#!/usr/bin/env bash
# Fresh bounded RAW -> AIDocking V2 -> PT V2 build followed by the complete
# read-only scientific contract audit. All artifacts stay below wuzheyu/outputs.

set -euo pipefail

PROJECT=${PROJECT:-/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock}
PYTHON=${PYTHON:-/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python}
RAW_ROOT=${RAW_ROOT:-/home/dataset-local/data_local/wuzheyu/datasets/raw/Apo2Mo}
ESM_MODEL=${ESM_MODEL:-/home/dataset-local/data_local/wuzheyu/software/esm/esm2_t33_650M_UR50D.pt}
SOURCE_RUN=${SOURCE_RUN:-/home/dataset-local/data_local/wuzheyu/outputs/data_v2_apo2mol_real16_mappingfix_20260804_181124}
RELEASE=${RELEASE:-Apo2Mo_LOCAL_RAW_SNAPSHOT_20260804_CANDIDATE}
MFD_CPU_WORKERS=${MFD_CPU_WORKERS:-24}
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
STAMP=${STAMP:-$(date +%Y%m%d_%H%M%S)}
RUN_DIR=${RUN_DIR:-/home/dataset-local/data_local/wuzheyu/outputs/data_v2_apo2mol_real16_v4_scientific_${STAMP}}

export PROJECT PYTHON RAW_ROOT ESM_MODEL SOURCE_RUN RELEASE
export MFD_CPU_WORKERS CUDA_VISIBLE_DEVICES
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
# The audit uses sample-level workers. Keep each worker single-threaded so the
# total CPU budget is 24 rather than 24 x an implicit BLAS/OpenMP pool.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

if [[ "$MFD_CPU_WORKERS" -lt 1 || "$MFD_CPU_WORKERS" -gt 24 ]]; then
    echo "[FATAL] MFD_CPU_WORKERS must be in [1,24]"
    exit 2
fi

SOURCE_MANIFEST="$SOURCE_RUN/aidocking_v2/root_manifest.json"
FIXED_MANIFEST="$RUN_DIR/fixed_real16.jsonl"
BUILD_LOG="$RUN_DIR/build.log"
AUDIT_LOG="$RUN_DIR/scientific_audit.log"
AUDIT_DIR="$RUN_DIR/scientific_audit"
EVIDENCE_DIR="$RUN_DIR/evidence_bundle"
ARCHIVE="${RUN_DIR}_evidence.tar.gz"
SHA_FILE="${ARCHIVE}.sha256"

for required in "$PROJECT" "$PYTHON" "$RAW_ROOT" "$ESM_MODEL" "$SOURCE_MANIFEST"; do
    if [[ ! -e "$required" ]]; then
        echo "[FATAL] missing required path: $required"
        exit 2
    fi
done
if [[ -e "$RUN_DIR" ]]; then
    echo "[FATAL] RUN_DIR already exists: $RUN_DIR"
    exit 2
fi

mkdir -p "$RUN_DIR"
cd "$PROJECT"

echo "========== PREFLIGHT ==========" | tee "$RUN_DIR/run.log"
date -Is | tee -a "$RUN_DIR/run.log"
echo "PROJECT=$PROJECT" | tee -a "$RUN_DIR/run.log"
echo "RUN_DIR=$RUN_DIR" | tee -a "$RUN_DIR/run.log"
echo "MFD_CPU_WORKERS=$MFD_CPU_WORKERS" | tee -a "$RUN_DIR/run.log"
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES" | tee -a "$RUN_DIR/run.log"

"$PYTHON" -m compileall -q multiflowdock scripts tools tests
echo "[COMPILE_PASS]" | tee -a "$RUN_DIR/run.log"

if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
    "$PYTHON" -m pytest -q \
        tests/data_v2 \
        tests/data_v2_candidate/test_apobind_authority_sources.py \
        2>&1 | tee "$RUN_DIR/tests.log"
    echo "[TESTS_RUN_PASS]" | tee -a "$RUN_DIR/run.log"
else
    echo "[TESTS_NOT_RUN_MISSING_DEPENDENCY] pytest" \
        | tee "$RUN_DIR/tests.log" \
        | tee -a "$RUN_DIR/run.log"
fi

"$PYTHON" - "$SOURCE_MANIFEST" "$FIXED_MANIFEST" <<'PY'
import json
import sys
from pathlib import Path

source = Path(sys.argv[1])
destination = Path(sys.argv[2])
payload = json.loads(source.read_text(encoding="utf-8"))
rows = payload.get("samples", [])
raw_ids = [str(row["raw_sample_id"]) for row in rows]
if len(raw_ids) != 16 or len(set(raw_ids)) != 16:
    raise RuntimeError(
        f"EXPECTED_EXACTLY_16_UNIQUE_SOURCE_IDS: actual={len(raw_ids)}"
    )
destination.write_text(
    "".join(
        json.dumps({"raw_sample_id": raw_id}, sort_keys=True) + "\n"
        for raw_id in raw_ids
    ),
    encoding="utf-8",
)
print(f"[FIXED_MANIFEST_READY] n={len(raw_ids)} path={destination}")
PY

echo "========== FRESH V4 BUILD ==========" | tee -a "$RUN_DIR/run.log"
"$PYTHON" scripts/build_coflowdock_data_v2.py all \
    --raw-root "$RAW_ROOT" \
    --dataset apo2mol \
    --release "$RELEASE" \
    --output-root "$RUN_DIR" \
    --fixed-sample-manifest "$FIXED_MANIFEST" \
    --profile generator_training \
    --esm-model-path "$ESM_MODEL" \
    --esm-device cuda \
    2>&1 | tee "$BUILD_LOG"

echo "========== V4 NAME CONTRACT ==========" | tee -a "$RUN_DIR/run.log"
"$PYTHON" - "$RUN_DIR" <<'PY' | tee -a "$RUN_DIR/run.log"
import json
import sys
from pathlib import Path

run_dir = Path(sys.argv[1])
for root_name, expected_contract in (
    ("aidocking_v2", "coflowdock-aidocking-v2-manifest-6"),
    ("pt_v2", "coflowdock-pt-v2-manifest-4"),
):
    root = run_dir / root_name
    manifest = json.loads((root / "root_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("contract_version") != expected_contract:
        raise RuntimeError(
            f"CONTRACT_MISMATCH:{root_name}:{manifest.get('contract_version')}"
        )
    rows = manifest.get("samples", [])
    for row in rows:
        raw_id = str(row["raw_sample_id"])
        if str(row.get("sample_directory", "")) != raw_id:
            raise RuntimeError(f"SAMPLE_DIRECTORY_BINDING_MISMATCH:{raw_id}")
        if not (root / "samples" / raw_id).is_dir():
            raise RuntimeError(f"RAW_NAMED_SAMPLE_DIRECTORY_MISSING:{raw_id}")
    print(f"[V4_NAME_CONTRACT_PASS] root={root_name} n={len(rows)}")
PY

echo "========== SCIENTIFIC AUDIT ==========" | tee -a "$RUN_DIR/run.log"
set +e
"$PYTHON" tools/audit_data_v2_scientific_contract.py \
    --pt-root "$RUN_DIR/pt_v2" \
    --output-dir "$AUDIT_DIR" \
    --fixed-sample-manifest "$FIXED_MANIFEST" \
    --workers "$MFD_CPU_WORKERS" \
    2>&1 | tee "$AUDIT_LOG"
AUDIT_RC=${PIPESTATUS[0]}
set -e

echo "========== COMPLETE ==========" | tee -a "$RUN_DIR/run.log"
echo "[AUDIT_RC] $AUDIT_RC" | tee -a "$RUN_DIR/run.log"
echo "[RUN_DIR] $RUN_DIR" | tee -a "$RUN_DIR/run.log"
echo "[ARCHIVE] $ARCHIVE" | tee -a "$RUN_DIR/run.log"
echo "[SHA256] $SHA_FILE" | tee -a "$RUN_DIR/run.log"

mkdir -p "$EVIDENCE_DIR"
cp -- "$RUN_DIR/run.log" "$EVIDENCE_DIR/run.log"
cp -- "$RUN_DIR/tests.log" "$EVIDENCE_DIR/tests.log"
cp -- "$BUILD_LOG" "$EVIDENCE_DIR/build.log"
cp -- "$AUDIT_LOG" "$EVIDENCE_DIR/scientific_audit.log"
cp -- "$FIXED_MANIFEST" "$EVIDENCE_DIR/fixed_real16.jsonl"
cp -- "$RUN_DIR/aidocking_v2/root_manifest.json" \
    "$EVIDENCE_DIR/aidocking_root_manifest.json"
cp -- "$RUN_DIR/pt_v2/root_manifest.json" \
    "$EVIDENCE_DIR/pt_root_manifest.json"
cp -R -- "$AUDIT_DIR" "$EVIDENCE_DIR/scientific_audit"

"$PYTHON" - "$RUN_DIR" "$AUDIT_RC" <<'PY'
import json
import platform
import sys
from pathlib import Path

run_dir = Path(sys.argv[1])
payload = {
    "audit_rc": int(sys.argv[2]),
    "python": sys.version,
    "platform": platform.platform(),
}
(run_dir / "evidence_bundle" / "final_status.json").write_text(
    json.dumps(payload, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
PY

tar -C "$RUN_DIR" -czf "$ARCHIVE" evidence_bundle
sha256sum "$ARCHIVE" > "$SHA_FILE"

ls -lh "$ARCHIVE" "$SHA_FILE"
cat "$SHA_FILE"

exit "$AUDIT_RC"
