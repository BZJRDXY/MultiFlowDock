#!/usr/bin/env bash
set -euo pipefail

BASE=${MFD_BASE:-/home/dataset-local/data_local/wuzheyu}
PROJECT=${MFD_PROJECT:-$BASE/projects/MultiFlowDock}
PYTHON=${MFD_PYTHON:-$BASE/envs/docking/bin/python}

AID_APOBIND=${MFD_AID_APOBIND:-$BASE/datasets/aigen_doocking/APObind_v3_AIDocking_V2_full_20260805_191841/aidocking_v2}
AID_APO2MOL=${MFD_AID_APO2MOL:-$BASE/datasets/aigen_doocking/Apo2Mol_AIDocking_V2_roundtrip11_20260805_203105/aidocking_v2}
V7_EVIDENCE=${MFD_V7_EVIDENCE:-$BASE/outputs/pt_v2_preflight_v7_full35104_20260812_120857}
TRUNK=${MFD_TRUNK:-$BASE/outputs/ckpt/trunk/static_trunk_v6c_phase2_recall_safety_cap2048_3epoch_4gpu0123_from_original_E9_20260831_162305/trunk__trunk-only__ckpt_epoch2.pt}
ESM_MODEL=${MFD_ESM_MODEL:-$BASE/software/esm/esm2_t33_650M_UR50D.pt}

STAMP=${MFD_STAMP:-$(date +%Y%m%d_%H%M%S)}
RUN=${MFD_RUN:-$BASE/outputs/pt_v2_schema_v5_mixed128_plus4unsupported_${STAMP}}
REUSE_POSITIVE_RUN=${MFD_REUSE_POSITIVE_RUN:-}
SELECTION=$RUN/selection
EVIDENCE=$RUN/evidence

CHILD_PIDS=()
cleanup_children() {
  local pid
  for pid in "${CHILD_PIDS[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup_children EXIT INT TERM

mkdir -p "$RUN/logs"
cd "$PROJECT"
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

echo "========== MIXED128 + 4 UNSUPPORTED PREFLIGHT =========="
date --iso-8601=seconds
for path in "$PROJECT" "$AID_APOBIND" "$AID_APO2MOL" "$V7_EVIDENCE"; do
  test -d "$path"
  echo "[PASS_DIR] $path"
done
for path in "$PYTHON" "$TRUNK" "$ESM_MODEL"; do
  test -e "$path"
  echo "[PASS_PATH] $path"
done
test -x "$PYTHON"
test ! -e "$SELECTION"
sha256sum "$TRUNK" "$ESM_MODEL" | tee "$RUN/source_hashes.txt"

# Audit provenance only: this snapshot does not redefine historical PT build UIDs.
"$PYTHON" - "$PROJECT" "$RUN/source_code_hashes.json" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

project = Path(sys.argv[1])
files = set()
for directory in ("multiflowdock", "scripts", "tools", "configs"):
    files.update(p for p in (project / directory).rglob("*")
                 if p.is_file() and p.suffix in {".py", ".sh", ".yaml", ".yml"})
rows = [{"path": p.relative_to(project).as_posix(),
         "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in sorted(files, key=lambda p: p.relative_to(project).as_posix())]
encoded = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")
payload = {"scope": "MIXED128_PLUS4_UNSUPPORTED_SOURCE_EVIDENCE_NOT_PRODUCTION_BUILD_UID",
           "source_tree_sha256": hashlib.sha256(encoded).hexdigest(), "files": rows}
Path(sys.argv[2]).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print("[SOURCE_CODE_SHA256]", payload["source_tree_sha256"], flush=True)
PY

"$PYTHON" -m compileall -q multiflowdock scripts tools tests
echo "[COMPILE_PASS]"
"$PYTHON" scripts/check_pt_v2_schema_v5_contract.py \
  2>&1 | tee "$RUN/logs/schema_v5_contract.log"

if "$PYTHON" -c 'import pytest' >/dev/null 2>&1; then
  "$PYTHON" -m pytest -q tests/data_v2 \
    2>&1 | tee "$RUN/logs/tests_data_v2.log"
  echo "[DATA_V2_TESTS_PASS]"
else
  echo "[PYTEST_SKIPPED_UNAVAILABLE] executable schema-v5 contract remains mandatory" \
    | tee "$RUN/logs/tests_data_v2.log"
fi

echo "========== FREEZE MIXED128 + 4 UNSUPPORTED SELECTION =========="
"$PYTHON" tools/prepare_pt_v2_mixed132_manifests.py \
  --v7-evidence-dir "$V7_EVIDENCE" \
  --aidocking-root "$AID_APOBIND" \
  --aidocking-root "$AID_APO2MOL" \
  --output-dir "$SELECTION" \
  2>&1 | tee "$RUN/logs/selection.log"

cat > "$RUN/run_contract.json" <<EOF
{
  "contract": "coflowdock-pt-v2-schema-v5-mixed128-plus4-unsupported-run-v2",
  "run": "$RUN",
  "positive_count": 64,
  "negative_fail_closed_count": 64,
  "seed_unsupported_count": 4,
  "aidocking_roots": ["$AID_APOBIND", "$AID_APO2MOL"],
  "v7_evidence": "$V7_EVIDENCE",
  "frozen_trunk": "$TRUNK",
  "esm_model": "$ESM_MODEL",
  "publication_scope": "audit",
  "full_pt_authorized": false,
  "dynamic_built_or_tested": false
}
EOF

build_positive() {
  local root_index=$1
  local physical_gpu=$2
  local aid_root=$3
  local work=$RUN/positive_root${root_index}
  mkdir -p "$work"
  CUDA_VISIBLE_DEVICES="$physical_gpu" "$PYTHON" \
    scripts/build_coflowdock_data_v2.py build-pt \
    --publication-scope audit \
    --output-root "$work" \
    --aidocking-root "$aid_root" \
    --pt-root "$work/pt_v2" \
    --esm-model-path "$ESM_MODEL" \
    --esm-device cuda \
    --profile generator_training \
    --fixed-sample-manifest "$SELECTION/positive64_root${root_index}.jsonl" \
    --progress-every 4 \
    2>&1 | tee "$RUN/logs/positive_root${root_index}.log"
}

echo "========== BUILD POSITIVE64 =========="
if [[ -n "$REUSE_POSITIVE_RUN" ]]; then
  "$PYTHON" scripts/verify_pt_v2_mixed_positive_reuse.py \
    --source-run "$REUSE_POSITIVE_RUN" --run "$RUN" \
    2>&1 | tee "$RUN/logs/positive_reuse.log"
  for index in 0 1; do
    # Subsequent stages only read these roots; do not copy or rebuild large PTs.
    ln -s "$(realpath "$REUSE_POSITIVE_RUN/positive_root${index}")" \
      "$RUN/positive_root${index}"
  done
else
build_positive 0 0 "$AID_APOBIND" &
POS0_PID=$!
CHILD_PIDS+=("$POS0_PID")
build_positive 1 1 "$AID_APO2MOL" &
POS1_PID=$!
CHILD_PIDS+=("$POS1_PID")
wait "$POS0_PID"
wait "$POS1_PID"
CHILD_PIDS=()
fi
echo "[POSITIVE64_BUILD_PASS]"

build_negative() {
  local root_index=$1
  local physical_gpu=$2
  local aid_root=$3
  local work=$RUN/negative_root${root_index}
  mkdir -p "$work"
  set +e
  CUDA_VISIBLE_DEVICES="$physical_gpu" "$PYTHON" \
    scripts/build_coflowdock_data_v2.py build-pt \
    --publication-scope audit \
    --audit-expected-profile-failures \
    --output-root "$work" \
    --aidocking-root "$aid_root" \
    --pt-root "$work/pt_v2" \
    --esm-model-path "$ESM_MODEL" \
    --esm-device cuda \
    --profile generator_training \
    --fixed-sample-manifest "$SELECTION/negative64_root${root_index}.jsonl" \
    --progress-every 4 \
    > >(tee "$RUN/logs/negative_root${root_index}.log") 2>&1
  local rc=$?
  set -e
  echo "$rc" > "$work/expected_failure_rc.txt"
  if [[ "$rc" -eq 0 ]]; then
    echo "NEGATIVE_CONTROL_BUILD_UNEXPECTEDLY_SUCCEEDED:root=$root_index" >&2
    return 1
  fi
}

echo "========== NEGATIVE64 FAIL-CLOSED =========="
build_negative 0 2 "$AID_APOBIND" &
NEG0_PID=$!
CHILD_PIDS+=("$NEG0_PID")
build_negative 1 3 "$AID_APO2MOL" &
NEG1_PID=$!
CHILD_PIDS+=("$NEG1_PID")
wait "$NEG0_PID"
wait "$NEG1_PID"
CHILD_PIDS=()

"$PYTHON" - "$RUN" "$SELECTION" <<'PY'
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
selection = Path(sys.argv[2])
selected_total = failed_total = published_total = 0
for index in (0, 1):
    root = run / f"negative_root{index}" / "pt_v2"
    report_path = root / "build_report.json"
    if not report_path.is_file():
        raise SystemExit(f"NEGATIVE_BUILD_REPORT_MISSING:{report_path}")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    selected = int(report["n_selected"])
    failed = int(report["n_failed"])
    published = int(report["n_published"])
    if selected <= 0 or failed != selected or published != 0:
        raise SystemExit(
            f"NEGATIVE_FAIL_CLOSED_MISMATCH:root={index}:"
            f"selected={selected}:failed={failed}:published={published}"
        )
    if (root / "root_manifest.json").exists():
        raise SystemExit(f"NEGATIVE_ROOT_MUST_NOT_PUBLISH:{root}")
    expected_rows = [
        json.loads(line)
        for line in (selection / f"negative64_root{index}.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    expected_by_id = {
        str(row["raw_sample_id"]): {
            str(reason)
            for reason in row.get("would_fail_current_pt_builder_reasons", [])
        }
        for row in expected_rows
    }
    actual_by_id = {
        Path(str(row["sample_dir"])).name: str(row["reason"])
        for row in report.get("failures", [])
    }
    if set(actual_by_id) != set(expected_by_id):
        raise SystemExit(
            f"NEGATIVE_FAILURE_ID_SET_MISMATCH:root={index}:"
            f"expected={sorted(expected_by_id)}:actual={sorted(actual_by_id)}"
        )
    for raw_id, expected_reasons in expected_by_id.items():
        if not expected_reasons:
            raise SystemExit(
                f"NEGATIVE_EXPECTED_REASON_MISSING:root={index}:sample={raw_id}"
            )
        actual_reason = actual_by_id[raw_id]
        matched = sorted(
            reason for reason in expected_reasons if reason in actual_reason
        )
        if not matched:
            raise SystemExit(
                f"NEGATIVE_FAILURE_REASON_MISMATCH:root={index}:sample={raw_id}:"
                f"expected={sorted(expected_reasons)}:actual={actual_reason}"
            )
    selected_total += selected
    failed_total += failed
    published_total += published
if selected_total != 64 or failed_total != 64 or published_total != 0:
    raise SystemExit(
        f"NEGATIVE64_TOTAL_MISMATCH:selected={selected_total}:"
        f"failed={failed_total}:published={published_total}"
    )
print("[NEGATIVE64_FAIL_CLOSED_PASS] selected=64 failed=64 published=0")
PY

audit_positive() {
  local root_index=$1
  "$PYTHON" tools/audit_data_v2_scientific_contract.py \
    --pt-root "$RUN/positive_root${root_index}/pt_v2" \
    --output-dir "$RUN/scientific_root${root_index}" \
    --workers 12 \
    2>&1 | tee "$RUN/logs/scientific_root${root_index}.log"
}

echo "========== SCIENTIFIC ORACLE AUDIT =========="
audit_positive 0 &
SCI0_PID=$!
CHILD_PIDS+=("$SCI0_PID")
audit_positive 1 &
SCI1_PID=$!
CHILD_PIDS+=("$SCI1_PID")
wait "$SCI0_PID"
wait "$SCI1_PID"
CHILD_PIDS=()
echo "[SCIENTIFIC_ORACLE_AUDIT_PASS]"

echo "========== FROZEN TRUNK COMPATIBILITY =========="
CUDA_VISIBLE_DEVICES=0 "$PYTHON" \
  tools/audit_pt_v2_frozen_trunk_compatibility.py \
  --checkpoint "$TRUNK" \
  --pt-root "$RUN/positive_root0/pt_v2" \
  --pt-root "$RUN/positive_root1/pt_v2" \
  --device cuda \
  --output "$RUN/frozen_trunk_compatibility.json" \
  --progress-every 4 \
  2>&1 | tee "$RUN/logs/frozen_trunk_compatibility.log"

echo "========== EVIDENCE PACKAGE =========="
mkdir -p "$EVIDENCE"
cp -a "$SELECTION" "$EVIDENCE/selection"
cp -a "$RUN/logs" "$EVIDENCE/logs"
cp -a "$RUN/run_contract.json" "$RUN/source_hashes.txt" \
  "$RUN/source_code_hashes.json" \
  "$RUN/frozen_trunk_compatibility.json" "$EVIDENCE/"
if [[ -f "$RUN/positive_reuse.json" ]]; then
  cp -a "$RUN/positive_reuse.json" "$EVIDENCE/"
fi
for index in 0 1; do
  mkdir -p "$EVIDENCE/positive_root${index}" "$EVIDENCE/negative_root${index}"
  cp -a "$RUN/positive_root${index}/pt_v2/build_report.json" \
    "$RUN/positive_root${index}/pt_v2/root_manifest.json" \
    "$EVIDENCE/positive_root${index}/"
  cp -a "$RUN/negative_root${index}/pt_v2/build_report.json" \
    "$RUN/negative_root${index}/expected_failure_rc.txt" \
    "$EVIDENCE/negative_root${index}/"
  cp -a "$RUN/scientific_root${index}" "$EVIDENCE/scientific_root${index}"
done

"$PYTHON" - "$EVIDENCE" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
rows = []
for path in sorted(p for p in root.rglob("*") if p.is_file()):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rows.append({"path": str(path.relative_to(root)), "sha256": digest, "bytes": path.stat().st_size})
(root / "evidence_hashes.json").write_text(
    json.dumps({"files": rows}, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
PY

ARCHIVE=${RUN}_evidence.tar.gz
tar -C "$(dirname "$EVIDENCE")" -czf "$ARCHIVE" "$(basename "$EVIDENCE")"
sha256sum "$ARCHIVE" > "${ARCHIVE}.sha256"
(cd "$(dirname "$ARCHIVE")" && sha256sum -c "$(basename "${ARCHIVE}.sha256")")

echo "========== MIXED128 + 4 UNSUPPORTED EXECUTION PASS =========="
echo "[RUN] $RUN"
echo "[POSITIVE_PT_ROOT_0] $RUN/positive_root0/pt_v2"
echo "[POSITIVE_PT_ROOT_1] $RUN/positive_root1/pt_v2"
echo "[EVIDENCE_ARCHIVE] $ARCHIVE"
echo "[EVIDENCE_SHA256] ${ARCHIVE}.sha256"
echo "[FULL_PT_STILL_NOT_AUTHORIZED_UNTIL_EVIDENCE_REVIEW]"
echo "[PENDING] geometry distribution review + matched V1/V2 Trunk quality comparison"
