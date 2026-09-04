#!/usr/bin/env bash
set -euo pipefail

PROJECT=${PROJECT:-/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock}
PYTHON=${PYTHON:-/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python}
RAW_ROOT=${RAW_ROOT:-/home/dataset-local/data_local/wuzheyu/datasets/raw/apobind_v3/v2019-other-PL}
CLOSURE=${CLOSURE:-/home/dataset-local/data_local/wuzheyu/outputs/apobind_historical_evidence_closure_20260804_212605/apobind_p0_raw_apo_joined.tsv}
CCD=${CCD:-/home/dataset-local/data_local/wuzheyu/software/wwpdb_ccd/20260804/components.cif.gz}
ENTRY_CACHE=${ENTRY_CACHE:-/home/dataset-local/data_local/wuzheyu/tmp/rcsb_apobind_structures}
WORKERS=${MFD_CPU_WORKERS:-24}
STAMP=${STAMP:-$(date +%Y%m%d_%H%M%S)}
RUN_DIR=${RUN_DIR:-/home/dataset-local/data_local/wuzheyu/outputs/apobind_full2936_official_ccd_revalidation_${STAMP}}

FIXED="$RUN_DIR/fixed2936_manifest.txt"
SOURCES="$RUN_DIR/authority_sources"
COMPILED="$RUN_DIR/compiled_authority"
EVIDENCE="$RUN_DIR/evidence"
LOG="$RUN_DIR/run.log"

mkdir -p "$RUN_DIR"
cd "$PROJECT"
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

exec > >(tee "$LOG") 2>&1

echo "========== BASIC =========="
date -Is
echo "[PROJECT] $PROJECT"
echo "[RAW_ROOT] $RAW_ROOT"
echo "[CLOSURE] $CLOSURE"
echo "[CCD] $CCD"
echo "[ENTRY_CACHE] $ENTRY_CACHE"
echo "[WORKERS] $WORKERS"
echo "[RUN_DIR] $RUN_DIR"

test -x "$PYTHON"
test -d "$RAW_ROOT"
test -f "$CLOSURE"
test -f "$CCD"
test -d "$ENTRY_CACHE"
test "$WORKERS" -eq 24

"$PYTHON" -m compileall -q multiflowdock scripts tools tests
"$PYTHON" - <<'PY'
from multiflowdock.data_v2.apobind_authority import (
    APOBIND_AUTHORITY_COMPILER_CONTRACT,
    P05_STEREO_RECOVERY_ACCEPTED_STATUS,
    _ligand_decision_for_closure,
)

assert APOBIND_AUTHORITY_COMPILER_CONTRACT == (
    "coflowdock-apobind-official-ccd-authority-compiler-v5-stable-identity"
)
assert P05_STEREO_RECOVERY_ACCEPTED_STATUS == "CCD_AND_3D_AGREE_RAW_TAG_UNTRUSTED"
assert _ligand_decision_for_closure(
    {"p0_status": "RECOVERABLE_UNIQUE", "p05_status": ""}
) == "CCD_RECOVERED_UNIQUE_OFFICIAL_REVALIDATED"
assert _ligand_decision_for_closure(
    {
        "p0_status": "STEREO_CONFLICT",
        "p05_status": "CCD_AND_3D_AGREE_RAW_TAG_UNTRUSTED",
    }
) == "CCD_RECOVERED_STEREO_OFFICIAL_REVALIDATED"
print("[V4_ADMISSION_CONTRACT_PASS]")
PY

echo "========== BUILD FIXED 2936 MANIFEST =========="
"$PYTHON" - "$CLOSURE" "$FIXED" "$RUN_DIR/candidate_counts.json" <<'PY'
import csv
import json
import sys
from collections import Counter
from pathlib import Path

closure_path, fixed_path, counts_path = map(Path, sys.argv[1:])
rows = list(csv.DictReader(closure_path.open(encoding="utf-8", newline=""), delimiter="\t"))
selected = []
kind = Counter()
seen = set()
for row in rows:
    sid = row["sample_id"].strip()
    raw_apo = row["is_raw_apo"].strip().lower() in {"1", "true", "yes"}
    raw_valid = row["raw_strict_valid"].strip().lower() in {"1", "true", "yes"}
    p0 = row["p0_status"].strip()
    p05 = row["p05_status"].strip()
    mode = None
    if raw_apo and not raw_valid and p0 == "RECOVERABLE_UNIQUE" and not p05:
        mode = "RECOVERABLE_UNIQUE"
    elif (
        raw_apo
        and not raw_valid
        and p0 == "STEREO_CONFLICT"
        and p05 == "CCD_AND_3D_AGREE_RAW_TAG_UNTRUSTED"
    ):
        mode = "P05_STEREO_VALIDATED"
    if mode:
        if not sid or sid in seen:
            raise RuntimeError(f"DUPLICATE_OR_EMPTY_SELECTED_SAMPLE:{sid!r}")
        seen.add(sid)
        selected.append(sid)
        kind[mode] += 1

expected = {"RECOVERABLE_UNIQUE": 2306, "P05_STEREO_VALIDATED": 630}
if dict(kind) != expected or len(selected) != 2936:
    raise RuntimeError(
        f"FULL_CANDIDATE_CLOSURE_MISMATCH:counts={dict(kind)}:n={len(selected)}"
    )
selected.sort()
fixed_path.write_text("".join(f"{sid}\n" for sid in selected), encoding="utf-8")
payload = {"status": "PASS", "selected_n": len(selected), "counts": dict(kind)}
counts_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(payload, indent=2, sort_keys=True))
PY

echo "========== REUSE HISTORICAL ENTRY CACHE =========="
mkdir -p "$SOURCES/entry_mmcif"
"$PYTHON" - "$FIXED" "$ENTRY_CACHE" "$SOURCES/entry_mmcif" <<'PY'
import os
import shutil
import sys
from pathlib import Path

fixed, cache, destination = map(Path, sys.argv[1:])
linked = missing = 0
for sid in fixed.read_text(encoding="utf-8").splitlines():
    source = cache / f"{sid.lower()}.cif.gz"
    target = destination / f"{sid.lower()}.cif.gz"
    if not source.is_file():
        missing += 1
        continue
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)
    linked += 1
print(f"[ENTRY_CACHE_REUSED] n={linked}")
print(f"[ENTRY_MMCIF_TO_DOWNLOAD] n={missing}")
PY

echo "========== PREPARE OFFICIAL SOURCES =========="
"$PYTHON" tools/prepare_apobind_authority_sources.py \
  --fixed-sample-manifest "$FIXED" \
  --components-cif-gz "$CCD" \
  --expected-components-sha256 474b5c03cf8dcc1f6d4ebba4d331627c3cb4a31fe885b66f47dd48b28c396214 \
  --output-root "$SOURCES" \
  --workers "$WORKERS" \
  --timeout-sec 60 \
  --retries 3

echo "========== COMPILE ALL 2936 CANDIDATES =========="
"$PYTHON" tools/compile_apobind_official_ccd_authority.py \
  --fixed-sample-manifest "$FIXED" \
  --historical-closure-tsv "$CLOSURE" \
  --raw-root "$RAW_ROOT" \
  --authority-source-root "$SOURCES" \
  --output-root "$COMPILED" \
  --release apobind-v2019-other-PL-authority-v4 \
  --workers "$WORKERS" \
  --coordinate-tolerance-angstrom 0.05 \
  --allow-partial

echo "========== FINAL CONTRACT =========="
"$PYTHON" - "$RUN_DIR" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

root = Path(sys.argv[1])
compiled = root / "compiled_authority"
summary = json.loads((compiled / "summary.json").read_text(encoding="utf-8"))
audit = [json.loads(line) for line in (compiled / "authority_revalidation_audit.jsonl").read_text(encoding="utf-8").splitlines() if line]
authority = [json.loads(line) for line in (compiled / "authority_manifest.jsonl").read_text(encoding="utf-8").splitlines() if line]
if summary["contract_version"] != "coflowdock-apobind-official-ccd-authority-compiler-v5-stable-identity":
    raise RuntimeError(summary)
if summary["n_selected"] != 2936 or summary["n_pass"] + summary["n_fail"] != 2936:
    raise RuntimeError(summary)
if len(audit) != 2936 or len(authority) != summary["n_pass"]:
    raise RuntimeError("OUTPUT_ROW_COUNT_MISMATCH")
decision_counts = Counter(row["ligand_decision_status"] for row in authority)
failure_dispositions = Counter(row.get("stereo_disposition", "") or "OTHER" for row in audit if row["status"] != "PASS")
result = {
    "status": summary["status"],
    "selected_n": 2936,
    "publishable_n": summary["n_pass"],
    "excluded_or_unresolved_n": summary["n_fail"],
    "decision_counts": dict(sorted(decision_counts.items())),
    "failure_disposition_counts": dict(sorted(failure_dispositions.items())),
    "authority_manifest": str((compiled / "authority_manifest.jsonl").resolve()),
}
(root / "full_disposition_summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
print(json.dumps(result, indent=2, sort_keys=True))
PY

echo "========== PACKAGE KEY EVIDENCE =========="
mkdir -p "$EVIDENCE"
cp -- "$FIXED" "$RUN_DIR/candidate_counts.json" "$RUN_DIR/full_disposition_summary.json" "$EVIDENCE/"
cp -- "$SOURCES/authority_source_manifest.json" "$SOURCES/entry_index.tsv" "$EVIDENCE/"
cp -- \
  "$COMPILED/summary.json" \
  "$COMPILED/evidence_hashes.json" \
  "$COMPILED/authority_compiler_manifest.json" \
  "$COMPILED/authority_revalidation_audit.jsonl" \
  "$COMPILED/failures.jsonl" \
  "$COMPILED/authority_manifest.jsonl" \
  "$EVIDENCE/"
cp -- "$LOG" "$EVIDENCE/run.log"

"$PYTHON" - "$EVIDENCE" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
payload = {}
for path in sorted(p for p in root.iterdir() if p.is_file() and p.name != "evidence_sha256.json"):
    payload[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
(root / "evidence_sha256.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

ARCHIVE="${RUN_DIR}_evidence.tar.gz"
tar -C "$(dirname "$RUN_DIR")" -czf "$ARCHIVE" "$(basename "$RUN_DIR")/evidence"
sha256sum "$ARCHIVE" > "${ARCHIVE}.sha256"

echo "[FULL2936_COMPLETE]"
echo "[RUN_DIR] $RUN_DIR"
echo "[SUMMARY] $RUN_DIR/full_disposition_summary.json"
echo "[AUTHORITY_MANIFEST] $COMPILED/authority_manifest.jsonl"
echo "[ARCHIVE] $ARCHIVE"
echo "[SHA256] ${ARCHIVE}.sha256"
