#!/usr/bin/env bash
set -euo pipefail

PROJECT=${PROJECT:-/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock}
PYTHON=${PYTHON:-/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python}
SOURCE_RUN=${SOURCE_RUN:-/home/dataset-local/data_local/wuzheyu/outputs/apobind_full2936_official_ccd_revalidation_20260805_111344}
RAW_ROOT=${RAW_ROOT:-/home/dataset-local/data_local/wuzheyu/datasets/raw/apobind_v3/v2019-other-PL}
CLOSURE=${CLOSURE:-/home/dataset-local/data_local/wuzheyu/outputs/apobind_historical_evidence_closure_20260804_212605/apobind_p0_raw_apo_joined.tsv}
CCD=${CCD:-/home/dataset-local/data_local/wuzheyu/software/wwpdb_ccd/20260804/components.cif.gz}
WORKERS=${MFD_CPU_WORKERS:-24}
STAMP=${STAMP:-$(date +%Y%m%d_%H%M%S)}
RUN_DIR=${RUN_DIR:-/home/dataset-local/data_local/wuzheyu/outputs/apobind_authority_contract_repair11_${STAMP}}

SOURCE_COMPILED="$SOURCE_RUN/compiled_authority"
FIXED="$RUN_DIR/repair11_fixed_manifest.txt"
SOURCES="$RUN_DIR/authority_sources"
REPAIR="$RUN_DIR/repair_compiled"
MERGED="$RUN_DIR/merged_authority"
EVIDENCE="$RUN_DIR/evidence"
LOG="$RUN_DIR/run.log"

mkdir -p "$RUN_DIR"
cd "$PROJECT"
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
exec > >(tee "$LOG") 2>&1

echo "========== BASIC =========="
date -Is
echo "[SOURCE_RUN] $SOURCE_RUN"
echo "[RUN_DIR] $RUN_DIR"
echo "[WORKERS_REQUESTED] $WORKERS"

test -x "$PYTHON"
test -d "$RAW_ROOT"
test -f "$CLOSURE"
test -f "$CCD"
test -f "$SOURCE_COMPILED/authority_manifest.jsonl"
test -f "$SOURCE_COMPILED/failures.jsonl"
test -f "$SOURCE_RUN/authority_sources/authority_source_manifest.json"
test "$WORKERS" -eq 24

"$PYTHON" -m compileall -q multiflowdock scripts tools tests
"$PYTHON" - <<'PY'
from multiflowdock.data_v2.apobind_authority import (
    APOBIND_AUTHORITY_COMPILER_CONTRACT,
    _entry_id_from_structure_path,
)

assert APOBIND_AUTHORITY_COMPILER_CONTRACT == (
    "coflowdock-apobind-official-ccd-authority-compiler-v5-stable-identity"
)
assert _entry_id_from_structure_path(__import__("pathlib").Path("1abc.pdb.gz")) == "1abc"
assert _entry_id_from_structure_path(__import__("pathlib").Path("1abc.cif.gz")) == "1abc"
print("[V5_STABLE_IDENTITY_CONTRACT_PASS]")
PY

echo "========== SELECT ONLY 11 CONTRACT-REPAIR ROWS =========="
"$PYTHON" - "$SOURCE_COMPILED/failures.jsonl" "$FIXED" <<'PY'
import json
import sys
from collections import Counter
from pathlib import Path

source, output = map(Path, sys.argv[1:])
rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines() if line]
selected = []
counts = Counter()
for row in rows:
    reason = str(row.get("reason", ""))
    if "SOURCE_BUNDLE_ENTRY_DIFFERS_FROM_HISTORICAL_ENTRY" in reason:
        counts["PDB_TO_MMCIF_SOURCE_TRANSITION"] += 1
    elif "HISTORICAL_MAPPING_DIFFERS_FROM_OFFICIAL_REVALIDATION" in reason:
        counts["LEGACY_CCD_NUMERIC_INDEX_DOMAIN"] += 1
    else:
        continue
    selected.append(str(row["sample_id"]))
expected = {
    "PDB_TO_MMCIF_SOURCE_TRANSITION": 6,
    "LEGACY_CCD_NUMERIC_INDEX_DOMAIN": 5,
}
if dict(counts) != expected or len(selected) != 11 or len(set(selected)) != 11:
    raise RuntimeError(f"REPAIR11_SELECTION_MISMATCH:counts={dict(counts)}:ids={selected}")
output.write_text("".join(f"{sample_id}\n" for sample_id in sorted(selected)), encoding="utf-8")
print(json.dumps({"selected_n": 11, "counts": dict(counts), "ids": sorted(selected)}, indent=2))
PY

echo "========== REUSE VERIFIED OFFICIAL MMCIF =========="
mkdir -p "$SOURCES/entry_mmcif"
"$PYTHON" - "$FIXED" "$SOURCE_RUN/authority_sources/entry_mmcif" "$SOURCES/entry_mmcif" <<'PY'
import os
import shutil
import sys
from pathlib import Path

fixed, source_root, destination = map(Path, sys.argv[1:])
for sample_id in fixed.read_text(encoding="utf-8").splitlines():
    source = source_root / f"{sample_id.lower()}.cif.gz"
    target = destination / source.name
    if not source.is_file():
        raise FileNotFoundError(source)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)
print("[REUSED_ENTRY_MMCIF] n=11")
PY

"$PYTHON" tools/prepare_apobind_authority_sources.py \
  --fixed-sample-manifest "$FIXED" \
  --components-cif-gz "$CCD" \
  --expected-components-sha256 474b5c03cf8dcc1f6d4ebba4d331627c3cb4a31fe885b66f47dd48b28c396214 \
  --output-root "$SOURCES" \
  --workers "$WORKERS" \
  --timeout-sec 60 \
  --retries 3

echo "========== REVALIDATE 11 =========="
"$PYTHON" tools/compile_apobind_official_ccd_authority.py \
  --fixed-sample-manifest "$FIXED" \
  --historical-closure-tsv "$CLOSURE" \
  --raw-root "$RAW_ROOT" \
  --authority-source-root "$SOURCES" \
  --output-root "$REPAIR" \
  --release apobind-v2019-other-PL-authority-v5-repair11 \
  --workers "$WORKERS" \
  --coordinate-tolerance-angstrom 0.05 \
  --allow-partial

echo "========== MERGE WITHOUT OVERWRITING BASE =========="
"$PYTHON" tools/merge_apobind_authority_repair.py \
  --base-manifest "$SOURCE_COMPILED/authority_manifest.jsonl" \
  --base-failures "$SOURCE_COMPILED/failures.jsonl" \
  --repair-manifest "$REPAIR/authority_manifest.jsonl" \
  --repair-failures "$REPAIR/failures.jsonl" \
  --repair-fixed-manifest "$FIXED" \
  --historical-closure-tsv "$CLOSURE" \
  --output-root "$MERGED"

"$PYTHON" - "$MERGED/summary.json" <<'PY'
import json
import sys
from pathlib import Path

summary = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
assert summary["contract_version"] == "coflowdock-apobind-authority-repair-merge-v1"
assert summary["original_selected_n"] == 2936
assert summary["base_pass_n"] == 2872
assert summary["base_fail_n"] == 64
assert summary["repair_selected_n"] == 11
assert summary["final_pass_n"] + summary["final_fail_n"] == 2936
print("[MERGED_AUTHORITY_CONTRACT_PASS]")
print(json.dumps(summary, indent=2, sort_keys=True))
PY

echo "========== PACKAGE KEY EVIDENCE =========="
mkdir -p "$EVIDENCE"
cp -- "$FIXED" "$EVIDENCE/"
cp -- "$REPAIR/summary.json" "$EVIDENCE/repair_summary.json"
cp -- "$REPAIR/evidence_hashes.json" "$EVIDENCE/repair_evidence_hashes.json"
cp -- "$REPAIR/authority_revalidation_audit.jsonl" "$EVIDENCE/repair_audit.jsonl"
cp -- "$REPAIR/failures.jsonl" "$EVIDENCE/repair_failures.jsonl"
cp -- "$REPAIR/authority_manifest.jsonl" "$EVIDENCE/repair_authority_manifest.jsonl"
cp -- "$MERGED/summary.json" "$EVIDENCE/merged_summary.json"
cp -- "$MERGED/evidence_hashes.json" "$EVIDENCE/merged_evidence_hashes.json"
cp -- "$MERGED/failures.jsonl" "$EVIDENCE/merged_failures.jsonl"
cp -- "$MERGED/authority_manifest.jsonl" "$EVIDENCE/merged_authority_manifest.jsonl"
cp -- "$MERGED/final_disposition.tsv" "$MERGED/excluded_stereo_conflict_ids.txt" "$MERGED/unresolved_ids.txt" "$EVIDENCE/"
cp -- "$LOG" "$EVIDENCE/run.log"

"$PYTHON" - "$EVIDENCE" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
hashes = {
    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
    for path in sorted(root.iterdir())
    if path.is_file() and path.name != "evidence_sha256.json"
}
(root / "evidence_sha256.json").write_text(
    json.dumps(hashes, indent=2, sort_keys=True) + "\n",
    encoding="utf-8",
)
PY

ARCHIVE="${RUN_DIR}_evidence.tar.gz"
tar -C "$(dirname "$RUN_DIR")" -czf "$ARCHIVE" "$(basename "$RUN_DIR")/evidence"
sha256sum "$ARCHIVE" > "${ARCHIVE}.sha256"

echo "[REPAIR_AND_MERGE_COMPLETE]"
echo "[RUN_DIR] $RUN_DIR"
echo "[FINAL_AUTHORITY] $MERGED/authority_manifest.jsonl"
echo "[FINAL_FAILURES] $MERGED/failures.jsonl"
echo "[SUMMARY] $MERGED/summary.json"
echo "[ARCHIVE] $ARCHIVE"
echo "[SHA256] ${ARCHIVE}.sha256"
