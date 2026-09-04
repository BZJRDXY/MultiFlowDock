#!/usr/bin/env bash
set -euo pipefail

PROJECT=${PROJECT:-/home/dataset-local/data_local/wuzheyu/projects/MultiFlowDock}
PYTHON=${PYTHON:-/home/dataset-local/data_local/wuzheyu/envs/docking/bin/python}
APO2MOL_RAW=${APO2MOL_RAW:-/home/dataset-local/data_local/wuzheyu/datasets/raw/Apo2Mo}
APOBIND_RAW=${APOBIND_RAW:-/home/dataset-local/data_local/wuzheyu/datasets/raw/apobind_v3/v2019-other-PL}
APO2MOL_LEGACY=${APO2MOL_LEGACY:-/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/Apo2Mol_clean_obabel}
APOBIND_LEGACY=${APOBIND_LEGACY:-/home/dataset-local/data_local/wuzheyu/datasets/aigen_doocking/APObind_v3_clean_obabel}
APOBIND_ENTRY_INDEX=${APOBIND_ENTRY_INDEX:-}
CCD_ROOT=${CCD_ROOT:-}
FIXED_N=${FIXED_N:-256}
MFD_CPU_WORKERS=${MFD_CPU_WORKERS:-24}
MFD_AUDIT_PROGRESS_EVERY=${MFD_AUDIT_PROGRESS_EVERY:-16}
MFD_AUDIT_STALL_TIMEOUT_SEC=${MFD_AUDIT_STALL_TIMEOUT_SEC:-60}
MFD_AUDIT_SLOW_SAMPLE_SEC=${MFD_AUDIT_SLOW_SAMPLE_SEC:-5}
RUN_DIR=${RUN_DIR:-/home/dataset-local/data_local/wuzheyu/outputs/data_v2_raw_readonly_audit_$(date +%Y%m%d_%H%M%S)}

test -d "$PROJECT"
test -x "$PYTHON"
test -d "$APO2MOL_RAW"
test -d "$APOBIND_RAW"
test ! -e "$RUN_DIR"
mkdir -p "$RUN_DIR"

export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

cd "$PROJECT"

{
  echo "PROJECT=$PROJECT"
  echo "PYTHON=$PYTHON"
  echo "APO2MOL_RAW=$APO2MOL_RAW"
  echo "APOBIND_RAW=$APOBIND_RAW"
  echo "APO2MOL_LEGACY=$APO2MOL_LEGACY"
  echo "APOBIND_LEGACY=$APOBIND_LEGACY"
  echo "APOBIND_ENTRY_INDEX=$APOBIND_ENTRY_INDEX"
  echo "CCD_ROOT=$CCD_ROOT"
  echo "FIXED_N=$FIXED_N"
  echo "MFD_CPU_WORKERS=$MFD_CPU_WORKERS"
  echo "MFD_AUDIT_PROGRESS_EVERY=$MFD_AUDIT_PROGRESS_EVERY"
  echo "MFD_AUDIT_STALL_TIMEOUT_SEC=$MFD_AUDIT_STALL_TIMEOUT_SEC"
  echo "MFD_AUDIT_SLOW_SAMPLE_SEC=$MFD_AUDIT_SLOW_SAMPLE_SEC"
  echo "RUN_DIR=$RUN_DIR"
  date -Is
  "$PYTHON" --version
} | tee "$RUN_DIR/run_config.txt"

"$PYTHON" -m compileall -q multiflowdock scripts tools
echo "[COMPILE_PASS]" | tee -a "$RUN_DIR/run_config.txt"

export APO2MOL_RAW APOBIND_RAW FIXED_N MFD_CPU_WORKERS MFD_AUDIT_PROGRESS_EVERY RUN_DIR
"$PYTHON" - <<'PY' 2>&1 | tee "$RUN_DIR/fixed_manifest_build.log"
import hashlib
import json
import os
from pathlib import Path

run_dir = Path(os.environ["RUN_DIR"])
fixed_n = int(os.environ["FIXED_N"])
datasets = {
    "apo2mol": (
        Path(os.environ["APO2MOL_RAW"]),
        "Apo2Mo_LOCAL_RAW_SNAPSHOT_20260804_CANDIDATE",
    ),
    "apobind": (Path(os.environ["APOBIND_RAW"]), "v2019-other-PL"),
}
inventory = {}
for dataset, (root, release) in datasets.items():
    ids = sorted(path.name for path in root.iterdir() if path.is_dir())
    ranked = sorted(
        ids,
        key=lambda raw_id: (
            hashlib.sha256(
                f"mfd-data-v2-fixed-v1|{dataset}|{release}|{raw_id}".encode()
            ).hexdigest(),
            raw_id,
        ),
    )
    selected = ranked[: min(fixed_n, len(ranked))]
    manifest = run_dir / f"{dataset}_fixed_manifest.jsonl"
    with manifest.open("w", encoding="utf-8", newline="\n") as handle:
        for raw_id in selected:
            handle.write(
                json.dumps(
                    {
                        "dataset": dataset,
                        "release": release,
                        "raw_sample_id": raw_id,
                        "selection_protocol": "sha256_rank_mfd_data_v2_fixed_v1",
                    },
                    sort_keys=True,
                )
                + "\n"
            )
    inventory[dataset] = {
        "raw_root": str(root),
        "release": release,
        "raw_directory_total": len(ids),
        "fixed_manifest_count": len(selected),
        "fixed_manifest": str(manifest),
        "fixed_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
    }
(run_dir / "raw_layout_inventory.json").write_text(
    json.dumps(inventory, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(json.dumps(inventory, indent=2, sort_keys=True))
PY

apo_args=(
  --dataset apo2mol
  --release Apo2Mo_LOCAL_RAW_SNAPSHOT_20260804_CANDIDATE
  --raw-root "$APO2MOL_RAW"
  --fixed-sample-manifest "$RUN_DIR/apo2mol_fixed_manifest.jsonl"
  --cpu-workers "$MFD_CPU_WORKERS"
  --progress-every "$MFD_AUDIT_PROGRESS_EVERY"
  --worker-stall-timeout-sec "$MFD_AUDIT_STALL_TIMEOUT_SEC"
  --slow-sample-sec "$MFD_AUDIT_SLOW_SAMPLE_SEC"
  --protein-mapping-mode source_only
  --output-dir "$RUN_DIR/apo2mol_audit"
)
if [[ -d "$APO2MOL_LEGACY" ]]; then
  apo_args+=(--legacy-root "$APO2MOL_LEGACY")
fi
"$PYTHON" tools/audit_data_v2_candidate.py "${apo_args[@]}" \
  2>&1 | tee "$RUN_DIR/apo2mol_audit.log"

apobind_args=(
  --dataset apobind
  --release v2019-other-PL
  --raw-root "$APOBIND_RAW"
  --fixed-sample-manifest "$RUN_DIR/apobind_fixed_manifest.jsonl"
  --cpu-workers "$MFD_CPU_WORKERS"
  --progress-every "$MFD_AUDIT_PROGRESS_EVERY"
  --worker-stall-timeout-sec "$MFD_AUDIT_STALL_TIMEOUT_SEC"
  --slow-sample-sec "$MFD_AUDIT_SLOW_SAMPLE_SEC"
  --protein-mapping-mode source_only
  --output-dir "$RUN_DIR/apobind_audit"
)
if [[ -d "$APOBIND_LEGACY" ]]; then
  apobind_args+=(--legacy-root "$APOBIND_LEGACY")
fi
if [[ -n "$APOBIND_ENTRY_INDEX" && -f "$APOBIND_ENTRY_INDEX" ]]; then
  apobind_args+=(--entry-index-tsv "$APOBIND_ENTRY_INDEX")
fi
if [[ -n "$CCD_ROOT" && -d "$CCD_ROOT" ]]; then
  apobind_args+=(--ccd-root "$CCD_ROOT")
fi
"$PYTHON" tools/audit_data_v2_candidate.py "${apobind_args[@]}" \
  2>&1 | tee "$RUN_DIR/apobind_audit.log"

"$PYTHON" - "$RUN_DIR" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
hashes = {}
for path in sorted(p for p in root.rglob("*") if p.is_file()):
    if path.name == "evidence_sha256.json":
        continue
    hashes[path.relative_to(root).as_posix()] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
(root / "evidence_sha256.json").write_text(
    json.dumps(hashes, indent=2, sort_keys=True) + "\n", encoding="utf-8"
)
print(f"[READ_ONLY_AUDIT_PASS] files_hashed={len(hashes)}")
print(f"[RUN_DIR] {root}")
PY

archive="${RUN_DIR}_evidence.tar.gz"
sha_file="${archive}.sha256"
tar -C "$(dirname "$RUN_DIR")" -czf "$archive" "$(basename "$RUN_DIR")"
sha256sum "$archive" > "$sha_file"

echo "[ARCHIVE] $archive"
echo "[SHA256] $sha_file"
