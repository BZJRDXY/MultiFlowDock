#!/usr/bin/env bash
# Read-only continuation: existing positive64 -> scientific audit -> Trunk.
# Does NOT rebuild PT/seed/ESM, rerun negative controls, or authorize full PT.
set -euo pipefail
BASE=/home/dataset-local/data_local/wuzheyu
PROJECT=${MFD_PROJECT:-$BASE/projects/MultiFlowDock}
PYTHON=${MFD_PYTHON:-$BASE/envs/docking/bin/python}
SOURCE_RUN=${MFD_SOURCE_RUN:-$BASE/outputs/pt_v2_mixed_continue_mappingfix_20260902_161803}
SCIENTIFIC_REUSE_RUN=${MFD_SCIENTIFIC_REUSE_RUN:-}
TRUNK=${MFD_TRUNK:-$BASE/outputs/ckpt/trunk/static_trunk_v6c_phase2_recall_safety_cap2048_3epoch_4gpu0123_from_original_E9_20260831_162305/trunk__trunk-only__ckpt_epoch2.pt}
RUN=${MFD_RUN:-$BASE/outputs/pt_v2_scientific_continue_$(date +%Y%m%d_%H%M%S)_$$}
echo "[SOURCE_RUN] $SOURCE_RUN"
echo "[NEW_AUDIT_RUN] $RUN"
cd "$PROJECT" || { echo "[MISSING_PROJECT] $PROJECT"; exit 1; }
export PYTHONPATH="$PROJECT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
[[ -x "$PYTHON" ]] || { echo "[MISSING_PYTHON] $PYTHON"; exit 1; }
"$PYTHON" - "$RUN" <<'PY'
from multiflowdock.data_v2.path_policy import require_audit_output_path
import sys
require_audit_output_path(sys.argv[1])
PY
mkdir -p "$RUN/logs"
CHILD_PIDS=()
exec 3>&1 4>&2
finish() {
  local rc=$?
  trap - EXIT INT TERM
  for pid in "${CHILD_PIDS[@]}"; do
    kill -TERM "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
  printf '%s\n' "$rc" > "$RUN/audit_exit_code.txt"
  # Close and drain the logger before tar, so even failure logs are stable.
  if [[ -n "${LOGGER_PID:-}" ]]; then
    exec 1>&3 2>&4
    wait "$LOGGER_PID" || true
  fi
  local archive=${RUN}_evidence.tar.gz
  if tar -C "$(dirname "$RUN")" -czf "$archive" "$(basename "$RUN")"; then
    sha256sum "$archive" > "${archive}.sha256"
    echo "[ARCHIVE] $archive"
    echo "[SHA256] ${archive}.sha256"
  else
    echo "[PACKAGE_FAILED] preserve $RUN"
    rc=1
  fi
  echo "[AUDIT_RC] $rc"
  exit "$rc"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
exec > >(tee "$RUN/launcher.log") 2>&1
LOGGER_PID=$!

echo "========== VERIFY EXISTING INPUTS =========="
"$PYTHON" - "$SOURCE_RUN" "$RUN" "$TRUNK" "$SCIENTIFIC_REUSE_RUN" <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path
from multiflowdock.data_v2.scientific_audit import SCIENTIFIC_AUDIT_CONTRACT, reuse_verified_scientific_evidence
source, run, trunk = map(Path, sys.argv[1:4])
scientific_reuse = sys.argv[4]
scientific_reuse_evidence = []
if SCIENTIFIC_AUDIT_CONTRACT != 'coflowdock-pt-v2-scientific-audit-v3-coordinate-closure':
    raise SystemExit('AUDIT_CODE_NOT_UPDATED')
reuse = json.loads((source / 'positive_reuse.json').read_text())
if reuse['reuse'] != 'VERIFIED_READ_ONLY':
    raise SystemExit('POSITIVE_REUSE_NOT_VERIFIED')
rows = {int(r['root_index']): r for r in reuse['roots']}
if set(rows) != {0, 1}:
    raise SystemExit('POSITIVE_REUSE_ROOTS_MISMATCH')
for i, count in ((0, 41), (1, 23)):
    root = source / f'positive_root{i}' / 'pt_v2'
    path = root / 'root_manifest.json'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != rows[i]['root_manifest_sha256'] or rows[i]['n_training_samples_verified'] != count:
        raise SystemExit(f'EXISTING_POSITIVE_ROOT_CHANGED:{i}')
    shutil.copy2(path, run / f'positive_root{i}_manifest.json')
    print(f'[EXISTING_PT_VERIFIED] root={i} n={count} sha256={digest}', flush=True)
    if scientific_reuse:
        scientific_reuse_evidence.append(reuse_verified_scientific_evidence(
            Path(scientific_reuse) / f'scientific_root{i}', run / f'scientific_root{i}',
            root_manifest=path, expected_sample_n=count,
        ))
        print(f'[SCIENTIFIC_REUSED_VERIFIED] root={i} n={count}', flush=True)
    report = source / f'negative_root{i}' / 'pt_v2' / 'build_report.json'
    if report.is_file():
        shutil.copy2(report, run / f'previous_negative_root{i}_report.json')
for name in ('positive_reuse.json', 'run_contract.json', 'source_code_hashes.json'):
    shutil.copy2(source / name, run / f'previous_{name}')
shutil.copytree(source / 'selection', run / 'previous_selection')
h = hashlib.sha256()
with trunk.open('rb') as handle:
    for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
        h.update(block)
if h.hexdigest() != '50983c7412448d9a4f9141fbb4226b9eb3cf095f480e0b791e6b4e7d34cc2b5e':
    raise SystemExit('FROZEN_TRUNK_HASH_MISMATCH')
code = {p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for folder in ('multiflowdock', 'scripts', 'tools')
        for p in sorted(Path(folder).rglob('*')) if p.is_file() and p.suffix in ('.py', '.sh')}
(run / 'continuation_provenance.json').write_text(json.dumps({
    'source_run': str(source), 'checkpoint': str(trunk), 'checkpoint_sha256': h.hexdigest(),
    'audit_contract': SCIENTIFIC_AUDIT_CONTRACT, 'source_code_hashes': code,
    'negative_controls': 'PREVIOUS_EVIDENCE_ONLY_NOT_RERUN', 'pt_rebuilt': False,
    'scientific_reuse_evidence': scientific_reuse_evidence,
    'full_pt_authorized': False,
}, indent=2) + '\n')
print('[NO_PT_REBUILD_NO_SEED_NO_ESM_NO_NEGATIVE_RERUN]', flush=True)
PY

echo "========== EXECUTABLE CONTRACT =========="
"$PYTHON" scripts/check_pt_v2_schema_v5_contract.py
if [[ -z "$SCIENTIFIC_REUSE_RUN" ]]; then
echo "========== SCIENTIFIC AUDIT: 12 + 12 CPU WORKERS =========="
for i in 0 1; do
  "$PYTHON" tools/audit_data_v2_scientific_contract.py \
    --pt-root "$SOURCE_RUN/positive_root${i}/pt_v2" \
    --output-dir "$RUN/scientific_root${i}" --workers 12 \
    > "$RUN/logs/scientific_root${i}.log" 2>&1 &
  CHILD_PIDS+=("$!")
  echo "[SCIENTIFIC_STARTED] root=$i pid=$! log=$RUN/logs/scientific_root${i}.log"
done
SCI_RC=0
for i in 0 1; do
  if wait "${CHILD_PIDS[$i]}"; then
    echo "[SCIENTIFIC_PASS] root=$i"
  else
    SCI_RC=1
    echo "[SCIENTIFIC_FAIL] root=$i"
    tail -n 35 "$RUN/logs/scientific_root${i}.log"
  fi
done
CHILD_PIDS=()
if [[ "$SCI_RC" != 0 ]]; then exit "$SCI_RC"; fi
else
  echo "[SKIP_SCIENTIFIC_RERUN] same-root PASS reports hash-verified and copied above"
fi

echo "========== FROZEN TRUNK: GPU ${MFD_AUDIT_GPU:-0}, NO OPTIMIZER UPDATE =========="
CUDA_VISIBLE_DEVICES=${MFD_AUDIT_GPU:-0} "$PYTHON" tools/audit_pt_v2_frozen_trunk_compatibility.py \
  --checkpoint "$TRUNK" \
  --pt-root "$SOURCE_RUN/positive_root0/pt_v2" \
  --pt-root "$SOURCE_RUN/positive_root1/pt_v2" \
  --device cuda --output "$RUN/frozen_trunk_compatibility.json" --progress-every 4 \
  2>&1 | tee "$RUN/logs/frozen_trunk_compatibility.log"
echo "[CONTINUATION_PASS] review geometry distributions and Trunk quality before full PT"
