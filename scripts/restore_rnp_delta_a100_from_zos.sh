#!/usr/bin/env bash
# Receive accepted RNP delta only; no GPU or training/active-manifest change.
set -Eeuo pipefail
trap 'echo "[RESTORE_ERROR] line=$LINENO command=$BASH_COMMAND" >&2' ERR
BASE=/home/dataset-local/data_local/wuzheyu
CACHE="$BASE/datasets/cache"
TASK=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
NAME=$(basename -- "$TASK")
[[ "$TASK" == "$CACHE/$NAME" && "$NAME" == RNP_PT_delta_transfer_* ]]
PYTHON="$BASE/envs/docking/bin/python"
test -x "$PYTHON"
command -v rclone >/dev/null
exec 9>"$TASK/restore.lock"
flock -n 9 || { echo '[STOP] Receiver already active'; exit 1; }
export CUDA_VISIBLE_DEVICES=''
CLOUD="beijing11:bucket-2012502/wuzheyu/datasets/cache/$NAME"
DEST="$CACHE/${NAME/transfer/restored}"
OLDSOURCES="$CACHE/New_PT_transfer_20261009_113045/all_new_pt_sources.json"
OLDINVENTORY="$CACHE/New_PT_restored_20261009_113045/migration_inventory.json"
[[ -f "$OLDSOURCES" && -f "$OLDINVENTORY" ]]
echo "[START] $(date -Is) task=$TASK"
AVAILABLE=$(df -B1 --output=avail "$CACHE" | tail -n 1 | tr -d ' ')
(( AVAILABLE >= 2*1024*1024*1024 )) || { echo '[STOP] Need 2 GiB free'; exit 1; }
for file in SHA256SUMS migration_inventory.json verify_new_pt_transfer.py RNP_PT_delta.tar.gz; do
  rclone copyto "$CLOUD/$file" "$TASK/$file" --stats=30s --stats-one-line --log-level INFO
done
cd "$TASK"
sha256sum -c SHA256SUMS
if [[ -e "$DEST" || -L "$DEST" ]]; then
  [[ -d "$DEST" && ! -L "$DEST" ]]
  cmp -s "$TASK/migration_inventory.json" "$DEST/migration_inventory.json"
  "$PYTHON" "$TASK/verify_new_pt_transfer.py" --verify "$DEST"
else
  STAGE=$(mktemp -d "$CACHE/.RNP_PT_delta_restore_XXXXXX")
  "$PYTHON" - "$TASK/RNP_PT_delta.tar.gz" "$STAGE" <<'PY'
import sys,tarfile
from pathlib import Path
with tarfile.open(sys.argv[1],'r:gz') as tar:
    for member in tar.getmembers():
        if Path(member.name).is_absolute() or '..' in Path(member.name).parts or not member.isfile():
            raise ValueError('UNSAFE_ARCHIVE_MEMBER')
    tar.extractall(sys.argv[2])
PY
  "$PYTHON" "$TASK/verify_new_pt_transfer.py" --verify "$STAGE"
  [[ ! -e "$DEST" && ! -L "$DEST" ]]
  mv -T -- "$STAGE" "$DEST"
fi
"$PYTHON" "$TASK/verify_new_pt_transfer.py" --merge-delta "$DEST" --workspace "$TASK" \
  --old-sources "$OLDSOURCES" --baseline-inventory "$OLDINVENTORY"
echo "[A100_RNP_DELTA_READY] $DEST"
echo "[FUTURE_TRAINING_SOURCES] $TASK/all_new_pt_sources.json"
echo '[NOTE] Data synchronized only. Current training population was NOT changed or restarted.'
