#!/usr/bin/env bash
# Restore data only. No training, GPU use, source rewriting, or old-cache overwrite.
set -Eeuo pipefail
trap 'echo "[RESTORE_ERROR] line=$LINENO command=$BASH_COMMAND" >&2' ERR
BASE=/home/dataset-local/data_local/wuzheyu
CACHE="$BASE/datasets/cache"
TASK=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
NAME=$(basename -- "$TASK")
[[ "$TASK" == "$CACHE/$NAME" && "$NAME" == New_PT_transfer_* ]]
PYTHON="$BASE/envs/docking/bin/python"
test -x "$PYTHON"
command -v rclone >/dev/null
exec 9>"$TASK/restore.lock"
flock -n 9 || { echo '[STOP] Receiver already active'; exit 1; }
export CUDA_VISIBLE_DEVICES=''
CLOUD="beijing11:bucket-2012502/wuzheyu/datasets/cache/$NAME"
DEST="$CACHE/${NAME/transfer/restored}"
echo "[START] $(date -Is) task=$TASK"
AVAILABLE=$(df -B1 --output=avail "$CACHE" | tail -n 1 | tr -d ' ')
(( AVAILABLE >= 40*1024*1024*1024 )) || { echo '[STOP] Need 40 GiB free'; exit 1; }

echo '[STAGE] Download DockGen/RNP frozen snapshot'
for file in SHA256SUMS migration_inventory.json verify_new_pt_transfer.py \
            CRYPTOBENCH_RECEIVER_SHA256 DockGen_RNP_PT.tar.gz; do
    rclone copyto "$CLOUD/$file" "$TASK/$file" \
        --stats=30s --stats-one-line --log-level INFO
done
cd "$TASK"
sha256sum -c SHA256SUMS
if [[ -e "$DEST" || -L "$DEST" ]]; then
    [[ -d "$DEST" && ! -L "$DEST" ]]
    cmp -s "$TASK/migration_inventory.json" "$DEST/migration_inventory.json"
    "$PYTHON" "$TASK/verify_new_pt_transfer.py" --verify "$DEST"
else
    STAGE=$(mktemp -d "$CACHE/.New_PT_restore_XXXXXX")
    echo "[EXTRACTING] $STAGE"
    "$PYTHON" - "$TASK/DockGen_RNP_PT.tar.gz" "$STAGE" <<'PY'
import sys, tarfile
from pathlib import Path
with tarfile.open(sys.argv[1], 'r:gz') as tar:
    for member in tar.getmembers():
        if Path(member.name).is_absolute() or '..' in Path(member.name).parts or not member.isfile():
            raise ValueError('UNSAFE_ARCHIVE_MEMBER')
    tar.extractall(sys.argv[2])
PY
    "$PYTHON" "$TASK/verify_new_pt_transfer.py" --verify "$STAGE"
    [[ ! -e "$DEST" && ! -L "$DEST" ]]
    mv -T -- "$STAGE" "$DEST"
fi

echo '[STAGE] Verify/reuse CryptoBench PT2758; restore only if absent'
OLDTASK="$CACHE/CryptoBench_transfer_2758_20261002_2000"
OLDDEST="$CACHE/CryptoBench_PT2758_from_Pro5000_20261002"
OLDCLOUD=beijing11:bucket-2012502/wuzheyu/datasets/cache/CryptoBench_transfer_2758_20261002_2000
mkdir -p "$OLDTASK"
exec 8>"$OLDTASK/restore.lock"
flock -n 8 || { echo '[STOP] Existing CryptoBench receiver is active; retry later'; exit 1; }
rclone copyto "$OLDCLOUD/verify_cryptobench_transfer.py" "$TASK/verify_cryptobench_transfer.py"
printf '%s  %s\n' \
  61fc9924dc7b1e691af588c7bcfbf66da8f8704a0395772980cb3ed739c1a421 \
  "$TASK/verify_cryptobench_transfer.py" | sha256sum -c -
if [[ -e "$OLDDEST" || -L "$OLDDEST" ]]; then
    [[ -d "$OLDDEST" && ! -L "$OLDDEST" ]]
    "$PYTHON" "$TASK/verify_cryptobench_transfer.py" --root "$OLDDEST"
else
    # Release the old receiver lock: its own script acquires that same lock.
    flock -u 8
    rclone copyto "$OLDCLOUD/restore_a100_v2.sh" "$TASK/restore_cryptobench_v2.sh"
    # Compatibility receiver is frozen and pinned by this transfer.
    EXPECTED=$(awk '$2=="restore_a100_v2.sh" {print $1}' "$TASK/CRYPTOBENCH_RECEIVER_SHA256")
    [[ -n "$EXPECTED" ]]
    printf '%s  %s\n' "$EXPECTED" "$TASK/restore_cryptobench_v2.sh" | sha256sum -c -
    if [[ -e "$OLDTASK/restore_a100_v2.sh" ]]; then
        cmp -s "$TASK/restore_cryptobench_v2.sh" "$OLDTASK/restore_a100_v2.sh"
    else
        cp -- "$TASK/restore_cryptobench_v2.sh" "$OLDTASK/restore_a100_v2.sh"
    fi
    bash "$OLDTASK/restore_a100_v2.sh"
fi
"$PYTHON" - "$TASK" "$DEST" "$OLDDEST" <<'PY'
import json, sys
from pathlib import Path
task, new, old = map(Path, sys.argv[1:])
inventory = json.loads((new/'migration_inventory.json').read_text())
sources = [dict(family=x['family'], root=str(new/x['pt_root']), count=len(x['indices']),
                indices=x['indices']) for x in inventory['pt_roots']]
crypto = json.loads((old/'migration_inventory.json').read_text())
sources += [dict(family='CryptoBench', root=str(old/x['relative_path']), count=x['n'])
            for x in crypto['pt_roots']]
seen = set()
for source in sources:
    rm = json.loads((Path(source['root'])/'root_manifest.json').read_text())
    indices = source.get('indices', list(range(len(rm['samples']))))
    if len(indices) != source['count']:
        raise ValueError('RUNTIME_SELECTION_COUNT_MISMATCH')
    for i in indices:
        uid = rm['samples'][i]['sample_uid']
        if uid in seen:
            raise ValueError('DUPLICATE_SELECTED_PT_ACROSS_TRANSFERS')
        seen.add(uid)
data = dict(total=len(seen), sources=sources, training_started=False,
            note='New PT only; original A100 35252 population is not copied or changed.')
path = task/'all_new_pt_sources.json'
if path.exists() and json.loads(path.read_text()) != data:
    raise ValueError('EXISTING_RUNTIME_SOURCE_LIST_DIFFERS')
path.write_text(json.dumps(data, indent=2)+'\n')
print('[NEW_PT_POPULATION_READY]', len(seen), str(path), flush=True)
PY
echo "[A100_NEW_PT_READY] $DEST"
echo "[A100_CRYPTOBENCH_READY] $OLDDEST"
echo '[NOTE] selected_rows.jsonl uses relative paths; apply the destination prefix.'
echo '[NOTE] Data transfer only. No training launched; no existing training manifest changed.'
