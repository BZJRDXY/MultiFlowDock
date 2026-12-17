#!/usr/bin/env bash
# Restore the verified PT2758 transfer only. Never alter training or old caches.
set -Eeuo pipefail
trap 'echo "[RESTORE_ERROR] line=$LINENO command=$BASH_COMMAND" >&2' ERR

BASE=/home/dataset-local/data_local/wuzheyu
CACHE="$BASE/datasets/cache"
NAME=CryptoBench_transfer_2758_20261002_2000
TRANSFER=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
DEST="$CACHE/CryptoBench_PT2758_from_Pro5000_20261002"
CLOUD="beijing11:bucket-2012502/wuzheyu/datasets/cache/$NAME"
PYTHON="$BASE/envs/docking/bin/python"
[[ "$TRANSFER" == "$CACHE/$NAME" && -x "$PYTHON" ]]
[[ "$(realpath -e -- "$CACHE")" == "$CACHE" ]]
command -v rclone >/dev/null
command -v flock >/dev/null
exec 9>"$TRANSFER/restore.lock"
flock -n 9 || { echo '[STOP] Another receiver is active'; exit 1; }

AVAILABLE=$(df -B1 --output=avail "$CACHE" | tail -n 1 | tr -d ' ')
(( AVAILABLE >= 32*1024*1024*1024 )) || { echo '[STOP] Need at least 32 GiB free'; exit 1; }
# Downloading from the existing bucket needs no S3 create-bucket option.
# Retain the original receiver as a bundle artifact for its frozen SHA256SUMS;
# a separately published compatibility receiver must not replace that artifact.
for file in CryptoBench_PT2758.tar.gz migration_inventory.json verify_cryptobench_transfer.py restore_a100.sh SHA256SUMS; do
    rclone copyto "$CLOUD/$file" "$TRANSFER/$file" \
        --stats=30s --stats-one-line
done
cd "$TRANSFER"
sha256sum -c SHA256SUMS

if [[ -e "$DEST" || -L "$DEST" ]]; then
    [[ -d "$DEST" && ! -L "$DEST" ]]
    cmp -s -- "$TRANSFER/migration_inventory.json" "$DEST/migration_inventory.json"
    CUDA_VISIBLE_DEVICES='' "$PYTHON" verify_cryptobench_transfer.py --root "$DEST"
    echo "[A100_CRYPTOBENCH_ALREADY_VERIFIED] $DEST"
    exit 0
fi

STAGE=$(mktemp -d "$CACHE/.CryptoBench_PT2758_restore_XXXXXX")
echo "[EXTRACTING] $STAGE"
tar -xzf "$TRANSFER/CryptoBench_PT2758.tar.gz" -C "$STAGE"
CUDA_VISIBLE_DEVICES='' "$PYTHON" "$TRANSFER/verify_cryptobench_transfer.py" --root "$STAGE"
[[ ! -e "$DEST" && ! -L "$DEST" && "$(realpath -e -- "$STAGE")" == "$STAGE" ]]
mv -T -- "$STAGE" "$DEST"
echo "[A100_CRYPTOBENCH_PT2758_READY] $DEST"
echo '[COUNTS] total=2758 train=2251 official_test=507'
echo '[NOTE] Historical absolute paths are provenance. Use this destination and migration_inventory.json for runtime roots.'
echo '[NOTE] No training started, no GPU used, no old dataset overwritten. Matching-code/model evaluation remains a separate task.'
