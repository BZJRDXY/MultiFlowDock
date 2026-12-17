param(
    [string]$LocalRoot = 'H:/rawdata/Experimental_ApoHolo_Atlas',
    [int]$DownloadPid,
    [string]$ServerRoot = '/data/exp/users/wuzheyu/datasets/raw/Experimental_ApoHolo_Atlas',
    [switch]$TransferOnly
)
$ErrorActionPreference = 'Stop'
$identity = 'C:/Users/pc123/.ssh/id_ed25519'
$remote = 'wuzheyu@124.220.66.42'
$code = '/data/fast2/users/wuzheyu/projects/MultiFlowDock_Atlas_20261012/tools/apo_holo_atlas'
$relative = 'sources/AHoJ-DB/v2c/ahojdb_v2c.tar.gz'
$asset = Join-Path $LocalRoot $relative
$receipt = "$asset.source.json"
while (-not (Test-Path -LiteralPath $receipt)) {
    if ($DownloadPid -and -not (Get-Process -Id $DownloadPid -ErrorAction SilentlyContinue)) {
        throw 'AHoJ download exited without a completed receipt; inspect download error log.'
    }
    Start-Sleep -Seconds 30
}
$record = Get-Content -LiteralPath $receipt -Raw | ConvertFrom-Json
if ((Get-Item -LiteralPath $asset).Length -ne $record.bytes) { throw 'Local archive size mismatch.' }
$incoming = "$ServerRoot/work/ahoj_local_relay_20261012"
& ssh -i $identity -o BatchMode=yes -o ConnectTimeout=15 $remote "mkdir -p $incoming/AHoJ-DB/v2c"
if ($LASTEXITCODE) { throw 'Unable to create relay staging.' }
& scp -i $identity -o BatchMode=yes $asset $receipt "${remote}:$incoming/AHoJ-DB/v2c/"
if ($LASTEXITCODE) { throw 'Archive relay failed; local source preserved.' }
$script = @"
set -eu
PY=/data/fast2/users/wuzheyu/envs/docking/bin/python
`"`$PY`" $code/receive_sources.py --root $ServerRoot --incoming $incoming --source ahoj
if [ '$($TransferOnly.IsPresent.ToString().ToLowerInvariant())' = 'false' ]; then
test ! -e $ServerRoot/work/ahoj_import_20261012.log
nohup nice -n 10 `"`$PY`" -u $code/import_ahoj_archive.py --root $ServerRoot > $ServerRoot/work/ahoj_import_20261012.log 2>&1 < /dev/null &
printf '[AHOJ_IMPORT_STARTED] pid=%s\n' `"`$!`"
else
printf '[AHOJ_TRANSFER_READY] import remains paused\n'
fi
# end
"@
$script | & ssh -i $identity -o BatchMode=yes -o ConnectTimeout=15 $remote 'bash -s'
if ($LASTEXITCODE) { throw 'Remote verification/import launch failed.' }
