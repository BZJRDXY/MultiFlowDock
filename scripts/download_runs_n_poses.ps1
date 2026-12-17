param(
    [string]$Destination = 'H:/rawdata/RunsNPoses',
    [int]$RecordId = 18366081
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$root = [IO.Path]::GetFullPath($Destination)
[IO.Directory]::CreateDirectory($root) | Out-Null
$downloadLock = [IO.File]::Open((Join-Path $root 'download.lock'),
    [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)
try {
    $recordUrl = "https://zenodo.org/api/records/$RecordId"
    $metadataPath = Join-Path $root 'zenodo_record.json'
    if (-not (Test-Path -LiteralPath $metadataPath)) {
        Invoke-WebRequest -Uri $recordUrl -OutFile $metadataPath -TimeoutSec 60
    }
    $record = Get-Content -LiteralPath $metadataPath -Raw | ConvertFrom-Json
    if ([int]$record.id -ne $RecordId) { throw 'ZENODO_RECORD_ID_MISMATCH' }
    # Experimental ground truth only: do not acquire/use cofolding predictions.
    $keys = @('inputs.json', 'annotations.csv', 'OUTPUT_TERMS_OF_USE.md',
        'Legally_Binding_Terms_of_Use.txt', 'ground_truth.tar.gz',
        'all_similarity_scores.parquet')
    $verified = @()
    Write-Output "[START] $([DateTimeOffset]::Now.ToString('o')) record=$RecordId destination=$root"
    foreach ($key in $keys) {
        $entries = @($record.files | Where-Object { $_.key -eq $key })
        if ($entries.Count -ne 1) { throw "ZENODO_FILE_NOT_UNIQUE:$key" }
        $entry = $entries[0]
        if (-not $entry.checksum.StartsWith('md5:')) { throw "UNSUPPORTED_CHECKSUM:$key" }
        $expectedHash = $entry.checksum.Substring(4)
        $final = Join-Path $root $key
        $partial = "$final.partial"
        if (Test-Path -LiteralPath $final) {
            if ((Get-Item -LiteralPath $final).Length -ne [long]$entry.size -or
                (Get-FileHash -LiteralPath $final -Algorithm MD5).Hash.ToLowerInvariant() -ne $expectedHash) {
                throw "EXISTING_FILE_MISMATCH_PRESERVED:$final"
            }
        } else {
            $partialComplete = (Test-Path -LiteralPath $partial) -and
                (Get-Item -LiteralPath $partial).Length -eq [long]$entry.size
            if (-not $partialComplete) {
                Write-Output "[DOWNLOAD] $key bytes=$($entry.size)"
                # .NET networking works on this host; native curl stalls here.
                $downloaded = $false
                foreach ($attempt in 1..3) {
                    try {
                        $webArgs = @{Uri=$entry.links.self; OutFile=$partial; TimeoutSec=600}
                        if (Test-Path -LiteralPath $partial) { $webArgs.Resume = $true }
                        Invoke-WebRequest @webArgs
                        $downloaded = $true
                        break
                    } catch {
                        Write-Output "[DOWNLOAD_RETRY] file=$key attempt=$attempt error=$($_.Exception.Message)"
                        if ($attempt -eq 3) { throw }
                        Start-Sleep -Seconds 3
                    }
                }
                if (-not $downloaded) { throw "DOWNLOAD_FAILED:$key" }
            }
            if ((Get-Item -LiteralPath $partial).Length -ne [long]$entry.size -or
                (Get-FileHash -LiteralPath $partial -Algorithm MD5).Hash.ToLowerInvariant() -ne $expectedHash) {
                throw "DOWNLOAD_CHECKSUM_MISMATCH_PRESERVED:$partial"
            }
            Move-Item -LiteralPath $partial -Destination $final
        }
        $verified += [pscustomobject]@{file=$key; size=[long]$entry.size;
            md5=$expectedHash; sha256=(Get-FileHash -LiteralPath $final -Algorithm SHA256).Hash.ToLowerInvariant()}
        Write-Output "[VERIFIED] $key"
    }
    $receipt = [pscustomobject]@{status='DOWNLOAD_CONTENT_VERIFIED';
        verified_at=[DateTimeOffset]::Now.ToString('o'); record_id=$RecordId;
        source=$recordUrl; destination=$root; files=$verified;
        excluded=@('msa_files.tar.gz','prediction_files.tar.gz','predictions.tar.gz','posebusters_results.tar.gz');
        pt_created=$false; training_started=$false}
    $receipt | ConvertTo-Json -Depth 6 | Set-Content -LiteralPath (Join-Path $root 'download_receipt.json') -Encoding utf8
    Write-Output "[COMPLETE] $root"
} finally {
    $downloadLock.Dispose()
}
