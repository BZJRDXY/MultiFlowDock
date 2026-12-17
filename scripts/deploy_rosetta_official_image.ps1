param(
    [string]$ArtifactDirectory = 'G:/桌面/MultiFlowDock_file/software/joint_postprocess_deploy_20261016'
)
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$rosettaDigest = '6cf00cb0fa4c8ba68e957d30ba376f089cdc11ed8ef868f4684cd38af4da9bef'
$rosettaImageDigest = '59b9166d5cf3f5e06e95df42be1f363855e19542e2b5c82bc06a67cb2e027980'
$rosettaDestination = Join-Path $ArtifactDirectory 'rosetta_main_layer.tar.gz'
New-Item -ItemType Directory -Path $ArtifactDirectory -Force | Out-Null
$rosettaToken = (Invoke-RestMethod -Uri 'https://auth.docker.io/token?service=registry.docker.io&scope=repository:rosettacommons/rosetta:pull' -TimeoutSec 30).token
$rosettaHandler = [System.Net.Http.HttpClientHandler]::new()
$rosettaClient = [System.Net.Http.HttpClient]::new($rosettaHandler)
$rosettaClient.Timeout = [TimeSpan]::FromMinutes(25)
$rosettaClient.DefaultRequestHeaders.Authorization = [System.Net.Http.Headers.AuthenticationHeaderValue]::new('Bearer', $rosettaToken)
$rosettaManifest = $rosettaClient.GetStringAsync("https://registry-1.docker.io/v2/rosettacommons/rosetta/manifests/sha256:$rosettaImageDigest").GetAwaiter().GetResult()
$rosettaManifest | Set-Content -LiteralPath (Join-Path $ArtifactDirectory 'rosetta_official_manifest.json') -Encoding utf8
$rosettaWatch = [Diagnostics.Stopwatch]::StartNew()
if (-not (Test-Path -LiteralPath $rosettaDestination)) {
    $rosettaResponse = $rosettaClient.GetAsync("https://registry-1.docker.io/v2/rosettacommons/rosetta/blobs/sha256:$rosettaDigest", [System.Net.Http.HttpCompletionOption]::ResponseHeadersRead).GetAwaiter().GetResult()
    $rosettaResponse.EnsureSuccessStatusCode() | Out-Null
    $rosettaStream = $rosettaResponse.Content.ReadAsStreamAsync().GetAwaiter().GetResult()
    $rosettaFile = [IO.File]::Open("$rosettaDestination.partial", [IO.FileMode]::CreateNew)
    try {
        $rosettaBuffer = [byte[]]::new(4194304)
        $rosettaTotal = [long]0
        $rosettaLastReport = 0
        while (($rosettaCount = $rosettaStream.Read($rosettaBuffer, 0, $rosettaBuffer.Length)) -gt 0) {
            $rosettaFile.Write($rosettaBuffer, 0, $rosettaCount)
            $rosettaTotal += $rosettaCount
            if ($rosettaWatch.Elapsed.TotalSeconds - $rosettaLastReport -ge 30) {
                @{bytes=$rosettaTotal;seconds=[int]$rosettaWatch.Elapsed.TotalSeconds} | ConvertTo-Json -Compress
                $rosettaLastReport = $rosettaWatch.Elapsed.TotalSeconds
            }
        }
    } finally {
        $rosettaFile.Dispose()
        $rosettaStream.Dispose()
    }
    if ($rosettaTotal -ne 2105606301) { throw 'Official Rosetta layer size mismatch' }
    $rosettaActualHash = (Get-FileHash -LiteralPath "$rosettaDestination.partial" -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($rosettaActualHash -ne $rosettaDigest) { throw 'Official Rosetta layer digest mismatch' }
    Move-Item -LiteralPath "$rosettaDestination.partial" -Destination $rosettaDestination
}
$rosettaReceipt = @{source='Official Docker Hub rosettacommons/rosetta linux/amd64';manifest_sha256=$rosettaImageDigest;layer_sha256=$rosettaDigest;path=$rosettaDestination;bytes=(Get-Item -LiteralPath $rosettaDestination).Length;seconds=$rosettaWatch.Elapsed.TotalSeconds}
$rosettaReceipt | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $ArtifactDirectory 'rosetta_download_receipt.json') -Encoding utf8
$rosettaReceipt | ConvertTo-Json -Compress
& scp -q -i 'C:/Users/pc123/.ssh/id_ed25519' $rosettaDestination 'wuzheyu@124.220.66.42:/data/exp/users/wuzheyu/outputs/evaluations/joint_postprocess12_20261016_2016/software/'
if ($LASTEXITCODE -ne 0) { throw 'Rosetta layer transfer failed' }
$rosettaClient.Dispose()
