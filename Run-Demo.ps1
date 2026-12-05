param(
    [string]$Python = 'python',
    [ValidateSet('scan','phase-shift','unique')][string]$Workload = 'scan'
)
$ErrorActionPreference = 'Stop'
$taskPreviousPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
    & $Python -m kv_cache_lab verify-reference
    if ($LASTEXITCODE -ne 0) { throw 'Upstream source verification failed.' }
    & $Python -m kv_cache_lab replay --workload $Workload --output (Join-Path $PSScriptRoot "reports\replay-$Workload.json")
    if ($LASTEXITCODE -ne 0) { throw 'Replay failed.' }
} finally {
    $env:PYTHONPATH = $taskPreviousPythonPath
}

