param(
    [Parameter(Mandatory=$true)][string]$Model,
    [string]$Python = 'python',
    [int]$Count = 24,
    [int]$Repeats = 3
)
$ErrorActionPreference = 'Stop'
$taskPreviousPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
    & $Python -m kv_cache_lab gpu --model $Model --count $Count --repeats $Repeats --output (Join-Path $PSScriptRoot 'reports\gpu-report.json')
    if ($LASTEXITCODE -ne 0) { throw 'GPU validation failed; inspect the report or error output.' }
} finally {
    $env:PYTHONPATH = $taskPreviousPythonPath
}

