param([string]$Python = 'python')
$ErrorActionPreference = 'Stop'
$taskPreviousPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $PSScriptRoot 'src'
    & $Python -m unittest discover -s (Join-Path $PSScriptRoot 'tests') -v
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed.' }
} finally {
    $env:PYTHONPATH = $taskPreviousPythonPath
}

