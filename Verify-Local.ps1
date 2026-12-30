param([switch]$Browser)
$ErrorActionPreference = 'Stop'
if ($env:DS_POSTGRES -or $env:DS_REDIS) {
    throw 'Use a shell without external storage configured for local checks.'
}
Push-Location $PSScriptRoot
try {
    $python = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $python)) {
        throw 'Set up the virtual environment using README.md first.'
    }
    $tests = @('test_inference.py', 'test_garments.py', 'test_isolation.py', 'test_pilot_access.py', 'test_durable.py', 'test_memory.py', 'test_personal.py', 'test_lens.py', 'test_planner.py', 'test_stylist.py', 'test_outfits.py')
    if ($Browser) {
        $tests += @('test_wardrobe.py', 'test_outfit_ui.py', 'test_planner_ui.py')
    }
    & $python -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed.' }
    foreach ($test in $tests) {
        Write-Host "Running $test"
        $options = @()
        if ($test -eq 'test_outfits.py') { $options += '--ai' }
        if ($Browser -and $test -eq 'test_stylist.py') { $options += '--live' }
        & $python $test @options
        if ($LASTEXITCODE -ne 0) { throw "Failed $test" }
    }
    Write-Host "Passed $($tests.Count) local test suites."
} finally {
    Pop-Location
}
