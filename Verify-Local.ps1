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
    $tests = @('tests.test_inference', 'tests.test_garments', 'tests.test_isolation', 'tests.test_pilot_access', 'tests.test_durable', 'tests.test_memory', 'tests.test_personal', 'tests.test_lens', 'tests.test_planner', 'tests.test_stylist', 'tests.test_outfits')
    if ($Browser) {
        $tests += @('tests.test_wardrobe', 'tests.test_outfit_ui', 'tests.test_planner_ui')
    }
    & $python -m pip check
    if ($LASTEXITCODE -ne 0) { throw 'Dependency check failed.' }
    foreach ($test in $tests) {
        Write-Host "Running $test"
        $options = @()
        if ($test -eq 'tests.test_outfits') { $options += '--ai' }
        if ($Browser -and $test -eq 'tests.test_stylist') { $options += '--live' }
        & $python -m $test @options
        if ($LASTEXITCODE -ne 0) { throw "Failed $test" }
    }
    Write-Host "Passed $($tests.Count) local test suites."
} finally {
    Pop-Location
}
