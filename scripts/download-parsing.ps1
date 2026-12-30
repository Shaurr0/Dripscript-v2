$ErrorActionPreference='Stop'
$folder=Join-Path (Split-Path -Parent $PSScriptRoot) 'data/atr'
New-Item -ItemType Directory -Force $folder | Out-Null
$root='https://huggingface.co/datasets/mattmdjaga/human_parsing_dataset/resolve/db120bb5c18c146a8fbd2160f7575a288269fe7d/data'
function Save-ParsingShard($File,$Digest) {
    $path=Join-Path $folder $File
    if (!(Test-Path -LiteralPath $path)) {
        curl.exe -fsSL --retry 3 "$root/$File" -o "$path.partial"
        if ($LASTEXITCODE -or (Get-FileHash -LiteralPath "$path.partial").Hash -ne $Digest) { throw "Invalid download $File" }
        Move-Item -LiteralPath "$path.partial" -Destination $path
    }
    if ((Get-FileHash -LiteralPath $path).Hash -ne $Digest) { throw "Unexpected file $File" }
    Write-Host "Verified $File"
}
Save-ParsingShard 'train-00000-of-00002-f3a663f7140ee7fd.parquet' 'e7cec162c612c19a87faff3cf13e118c61fdfcae140a494c969c7fefe5bb5e42'
Save-ParsingShard 'train-00001-of-00002-74610e243c32d5d6.parquet' 'cf4b78a6173d5fb93bda442548e74478764ccc89f5a7be5291773fe2045701c8'
