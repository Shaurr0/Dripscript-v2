$ErrorActionPreference='Stop'
$target=Join-Path (Split-Path -Parent $PSScriptRoot) 'data/qwen'
New-Item -ItemType Directory -Force -Path $target | Out-Null
function Save-CompactModel($Repository,$Revision,$File,$Digest) {
    $path=Join-Path $target $File
    if (Test-Path -LiteralPath $path) {
        if ((Get-FileHash -LiteralPath $path).Hash -eq $Digest) { return }
        throw "Checksum mismatch in existing file $File"
    }
    $pending="$path.partial"
    curl.exe -fsSL --retry 3 "https://huggingface.co/$Repository/resolve/$Revision/$File" -o $pending
    if ($LASTEXITCODE -or (Get-FileHash -LiteralPath $pending).Hash -ne $Digest) { throw "Could not verify $File" }
    Move-Item -LiteralPath $pending -Destination $path
    Write-Host "Verified $File"
}
$vision='ggml-org/SmolVLM-500M-Instruct-GGUF'
$revision='72e986006ef53e37cdd3f6d4241c90b0f01df376'
Save-CompactModel $vision $revision 'SmolVLM-500M-Instruct-Q8_0.gguf' '9d4612de6a42214499e301494a3ecc2be0abdd9de44e663bda63f1152fad1bf4'
Save-CompactModel $vision $revision 'mmproj-SmolVLM-500M-Instruct-Q8_0.gguf' 'd1eb8b6b23979205fdf63703ed10f788131a3f812c7b1f72e0119d5d81295150'
Save-CompactModel 'Qwen/Qwen2.5-0.5B-Instruct-GGUF' '9217f5db79a29953eb74d5343926648285ec7e67' 'qwen2.5-0.5b-instruct-q4_k_m.gguf' '74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db'
