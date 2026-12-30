Set-Location (Split-Path -Parent $PSScriptRoot)
$ErrorActionPreference='Stop'
foreach ($file in 'train-00000-of-00002-6cff4c59f91661c3.parquet','train-00001-of-00002-bb459e5ac5f01e71.parquet') {
curl.exe -fsSL --retry 2 "https://huggingface.co/datasets/ashraq/fashion-product-images-small/resolve/main/data/$file" -o "data/$file"
if ($LASTEXITCODE) { throw 'Dataset download failed' }
}
curl.exe -fsSL https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth -o data/mobile.pth
curl.exe -fsSL --retry 2 https://huggingface.co/laion/CLIP-ViT-B-32-laion2B-s34B-b79K/resolve/main/open_clip_model.safetensors -o data/clip.safetensors
curl.exe -fLsS --retry 2 https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2netp.onnx -o data/u2netp.onnx
