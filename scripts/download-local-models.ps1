param([switch]$Compact)
Set-Location (Split-Path -Parent $PSScriptRoot)
$ErrorActionPreference='Stop'
function Get-LocalWeights($repo,$name,$folder){
 New-Item -ItemType Directory -Force "data/$folder" | Out-Null
 curl.exe -fsSL --retry 2 "https://huggingface.co/$repo/resolve/main/$name" -o "data/$folder/$name"
 if($LASTEXITCODE){throw $name}
}
foreach($file in 'config.json','merges.txt','preprocessor_config.json','special_tokens_map.json','tokenizer.json','tokenizer_config.json','vocab.json','model.safetensors'){Get-LocalWeights 'patrickjohncyh/fashion-clip' $file 'fashionclip'}
if ($Compact) {
    & "$PSScriptRoot\download-compact.ps1"
} else {
    foreach($file in 'Qwen2.5-VL-3B-Instruct-q4_k_m.gguf','Qwen2.5-VL-3B-Instruct-mmproj-f16.gguf'){Get-LocalWeights 'Mungert/Qwen2.5-VL-3B-Instruct-GGUF' $file 'qwen'}
}
curl.exe -fsSL https://huggingface.co/datasets/VieVie31/LogoDet-3k/raw/main/README.md -o data/logo-card.md
curl.exe -fsSL --retry 2 https://huggingface.co/datasets/VieVie31/LogoDet-3k/resolve/main/data/train-00000-of-00006.parquet -o data/logos.parquet
if($LASTEXITCODE){throw 'LogoDet download failed'}
curl.exe -fsSL --retry 2 https://huggingface.co/datasets/VieVie31/LogoDet-3k/resolve/main/data/train-00001-of-00006.parquet -o data/logos2.parquet
if($LASTEXITCODE){throw 'Second LogoDet shard failed'}
curl.exe -fsSL https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt -o data/yolo11n.pt
if($LASTEXITCODE){throw 'YOLO base download failed'}
curl.exe -fsSL https://github.com/ggml-org/llama.cpp/releases/download/b13578/llama-b13578-bin-win-cpu-x64.zip -o data/llama.zip
if($LASTEXITCODE){throw 'Runtime download failed'}
Expand-Archive data/llama.zip data/llama -Force
