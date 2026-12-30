$ErrorActionPreference = 'Stop'
$folder = Join-Path (Split-Path -Parent $PSScriptRoot) 'data/fashionpedia'
New-Item -ItemType Directory -Path $folder -Force | Out-Null
function Save-InstanceAsset([string]$Url, [string]$Destination, [long]$Bytes) {
    if (!(Test-Path -LiteralPath $Destination)) {
        curl.exe --fail --location --retry 3 -C - --output "$Destination.partial" $Url
        if ($LASTEXITCODE -or (Get-Item -LiteralPath "$Destination.partial").Length -ne $Bytes) {
            throw "Incomplete download $Destination"
        }
        Move-Item -LiteralPath "$Destination.partial" -Destination $Destination
    }
    if ((Get-Item -LiteralPath $Destination).Length -ne $Bytes) {
        throw "Check existing file $Destination"
    }
}
$weights = Join-Path (Split-Path -Parent $PSScriptRoot) 'data/yolo11s-seg.pt'
Save-InstanceAsset 'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11s-seg.pt' $weights 20669228
if ((Get-FileHash -LiteralPath $weights -Algorithm SHA256).Hash -ne '1CAA81C0195412EFA411B632BCFB8C184939DDDB6AE41F6A80C41B211FF257C3') {
    throw 'Unexpected pretrained checkpoint'
}
$source = 'https://s3.amazonaws.com/ifashionist-dataset'
Save-InstanceAsset "$source/annotations/instances_attributes_val2020.json" (Join-Path $folder 'instances_attributes_val2020.json') 14533475
Save-InstanceAsset "$source/annotations/instances_attributes_train2020.json" (Join-Path $folder 'instances_attributes_train2020.json') 542193045
Save-InstanceAsset "$source/images/val_test2020.zip" (Join-Path $folder 'val_test2020.zip') 236499034
Save-InstanceAsset "$source/images/train2020.zip" (Join-Path $folder 'train2020.zip') 3344364592

