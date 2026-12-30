Set-Location (Split-Path -Parent $PSScriptRoot)
New-Item -ItemType Directory -Force data/polyvore | Out-Null
foreach($file in 'categories.csv','disjoint/train.json','disjoint/valid.json','disjoint/test.json','polyvore_item_metadata.json'){
 $name=Split-Path $file -Leaf
 curl.exe -fsSL --retry 2 "https://huggingface.co/datasets/Stylique/Polyvore/resolve/main/$file" -o "data/polyvore/$name"
 if($LASTEXITCODE){throw $name}
}
curl.exe -fsSL --retry 2 https://huggingface.co/datasets/Stylique/Polyvore/resolve/main/images.zip -o data/polyvore/images.zip
if($LASTEXITCODE){throw 'Image download failed'}
