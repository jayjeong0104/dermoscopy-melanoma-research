param(
    [string]$DataRoot = "D:\SkinCancerData\SIIM_ISIC_2020"
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"

$url = "https://isic-archive.s3.amazonaws.com/challenges/2020/ISIC_2020_Training_JPEG.zip"
$archive = Join-Path $DataRoot "ISIC_2020_Training_JPEG.zip"
$imageDir = Join-Path $DataRoot "train"
$expectedImages = 33126
$expectedBytes = 24707698022

New-Item -ItemType Directory -Force -Path $DataRoot | Out-Null
New-Item -ItemType Directory -Force -Path $imageDir | Out-Null

$currentImages = @(Get-ChildItem -LiteralPath $imageDir -File -Recurse -Include *.jpg,*.jpeg -ErrorAction SilentlyContinue).Count
if ($currentImages -eq $expectedImages) {
    Write-Host "SIIM-ISIC 2020 is already extracted with $currentImages images."
    exit 0
}

$driveName = (Split-Path -Qualifier $DataRoot).TrimEnd(":")
$freeBytes = (Get-PSDrive -Name $driveName).Free
if ($freeBytes -lt ($expectedBytes * 2 + 5GB)) {
    throw "Insufficient free space on ${driveName}: for archive plus extraction."
}

Write-Host "Downloading the official SIIM-ISIC 2020 JPEG snapshot ($expectedBytes bytes)."
& curl.exe `
    --fail `
    --location `
    --continue-at - `
    --silent `
    --show-error `
    --retry 12 `
    --retry-delay 10 `
    --output $archive `
    $url
if ($LASTEXITCODE -ne 0) {
    throw "curl failed with exit code $LASTEXITCODE"
}

$actualBytes = (Get-Item -LiteralPath $archive).Length
if ($actualBytes -ne $expectedBytes) {
    throw "Archive size mismatch: expected $expectedBytes, found $actualBytes."
}

Add-Type -AssemblyName System.IO.Compression.FileSystem
$zip = [System.IO.Compression.ZipFile]::OpenRead($archive)
try {
    $archiveImages = @($zip.Entries | Where-Object { $_.FullName -match "\.(jpg|jpeg)$" }).Count
} finally {
    $zip.Dispose()
}
if ($archiveImages -ne $expectedImages) {
    throw "Archive contains $archiveImages JPEG images; expected $expectedImages."
}

Write-Host "Extracting $archiveImages verified archive entries."
& tar.exe -xf $archive -C $imageDir
if ($LASTEXITCODE -ne 0) {
    throw "Archive extraction failed with exit code $LASTEXITCODE"
}

$currentImages = @(Get-ChildItem -LiteralPath $imageDir -File -Recurse -Include *.jpg,*.jpeg).Count
if ($currentImages -ne $expectedImages) {
    throw "Extracted image count mismatch: expected $expectedImages, found $currentImages."
}

Write-Host "SIIM-ISIC 2020 download and extraction completed with $currentImages images."
