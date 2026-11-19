param(
    [string]$DestinationRoot = "D:\SkinCancerData\DERM12345"
)

$ErrorActionPreference = "Stop"
$url = "https://dataverse.harvard.edu/api/access/datafile/10736995"
$expectedBytes = 1364209784
$expectedMd5 = "eaf822e5a3951875b7466047426b2358"

function Get-Md5([string]$Path) {
    $md5 = [System.Security.Cryptography.MD5]::Create()
    $stream = [System.IO.File]::OpenRead($Path)
    try {
        return -join ($md5.ComputeHash($stream) | ForEach-Object { $_.ToString("x2") })
    }
    finally {
        $stream.Dispose()
        $md5.Dispose()
    }
}

New-Item -ItemType Directory -Path $DestinationRoot -Force | Out-Null
$archivePath = Join-Path $DestinationRoot "derm12345_test.zip"

if (Test-Path -LiteralPath $archivePath) {
    $currentBytes = (Get-Item -LiteralPath $archivePath).Length
    if ($currentBytes -gt $expectedBytes) {
        throw "Existing archive is larger than the official file: $currentBytes bytes."
    }
    if ($currentBytes -eq $expectedBytes -and (Get-Md5 $archivePath) -eq $expectedMd5) {
        Write-Output "Verified existing DERM12345 test archive: $currentBytes bytes, MD5 $expectedMd5"
        exit 0
    }
}

Write-Output "Downloading the official DERM12345 test archive to $archivePath"
& curl.exe `
    --location `
    --fail `
    --retry 5 `
    --retry-delay 5 `
    --continue-at - `
    --output $archivePath `
    $url
if ($LASTEXITCODE -ne 0) {
    throw "curl failed with exit code $LASTEXITCODE."
}

$actualBytes = (Get-Item -LiteralPath $archivePath).Length
if ($actualBytes -ne $expectedBytes) {
    throw "Archive size mismatch: expected $expectedBytes bytes, received $actualBytes."
}

$actualMd5 = Get-Md5 $archivePath
if ($actualMd5 -ne $expectedMd5) {
    throw "Archive MD5 mismatch: expected $expectedMd5, received $actualMd5."
}

Write-Output "Verified DERM12345 test archive: $actualBytes bytes, MD5 $actualMd5"
