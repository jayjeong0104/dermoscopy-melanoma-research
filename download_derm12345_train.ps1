param(
    [string]$DestinationRoot = "D:\SkinCancerData\DERM12345"
)

$ErrorActionPreference = "Stop"
$files = @(
    @{
        Name = "derm12345_train_part_1.zip"
        Id = 10737001
        Bytes = 2546603585
        Md5 = "22678b59d31da37883159ab5e42679ac"
    },
    @{
        Name = "derm12345_train_part_2.zip"
        Id = 10737002
        Bytes = 2651572884
        Md5 = "83c043205737fc03f889ba3e65ea835f"
    }
)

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
foreach ($file in $files) {
    $archivePath = Join-Path $DestinationRoot $file.Name
    $url = "https://dataverse.harvard.edu/api/access/datafile/$($file.Id)"
    if (Test-Path -LiteralPath $archivePath) {
        $currentBytes = (Get-Item -LiteralPath $archivePath).Length
        if ($currentBytes -gt $file.Bytes) {
            throw "$($file.Name) is larger than the official file: $currentBytes bytes."
        }
        if ($currentBytes -eq $file.Bytes -and (Get-Md5 $archivePath) -eq $file.Md5) {
            Write-Output "Verified existing $($file.Name); skipping download."
            continue
        }
    }

    Write-Output "Downloading $($file.Name) to $archivePath"
    & curl.exe `
        --location `
        --fail `
        --retry 5 `
        --retry-delay 5 `
        --continue-at - `
        --output $archivePath `
        $url
    if ($LASTEXITCODE -ne 0) {
        throw "curl failed for $($file.Name) with exit code $LASTEXITCODE."
    }

    $actualBytes = (Get-Item -LiteralPath $archivePath).Length
    if ($actualBytes -ne $file.Bytes) {
        throw "$($file.Name) size mismatch: expected $($file.Bytes), received $actualBytes."
    }
    $actualMd5 = Get-Md5 $archivePath
    if ($actualMd5 -ne $file.Md5) {
        throw "$($file.Name) MD5 mismatch: expected $($file.Md5), received $actualMd5."
    }
    Write-Output "Verified $($file.Name): $actualBytes bytes, MD5 $actualMd5"
}
