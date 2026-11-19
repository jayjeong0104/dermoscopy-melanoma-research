param(
    [Parameter(Mandatory = $true)]
    [string]$PidFile,
    [int]$MaximumHours = 12
)

$ErrorActionPreference = "Stop"

$signature = @'
using System;
using System.Runtime.InteropServices;

public static class SleepControl
{
    [DllImport("kernel32.dll", SetLastError = true)]
    public static extern uint SetThreadExecutionState(uint executionState);
}
'@

Add-Type -TypeDefinition $signature

$esContinuous = [Convert]::ToUInt32("80000000", 16)
$esSystemRequired = [uint32]0x00000001
$deadline = (Get-Date).AddHours($MaximumHours)

try {
    $state = [SleepControl]::SetThreadExecutionState($esContinuous -bor $esSystemRequired)
    if ($state -eq 0) {
        throw "SetThreadExecutionState failed with Win32 error $([Runtime.InteropServices.Marshal]::GetLastWin32Error())."
    }

    while ((Test-Path -LiteralPath $PidFile) -and ((Get-Date) -lt $deadline)) {
        Start-Sleep -Seconds 30
        [void][SleepControl]::SetThreadExecutionState($esContinuous -bor $esSystemRequired)
    }
}
finally {
    [void][SleepControl]::SetThreadExecutionState($esContinuous)
}
