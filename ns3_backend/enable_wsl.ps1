# Run as Administrator. Enable prerequisites without restarting the computer.
$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$logDirectory = Join-Path $projectRoot 'tmp\ns3-setup'
New-Item -ItemType Directory -Force -Path $logDirectory | Out-Null
$logPath = Join-Path $logDirectory 'windows-features.log'
Start-Transcript -Path $logPath -Force | Out-Null
try {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $principal = New-Object Security.Principal.WindowsPrincipal($identity)
    if (-not $principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw 'This prerequisite step requires an Administrator PowerShell.'
    }
    $restartRequired = $false
    foreach ($feature in @('VirtualMachinePlatform', 'Microsoft-Windows-Subsystem-Linux')) {
        $current = Get-WindowsOptionalFeature -Online -FeatureName $feature
        if ($current.State -ne 'Enabled') {
            $result = Enable-WindowsOptionalFeature -Online -FeatureName $feature -All -NoRestart
            $restartRequired = $restartRequired -or $result.RestartNeeded
        }
    }
    $processors = Get-CimInstance Win32_Processor | Select-Object Name, VirtualizationFirmwareEnabled, SecondLevelAddressTranslationExtensions
    $status = @{
        restart_required = $restartRequired
        processors = @($processors)
        timestamp = (Get-Date).ToString('o')
    }
    $status | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $logDirectory 'windows-status.json') -Encoding UTF8
    Write-Output ($status | ConvertTo-Json -Depth 5)
} finally {
    Stop-Transcript | Out-Null
}
