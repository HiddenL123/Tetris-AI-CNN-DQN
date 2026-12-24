param(
    [Parameter(Mandatory=$true)][string]$Config,
    [string]$Python = (Get-Command python -ErrorAction Stop).Source,
    [string]$TaskName = 'Tetris-Runpod-Results'
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$configPath = (Resolve-Path -LiteralPath $Config).Path
if ($configPath.Contains('"') -or $Python.Contains('"')) { throw 'Invalid quoted path' }
if (Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue) { throw 'Task exists; choose a new TaskName' }
$action = New-ScheduledTaskAction -Execute $Python -Argument ('-B -m tools.cloud.download --config "' + $configPath + '"') -WorkingDirectory $repo
$logon = New-ScheduledTaskTrigger -AtLogOn -User ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name)
$repeat = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 15)
$settings = New-ScheduledTaskSettingsSet -StartWhenAvailable -RunOnlyIfNetworkAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Hours 2) -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
$principal = New-ScheduledTaskPrincipal -UserId ([System.Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
Register-ScheduledTask -TaskName $TaskName -Action $action -Trigger @($logon,$repeat) -Settings $settings -Principal $principal -Description 'Download and SHA-256 verify Tetris results through Runpod S3; no GPU startup.'
