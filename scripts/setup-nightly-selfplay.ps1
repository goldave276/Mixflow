param(
  [string]$Time = "02:00",
  [int]$Pairs = 20,
  [int]$Candidates = 16,
  [switch]$Unregister
)

$ErrorActionPreference = "Stop"
$TaskName = "MixFlow-Nightly-SelfPlay"

if ($Unregister) {
  Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue
  Write-Host "Tâche '$TaskName' supprimée."
  exit 0
}

$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$BackendDir = Join-Path $RepoRoot "backend"
$PythonExe = Join-Path $BackendDir ".venv\Scripts\python.exe"

if (-not (Test-Path $PythonExe)) {
  throw "Environnement Python introuvable : $PythonExe"
}

$Action = New-ScheduledTaskAction `
  -Execute $PythonExe `
  -Argument "-m scripts.self_play --pairs $Pairs --candidates $Candidates" `
  -WorkingDirectory $BackendDir

$Trigger = New-ScheduledTaskTrigger -Daily -At $Time
$Settings = New-ScheduledTaskSettingsSet `
  -AllowStartIfOnBatteries `
  -DontStopIfGoingOnBatteries `
  -StartWhenAvailable `
  -ExecutionTimeLimit (New-TimeSpan -Hours 2)

Register-ScheduledTask `
  -TaskName $TaskName `
  -Action $Action `
  -Trigger $Trigger `
  -Settings $Settings `
  -Description "Entraînement autonome nocturne MixFlow (Stems + Policy + Critique)" `
  -Force | Out-Null

Write-Host "Tâche '$TaskName' enregistrée : tous les jours à $Time ($Pairs paires, $Candidates candidats)."
Write-Host "Pour tester tout de suite : Start-ScheduledTask -TaskName '$TaskName'"
Write-Host "Pour la supprimer : .\scripts\setup-nightly-selfplay.ps1 -Unregister"
