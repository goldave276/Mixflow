param(
  [int]$Port = 18080,
  [string]$FrontendOrigin = '*'
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$backendRoot = Join-Path $repoRoot 'backend'
$pythonExe = Join-Path $backendRoot '.venv\Scripts\python.exe'

if (-not (Test-Path -LiteralPath $pythonExe)) {
  throw "Environnement Python introuvable : $pythonExe`nCrée d'abord backend\.venv puis installe backend\requirements.txt."
}

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
  throw 'FFmpeg est requis pour analyser et rendre les previews audio. Ajoute ffmpeg au PATH puis relance.'
}

$env:OMP_NUM_THREADS = if ($env:OMP_NUM_THREADS) { $env:OMP_NUM_THREADS } else { '4' }
$env:MKL_NUM_THREADS = if ($env:MKL_NUM_THREADS) { $env:MKL_NUM_THREADS } else { '4' }
$env:OPENBLAS_NUM_THREADS = if ($env:OPENBLAS_NUM_THREADS) { $env:OPENBLAS_NUM_THREADS } else { '4' }
$env:NUMEXPR_MAX_THREADS = if ($env:NUMEXPR_MAX_THREADS) { $env:NUMEXPR_MAX_THREADS } else { '4' }
$env:MIXFLOW_ENABLE_CLAP = '0'
$env:MIXFLOW_ALLOWED_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173,$FrontendOrigin"

Write-Host ''
Write-Host 'MixFlow local engine' -ForegroundColor Cyan
Write-Host "API     : http://127.0.0.1:$Port"
Write-Host "Health  : http://127.0.0.1:$Port/health"
Write-Host 'CLAP    : désactivé (entraînement léger et sûr pour la mémoire)'
Write-Host 'Arrêt   : Ctrl+C'
Write-Host ''

Push-Location $repoRoot
try {
  & $pythonExe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port $Port --workers 1
  if ($LASTEXITCODE -ne 0) {
    throw "FastAPI s'est arrêté avec le code $LASTEXITCODE."
  }
}
finally {
  Pop-Location
}
