param(
  [string]$Python = ""
)

$ErrorActionPreference = "Stop"

if (-not $Python) {
  $candidates = @(
    (Join-Path $PSScriptRoot ".venv\Scripts\python.exe"),
    (Join-Path $PSScriptRoot "venv\Scripts\python.exe"),
    (Join-Path $PSScriptRoot "..\karaose-editor\scripts\judgement-extractor\.venv\Scripts\python.exe"),
    "python"
  )

  foreach ($candidate in $candidates) {
    if ($candidate -eq "python" -or (Test-Path $candidate)) {
      $Python = $candidate
      break
    }
  }
}

Write-Host "Building mood-analyzer.exe using: $Python"

& $Python -m PyInstaller `
  --noconfirm `
  --clean `
  --onefile `
  --name "mood-analyzer" `
  --paths "src" `
  --collect-submodules "mood_analyzer" `
  --collect-all "librosa" `
  --collect-all "soundfile" `
  --collect-data "scipy" `
  "analyze.py"

if ($LASTEXITCODE -ne 0) {
  throw "PyInstaller failed with exit code $LASTEXITCODE"
}

Write-Host "Built: $(Join-Path $PSScriptRoot 'dist\mood-analyzer.exe')"
