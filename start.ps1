# VERITAS Labs — One-Click Local Launcher (Windows PowerShell)
# Starts both the FastAPI ML backend (port 8000) and Vite frontend (port 5173).

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting VERITAS Labs Optical Forensics..." -ForegroundColor Cyan

# Start FastAPI ML backend if venv exists
$VenvPython = Join-Path $Root "backend\.venv\Scripts\python.exe"
if (Test-Path $VenvPython) {
  Write-Host "-> Launching Live ML Backend on http://127.0.0.1:8000" -ForegroundColor Green
  Start-Process powershell -ArgumentList @(
    "-NoExit",
    "-Command",
    "Set-Location '$Root'; & '$VenvPython' -m uvicorn app:app --app-dir backend --host 127.0.0.1 --port 8000"
  )
} else {
  Write-Host "-> backend\.venv not found; running frontend with built-in Local Signal Engine." -ForegroundColor Yellow
}

# Launch Vite frontend
Write-Host "-> Launching Frontend on http://localhost:5173" -ForegroundColor Green
Set-Location $Root
npm run dev -- --port 5173
