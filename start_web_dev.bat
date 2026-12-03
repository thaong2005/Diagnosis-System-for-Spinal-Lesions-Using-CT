@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Missing .venv. Follow docs\guides\windows_integration.md first.
  pause
  exit /b 1
)

".venv\Scripts\python.exe" -c "import fastapi, uvicorn, multipart, SimpleITK, torch"
if errorlevel 1 (
  echo Missing web dependencies. Run: .venv\Scripts\python.exe -m pip install -r web\backend\requirements-web.txt
  pause
  exit /b 1
)

if not exist "web\frontend\node_modules" (
  echo Installing frontend dependencies...
  pushd "web\frontend"
  call npm install
  if errorlevel 1 (
    popd
    echo Failed to install frontend dependencies.
    pause
    exit /b 1
  )
  popd
)

echo ========================================================================
echo Spinal CT Hybrid Demo - Hot-Reload Dev Mode
echo   Backend API:  http://127.0.0.1:8000
echo   Frontend Dev: http://127.0.0.1:5173/ ^(Vite /api proxy^)
echo Press Q or Ctrl+C in this window to stop both servers cleanly.
echo ========================================================================

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$root = (Get-Location).Path;" ^
  "$py = Join-Path $root '.venv\Scripts\python.exe';" ^
  "$fe = Join-Path $root 'web\frontend';" ^
  "$beProc = Start-Process -FilePath $py -ArgumentList '-m','uvicorn','web.backend.main:app','--host','127.0.0.1','--port','8000' -WorkingDirectory $root -PassThru;" ^
  "$feProc = Start-Process -FilePath 'cmd.exe' -ArgumentList '/c','npm','run','dev' -WorkingDirectory $fe -PassThru;" ^
  "try {" ^
  "  $opened = $false;" ^
  "  for ($i = 0; $i -lt 120; $i++) {" ^
  "    if ($beProc.HasExited -or $feProc.HasExited) { break };" ^
  "    try {" ^
  "      $h = Invoke-WebRequest -Uri 'http://127.0.0.1:8000/api/health' -UseBasicParsing -TimeoutSec 2;" ^
  "      $v = Invoke-WebRequest -Uri 'http://127.0.0.1:5173/' -UseBasicParsing -TimeoutSec 2;" ^
  "      if ($h.StatusCode -eq 200 -and $v.StatusCode -eq 200) { Start-Process 'http://127.0.0.1:5173/'; $opened = $true; break }" ^
  "    } catch {};" ^
  "    Start-Sleep -Milliseconds 500;" ^
  "  };" ^
  "  if ($opened) { Write-Host 'Both servers ready at http://127.0.0.1:5173/ (press Q to stop)...' };" ^
  "  while (-not $beProc.HasExited -and -not $feProc.HasExited) {" ^
  "    if ([Console]::KeyAvailable) { $k = [Console]::ReadKey($true); if ($k.Key -eq 'Q' -or $k.Key -eq 'Enter') { break } };" ^
  "    Start-Sleep -Milliseconds 250;" ^
  "  };" ^
  "} finally {" ^
  "  Write-Host 'Stopping Backend and Frontend servers...';" ^
  "  if ($feProc -and -not $feProc.HasExited) { & taskkill /PID $feProc.Id /T /F > $null 2>&1 };" ^
  "  if ($beProc -and -not $beProc.HasExited) { & taskkill /PID $beProc.Id /T /F > $null 2>&1 };" ^
  "}"

if errorlevel 1 pause
