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

powershell -NoProfile -Command "$dist = 'web\frontend\dist\index.html'; if (-not (Test-Path $dist)) { exit 2 }; $dt = (Get-Item $dist).LastWriteTimeUtc; $newer = Get-ChildItem -Path 'web\frontend\src','web\frontend\index.html','web\frontend\package.json','web\frontend\vite.config.ts' -Recurse -File -ErrorAction SilentlyContinue | Where-Object { $_.LastWriteTimeUtc -gt $dt } | Select-Object -First 1; if ($newer) { exit 2 } else { exit 0 }"
if errorlevel 2 (
  echo Building Web Frontend ^(web\frontend\dist^)...
  if not exist "web\frontend\node_modules" (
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
  pushd "web\frontend"
  call npm run build
  if errorlevel 1 (
    popd
    echo Frontend build failed.
    pause
    exit /b 1
  )
  popd
)

echo ========================================================================
echo Spinal CT Hybrid Demo (Web UI + API): http://127.0.0.1:8000/
echo Swagger API Docs:                   http://127.0.0.1:8000/docs
echo.
echo Browser will open automatically once the server finishes loading models.
echo To expose publicly via Cloudflare Tunnel, open another terminal and run:
echo   cloudflared tunnel --url http://localhost:8000
echo ========================================================================

start "" /B powershell -NoProfile -WindowStyle Hidden -Command "$u='http://127.0.0.1:8000/api/health'; for($i=0;$i -lt 120;$i++){ try { $r=Invoke-WebRequest -Uri $u -UseBasicParsing -TimeoutSec 2; if($r.StatusCode -eq 200){ Start-Process 'http://127.0.0.1:8000/'; break } } catch {}; Start-Sleep -Milliseconds 500 }"

".venv\Scripts\python.exe" -m uvicorn web.backend.main:app --host 127.0.0.1 --port 8000
if errorlevel 1 pause
