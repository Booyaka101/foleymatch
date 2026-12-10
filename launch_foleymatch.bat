@echo off
setlocal
cd /d "%~dp0"

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "VENV_CLI=%~dp0.venv\Scripts\foleymatch.exe"
set "HOST=127.0.0.1"
set "PORT=8765"

if not exist "%VENV_CLI%" (
    echo [FoleyMatch] Virtual environment not found. Running first-time Windows setup...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_windows.ps1"
    if errorlevel 1 (
        echo [FoleyMatch] Setup failed. Review the output above.
        pause
        exit /b 1
    )
)

echo [FoleyMatch] Starting local studio server at http://%HOST%:%PORT% ...
start "" /b powershell -NoProfile -Command "$url='http://%HOST%:%PORT%'; for($i=0;$i -lt 30;$i++){ try { $null = Invoke-WebRequest -UseBasicParsing -Uri ($url + '/api/stats') -TimeoutSec 1; break } catch { Start-Sleep -Milliseconds 500 } }; Start-Process $url"

"%VENV_CLI%" serve --host %HOST% --port %PORT% %*
if errorlevel 1 (
    echo [FoleyMatch] Server exited with an error.
    pause
    exit /b 1
)
endlocal
