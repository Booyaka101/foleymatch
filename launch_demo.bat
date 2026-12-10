@echo off
setlocal
cd /d "%~dp0"

set "VENV_PY=%~dp0.venv\Scripts\python.exe"
set "VENV_CLI=%~dp0.venv\Scripts\foleymatch.exe"
set "DEMO_DB=%~dp0demo_workspace\demo_vault.duckdb"
set "DEMO_VIDEOS=%~dp0demo_workspace\sample_videos"
set "HOST=127.0.0.1"
set "PORT=8765"

if not exist "%VENV_CLI%" (
    echo [FoleyMatch Demo] Virtual environment not found. Running first-time Windows setup...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\setup_windows.ps1"
    if errorlevel 1 (
        echo [FoleyMatch Demo] Setup failed. Review the output above.
        pause
        exit /b 1
    )
)

if not exist "%DEMO_DB%" (
    echo [FoleyMatch Demo] Demo vault not found. Building demo_workspace...
    "%VENV_PY%" "%~dp0scripts\build_demo.py"
    if errorlevel 1 (
        echo [FoleyMatch Demo] Demo build failed. Review the output above.
        pause
        exit /b 1
    )
)

echo [FoleyMatch Demo] Starting studio with pre-indexed 500-file SFX vault at http://%HOST%:%PORT% ...
start "" /b powershell -NoProfile -Command "$url='http://%HOST%:%PORT%'; for($i=0;$i -lt 30;$i++){ try { $null = Invoke-WebRequest -UseBasicParsing -Uri ($url + '/api/stats') -TimeoutSec 1; break } catch { Start-Sleep -Milliseconds 500 } }; Start-Process $url"

"%VENV_CLI%" serve --db "%DEMO_DB%" --demos-dir "%DEMO_VIDEOS%" --host %HOST% --port %PORT% %*
if errorlevel 1 (
    echo [FoleyMatch Demo] Server exited with an error.
    pause
    exit /b 1
)
endlocal
