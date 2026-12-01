@echo off
setlocal
set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
set "BOX=%~dp0.."
set "PORT=%~1"
if not defined PORT set "PORT=50125"
set "PYTHON=%BOX%\.local\venv\Scripts\python.exe"
if not exist "%PYTHON%" set "PYTHON=%BOX%\irodori-tts\.venv\Scripts\python.exe"
if not exist "%BOX%\logs" mkdir "%BOX%\logs"
powershell.exe -NoProfile -Command "try { $p=(Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction Stop).OwningProcess; Write-Output ('Irodori Engine is already running (PID ' + $p + ').'); exit 0 } catch { exit 1 }" >> "%BOX%\logs\browser-engine.log" 2>&1
if not errorlevel 1 exit /b 0
rem The editor settings write .local\engine-backend.json ({"backend":"python"|"rust"}). Missing means Python (stable).
set "BACKEND=python"
if exist "%BOX%\.local\engine-backend.json" findstr /r /c:"\"backend\" *: *\"rust\"" "%BOX%\.local\engine-backend.json" >nul 2>&1 && set "BACKEND=rust"
rem open_browser.bat --engine rust|python overrides the saved choice for this session only.
if /i "%KATARIBE_ENGINE_BACKEND%"=="rust" set "BACKEND=rust"
if /i "%KATARIBE_ENGINE_BACKEND%"=="python" set "BACKEND=python"
if /i not "%BACKEND%"=="rust" goto run_python
set "RS_EXE=%KATARIBE_RS_EXE%"
if not defined RS_EXE set "RS_EXE=%BOX%\.local\rust-engine\kataribe-rs.exe"
set "RS_PLANS=%KATARIBE_RS_PLANS%"
if not defined RS_PLANS set "RS_PLANS=%BOX%\.local\rust-engine\plans"
for %%I in ("%RS_EXE%") do set "RS_DIR=%%~dpI"
if exist "%RS_EXE%" if exist "%RS_PLANS%\" if not exist "%RS_DIR%install.partial" goto run_rust
echo [engine] Rust engine selected but not ready (exe: %RS_EXE%, plans: %RS_PLANS%). Starting the Python engine instead. >> "%BOX%\logs\browser-engine.log"
:run_python
"%PYTHON%" -u "%BOX%\irodori-tts\wrapper\editor_engine.py" --host 127.0.0.1 --port %PORT% >> "%BOX%\logs\browser-engine.log" 2>&1
exit /b %errorlevel%
:run_rust
set "KATARIBE_HOME=%BOX%"
set "KATARIBE_SETTINGS=%BOX%\.local\rust-engine\rust-settings.json"
set "KATARIBE_SPEAKER_SAVE_DIR=%BOX%\speakers"
set "IRODORI_RUNTIME_DIR=%BOX%\runtime"
set "IRODORI_HF_HOME=%BOX%\.cache\huggingface"
set "HF_HOME=%BOX%\.cache\huggingface"
set "IRODORI_CACHE_DIR=%BOX%\.cache\irodori-tts-cache"
set "IRODORI_MODEL_DIR=%BOX%\models"
set "IRODORI_EMBED_DIR=%BOX%\speakers"
set "IRODORI_OUT_DIR=%BOX%\outputs"
"%RS_EXE%" serve "%RS_PLANS%" %PORT% >> "%BOX%\logs\browser-engine.log" 2>&1
exit /b %errorlevel%
