@echo off
setlocal
set "PROJECT_ROOT=%~dp0..\..\.."
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_ROOT=%%~fI"
if not exist "%PROJECT_ROOT%\project.layout.json" set "PROJECT_ROOT=%~dp0..\.."
for %%I in ("%PROJECT_ROOT%") do set "PROJECT_ROOT=%%~fI"
set "VENV=%PROJECT_ROOT%\local\environments\study-v6-0"
set "PYTHON=%VENV%\Scripts\python.exe"
if not exist "%PYTHON%" (
  python -m venv "%VENV%"
  if errorlevel 1 (echo Python could not create the isolated V6 environment.& exit /b 1)
)
"%PYTHON%" -c "import librosa, numpy, soundfile, torch" >nul 2>&1
if errorlevel 1 (
  "%PYTHON%" -m pip install -r "%~dp0requirements.txt"
  if errorlevel 1 (echo V6 runtime dependencies could not be installed.& exit /b 1)
)
start "CNN V6.0 live monitor" "%PYTHON%" "%~dp0server.py"
for /l %%I in (1,1,60) do (
  "%PYTHON%" -c "from urllib.request import urlopen; urlopen('http://127.0.0.1:8770/api/health', timeout=1)" >nul 2>&1
  if not errorlevel 1 goto :ready
  timeout /t 1 /nobreak >nul
)
echo CNN V6.0 did not become ready within 60 seconds. Check the local monitor window for the startup error.
exit /b 1
:ready
start "" http://127.0.0.1:8770
endlocal
