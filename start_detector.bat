@echo off
setlocal
cd /d "%~dp0"
set "PYTHON_EXE=%~dp0..\..\local\study-v5-1\venvs\v51-frontend\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
  echo The local V5.1 frontend environment is missing. Create it with Python 3.12 and requirements-live.txt.
  exit /b 1
)
"%PYTHON_EXE%" scripts\check_live_environment.py
if errorlevel 1 exit /b 1
"%PYTHON_EXE%" scripts\live_detector.py --check
if errorlevel 1 exit /b 1
"%PYTHON_EXE%" scripts\launch_detector.py
exit /b %ERRORLEVEL%
