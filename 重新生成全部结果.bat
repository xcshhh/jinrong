@echo off
setlocal
cd /d "%~dp0"
title Financial News Quant System - Regenerate Results

if exist ".venv\Scripts\python.exe" goto install_deps
set "PYTHON_EXE=python"
if exist "C:\Users\Administrator\AppData\Local\Programs\Python\Python310\python.exe" set "PYTHON_EXE=C:\Users\Administrator\AppData\Local\Programs\Python\Python310\python.exe"
"%PYTHON_EXE%" -m venv .venv
if errorlevel 1 goto error

:install_deps
echo [1/4] Installing dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto error

echo [2/4] Collecting data...
".venv\Scripts\python.exe" scripts\collect_data.py --pages 150
if errorlevel 1 goto error

echo [3/4] Running pipeline...
".venv\Scripts\python.exe" scripts\run_pipeline.py
if errorlevel 1 goto error

echo [4/4] Running tests...
".venv\Scripts\python.exe" -m unittest discover -s tests -v
if errorlevel 1 goto error

echo.
echo All results were regenerated.
pause
exit /b 0

:error
echo.
echo [ERROR] Execution failed. Check the messages above.
pause
exit /b 1

