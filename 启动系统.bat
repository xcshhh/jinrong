@echo off
setlocal
cd /d "%~dp0"
title Financial News Quant System

echo ============================================================
echo   Financial News Sentiment Quant System
echo   First run needs internet to install Python dependencies.
echo ============================================================
echo.

if exist ".venv\Scripts\python.exe" goto install_deps

echo [1/3] Creating Python virtual environment...
set "PYTHON_EXE=python"
if exist "C:\Users\Administrator\AppData\Local\Programs\Python\Python310\python.exe" set "PYTHON_EXE=C:\Users\Administrator\AppData\Local\Programs\Python\Python310\python.exe"
"%PYTHON_EXE%" -m venv .venv
if errorlevel 1 goto create_error

:install_deps
echo [2/3] Checking and installing dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto install_error

echo [3/3] Starting Streamlit...
echo Dashboard: http://127.0.0.1:8501
echo If the browser does not open, open the URL manually.
echo Press Ctrl+C or close this window to stop the server.
".venv\Scripts\python.exe" -m streamlit run app\streamlit_app.py
exit /b 0

:create_error
echo.
echo [ERROR] Failed to create .venv.
echo Try this command in the project folder:
echo python -m venv .venv
pause
exit /b 1

:install_error
echo.
echo [ERROR] Dependency installation failed.
echo Run this command in the project folder:
echo .\.venv\Scripts\python.exe -m pip install -r requirements.txt
pause
exit /b 1
