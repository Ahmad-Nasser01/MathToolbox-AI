@echo off
REM First run: creates .venv and installs packages (a few minutes, needs internet).
REM Later runs start at once. Needs Python 3.10, 3.11 or 3.12 (the OCR package does not support 3.13+).
cd /d "%~dp0"
if exist .venv\Scripts\python.exe goto run

set PYCMD=
py -3.12 --version >nul 2>&1 && set PYCMD=py -3.12
if not defined PYCMD py -3.11 --version >nul 2>&1 && set PYCMD=py -3.11
if not defined PYCMD py -3.10 --version >nul 2>&1 && set PYCMD=py -3.10
if not defined PYCMD (
  echo.
  echo Python 3.12 was not found.
  echo Install it from https://www.python.org/downloads/release/python-3128/
  echo  - choose "Windows installer (64-bit)"
  echo  - tick "Add python.exe to PATH" during install
  echo Then run this file again.
  pause
  exit /b 1
)
echo Creating virtual environment with %PYCMD% ...
%PYCMD% -m venv .venv || goto fail
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt || goto fail

:run
.venv\Scripts\python.exe -m streamlit run mathtoolbox\app.py
pause
exit /b 0

:fail
echo.
echo Setup failed. Delete the .venv folder, check your internet connection and try again.
rmdir /s /q .venv 2>nul
pause
exit /b 1
