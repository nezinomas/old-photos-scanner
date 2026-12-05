@echo off
rem Old photos scanner - double-click to start scanning.
rem Extra commands:  scan.bat devices | scan.bat info | scan.bat process FRONT BACK | scan.bat --help
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"

if exist "%PY%" goto check_deps
echo First run: creating the Python environment in .venv ...
where py >nul 2>nul
if %errorlevel%==0 (
    py -3 -m venv .venv
) else (
    python -m venv .venv
)
if not exist "%PY%" (
    echo.
    echo Could not create the Python environment.
    echo Install Python 3.10 or newer from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" during setup, then run this again.
    pause
    exit /b 1
)

:check_deps
rem Install or update packages whenever requirements.txt has changed.
fc /b requirements.txt .venv\installed-requirements.txt >nul 2>nul
if %errorlevel%==0 goto run
echo Installing Python packages ...
"%PY%" -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 (
    echo Package installation failed. Check the internet connection and try again.
    pause
    exit /b 1
)
copy /y requirements.txt .venv\installed-requirements.txt >nul

:run
"%PY%" -m photoscan %*
set "RC=%errorlevel%"
if "%~1"=="" pause
exit /b %RC%
