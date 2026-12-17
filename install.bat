@echo off
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto venv
where py >nul 2>&1
if errorlevel 1 goto system
py -3.11 -c "import sys" >nul 2>&1
if not errorlevel 1 goto py311
py -3.12 -c "import sys" >nul 2>&1
if not errorlevel 1 goto py312
:system
where python >nul 2>&1
if errorlevel 1 goto missing
python windows_launcher.py install %*
exit /b %errorlevel%
:py311
py -3.11 windows_launcher.py install %*
exit /b %errorlevel%
:py312
py -3.12 windows_launcher.py install %*
exit /b %errorlevel%
:venv
".venv\Scripts\python.exe" windows_launcher.py install %*
exit /b %errorlevel%
:missing
echo Python 3.11 or 3.12 x64 is required. Install from https://python.org/downloads/
exit /b 1
