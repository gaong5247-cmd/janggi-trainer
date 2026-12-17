@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Run install.bat first.
    exit /b 1
)
".venv\Scripts\python.exe" windows_launcher.py build_engine %*
exit /b %errorlevel%
