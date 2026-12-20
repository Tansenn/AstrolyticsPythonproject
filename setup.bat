@echo off
setlocal
cd /d "%~dp0"

python -m pip install -r requirements.txt
if errorlevel 1 goto setup_failed

python main.py
if errorlevel 1 goto setup_failed
exit /b 0

:setup_failed
echo Setup or application launch failed.
pause
exit /b 1
