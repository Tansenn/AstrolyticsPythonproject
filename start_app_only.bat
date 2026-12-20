@echo off
setlocal
cd /d "%~dp0"
python main.py --skip-ml
if errorlevel 1 pause
