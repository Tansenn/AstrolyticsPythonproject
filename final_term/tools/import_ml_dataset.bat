@echo off
setlocal
cd /d "%~dp0.."

python tools\ml_dataset_import.py
if errorlevel 1 echo Import stopped. Run it again later to resume saved progress.
pause
