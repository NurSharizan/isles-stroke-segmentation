@echo off
cd /d "%~dp0"
python verify_package.py
if errorlevel 1 exit /b 1
python run_c04.py --stage all
if errorlevel 1 exit /b 1
pause
