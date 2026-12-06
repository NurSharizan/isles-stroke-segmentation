@echo off
setlocal
if "%~2"=="" (
  echo Activate your installed GPU environment first.
  echo Usage: RUN_ALL_WINDOWS.cmd "D:\data\preprocessed_all" "D:\results\new_noaug_nodup"
  exit /b 2
)
cd /d "%~dp0"
python -u run_full_gpu.py --data "%~1" --out "%~2"
exit /b %errorlevel%
