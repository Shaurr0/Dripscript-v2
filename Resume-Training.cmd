@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -c "from ml import training_monitor as t; import sys; s=t.read()[0]; sys.exit(0 if (s=='Process stopped' or s.startswith('Stopped. training exited')) and any((t.RUNS/'instances-full/weights'/n).is_file() for n in ('resume.pt','first-epoch.pt')) else 'Resume unavailable. Check the monitor for an active job and a saved checkpoint.')"
if errorlevel 1 (
    pause
    exit /b 1
)
if exist "runs\instances-full\weights\resume.pt" (
    echo Resuming from the last completed epoch. Keep this window open.
    ".venv\Scripts\python.exe" -u -m ml.run_full_training --resume
) else (
    echo Restoring partial weights. Epoch 1 and the optimizer will restart.
    ".venv\Scripts\python.exe" -u -m ml.run_full_training
)
pause
