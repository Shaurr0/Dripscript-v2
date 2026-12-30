@echo off
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" -m ml.training_monitor
