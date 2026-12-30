@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" -m backend.photo_lab
if errorlevel 1 pause
