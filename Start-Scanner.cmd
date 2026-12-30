@echo off
cd /d "%~dp0"
".venv\Scripts\python.exe" photo_lab.py
if errorlevel 1 pause
