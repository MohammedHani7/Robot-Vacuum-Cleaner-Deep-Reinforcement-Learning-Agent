@echo off
cd /d "%~dp0"
python visualize.py --live
if errorlevel 1 pause
