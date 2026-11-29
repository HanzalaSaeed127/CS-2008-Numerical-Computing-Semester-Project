@echo off
rem Start Numerica from the folder containing this launcher.
cd /d "%~dp0"
where py >nul 2>nul
if not errorlevel 1 (
    py -3 app.py
) else (
    python app.py
)
pause
