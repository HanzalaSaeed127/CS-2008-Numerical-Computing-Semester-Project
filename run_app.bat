@echo off
rem Start Numerica from the folder containing this launcher.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m streamlit run app.py
pause
