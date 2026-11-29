@echo off
setlocal
cd /d "%~dp0"

:menu
echo.
echo Numerica setup
echo 1. Check Python and project packages
echo 2. Install Python 3.12 if no usable Python is found
echo 3. Install project packages
echo 4. Install Python if needed and all project packages
echo 5. Exit
set "OPTION="
set /p "OPTION=Choose an option (1-5): "

if "%OPTION%"=="1" call :check_setup
if "%OPTION%"=="1" goto :after_action
if "%OPTION%"=="2" call :ensure_python
if "%OPTION%"=="2" goto :after_action
if "%OPTION%"=="3" call :install_packages
if "%OPTION%"=="3" goto :after_action
if "%OPTION%"=="4" call :install_everything
if "%OPTION%"=="4" goto :after_action
if "%OPTION%"=="5" goto :finish

echo Please choose a number from 1 to 5.
goto :menu

:after_action
echo.
echo Run "Check and Install Requirements.bat" again to choose another task.
pause
goto :finish

:check_setup
call :find_python
if not defined PYTHON_EXE (
    echo No supported Python 3.10 or newer was found.
    echo Choose option 2 or 4 to install Python.
    exit /b 1
)
echo Python found:
"%PYTHON_EXE%" --version

if not exist ".venv\Scripts\python.exe" (
    echo Project environment is not set up yet.
    echo Choose option 3 or 4 to install the project packages.
    exit /b 0
)

".venv\Scripts\python.exe" -c "import hashlib,pathlib,sys; p=pathlib.Path('requirements.txt'); m=pathlib.Path('.venv/.requirements.sha256'); h=hashlib.sha256(p.read_bytes()).hexdigest(); sys.exit(0 if m.exists() and m.read_text().strip()==h else 1)"
if errorlevel 1 (
    echo Project packages are not installed or requirements.txt has changed.
    echo Choose option 3 or 4 to install them.
    exit /b 0
)
".venv\Scripts\python.exe" -c "import streamlit,numpy,scipy,sympy,pandas,matplotlib,plotly,pytest"
if errorlevel 1 (
    echo One or more project packages are missing. Choose option 3 or 4 to repair the setup.
    exit /b 0
)
echo Python and project packages are ready.
exit /b 0

:install_everything
call :ensure_python
if errorlevel 1 exit /b 1
call :install_packages
exit /b %errorlevel%

:install_packages
call :find_python
if not defined PYTHON_EXE (
    echo Python 3.10 or newer is required. Choose option 2 or 4 first.
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating the project virtual environment...
    "%PYTHON_EXE%" -m venv ".venv"
    if errorlevel 1 exit /b 1
)

echo Installing packages from requirements.txt...
".venv\Scripts\python.exe" -m pip install -r "requirements.txt"
if errorlevel 1 exit /b 1

".venv\Scripts\python.exe" -c "import hashlib,pathlib; p=pathlib.Path('requirements.txt'); pathlib.Path('.venv/.requirements.sha256').write_text(hashlib.sha256(p.read_bytes()).hexdigest())"
if errorlevel 1 exit /b 1
echo Setup complete. Open app.py in VS Code and click Run Python File.
exit /b 0

:ensure_python
call :find_python
if defined PYTHON_EXE (
    echo A usable Python installation was found:
    "%PYTHON_EXE%" --version
    exit /b 0
)

where winget >nul 2>nul
if errorlevel 1 (
    echo winget is unavailable. Install Python 3.12 from https://www.python.org/downloads/
    echo Then run this setup file again.
    exit /b 1
)

echo Installing Python 3.12 with winget...
winget install --id Python.Python.3.12 --exact --silent --accept-package-agreements --accept-source-agreements
if errorlevel 1 (
    echo Python installation failed. Install Python 3.12 manually and try again.
    exit /b 1
)

call :find_python
if not defined PYTHON_EXE (
    echo Python was installed, but this window cannot find it yet.
    echo Close this window, open a new one, and run "Check and Install Requirements.bat" again.
    exit /b 1
)
echo Python installed successfully:
"%PYTHON_EXE%" --version
exit /b 0

:find_python
set "PYTHON_EXE="
for /f "delims=" %%P in ('py -3 -c "import sys; print(sys.executable if sys.version_info >= (3,10) else '')" 2^>nul') do set "PYTHON_EXE=%%P"
if defined PYTHON_EXE exit /b 0
for /f "delims=" %%P in ('python -c "import sys; print(sys.executable if sys.version_info >= (3,10) else '')" 2^>nul') do set "PYTHON_EXE=%%P"
if defined PYTHON_EXE exit /b 0
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PYTHON_EXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if defined PYTHON_EXE exit /b 0
if exist "%ProgramFiles%\Python312\python.exe" set "PYTHON_EXE=%ProgramFiles%\Python312\python.exe"
exit /b 0

:finish
endlocal
exit /b 0
