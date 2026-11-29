# Start the app from its project folder so local imports resolve correctly.
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $projectRoot
& "$projectRoot\.venv\Scripts\python.exe" -m streamlit run app.py
