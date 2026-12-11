@echo off
cd /d "%~dp0"
if not exist venv\Scripts\python.exe (
    echo Please create the virtual environment and install requirements first.
    echo Run: python -m venv venv
    echo Then: venv\Scripts\activate
    echo Then: pip install -r requirements.txt
    pause
    exit /b 1
)
venv\Scripts\python.exe app.py
pause
