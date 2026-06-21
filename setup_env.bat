@echo off
echo Starting Virtual Environment Setup
echo ====================================================

if not exist ".venv" (
    echo Creating virtual environment
    python -m venv .venv
) else (
    echo Virtual environment already exists
)

echo Installing requirements
call .\.venv\Scripts\python.exe -m pip install --upgrade pip
call .\.venv\Scripts\pip.exe install -r requirements.txt

echo ====================================================
echo Environment setup complete
echo Activate using .venv\Scripts\activate.bat
echo ====================================================
