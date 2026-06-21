Write-Host "====================================================" -ForegroundColor Cyan
Write-Host "Starting Virtual Environment Setup..." -ForegroundColor Cyan
Write-Host "====================================================" -ForegroundColor Cyan

# 1. Create Python Virtual Environment (.venv)
if (-not (Test-Path ".venv")) {
    Write-Host "Creating virtual environment (.venv)..." -ForegroundColor Green
    python -m venv .venv
} else {
    Write-Host "Virtual environment (.venv) already exists." -ForegroundColor Yellow
}

# 2. Upgrade pip and install requirements in the virtual environment
Write-Host "Upgrading pip and installing requirements..." -ForegroundColor Green
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\pip.exe install -r requirements.txt

Write-Host "====================================================" -ForegroundColor Cyan
Write-Host "Environment setup complete! Run .\run.py using your virtual environment." -ForegroundColor Cyan
Write-Host "====================================================" -ForegroundColor Cyan
