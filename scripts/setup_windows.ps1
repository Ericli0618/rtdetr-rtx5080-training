$ErrorActionPreference = "Stop"

if (-not (Get-Command python -ErrorAction SilentlyContinue)) {
    throw "Python not found. Install Python 3.10-3.12 and enable Add Python to PATH."
}

python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt

Write-Host "Setup complete. Run: .\.venv\Scripts\Activate.ps1"
