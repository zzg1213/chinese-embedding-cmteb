param(
    [string]$VenvPath = ".venv",
    [string]$BasePython = "C:\Project\anaconda3\envs\torch_cuda\python.exe",
    [switch]$NoInstall
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $BasePython)) {
    throw "Base Python not found: $BasePython"
}

$VenvPython = Join-Path $VenvPath "Scripts\python.exe"

if (-not (Test-Path -LiteralPath $VenvPython)) {
    & $BasePython -m venv --system-site-packages $VenvPath
}

if (-not $NoInstall) {
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install -r requirements.txt
}

& $VenvPython -c "import sys, torch; print(sys.executable); print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')"
Write-Output "TEMP_VENV_PYTHON=$VenvPython"
