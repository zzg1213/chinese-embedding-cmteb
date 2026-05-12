param(
    [switch]$SmokeTest,
    [switch]$KeepEnv
)

$ErrorActionPreference = "Stop"
$env:HF_HUB_DISABLE_XET = "1"
$env:DISABLE_SAFETENSORS_CONVERSION = "1"
$VenvPath = ".venv"
$Python = Join-Path $VenvPath "Scripts\python.exe"

try {
    & .\scripts\setup_temp_env.ps1 -VenvPath $VenvPath

    $PythonFiles = Get-ChildItem -Path ".\scripts" -Filter "*.py" | ForEach-Object { $_.FullName }
    & $Python -m py_compile $PythonFiles

    if ($SmokeTest) {
        & $Python .\scripts\train.py --smoke-test
        & $Python .\scripts\evaluate.py --tasks LCQMC
    }
    else {
        & $Python .\scripts\train.py
        & $Python .\scripts\evaluate.py
    }
}
finally {
    if (-not $KeepEnv -and (Test-Path -LiteralPath $VenvPath)) {
        Remove-Item -LiteralPath $VenvPath -Recurse -Force
    }
}
