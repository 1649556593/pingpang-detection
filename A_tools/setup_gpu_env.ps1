# Member A | one-shot setup for the local "RTX 5060 cache acceleration" env.
#
#   pwsh -File A_tools\setup_gpu_env.ps1
#
# Does: py -3.11 -m venv .venv-gpu  ->  pip install -r A_tools/requirements-local-gpu.txt  ->  self-check.
# Idempotent: an existing .venv-gpu is reused; re-running just fills in missing packages.
# It NEVER touches .venv (the official CPU env) and is never part of the submission.
#
# ASCII-only on purpose: pip's requirement decoder and some PowerShell hosts fall
# back to the system locale codec (GBK here), which corrupts or rejects UTF-8 text.

param(
    # Index URL override. Measured: tuna 6.2 MB/s vs the globally configured aliyun 0.4 MB/s
    # for the nvidia-*-cu12 wheels. Pass -IndexUrl <url> to use another mirror.
    [string]$IndexUrl = "https://pypi.tuna.tsinghua.edu.cn/simple"
)
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot          # A_tools/.. = repo root
Set-Location $repo

# pip must read A_tools/requirements-local-gpu.txt as UTF-8 no matter the console locale.
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"

$venv = Join-Path $repo ".venv-gpu"
$py   = Join-Path $venv "Scripts\python.exe"
$req  = Join-Path $repo "A_tools/requirements-local-gpu.txt"

if (-not (Test-Path $py)) {
    Write-Host "[1/3] creating $venv (Python 3.11)" -ForegroundColor Cyan
    py -3.11 -m venv $venv
} else {
    Write-Host "[1/3] reusing $venv" -ForegroundColor Cyan
}

Write-Host "[2/3] pip install -r A_tools/requirements-local-gpu.txt (~1.2 GB: ORT-GPU + CUDA/cuDNN wheels)" -ForegroundColor Cyan
Write-Host "      index: $IndexUrl" -ForegroundColor DarkGray
# Measured 2026-10-11: the globally configured mirror (mirrors.aliyun.com) served the
# CUDA wheels at ~0.4 MB/s (=> ~50 min for 1.2 GB); pypi.tuna did 6.2 MB/s (=> ~4 min).
# Override per call; the user's global pip.ini is left untouched.
& $py -m pip install --no-input --progress-bar off -i $IndexUrl -r $req
if ($LASTEXITCODE -ne 0) { throw "pip install failed with exit code $LASTEXITCODE" }

Write-Host "[3/3] self-check: A_tools/check_gpu_env.py" -ForegroundColor Cyan
& $py -m A_tools.check_gpu_env
exit $LASTEXITCODE
