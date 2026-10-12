# Member A | start a long cache job as a DETACHED process (survives closing the DSH GUI/terminal).
#
#   pwsh -File A_tools\run_cache_job.ps1 -Name train_gpu -Device cuda -Set train
#   pwsh -File A_tools\run_cache_job.ps1 -Name heat_gpu  -Script cache_heatmaps -Device cuda
#   pwsh -File A_tools\run_cache_job.ps1 -Name train_cpu -Device cpu  -Set train -Python .venv
#
# Why: earlier measured lesson (HISTORY_A 2026-10-11) -- jobs started as harness
# background jobs die with the harness, and an 8-hour CPU cache run is exactly the
# kind of work you do NOT want to lose. Start-Process gives a detached process whose
# stdout/stderr go to a log file under A_tools/out/.
#
# ASCII-only on purpose (see A_tools/requirements-local-gpu.txt header).
#
# After it finishes:
#   .\.venv\Scripts\python -m A_tools.cache_detections --verify --set train --expect-device cuda
#   .\.venv\Scripts\python -m A_tools.cache_detections --report --set train

[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)][string]$Name,
    [ValidateSet("cache_detections", "cache_heatmaps")][string]$Script = "cache_detections",
    [ValidateSet("cpu", "cuda", "auto")][string]$Device = "cuda",
    [ValidateSet("train", "val")][string]$Set = "train",
    [string]$Limit = "",
    [string]$Groups = "",
    [string]$Python = ".venv-gpu",
    [switch]$Time,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo

$exe = Join-Path $repo "$Python\Scripts\python.exe"
if (-not (Test-Path $exe)) { throw "python not found: $exe" }

$log = Join-Path $repo "A_tools\out\$Name.log"
$err = Join-Path $repo "A_tools\out\$Name.err.log"
if (Test-Path $log) { Remove-Item $log -Force }
if (Test-Path $err) { Remove-Item $err -Force }

$argv = @("-u", "-m", "A_tools.$Script", "--device", $Device)
if ($Script -eq "cache_detections") {
    $argv += @("--set", $Set, "--json", "A_tools\out\$Name.json")
}
if ($Limit)  { $argv += @("--limit", $Limit) }
if ($Groups) { $argv += @("--groups", $Groups) }
if ($Time)   { $argv += "--time" }
if ($DryRun) { $argv += "--dry-run" }

Write-Host "detached start: $exe $($argv -join ' ')" -ForegroundColor Cyan
$p = Start-Process -FilePath $exe -ArgumentList $argv -WorkingDirectory $repo `
    -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -WindowStyle Hidden
Write-Host "pid = $($p.Id)"
Write-Host "stdout -> $log"
Write-Host "stderr -> $err"
Write-Host "watch : Get-Content '$log' -Tail 20 -Wait"
