# 训练集热图原图缓存（GPU）。脱离 DSH 会话运行，日志写 A_tools/out/gpu_heat_train.log
$ErrorActionPreference = "Continue"
$repo = "E:\work111\pingpang-detection"
Set-Location $repo
$env:PYTHONUTF8 = "1"
$py = Join-Path $repo ".venv-gpu\Scripts\python.exe"
$out = Join-Path $repo "A_tools\out"
$log = Join-Path $out "gpu_heat_train.log"
$err = Join-Path $out "gpu_heat_train.err.log"
$t0 = Get-Date
$p = Start-Process -FilePath $py `
    -ArgumentList @("-u", "-m", "A_tools.cache_heatmaps", "--set", "train", "--device", "cuda") `
    -WorkingDirectory $repo -RedirectStandardOutput $log -RedirectStandardError $err `
    -PassThru -WindowStyle Hidden -Wait
Write-Host "heat train exit=$($p.ExitCode) elapsed=$([int]((Get-Date)-$t0).TotalSeconds)s"

# 生成完立刻核一遍并汇总（用 CPU venv 的 python 也行，这里统一用 .venv-gpu）
$pyc = Join-Path $repo ".venv\Scripts\python.exe"
& $pyc -u -m A_tools.check_heat_cache --set train *> (Join-Path $out "gpu_heat_train_verify.log")
Write-Host "verify exit=$LASTEXITCODE"
Write-Host "ALL DONE"
