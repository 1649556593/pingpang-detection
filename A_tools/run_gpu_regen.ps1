# One-shot: regenerate all three caches on the RTX 5060 (detached from the DSH session).
#
# NOTE: this machine has only Windows PowerShell 5.1 (`powershell.exe`), NOT `pwsh`.
# Launch it with:
#   Start-Process -FilePath "powershell.exe" -ArgumentList @("-NoProfile","-ExecutionPolicy","Bypass","-File","<this file>") ...
#
# Logs: A_tools/out/gpu_regen_<step>.log
$ErrorActionPreference = "Continue"
$repo = "E:\work111\pingpang-detection"
Set-Location $repo
$env:PYTHONUTF8 = "1"
$py = Join-Path $repo ".venv-gpu\Scripts\python.exe"
$out = Join-Path $repo "A_tools\out"

function Run-Step($name, $argList) {
    $log = Join-Path $out "gpu_regen_$name.log"
    $err = Join-Path $out "gpu_regen_$name.err.log"
    Write-Host "[$(Get-Date -Format HH:mm:ss)] START $name"
    $p = Start-Process -FilePath $py -ArgumentList $argList -WorkingDirectory $repo `
        -RedirectStandardOutput $log -RedirectStandardError $err -PassThru -WindowStyle Hidden -Wait
    Write-Host "[$(Get-Date -Format HH:mm:ss)] END   $name exit=$($p.ExitCode)"
}

Run-Step "val" @("-u", "-m", "A_tools.cache_detections", "--set", "val", "--device", "cuda",
                 "--overwrite", "--time", "--json", "A_tools\out\cache_val_gpu.json")
Run-Step "heat" @("-u", "-m", "A_tools.cache_heatmaps", "--device", "cuda", "--overwrite")
Run-Step "train" @("-u", "-m", "A_tools.cache_detections", "--set", "train", "--device", "cuda",
                   "--overwrite", "--time", "--json", "A_tools\out\cache_train_gpu.json")

# 尾部校验：完整性 + 与 CPU 参考缓存逐条比对（比较用的是 CPU 版解释器，保证与老缓存同源）
$pycpu = Join-Path $repo ".venv\Scripts\python.exe"
Run-Step "verify_val" @("-u", "-m", "A_tools.cache_detections", "--verify", "--set", "val",
                        "--expect-device", "cuda")
Run-Step "verify_train" @("-u", "-m", "A_tools.cache_detections", "--verify", "--set", "train",
                          "--expect-device", "cuda")
Run-Step "cmp_val" @("-u", "-m", "A_tools.cmp_cache",
                     "A_tools\cache\pingpang_val_cpu", "A_tools\cache\pingpang_val")
Run-Step "cmp_train" @("-u", "-m", "A_tools.cmp_cache",
                       "A_tools\cache\pingpang_train_cpu", "A_tools\cache\pingpang_train")
Run-Step "report_val" @("-u", "-m", "A_tools.cache_detections", "--report", "--set", "val")
Run-Step "report_train" @("-u", "-m", "A_tools.cache_detections", "--report", "--set", "train")
Write-Host "[$(Get-Date -Format HH:mm:ss)] ALL DONE"
