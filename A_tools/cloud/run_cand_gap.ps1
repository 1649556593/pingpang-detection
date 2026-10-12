# Independent process: end-to-end validation of the two-rule candidate.
# ASCII-only on purpose: Windows PowerShell 5.1 parses .ps1 as ANSI/GBK,
# so non-ASCII bytes here corrupt quoting (see docs/A/HISTORY_A.md section 0.5.8).
# Usage: powershell -NoProfile -File A_tools/cloud/run_cand_gap.ps1
$ErrorActionPreference = 'Continue'
$env:PYTHONIOENCODING = 'utf-8'
$repo = 'E:\work111\pingpang-detection'
$py = Join-Path $repo '.venv\Scripts\python.exe'
$log = Join-Path $repo 'A_tools\out\cand_gap_run.log'

Set-Location (Join-Path $repo 'pingpang')
$stamp = Get-Date -Format s
"[$stamp] start trim_solution e2e (15 public videos, cpu)" | Out-File $log -Encoding utf8
& $py run.py --input public_data --output ..\out\cand_gap_cpu2 --solution participant.trim_solution:Solution --decoder cpu *>> $log
$code = $LASTEXITCODE
$stamp = Get-Date -Format s
"[$stamp] done exit=$code" | Out-File $log -Append -Encoding utf8
