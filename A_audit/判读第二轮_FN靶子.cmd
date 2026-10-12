@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" goto novenv
if not exist "A_audit\out\review_fn\items.jsonl" goto build
goto run

:build
echo [INFO] round-2 queue missing - building it first (a few seconds) ...
".venv\Scripts\python.exe" "A_audit\build_review_fn.py"
if errorlevel 1 goto fail

:run
echo.
echo === A detection-layer review GUI - ROUND 2 (FN targets) ===
echo   queue: A_audit\out\review_fn\items.jsonl  (13 cases, own labels.jsonl)
echo.
echo   0101-0105  NO_DETECT ....... no detection at the GT landing frame
echo   0106-0109  NOT_EMITTED ..... local max exists, rule did not report (control)
echo   0020 0044 0045 0048 ........ left over from round 1 (never judged)
echo.
echo   1-9 / 0 = cause          f = reflection flag     e = note
echo   v = cycle view presets: all / GT+model / GT only / boxes / clean
echo   a m r p t = toggle ONE layer: GT-ball  model-ring  pred-box  people  table
echo   x = toggle the model red ring (same as m)
echo   b / s = prev / next      g = next unlabeled
echo   left / right = step frame      Home = back to anchor
echo   q / Esc = save + quit    h = help
echo.
echo   Reminder: the anchor frame IS the GT landing frame. Step frames around it
echo   and switch to view "clean" to see whether the ball is really there.
echo.
".venv\Scripts\python.exe" "A_audit\review_gui.py" --dir "A_audit\out\review_fn" %*
if errorlevel 1 goto fail
exit /b 0

:novenv
echo [ERROR] .venv\Scripts\python.exe not found.
echo         Run this from the repo root: E:\work111\pingpang-detection
pause
exit /b 1

:fail
echo.
echo [ERROR] the command failed. See the message above.
pause
exit /b 1
