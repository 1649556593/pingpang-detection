@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" goto novenv

echo ===== step 1/2 : audit A1-A6 (about 1 minute, no inference) =====
".venv\Scripts\python.exe" "A_audit\det_audit.py" --all
if errorlevel 1 goto fail

echo.
echo ===== step 2/2 : build human review assets (6 per category) =====
".venv\Scripts\python.exe" "A_audit\build_review.py" --n-per-cat 6
if errorlevel 1 goto fail

echo.
echo DONE.
echo   report  : A_audit\out\det_audit.html
echo   GUI     : double-click  A_audit\打开判读工具.cmd
pause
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
