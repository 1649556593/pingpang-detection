@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"

rem ---- pick a python that can import numpy -------------------------------
set "PY="
if exist ".venv-gpu\Scripts\python.exe" set "PY=.venv-gpu\Scripts\python.exe"
if not defined PY if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not defined PY set "PY=python"

"%PY%" -c "import numpy" >nul 2>nul
if errorlevel 1 (
  echo [warn] numpy not importable via %PY%
  if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
)
"%PY%" -c "import numpy" >nul 2>nul
if errorlevel 1 set "PY=python"

echo ============================================================
echo  A-layer full matrix experiment (offline, CPU, no inference)
echo.
echo  Entry   : %~nx0
echo  Python  : %PY%
echo  Results : %CD%\matrix_exp
echo  Matrix  : SCORE_TH {0.4,0.5,0.6,0.7} x gap {1,2,3,4} x head {off,on} = 32
echo ============================================================
echo.

"%PY%" "A_audit\matrix_experiment.py" --ths 0.7,0.6,0.5,0.4 --gaps 1,2,3,4 --out "matrix_exp"
set "RC=%ERRORLEVEL%"

echo.
if "%RC%"=="0" (
  echo [DONE] results written to %CD%\matrix_exp
) else (
  echo [FAILED] exit code %RC%  --  see matrix_exp\run.log
)
echo.
if exist "%CD%\matrix_exp" start "" explorer "%CD%\matrix_exp"
echo Press any key to close this window.
pause >nul
endlocal
