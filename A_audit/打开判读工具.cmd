@echo off
setlocal
cd /d "%~dp0.."
if not exist ".venv\Scripts\python.exe" goto novenv
if not exist "A_audit\out\review\items.jsonl" goto build
goto run

:build
echo [INFO] review assets missing - building them first (about 1 minute) ...
".venv\Scripts\python.exe" "A_audit\build_review.py" --n-per-cat 6
if errorlevel 1 goto fail

:run
echo.
echo === A detection-layer review GUI ===
echo   1-9 / 0 = cause      f = reflection flag     e = note
echo   v = cycle view presets: all / GT+model / GT only / boxes / clean
echo   a m r p t = toggle ONE layer: GT-ball  model-ring  pred-box  people  table
echo   x = toggle the model red ring (same as m)
echo   b / left = prev      s / right = skip       g = next unlabeled
echo   q / Esc = save+quit  h = help
echo.
echo   layers (any combination; the same toggles are on the right panel):
echo     gt     = annotator: GT ball ring + GT landing ring
echo     model  = ours: detected ball centre (hollow red ring)
echo     pred   = ours: predicted landing box (yellow)
echo     people = annotator: player / referee boxes (blue)
echo     table  = annotator: table box (cyan)
echo   panels: full / zoom x4 / BALL close-up x6 / strip (each tile follows
echo           that frame own ball point) / heatmap viewer (native 1:1 size,
echo           no scrollbars of its own: use the WINDOW-WIDE horizontal bar at
echo           the bottom - 1) whole-frame heat 2) zoom at the POI)
echo.
".venv\Scripts\python.exe" "A_audit\review_gui.py" %*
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
