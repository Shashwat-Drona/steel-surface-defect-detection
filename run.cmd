@echo off
setlocal
cd /d "%~dp0"
set "PY=..\.venv\Scripts\python.exe"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Missing virtual environment. See README.md.
  exit /b 1
)
set "PYTHONUNBUFFERED=1"
set "OMP_NUM_THREADS=2"
if /i "%~1"=="smoke" goto smoke
if /i "%~1"=="classifier" goto classifier
if /i "%~1"=="yolo" goto yolo
if /i "%~1"=="finish" goto finish
if /i "%~1"=="demo" goto demo
if /i "%~1"=="server" goto server
if /i "%~1"=="legacy" goto legacy
if /i "%~1"=="check" goto check
echo Usage: .\run.cmd [smoke ^| classifier ^| yolo ^| finish ^| check ^| demo ^| server ^| legacy]
exit /b 1

:check
"%PY%" src\check_exports.py || exit /b 1
"%PY%" app\check_api.py || exit /b 1
"%PY%" src\check_demo.py
exit /b %errorlevel%

:smoke
"%PY%" src\train_classifier.py --smoke --epochs 2 --workers 0
exit /b %errorlevel%

:classifier
"%PY%" src\train_classifier.py --workers 0 || exit /b 1
"%PY%" src\evaluate_classifier.py --batch 8 --workers 0
exit /b %errorlevel%

:yolo
"%PY%" src\train_yolo.py --workers 0 || exit /b 1
"%PY%" src\evaluate_yolo.py --batch 4 --workers 0
exit /b %errorlevel%

:finish
"%PY%" src\benchmark.py || exit /b 1
"%PY%" src\export_onnx.py
exit /b %errorlevel%

:demo
"%PY%" app\server.py --open
exit /b %errorlevel%

:server
"%PY%" app\server.py
exit /b %errorlevel%

:legacy
"%PY%" -m streamlit run app\streamlit_app.py --browser.gatherUsageStats false
exit /b %errorlevel%
