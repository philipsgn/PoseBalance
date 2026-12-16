@echo off
setlocal
cd /d "%~dp0"

set "PYTHON_EXE=.venv\Scripts\python.exe"
if not exist "%PYTHON_EXE%" (
  echo [PoseBalance] Khong tim thay %PYTHON_EXE%. Hay kiem tra lai moi truong .venv.
  pause
  exit /b 1
)

echo ==================================================
echo   PoseBalance Local Web Portal ^& AI Workspace
echo   Mo trinh duyet tai: http://127.0.0.1:8000
echo   Nhan Ctrl+C de dung server
echo ==================================================

"%PYTHON_EXE%" -m uvicorn web.app:app --host 127.0.0.1 --port 8000 --reload
if errorlevel 1 (
  echo.
  echo [PoseBalance] Server dung voi ma loi %errorlevel%.
  pause
  exit /b %errorlevel%
)
