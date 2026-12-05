@echo off
rem SafePlate on Windows: first run creates .venv and installs the pinned packages, then runs the self-tests and starts the app.
rem Needs Python 3.10, 3.11 or 3.12 (py launcher). Model weights go in models\ (yolo11n.pt, yolo11n-pose.pt): they are never downloaded.
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Creating .venv ...
  py -3.12 -m venv .venv 2>nul || py -3.11 -m venv .venv 2>nul || py -3.10 -m venv .venv 2>nul
  if not exist ".venv\Scripts\python.exe" (
    echo Could not create .venv. Install Python 3.10, 3.11 or 3.12 from python.org and tick "Add py launcher".
    pause
    exit /b 1
  )
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt
  if errorlevel 1 (
    echo Package install failed. Check the internet connection and try again.
    pause
    exit /b 1
  )
)
if not exist "models\yolo11n.pt" echo [!] models\yolo11n.pt is missing: copy it there, or set SAFEPLATE_YOLO_DIR.
if not exist "models\yolo11n-pose.pt" echo [!] models\yolo11n-pose.pt is missing: copy it there, or set SAFEPLATE_YOLO_DIR.
".venv\Scripts\python.exe" bite_test.py --selftest
if errorlevel 1 (
  echo Self-test failed: not starting the app.
  pause
  exit /b 1
)
echo.
echo Starting SafePlate. Open http://127.0.0.1:7860 in your browser.
".venv\Scripts\python.exe" bite_test.py
pause
