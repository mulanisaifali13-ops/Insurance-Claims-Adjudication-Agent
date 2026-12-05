@echo off
REM Start the API (port 8000) and the UI (port 8501) in two windows, then open the UI.
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  echo Run setup.bat first.
  pause & exit /b 1
)
set PYTHONIOENCODING=utf-8
set HF_HUB_OFFLINE=1
start "Claims API :8000" cmd /k .venv\Scripts\python.exe -m uvicorn app.api.main:app --port 8000
start "Claims UI :8501" cmd /k .venv\Scripts\python.exe -m streamlit run app/ui/streamlit_app.py --server.port 8501 --server.headless true
timeout /t 8 >nul
start "" http://localhost:8501
echo UI:  http://localhost:8501
echo API: http://localhost:8000/docs
echo Close the two server windows to stop the app.
