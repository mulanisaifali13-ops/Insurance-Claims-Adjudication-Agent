@echo off
REM One-time setup on a new Windows laptop. Needs Python 3.11 or 3.12 and internet.
setlocal
cd /d "%~dp0"

echo === 1/5 Checking Python ===
set "PY="
py -3.11 --version >nul 2>&1 && set "PY=py -3.11"
if not defined PY py -3.12 --version >nul 2>&1 && set "PY=py -3.12"
if not defined PY python --version >nul 2>&1 && set "PY=python"
if not defined PY (
  echo Python 3.11 or 3.12 is not installed. Install it from https://www.python.org/downloads/ ^(tick "Add to PATH"^) and run setup.bat again.
  pause & exit /b 1
)
%PY% --version

echo === 2/5 Creating virtual environment .venv ===
if not exist .venv\Scripts\python.exe %PY% -m venv .venv || (echo venv creation failed & pause & exit /b 1)

echo === 3/5 Installing packages (CPU torch first; this takes several minutes) ===
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu || (echo torch install failed & pause & exit /b 1)
.venv\Scripts\python.exe -m pip install -r requirements.txt || (echo requirements install failed & pause & exit /b 1)

echo === 4/5 Downloading the embedding model (BAAI/bge-base-en-v1.5, about 440 MB) ===
.venv\Scripts\python.exe -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-base-en-v1.5'); print('embedding model ready')"

echo === 5/5 Checks ===
if not exist .env (
  copy .env.example .env >nul
  echo Created .env from .env.example: add your GROQ_API_KEY to it.
)
if exist "C:\Program Files\Tesseract-OCR\tessdata\eng.traineddata" (
  echo OCR: Tesseract found.
) else (
  echo OCR: Tesseract not found. Scanned PDFs and photos need it. Install with:
  echo     winget install --id UB-Mannheim.TesseractOCR
  echo The rest of the app works without it.
)
.venv\Scripts\python.exe -m pytest -q

echo.
echo Setup finished. Start the app with run.bat
pause
