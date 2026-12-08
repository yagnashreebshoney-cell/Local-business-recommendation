@echo off
REM =========================================================
REM  LocalLens - AI Business Discovery
REM  Quick Launch Script for Windows
REM =========================================================

echo.
echo  ╔══════════════════════════════════════════════╗
echo  ║   LocalLens - AI Business Discovery v1.0    ║
echo  ║   BTech AI & DS College Project             ║
echo  ╚══════════════════════════════════════════════╝
echo.

set ROOT=%~dp0
set VENV=%ROOT%venv

REM Check if venv exists
if not exist "%VENV%\Scripts\activate.bat" (
    echo [ERROR] Virtual environment not found!
    echo Please run: python -m venv venv
    echo Then: venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

REM Activate venv
call "%VENV%\Scripts\activate.bat"

REM Download NLTK data if needed
echo [*] Checking NLTK data...
python setup_nltk.py

REM Launch Streamlit
echo.
echo [*] Starting LocalLens...
echo [*] Open your browser at: http://localhost:8501
echo.
streamlit run app.py --server.port 8501 --server.headless false

pause
