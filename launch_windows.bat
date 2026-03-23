@echo off
echo ============================================
echo   XRay AI Diagnostics - Windows Launcher
echo ============================================
echo.

REM Check if virtual environment exists
if not exist "venv\Scripts\activate.bat" (
    echo Creating virtual environment...
    python -m venv venv
    if errorlevel 1 (
        echo ERROR: Python not found or venv creation failed.
        echo Please install Python 3.10+ from https://python.org
        pause
        exit /b 1
    )
)

REM Activate venv
call venv\Scripts\activate.bat

REM Check if dependencies installed
python -c "import streamlit" 2>nul
if errorlevel 1 (
    echo Installing dependencies...
    echo.
    
    REM Check for CUDA
    nvidia-smi >nul 2>&1
    if errorlevel 1 (
        echo No NVIDIA GPU detected - installing CPU version...
        pip install -r requirements-cpu.txt
    ) else (
        echo NVIDIA GPU detected - installing CUDA version...
        pip install -r requirements.txt
    )
)

REM Generate demo data if needed
if not exist "data\sample_images\manifest.json" (
    echo.
    echo Generating demo data and pre-training models...
    python utils\generate_demo_data.py
)

REM Copy env file if not exists
if not exist ".env" (
    copy .env.example .env
    echo.
    echo Created .env file - edit it to add your OpenAI API key (optional)
)

echo.
echo ============================================
echo  Launching Streamlit Dashboard...
echo  Open http://localhost:8501 in your browser
echo ============================================
echo.

streamlit run app.py --server.port=8501 --browser.gatherUsageStats=false

pause
