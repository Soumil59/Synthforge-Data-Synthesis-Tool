@echo off
echo ================================================
echo   SynthForge - AI Data Augmentation Studio
echo ================================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Install from https://python.org
    pause & exit /b 1
)

:: Install dependencies if needed
echo Checking dependencies...
pip show flask >nul 2>&1
if errorlevel 1 (
    echo Installing dependencies...
    pip install flask flask-cors requests Pillow opencv-python albumentations numpy
)

echo.
echo Starting SynthForge backend on http://localhost:5000
echo Open your browser to: http://localhost:5000
echo.
echo Press Ctrl+C to stop.
echo.

python app.py
pause
