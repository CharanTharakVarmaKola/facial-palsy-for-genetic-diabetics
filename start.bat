@echo off
chcp 65001 >nul
echo ========================================
echo   Facial Palsy Detection System
echo ========================================
echo.

:: Check Python
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found. Please install Python 3.10+
    exit /b 1
)

:: Check Node.js
node --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Node.js not found. Please install Node.js 18+
    exit /b 1
)

echo [1/4] Installing Python dependencies...
cd backend
pip install -q -r requirements.txt 2>nul
if errorlevel 1 (
    echo       Installing missing packages...
    pip install -q fastapi uvicorn python-socketio mediapipe opencv-python numpy onnxruntime torch torchvision python-dotenv supabase h5py albumentations
)

echo [2/4] Installing Node.js dependencies...
cd ..\frontend
if not exist node_modules (
    echo       Running npm install (first time)...
    npm install --silent
) else (
    echo       Node modules already installed.
)

echo [3/4] Building frontend for production...
npm run build 2>nul >nul

echo [4/4] Starting servers...
cd ..\backend
start /B "Backend Server" python main.py > logs.txt 2>&1
timeout /t 3 >nul

echo.
echo ========================================
echo   Servers Started Successfully!
echo ========================================
echo.
echo Backend:  http://localhost:8000
echo Frontend: http://localhost:8000 (served from backend)
echo.
echo Press any key to stop servers...
pause >nul

taskkill /F /IM python.exe /FI "WINDOWTITLE eq Backend Server" 2>nul
