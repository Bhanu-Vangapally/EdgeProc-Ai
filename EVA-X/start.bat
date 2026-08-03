@echo off
echo ====================================================================
echo   Launching EVA-X Chest X-ray Disease Detection System...
echo ====================================================================

:: Check if the virtual environment exists and activate it
if exist "venv\Scripts\activate.bat" (
    echo [System] Activating virtual environment...
    call venv\Scripts\activate.bat
) else (
    echo [Warning] Virtual environment 'venv' not found. Running with global python.
)

:: Start the background browser opener (waits 3 seconds for server startup, then opens page)
echo [System] Preparing browser window at http://127.0.0.1:8000 ...
start "" cmd /c "timeout /t 3 >nul && start http://127.0.0.1:8000"

:: Start the FastAPI app
echo [System] Starting FastAPI web server...
python api.py

pause
