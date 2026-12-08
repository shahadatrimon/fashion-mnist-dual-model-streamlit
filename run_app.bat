@echo off
setlocal
cd /d "%~dp0"

echo ======================================================
echo Fashion-MNIST Dual Model - FINAL NO-TENSORFLOW APP
echo ======================================================

set "PYTHON_EXE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%PYTHON_EXE%" (
    set "PYTHON_EXE=python"
)

echo.
echo [1/3] Checking Python...
"%PYTHON_EXE%" --version
if errorlevel 1 (
    echo Python could not be started. Install Python 3.12 64-bit.
    pause
    exit /b 1
)

echo.
echo [2/3] Installing requirements (TensorFlow is NOT included)...
"%PYTHON_EXE%" -m pip install --user -r requirements.txt
if errorlevel 1 (
    echo Package installation failed. See the error above.
    echo If Windows Device Guard blocks a package, ask your administrator.
    pause
    exit /b 1
)

echo.
echo [3/3] Starting the NEW app at http://localhost:8502
echo This uses port 8502 so it will not show the old app on port 8501.
"%PYTHON_EXE%" -m streamlit run app.py --server.port 8502
if errorlevel 1 (
    echo Streamlit stopped with an error. See the traceback above.
    pause
    exit /b 1
)

endlocal
