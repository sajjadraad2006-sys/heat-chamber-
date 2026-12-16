@echo off
setlocal EnableExtensions EnableDelayedExpansion
cd /d "%~dp0"
title Thermal Chamber Digital Twin - Launcher

echo ============================================================
echo   THERMAL CHAMBER DIGITAL TWIN (TRACK B)
echo   Control Systems Lab - Ch. 11 Observer ^& Predictive PID
echo ============================================================

set "PY_EXE="
if exist ".venv\Scripts\python.exe" (
    set "PY_EXE=.venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    if not errorlevel 1 set "PY_EXE=python"
)

if "%PY_EXE%"=="" (
    echo [ERROR] Python 3.10+ not found in PATH or .venv.
    pause
    exit /b 1
)

"%PY_EXE%" -c "import dash, serial, scipy" >nul 2>&1
if errorlevel 1 (
    echo [WARN] Missing required Python packages ^(dash, pyserial, scipy^).
    set /p INSTALL_DEPS="Install dependencies from requirements.txt now? [Y/n]: "
    if /i "!INSTALL_DEPS!"=="" set "INSTALL_DEPS=Y"
    if /i "!INSTALL_DEPS!"=="Y" (
        "%PY_EXE%" -m pip install -r requirements.txt
        if errorlevel 1 (
            echo [ERROR] Dependency installation failed.
            pause
            exit /b 1
        )
    ) else (
        echo [ERROR] Cannot launch without required dependencies.
        pause
        exit /b 1
    )
)

set "ARG=%~1"
if /i "%ARG%"=="--mock" goto MODE_MOCK
if /i "%ARG%"=="--calibrate" goto MODE_CAL
if /i "%ARG%"=="--test" goto MODE_TEST
if /i "%ARG%"=="--fake-mcu" goto MODE_FAKE
if /i "%ARG%"=="--menu" goto SHOW_MENU
if "%ARG%"=="" goto MODE_AUTO

"%PY_EXE%" launcher.py %*
goto CHECK_EXIT

:MODE_AUTO
echo [AUTO] Scanning COM ports for MCU, or falling back to Mock Mode...
echo URL: http://127.0.0.1:8050
"%PY_EXE%" launcher.py --auto --open-browser
goto CHECK_EXIT

:MODE_MOCK
echo [MOCK] Launching Dashboard in Mock Plant Mode...
echo URL: http://127.0.0.1:8050
"%PY_EXE%" launcher.py --mock --open-browser
goto CHECK_EXIT

:MODE_CAL
echo [CALIBRATE] Detecting MCU and starting System Identification...
"%PY_EXE%" launcher.py --calibrate --open-browser
goto CHECK_EXIT

:MODE_FAKE
echo [FAKE-MCU] Starting socket:// FakeMCUServer + Dashboard...
echo URL: http://127.0.0.1:8050
"%PY_EXE%" launcher.py --fake-mcu --open-browser
goto CHECK_EXIT

:MODE_TEST
echo [TEST] Running full automated pytest verification suite...
"%PY_EXE%" -m pytest tests/ -v -s
goto CHECK_EXIT

:SHOW_MENU
echo.
echo   [1] Auto-Detect Hardware / Mock Fallback ^(Default^)
echo   [2] Force Mock Plant Mode
echo   [3] Calibrate Real Hardware ^(sys_id.py^) ^& Launch
echo   [4] Demo Fake-MCU ^(socket://^) + Dashboard
echo   [5] Run Full Pytest Suite
echo.
set /p CHOICE="Select option [1-5]: "
if "%CHOICE%"=="1" goto MODE_AUTO
if "%CHOICE%"=="2" goto MODE_MOCK
if "%CHOICE%"=="3" goto MODE_CAL
if "%CHOICE%"=="4" goto MODE_FAKE
if "%CHOICE%"=="5" goto MODE_TEST
goto MODE_AUTO

:CHECK_EXIT
set "EXIT_CODE=%errorlevel%"
if not "%EXIT_CODE%"=="0" (
    echo.
    echo [ERROR] Launcher exited with code %EXIT_CODE%.
    pause
    exit /b %EXIT_CODE%
)
echo.
echo [DONE] Session ended cleanly.
pause
exit /b 0
