@echo off
title TradingView Debug Launcher
echo ==========================================================
echo [1/2] Launching TradingView with Debug Flag (Port 9222)...
echo ==========================================================
powershell -ExecutionPolicy Bypass -File "%~dp0launch_tv.ps1"

echo.
echo Waiting for TradingView to initialize (3 seconds)...
timeout /t 3 /nobreak > nul

echo.
echo ==========================================================
echo [2/2] Opening Chart Page in TradingView...
echo ==========================================================
powershell -ExecutionPolicy Bypass -File "%~dp0navigate_tv.ps1"

echo.
echo ==========================================================
echo Done! TradingView is now connected to port 9222 and ready.
echo ==========================================================
pause
