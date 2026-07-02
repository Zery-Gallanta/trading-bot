@echo off
title MT5 Trading Bots Launcher
color 0A
echo ====================================================
echo        SMC SNIPER TRADING BOTS LAUNCHER
echo ====================================================
echo.
echo This script will launch the Survival Bot (XAUUSD)
echo in a separate window.
echo.

set PYTHON="d:\CODE\Trading Bot\MT5_BOT\venv\Scripts\python.exe"
set SURVIVAL_DIR=d:\CODE\Trading Bot\mt5_survival_bot

echo Starting Survival Bot (XAUUSD)...
start "SMC Survival Bot (XAUUSD)" /d "%SURVIVAL_DIR%" cmd /k "set PYTHONIOENCODING=utf-8 && %PYTHON% main.py --demo"

echo.
echo ====================================================
echo SUCCESS: Survival Bot has been started!
echo Please keep the window open for the bot to trade.
echo ====================================================
echo.
pause
