@echo off
title Institutional Silver Bullet + 10,000-Candle MTF ML Bot
color 0A
echo.
echo ====================================================================
echo       INSTITUTIONAL 10k-CANDLE ML BOT  ^|  M5/M15/M30/H1 SYNERGY
echo ====================================================================
echo.

REM ── Set Python + Bot path ────────────────────────────────────────────
set PYTHON="d:\CODE\Trading Bot\MT5_BOT\venv\Scripts\python.exe"
set SURVIVAL_DIR=d:\CODE\Trading Bot\mt5_survival_bot

echo.
echo ====================================================================
echo [1/1] Starting 10,000-Candle Multi-Timeframe ML Trading Bot...
echo ====================================================================
echo.

REM ── Launch the bot ───────────────────────────────────────────────────
start "Institutional 10k-ML Bot" /d "%SURVIVAL_DIR%" cmd /k "set PYTHONIOENCODING=utf-8 && %PYTHON% main.py"

echo.
echo ====================================================================
echo  SUCCESS! Bot is training on 10,000 candles across M5, M15, M30, H1.
echo  Multi-Stage Lock: 50%% Partial TP @ 1R + Breakeven + Runner to 2R!
echo  Check Telegram for real-time trade signals and ML probability alerts.
echo ====================================================================
echo.
pause
