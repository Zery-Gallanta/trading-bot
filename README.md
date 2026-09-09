# Autonomous Trading Systems: Multi-Timeframe ML & Institutional MT5 Engine

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikitlearn-HistGradientBoosting-orange.svg)](https://scikit-learn.org/)
[![MetaTrader 5](https://img.shields.io/badge/MetaTrader-5-blue.svg)](https://www.metaquotes.net/en/metatrader5)
[![Telegram API](https://img.shields.io/badge/Telegram-API-blue.svg)](https://core.telegram.org/)
[![Forex Factory](https://img.shields.io/badge/Forex%20Factory-News%20Guard-red.svg)](https://www.forexfactory.com/)

An enterprise-grade, institutional algorithmic trading ecosystem featuring:
1. **10,000-Candle Multi-Timeframe Machine Learning Bot (MT5 Gold/Forex)**: Automated online feature extraction and predictive modeling (`HistGradientBoosting` in Scikit-Learn) with ICT market structure synergy.
2. **Economic News Calendar & Volatility Guard**: Integrated Forex Factory news engine that freezes trading before and after high-impact events (CPI, NFP, FOMC).
3. **Multi-Stage Position Management**: Dynamic 50% partial take-profit at 1R, automatic breakeven shift, runner management up to 2R+, and daily circuit breakers.
4. **Interactive Telegram Telemetry**: Bi-directional command dispatching (`/status`, `/pause`, `/resume`, `/closeall`) for real-time mobile risk control.
5. **Machine Learning Crypto Bot (Tokocrypto/CCXT)**: Dual-regime neural network classifier for cryptocurrency pairs.

---

## 📐 System Architecture

```
                                  [ Live Market Tick & Candle Stream ]
                                                    │
                   ┌────────────────────────────────┴────────────────────────────────┐
                   ▼                                                                 ▼
      [ Engine A: Institutional MT5 Bot ]                               [ Engine B: Crypto MLP Bot ]
                   │                                                                 │
    Top-Down Multi-Timeframe Ingestion                                  Technical Indicator Extraction
        (H1 Macro, M30, M15, M5)                                       (RSI, ADX, Bollinger Bands, ATR)
                   │                                                                 │
    10,000-Candle ML Model Pipeline                                       Neural Network Classifier
      (Scikit-Learn HistGradientBoosting)                                   (Scikit-Learn MLP)
                   │                                                                 │
   Forex Factory Economic News Guard                                       Execution via Tokocrypto
  (Auto-freeze on High-Impact USD Events)                                            │
                   │                                                                 │
  ICT Market Structure & Killzone Filter                                             │
      (Liquidity Sweeps, FVG, MSS)                                                   │
                   │                                                                 │
      Multi-Stage Execution Engine                                                   │
   (50% TP @ 1R, Breakeven Lock, 2R Runner)                                          │
                   │                                                                 │
                   └────────────────────────────────┬────────────────────────────────┘
                                                    │
                                  [ Bi-Directional Telegram Telemetry ]
                                    (/status, /pause, /resume, /closeall)
```

---

## 🤖 Engine A: Institutional 10k-Candle MTF Machine Learning Bot (MT5)

Designed for institutional execution on **XAUUSD (Gold)** and major Forex pairs via MetaTrader 5.

### Key Capabilities
* **10,000-Candle Dataset Training**: Pulls 10,000 historic candles across M5, M15, M30, and H1 timeframes upon startup.
* **Predictive Pipeline**: Computes 18 multi-timeframe features (EMA alignment ratios, RSI momentum across timeframes, and ATR volatility) with forward risk-to-reward target labeling.
* **ICT Market Structure & Killzones**: Filters trade candidates based on London (07:00–11:00 UTC) and New York (12:00–17:00 UTC) trading sessions, liquidity sweeps, and Fair Value Gaps (FVG).
* **Forex Factory News Guard**: Automatically downloads and caches global economic events. Prevents opening positions within 20 minutes before and 10 minutes after high-impact USD economic releases.
* **Execution & Stacking**: Employs dynamic position management with automatic 50% partial take-profit at 1R, automatic breakeven stop adjustment, and controlled order stacking with minimum pip spacing.

---

## 📈 Engine B: Neural Network Crypto Bot (Tokocrypto)

Built for cryptocurrency markets (ETH/USDT, BTC/USDT) via CCXT:
* **MLP Classifier**: 11-feature input neural network predicting price movements across trending and sideways market regimes.
* **Persistent State Tracking**: JSON-backed state recovery guaranteeing zero position loss across system reboots.
* **Risk Engine**: Trailing stop-loss, dynamic ATR-calibrated stop loss / take profit, and consecutive loss cooldowns.

---

## 📁 Repository Structure

```
.
├── mt5_survival_bot/           # Main Institutional MT5 Trading Engine
│   ├── main.py                 # Bot entry point
│   ├── TB5.bat                 # One-click desktop launcher
│   ├── config/
│   │   └── bot_config.example.json  # Configuration template (MT5, Risk, Telegram)
│   └── src/
│       ├── bot_orchestrator.py # Master loop & orchestration
│       ├── ml_trend_engine.py  # 10k-Candle ML training & inference pipeline
│       ├── strategy_silver_bullet.py # ICT Killzones, FVG, & liquidity scanner
│       ├── news_engine.py      # Forex Factory economic news volatility guard
│       ├── risk_manager.py     # Lot sizing, breakeven, and circuit breakers
│       ├── mt5_executor.py     # MetaTrader 5 order execution interface
│       └── telegram_bot.py     # Interactive Telegram bot handler
│
├── bot.py                      # Crypto trading bot (Tokocrypto / CCXT)
├── backtest.py                 # Crypto multi-regime backtesting suite
├── requirements.txt            # Python dependencies
└── README.md                   # System documentation
```

---

## 🚀 Setup & Quick Start

### 1. Prerequisites
* Windows 10/11 (Required for MetaTrader 5 API integration)
* Python 3.10+
* MetaTrader 5 Terminal installed and logged into your broker account

### 2. Installation
```bash
git clone https://github.com/Zery-Gallanta/trading-bot.git
cd trading-bot
pip install -r requirements.txt
```

### 3. Configuration
1. Copy `mt5_survival_bot/config/bot_config.example.json` to `mt5_survival_bot/config/bot_config.json`.
2. Fill in your broker account number, password, server, and Telegram bot token.

### 4. Running the Bot
Launch directly with Python or using the provided batch launcher:
```bash
# Via batch launcher
./TB5.bat

# Or directly via Python
python mt5_survival_bot/main.py
```

---

## 🎮 Interactive Telegram Commands

The bot provides real-time notifications and full remote control via Telegram:
* `/status` — View current balance, open positions, unrealized P&L, and system health.
* `/pause` — Halts opening new trades while preserving active position management.
* `/resume` — Resumes normal execution and signal evaluation.
* `/closeall` — Emergency liquidation: closes all open orders immediately.
* `/help` — Displays command menu and operating instructions.

---

## ⚠️ Disclaimer
*Trading financial instruments involves substantial risk of loss and is not suitable for every investor. This software is provided strictly for educational and research purposes. Always test thoroughly in demo/simulation accounts before deploying capital.*
