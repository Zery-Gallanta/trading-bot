# Autonomous Trading Systems: ML-Driven Crypto Bot & LLM-Validated Forex Bot

[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/scikitlearn-latest-orange.svg)](https://scikit-learn.org/)
[![Ollama](https://img.shields.io/badge/ollama-qwen3.5--9b-purple.svg)](https://ollama.com/)
[![MetaTrader 5](https://img.shields.io/badge/MetaTrader-5-blue.svg)](https://www.metaquotes.net/en/metatrader5)
[![Telegram API](https://img.shields.io/badge/Telegram-API-blue.svg)](https://core.telegram.org/)

An enterprise-grade, dual-engine autonomous trading system featuring:
1. **Machine Learning Crypto Bot (Tokocrypto/CCXT)**: A neural network classifier (MLP) utilizing multi-regime analysis to execute trades.
2. **AI-Validated Forex Bot (MetaTrader 5)**: An autonomous agent connecting technical indicators with local LLM reasoning (Qwen 3.5) to validate entries and manage risk parameters.

---

## 📐 System Architecture

```
                                  [ Market Data Feed ]
                                    /              \
                                   /                \
        [ Engine A: Crypto MLP Bot ]            [ Engine B: Forex MT5 Bot ]
                    │                                        │
         Extracts Technical Indicators             Extracts Indicators (EMA, RSI, MACD)
        (RSI, ADX, Bollinger Bands, ATR)                     │
                    │                                        │
           Neural Network Inference                  Local LLM Invalidation Check
            (Scikit-Learn MLP)                     (Ollama Qwen 3.5 / Confidence > 80%)
                    │                                        │
         Dynamic TP/SL via ATR                      Dynamic ATR Risk Engine (1.5x)
                    │                                        │
         Execution: Tokocrypto API                  Execution: HFM MT5 Connector
                    \                                        /
                     \                                      /
                     [ Unified Telegram Telemetry & Controls ]
```

---

## 🤖 Engine A: Neural Network Crypto Bot

The cryptocurrency engine is designed for **ETH/USDT** and **BTC/USDT** on the Tokocrypto exchange (via CCXT). 

### Key Features
* **Neural Network Classifier**: Built on a `Multi-Layer Perceptron (MLP)` neural network in scikit-learn, predicting price movements based on 11 technical feature inputs:
  * Momentum: RSI, Stochastic RSI (K & D lines).
  * Trend: ADX, EMA 9/21 ratio, EMA 50/200 ratio, Volume ratios.
  * Volatility: Bollinger Bands width, Price deviation to Lower Band, ATR ratio.
* **Multi-Regime Strategy**: Automatically detects market state (Sideways vs. Trending) and modifies trade logic accordingly.
* **State Management**: Persistent JSON-based state handling to protect active positions against system power cycles.
* **Risk Engine**: Automated trailing stop-loss (TSL) with break-even points, dynamic TP/SL calibrated via Average True Range (ATR), and cooldown periods.

---

## 📈 Engine B: LLM-Validated Forex Bot

The Forex engine connects python-based analytical pipelines to **MetaTrader 5** (tested with HFM Demo accounts).

### Key Features
* **AI Sentiment & Entry Filtering**: Queries a local Ollama instance running `qwen3.5:9b` to analyze technical indicators (EMA crossovers, MACD histogram, RSI overbought/oversold) and validates entries only when confidence exceeds **80%**.
* **Strict Capital Preservation**:
  * **Compounding Lot Sizing**: Automatically risks exactly **5.0%** of total account equity per trade.
  * **Daily Loss Limit**: Built-in circuit breaker halts all new trade entries if daily loss exceeds **15.0%**.
  * **Emergency Drawdown Stop**: Closes all open positions and shuts down the bot if total account drawdown exceeds **25.0%**.
* **Trade Management**: Dynamically manages trailing stops and shifts stop-loss to break-even once the trade reaches `1.0x ATR` in profit.

---

## 📊 Backtest & Performance Summary

The system was evaluated in a high-fidelity historical backtest using 1-Hour interval candle data.

### Crypto Bot (BTC/USDT, 1-Hour Timeframe, 6 Months)
* **Telemetry Sample Size**: 4,319 candles
* **Win Rate**: **68.75%** (completed round-trip trades)
* **Max Drawdown**: **-3.46%**
* **Capital Return**: High stability under sideways regimes (RSI 30-70), which accounted for **88.49%** of the backtest period.
* **Operational Verdict**: **LAYAK LIVE TRADING** (Fit for live production deployments due to high win-rate and low drawdown characteristics).

---

## 📁 Repository Structure

```
.
├── bot.py                  # Main Crypto Trading Bot (Tokocrypto)
├── backtest.py             # Backtesting suite for multi-regime evaluation
├── config.yaml             # Main configuration file (Crypto parameters)
├── model.joblib            # Trained Scikit-Learn MLP Classifier weights
├── state.json              # Active bot state persistence file
├── evaluation_log.json     # Telemetry evaluation and trade performance logging
│
├── MT5/                    # Forex Trading Engine
│   ├── main.py             # Entry point for MT5 trading loop
│   ├── config.yaml         # Credentials and risk limits for MT5/Telegram
│   ├── core/
│   │   ├── ai_engine.py    # Local Ollama Qwen API interface & parsing
│   │   ├── market_data.py  # MT5 indicators (EMA, RSI, MACD, ATR)
│   │   ├── risk_manager.py # Risk calculator, lot sizing, circuit breakers
│   │   └── executor.py     # Order manager and trailing stop handler
│   └── comms/
│       └── telegram_bot.py # Telegram integration (status, pause, closeall commands)
```

---

## 🚀 Setup & Installation

### Prerequisites
* Windows OS (Required for MetaTrader 5 integration)
* Python 3.10 or newer
* Ollama installed and running (`ollama pull qwen3.5:9b`)
* MetaTrader 5 terminal installed and logged into a demo/live account

### Setup Steps
1. **Clone the repository and install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure your API keys and credentials**:
   * Create a `.env` file in the root directory:
     ```env
     TOKOCRYPTO_API_KEY="your_api_key"
     TOKOCRYPTO_SECRET_KEY="your_secret_key"
     TELEGRAM_BOT_TOKEN="your_bot_token"
     TELEGRAM_CHAT_ID="your_chat_id"
     ```
   * Set up your broker credentials in `MT5/config.yaml`.

3. **Start the local AI model (for Forex bot)**:
   ```bash
   ollama serve
   ollama run qwen3.5:9b
   ```

4. **Run the systems**:
   * **Crypto Bot (Dry-run mode)**:
     ```bash
     python bot.py
     ```
   * **Forex Bot (Dry-run / Simulation mode)**:
     ```bash
     python MT5/main.py --dry-run
     ```
   * **Forex Bot (Live trading mode)**:
     ```bash
     python MT5/main.py
     ```

---

## 🎮 Telegram Telemetry & Remote Controls
The bots transmit live updates to Telegram and accept incoming commands:
* `/status` — View current balance, open positions, P&L, and system uptime.
* `/pause` — Halts new trade entries while continuing to manage active open trades.
* `/resume` — Resumes trade entry logic.
* `/closeall` — Triggers emergency liquidation, closing all open positions immediately.

---

## ⚠️ Disclaimer
*Trading financial instruments involves significant risk. These systems are provided for educational and research purposes only. Always test extensively in simulation (dry-run/demo) environments before deploying capital.*
