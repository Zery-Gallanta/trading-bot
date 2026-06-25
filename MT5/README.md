# Smart Gambler — Autonomous MT5 Trading Bot

AI-powered autonomous trading bot for HFM MT5 Demo accounts using the **Smart Gambler** strategy:
aggressive compounding, AI-driven entry signals, and strict risk management.

---

## 📁 Project Structure

```
MT5/
├── main.py                  # Entry point — main trading loop
├── config.yaml              # Configuration template (edit this first!)
├── requirements.txt         # Python dependencies
│
├── core/
│   ├── market_data.py       # MT5 connection + OHLCV + indicators (EMA, RSI, MACD, ATR)
│   ├── ai_engine.py         # Ollama LLM querying + JSON parsing + decision validation
│   ├── risk_manager.py      # Daily loss limit, drawdown circuit breaker, lot sizing
│   └── executor.py          # Order submission, trailing stop, breakeven, close-all
│
├── comms/
│   └── telegram_bot.py      # Telegram notifications + /status /pause /resume /closeall
│
├── utils/
│   └── logger.py            # Dual console + file logger
│
└── logs/                    # Auto-created log directory
    └── bot.log
```

---

## ⚙️ Prerequisites

| Requirement | Details |
|-------------|---------|
| Python | 3.10 or newer |
| MetaTrader 5 | Installed & logged into HFM Demo account |
| Ollama | Running locally with `qwen3:8b` model pulled |
| Telegram Bot | Created via [@BotFather](https://t.me/BotFather) |

---

## 🚀 Setup Instructions

### Step 1 — Clone/navigate to the bot folder
```powershell
cd "d:\CODE\Trading Bot\MT5"
```

### Step 2 — Create a virtual environment
```powershell
python -m venv venv
venv\Scripts\activate
```

### Step 3 — Install dependencies
```powershell
pip install -r requirements.txt
```

### Step 4 — Configure `config.yaml`
Open `config.yaml` and fill in your details:

```yaml
mt5:
  login: 12345678          # Your HFM Demo account number
  password: "YourPass"     # Your MT5 password
  server: "HFMarkets-Demo" # Server name (visible in MT5 login screen)

telegram:
  token: "YOUR_BOT_TOKEN"  # From @BotFather
  chat_id: 123456789       # Your chat ID (from @userinfobot)

ai:
  model: "qwen3:8b"        # Must match an ollama-pulled model
```

### Step 5 — Pull the AI model in Ollama
```powershell
ollama pull qwen3:8b
```

### Step 6 — Start Ollama server (in a separate terminal)
```powershell
ollama serve
```

### Step 7 — Run the bot

**Dry-run (safe testing — no real orders):**
```powershell
python main.py --dry-run
```

**Live trading:**
```powershell
python main.py
```

**Custom config file:**
```powershell
python main.py --config my_config.yaml
```

**Verbose debug logging:**
```powershell
python main.py --dry-run --log-level DEBUG
```

---

## 🎮 Telegram Commands

| Command | Action |
|---------|--------|
| `/start` | Show available commands |
| `/status` | Full bot status (balance, positions, P&L, uptime) |
| `/balance` | Account balance & today's P&L |
| `/pause` | Pause new trade entries (existing trades managed) |
| `/resume` | Resume trade entries |
| `/closeall` | Immediately close ALL open positions |

---

## 🔒 Risk Management Rules

| Parameter | Default | Description |
|-----------|---------|-------------|
| Risk per trade | 5% | % of balance risked per trade (compounding) |
| Max daily loss | 15% | Circuit breaker: no new trades if hit |
| Max drawdown | 25% | Emergency stop: close all & halt bot |
| Max SL | 1.5× ATR | Stop loss cannot exceed 1.5x current ATR |
| Min R:R | 2.0 | Take profit must be ≥ 2× the stop loss distance |
| Confidence threshold | 80% | AI signals below this are ignored |

---

## 🧩 AI Decision Flow

```
Market Data (M15 + H1)
        ↓
  Indicators computed
  (EMA 9/21/50, RSI, MACD, ATR)
        ↓
  Formatted prompt → Ollama (qwen3:8b)
        ↓
  JSON response parsed (markdown-tolerant)
        ↓
  Confidence < 80%? → WAIT
        ↓
  Risk validation (SL/TP/RR checks)
        ↓
  Lot size calculated (5% risk)
        ↓
  Order sent to MT5
        ↓
  Trailing stop + Breakeven managed each cycle
```

---

## ⚠️ Important Notes

- **Always test with `--dry-run` first** before switching to live mode.
- The `MetaTrader5` package only works on **Windows** (MT5 is Windows-only).
- Make sure MetaTrader 5 terminal is **open and logged in** before starting the bot.
- The bot uses a **magic number `202601`** on all orders for easy identification in MT5.
- Logs are saved to `logs/bot.log` with full DEBUG detail, regardless of console log level.

---

## 🛑 Stopping the Bot

Press `Ctrl+C` in the terminal. The bot will:
1. Complete the current cycle
2. Send a Telegram shutdown notification
3. Close the MT5 connection cleanly
