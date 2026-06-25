# Smart Gambler ALGO — Pure Rule-Based MT5 Trading Bot

A **100% algorithmic** autonomous trading bot for HFM MT5 Demo accounts.
No LLM/AI dependencies — instant deterministic signals from three
complementary technical setups, executed with strict risk management.

---

## 📁 Project Structure

```
MT5_BOT/
├── main.py                    # Entry point — main trading loop
├── config.yaml                # All settings — edit this first!
├── requirements.txt           # Python dependencies
│
├── core/
│   ├── market_data.py         # MT5 connection + OHLCV + EMA/RSI/BB/ATR
│   ├── rule_engine.py         # ★ NEW: 3 deterministic trading setups
│   ├── risk_manager.py        # Daily loss limit, drawdown stop, lot sizing
│   └── executor.py            # Order send, trailing stop, breakeven, close-all
│
├── comms/
│   └── telegram_bot.py        # Notifications + /status /pause /resume /closeall
│
├── utils/
│   └── logger.py              # Dual console + file logger
│
└── logs/                      # Auto-created
    └── bot.log
```

---

## 🧠 Trading Logic — Three Setups

| # | Setup | Type | Timeframes |
|---|-------|------|-----------|
| 1 | Bollinger Band Mean Reversion | Counter-trend | M15 signal + H1 trend filter |
| 2 | EMA (9/21) Crossover | Trend-following | M15 only |
| 3 | Rolling High/Low Breakout + Volume | Momentum | M15 only |

**Priority:** Setup 1 → Setup 2 → Setup 3 (first triggered wins per cycle)

### Setup 1 — Bollinger Mean Reversion
```
BUY:  M15 close ≤ BB_lower(20,2)  AND  RSI < 40  AND  H1 close > H1 EMA50
SELL: M15 close ≥ BB_upper(20,2)  AND  RSI > 60  AND  H1 close < H1 EMA50
```

### Setup 2 — EMA Crossover
```
BUY:  EMA(9) crosses ABOVE EMA(21)  AND  RSI > 50
SELL: EMA(9) crosses BELOW EMA(21)  AND  RSI < 50
```

### Setup 3 — Breakout Momentum
```
BUY:  M15 close > Highest High (last 20 bars)  AND  Volume > avg volume
SELL: M15 close < Lowest Low  (last 20 bars)   AND  Volume > avg volume
```

---

## 🛡 Risk Management

| Parameter | Value | Description |
|-----------|-------|-------------|
| Risk per trade | 5% | Compounding — based on current balance |
| Stop Loss | 1.5 × ATR(14) | Dynamic, adapts to volatility |
| Take Profit | 2.0 × SL distance | Always 1:2 Risk/Reward |
| Max open positions | 2 | Runs up to 2 trades simultaneously |
| Daily loss limit | 20% | Circuit breaker: no new trades if hit |
| Max drawdown | 30% | Emergency stop: close all & halt bot |
| Trailing stop | 1×ATR | Activated after breakeven is set |
| Breakeven | After 1×ATR profit | SL moved to entry price |

---

## ⚙️ Prerequisites

| Requirement | Version |
|-------------|---------|
| Python | 3.10+ |
| MetaTrader 5 | Installed & logged into HFM Demo |
| Windows | Required (MT5 library is Windows-only) |

---

## 🚀 Setup & Run

### 1 — Navigate to the bot folder
```powershell
cd "D:\CODE\Trading Bot\MT5_BOT"
```

### 2 — Create virtual environment
```powershell
python -m venv venv
venv\Scripts\activate
```

### 3 — Install dependencies
```powershell
pip install -r requirements.txt
```

### 4 — Edit `config.yaml`
Fill in your credentials:
```yaml
mt5:
  login: 12345678
  password: "YourPassword"
  server: "HFMarkets-Demo"

telegram:
  token: "YOUR_BOT_TOKEN"   # from @BotFather
  chat_id: 123456789         # from @userinfobot
```

### 5 — Run the bot

**Dry-run first (strongly recommended):**
```powershell
python main.py --dry-run
```

**Live trading:**
```powershell
python main.py
```

**Debug mode:**
```powershell
python main.py --dry-run --log-level DEBUG
```

---

## 📊 Sample Console Output

```
─────────────────────────────────────────────
⏱  Cycle 1 | 2026-06-17 13:00:00 | Uptime: 00h 00m 30s
─────────────────────────────────────────────
💼 Account | Balance=$10,000.00 | Equity=$10,000.00 | Positions=0

📊 [RULE ENGINE] Evaluating market conditions...
   M15 → Close=3012.55 | RSI=38.2 | EMA(9/21)=3008.4/3015.1 | BB=[2985.0, 3040.2] | ATR=18.5

✅ [RULE ENGINE] SETUP 1 TRIGGERED: BB Mean Reversion. Action: BUY
   SETUP 1 BUY — BB Mean Reversion: M15 close 3012.55 ≤ BB_lower 2985.00 | RSI 38.2 < 40 | H1 uptrend

💡 [MAIN] Signal accepted | BUY | Setup 1 | Entry≈3012.55 | SL=2984.8 | TP=3068.0 | ATR=18.5
   💹 [RISK] Lot sizing | Balance=$10,000.00 | Risk=5% ($500.00) | SL_dist=27.75 | → Lot=0.18

🚀 [EXECUTOR] Sending order | BUY 0.18 lots @ 3012.55 | SL=2984.80 | TP=3068.00 | Setup=1
✅ [EXECUTOR] Order FILLED | Ticket=12345 | BUY 0.18 lots @ 3012.60
```

---

## 🎮 Telegram Commands

| Command | Function |
|---------|---------|
| `/start` | List available commands |
| `/status` | Full bot status (balance, positions, P&L, uptime) |
| `/balance` | Account balance & today's P&L |
| `/pause` | Pause new entries (existing trades still managed) |
| `/resume` | Resume new entries |
| `/closeall` | Close ALL positions immediately |

---

## ⚠️ Notes

- **Always test with `--dry-run` first** — verifies your config and indicators without risk.
- `MetaTrader5` only works on **Windows**.
- Make sure **MetaTrader 5 is open and logged in** when starting the bot.
- All bot orders use magic number `202601` for easy identification in the MT5 terminal.
- Logs are in `logs/bot.log` with full DEBUG detail regardless of console level.
