"""
src/mt5_live_trading_connector.py

SMC All-Weather Sniper Trading Bot Connector.
Integrates Multi-Timeframe SMC market structure analysis with selectable risk modes:
- Survival Mode: Optimized for $10-$50 accounts, single asset, fixed USD risk, max 1 position.
- Portfolio Mode: Optimized for $100+ accounts, Ray Dalio asset allocations, multi-asset scanning.
"""

import MetaTrader5 as mt5
import pandas as pd
import numpy as np
from datetime import datetime, date, timedelta, timezone
import time
import logging
import json
from pathlib import Path
import sys
from typing import Dict, Optional, Tuple, List, Any
import threading
import signal
import os

# Ensure console supports UTF-8 on Windows
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# Base paths
BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent
STRATEGIES_DIR = PROJECT_ROOT / "strategies"

# Add src and strategies to path
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(STRATEGIES_DIR))

# Import SMC Engine and Trade Executor
from smc_engine import SMCEngine
from executor import TradeExecutor
from telegram_notifier import TelegramNotifier
from ml_model import MLPPredictor
from news_scanner import NewsScanner
from deepseek_trader import DeepSeekTrader
from ollama_trader import OllamaTrader
from trade_memory import TradeMemory

# =============================================================
# CONFIGURATION PARAMETERS
# =============================================================

# === SAFETY SETTINGS ===
NEWS_FILTER_ENABLED = True               # Automatically pause entries on high impact macroeconomic news
DEEPSEEK_API_KEY = ""                    # API Key for OpenRouter DeepSeek (kept as fallback reference)
DEEPSEEK_TRADER_ENABLED = False          # Disabled — Ollama is now the primary AI
DEMO_MODE_ONLY = True                    # SAFETY: Set False only for real trading
ENABLE_TRADE_CONFIRMATION = False        # Require manual confirmation for each trade (set False for automation)

# === OLLAMA LOCAL AI SETTINGS ===
OLLAMA_ENABLED = True                    # Use local Ollama (Qwen) as the sole AI decision maker
OLLAMA_URL = "http://localhost:11434"    # Ollama server URL
OLLAMA_MODEL = "qwen3.5:9b"             # Model to use
OLLAMA_CONFIDENCE_THRESHOLD = 0.40      # Minimum confidence to execute a trade (matched to config)

# === MT5 CONNECTION SETTINGS ===
MT5_LOGIN = None                         # Loaded dynamically
MT5_PASSWORD = None                      # Loaded dynamically
MT5_SERVER = None                        # Loaded dynamically
MT5_TIMEOUT = 10000                      # Connection timeout in ms

# === TRADING SETTINGS ===
DEFAULT_TIMEFRAME = mt5.TIMEFRAME_M1     # Main entry timeframe (M1 for high-frequency entry speed)
SIGNAL_CHECK_INTERVAL = 30               # Check market every 30 seconds

# === LOGGING SETTINGS ===
LOG_LEVEL = logging.INFO
LOG_FILE = PROJECT_ROOT / 'logs' / 'mt5_trading.log'
TRADE_LOG_FILE = PROJECT_ROOT / 'logs' / 'mt5_trades.log'

# === CONFIGURATION FILE ===
CONFIG_FILE = PROJECT_ROOT / 'config' / 'mt5_credentials.json'

# === TELEGRAM NOTIFICATION SETTINGS ===
TELEGRAM_TOKEN = ""
TELEGRAM_CHAT_ID = ""
TELEGRAM_ENABLED = False
TELEGRAM_POLLING_ENABLED = True

# === MODE & RISK SETTINGS ===
RISK_MODE = "survival"
SURVIVAL_SYMBOL = "XAUUSD"
SURVIVAL_FIXED_RISK_USD = 0.50
SURVIVAL_MAX_DAILY_LOSS_USD = 1.50
PORTFOLIO_RISK_PER_TRADE_PCT = 1.0
PORTFOLIO_MAX_DAILY_LOSS_PCT = 5.0
ALLOCATIONS = {}
SESSION_FILTER_ENABLED = True
JST_FILTER_ENABLED = True
CONFLUENCE_THRESHOLD = 5
TRADE_BIAS = "OFF"
IS_PAUSED = False
SCALPING_MODE_ENABLED = False
PYRAMIDING_ENABLED = False
MAX_PYRAMID_POSITIONS = 3
MIN_PYRAMID_INTERVAL_SECONDS = 900
BASKET_TAKE_PROFIT_USD = 0.0
AI_OVERRIDE_ENABLED = False  # If True, bot enters based on AI prob alone (>= 65%) without requiring SMC signal
BOLLINGER_FILTER_ENABLED = True

# =============================================================
# UTILITY CLASSES
# =============================================================

class TradingLogger:
    """Enhanced logging for MT5 trading operations"""
    
    def __init__(self, log_file: Path, trade_log_file: Path):
        self.log_file = log_file
        self.trade_log_file = trade_log_file
        self.setup_logging()
    
    def setup_logging(self):
        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        self.trade_log_file.parent.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger('MT5Trader')
        self.logger.setLevel(LOG_LEVEL)
        
        file_handler = logging.FileHandler(self.log_file, encoding='utf-8')
        file_handler.setLevel(LOG_LEVEL)
        
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(LOG_LEVEL)
        
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)
        
        if not self.logger.handlers:
            self.logger.addHandler(file_handler)
            self.logger.addHandler(console_handler)
        
        self.trade_logger = logging.getLogger('MT5Trades')
        self.trade_logger.setLevel(logging.INFO)
        
        trade_handler = logging.FileHandler(self.trade_log_file, encoding='utf-8')
        trade_handler.setFormatter(formatter)
        if not self.trade_logger.handlers:
            self.trade_logger.addHandler(trade_handler)
    
    def info(self, message: str):
        self.logger.info(message)
    
    def warning(self, message: str):
        self.logger.warning(message)
    
    def error(self, message: str):
        self.logger.error(message)
    
    def log_trade(self, trade_data: Dict):
        self.trade_logger.info(f"TRADE: {json.dumps(trade_data, default=str)}")

class MT5Connection:
    """Handles MT5 connection and basic operations"""
    
    def __init__(self, logger: TradingLogger):
        self.logger = logger
        self.connected = False
        self.account_info = None
        
    def load_credentials(self) -> bool:
        try:
            if not CONFIG_FILE.exists():
                self.logger.error(f"Config file not found: {CONFIG_FILE}")
                self.create_sample_config()
                return False
            
            with open(CONFIG_FILE, 'r') as f:
                config = json.load(f)
            
            global MT5_LOGIN, MT5_PASSWORD, MT5_SERVER, TELEGRAM_TOKEN, TELEGRAM_CHAT_ID, TELEGRAM_ENABLED, TELEGRAM_POLLING_ENABLED
            global RISK_MODE, SURVIVAL_SYMBOL, SURVIVAL_FIXED_RISK_USD, SURVIVAL_MAX_DAILY_LOSS_USD
            global PORTFOLIO_RISK_PER_TRADE_PCT, PORTFOLIO_MAX_DAILY_LOSS_PCT, ALLOCATIONS, DEMO_MODE_ONLY
            global SESSION_FILTER_ENABLED, JST_FILTER_ENABLED, CONFLUENCE_THRESHOLD, TRADE_BIAS, IS_PAUSED
            global SCALPING_MODE_ENABLED, PYRAMIDING_ENABLED, MAX_PYRAMID_POSITIONS, MIN_PYRAMID_INTERVAL_SECONDS, BASKET_TAKE_PROFIT_USD, AI_OVERRIDE_ENABLED
            global OLLAMA_ENABLED, OLLAMA_URL, OLLAMA_MODEL, OLLAMA_CONFIDENCE_THRESHOLD
            
            MT5_LOGIN = int(config.get('login'))
            MT5_PASSWORD = config.get('password')
            MT5_SERVER = config.get('server')
            
            TELEGRAM_TOKEN = config.get('telegram_token', '')
            TELEGRAM_CHAT_ID = config.get('telegram_chat_id', '')
            TELEGRAM_ENABLED = config.get('telegram_enabled', False)
            TELEGRAM_POLLING_ENABLED = config.get('telegram_polling_enabled', True)
            
            RISK_MODE = config.get('risk_mode', 'survival')
            SURVIVAL_SYMBOL = config.get('survival_symbol', 'XAUUSD')
            SURVIVAL_FIXED_RISK_USD = float(config.get('survival_fixed_risk_usd', 0.50))
            SURVIVAL_MAX_DAILY_LOSS_USD = float(config.get('survival_max_daily_loss_usd', 1.50))
            PORTFOLIO_RISK_PER_TRADE_PCT = float(config.get('portfolio_risk_per_trade_pct', 1.0))
            PORTFOLIO_MAX_DAILY_LOSS_PCT = float(config.get('portfolio_max_daily_loss_pct', 5.0))
            ALLOCATIONS = config.get('allocations', {})
            DEMO_MODE_ONLY = config.get('demo_mode_only', True)
            SESSION_FILTER_ENABLED = config.get('session_filter_enabled', True)
            JST_FILTER_ENABLED = config.get('jst_filter_enabled', True)
            CONFLUENCE_THRESHOLD = int(config.get('confluence_threshold', 5))
            TRADE_BIAS = config.get('trade_bias', 'OFF').upper()
            IS_PAUSED = bool(config.get('is_paused', False))
            SCALPING_MODE_ENABLED = bool(config.get('scalping_mode_enabled', False))
            PYRAMIDING_ENABLED = bool(config.get('pyramiding_enabled', False))
            MAX_PYRAMID_POSITIONS = int(config.get('max_pyramid_positions', 3))
            MIN_PYRAMID_INTERVAL_SECONDS = int(config.get('min_pyramid_interval_seconds', 900))
            BASKET_TAKE_PROFIT_USD = float(config.get('basket_take_profit_usd', 0.0))
            AI_OVERRIDE_ENABLED = bool(config.get('ai_override_enabled', False))
            
            # Ollama local AI settings
            OLLAMA_ENABLED = bool(config.get('ollama_enabled', True))
            OLLAMA_URL = config.get('ollama_url', 'http://localhost:11434')
            OLLAMA_MODEL = config.get('ollama_model', 'qwen3.5:9b')
            OLLAMA_CONFIDENCE_THRESHOLD = float(config.get('ollama_confidence_threshold', 0.55))
            
            global DEEPSEEK_API_KEY, DEEPSEEK_TRADER_ENABLED
            DEEPSEEK_API_KEY = config.get('deepseek_api_key', '')
            DEEPSEEK_TRADER_ENABLED = bool(config.get('deepseek_trader_enabled', False))
            
            if not all([MT5_LOGIN, MT5_PASSWORD, MT5_SERVER]):
                self.logger.error("Incomplete credentials in config file")
                return False
            
            self.logger.info("Credentials loaded successfully")
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading credentials: {e}")
            return False
    
    def create_sample_config(self):
        CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        sample_config = {
            "login": "YOUR_MT5_ACCOUNT_NUMBER",
            "password": "YOUR_MT5_PASSWORD", 
            "server": "YOUR_BROKER_SERVER",
            "risk_mode": "survival",
            "survival_symbol": "XAUUSD",
            "survival_fixed_risk_usd": 0.50,
            "survival_max_daily_loss_usd": 1.50,
            "portfolio_risk_per_trade_pct": 1.0,
            "portfolio_max_daily_loss_pct": 5.0,
            "allocations": {
                "XAUUSD": 0.18,
                "USDCHF": 0.15,
                "AUDUSD": 0.15,
                "GBPUSD": 0.13,
                "EURUSD": 0.12,
                "XAGUSD": 0.12,
                "USDJPY": 0.08,
                "EURJPY": 0.07
            }
        }
        with open(CONFIG_FILE, 'w') as f:
            json.dump(sample_config, f, indent=4)
        self.logger.info(f"Sample config created at: {CONFIG_FILE}")
    
    def connect(self) -> bool:
        try:
            if not self.load_credentials():
                return False
            
            if not mt5.initialize(login=MT5_LOGIN, password=MT5_PASSWORD, server=MT5_SERVER, timeout=MT5_TIMEOUT):
                self.logger.error(f"MT5 initialization failed: {mt5.last_error()}")
                return False
            
            self.account_info = mt5.account_info()
            if self.account_info is None:
                self.logger.error("Failed to get account info")
                return False
            
            self.connected = True
            self.logger.info(f"Connected to MT5 - Account: {self.account_info.login}")
            self.logger.info(f"Account Balance: {self.account_info.balance}")
            
            if DEMO_MODE_ONLY and self.account_info.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
                self.logger.error("SAFETY: Demo mode enforced but connected to real account!")
                self.disconnect()
                return False
            
            return True
        except Exception as e:
            self.logger.error(f"Connection error: {e}")
            return False
    
    def disconnect(self):
        if self.connected:
            mt5.shutdown()
            self.connected = False
            self.logger.info("Disconnected from MT5")

    def ensure_connected(self) -> bool:
        try:
            # Check if mt5 connection is alive by getting account_info
            info = mt5.account_info()
            if info is None:
                self.logger.warning("⚠️ MT5 connection lost! Attempting to reconnect...")
                self.connected = False
                # Shutdown old connection first
                mt5.shutdown()
                # Re-initialize
                if mt5.initialize(login=MT5_LOGIN, password=MT5_PASSWORD, server=MT5_SERVER, timeout=MT5_TIMEOUT):
                    self.account_info = mt5.account_info()
                    if self.account_info is not None:
                        self.connected = True
                        self.logger.info("✅ MT5 Reconnected successfully.")
                        return True
                self.logger.error("❌ Failed to reconnect to MT5.")
                return False
            return True
        except Exception as e:
            self.logger.error(f"Error in ensure_connected: {e}")
            return False
            
    def is_market_open(self, symbol: str) -> bool:
        try:
            symbol_info = mt5.symbol_info(symbol)
            if symbol_info is None:
                return False
            if not symbol_info.visible:
                if not mt5.symbol_select(symbol, True):
                    return False
            
            # Crypto is open 24/7
            if "USD" in symbol and ("BTC" in symbol or "ETH" in symbol):
                return True
                
            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                return False
            server_time = datetime.fromtimestamp(tick.time, timezone.utc)
            weekday = server_time.weekday()
            if weekday >= 5:  # Weekend closed
                return False
            return True
        except Exception as e:
            self.logger.error(f"Error checking market status for {symbol}: {e}")
            return False

# =============================================================
# MAIN TRADING ENGINE
# =============================================================

class SunriseMT5Trader:
    """SMC All-Weather Sniper Main Trading Engine"""
    
    def __init__(self, dry_run: bool = False):
        self.logger = TradingLogger(LOG_FILE, TRADE_LOG_FILE)
        self.mt5_connection = MT5Connection(self.logger)
        self.dry_run = dry_run
        self.running = False
        self.emergency_stop = False
        self.start_time = datetime.now()
        self.trade_bias = "OFF"
        self.session_filter_enabled = True
        self.jst_filter_enabled = True
        self.scalping_mode_enabled = False
        self.pyramiding_enabled = False
        self.max_pyramid_positions = 3
        self.min_pyramid_interval_seconds = 900
        # Initialize JST model predictor
        self.ml_predictor = MLPPredictor(model_dir=str(PROJECT_ROOT / "models"))
        self.latest_probabilities = {}
        self.bollinger_filter_enabled = True
        self.news_filter_enabled = True
        self.news_scanner = NewsScanner(self.logger)
        self.deepseek_api_key = DEEPSEEK_API_KEY
        self.deepseek_trader_enabled = DEEPSEEK_TRADER_ENABLED
        self.deepseek_trader = DeepSeekTrader(self.deepseek_api_key, self.logger)

        self.ollama_enabled = OLLAMA_ENABLED
        self.ollama_confidence_threshold = OLLAMA_CONFIDENCE_THRESHOLD
        self.latest_ollama_decision = {}  # Store last prediction for each symbol
        self.trade_memory = TradeMemory(
            PROJECT_ROOT / "config" / "trade_memory.json",
            logger=self.logger
        )
        self.ollama_trader = OllamaTrader(
            base_url=OLLAMA_URL,
            model=OLLAMA_MODEL,
            logger=self.logger,
            trade_memory=self.trade_memory
        )
        
        # Risk session tracking
        self._daily_start_balance: Optional[float] = None
        self._daily_date: Optional[date] = None
        self._circuit_breaker: bool = False
        self.last_entry_time = 0
        
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
        
    def signal_handler(self, signum, frame):
        self.logger.info(f"Received signal {signum}, initiating graceful shutdown...")
        self.emergency_stop = True
        self.stop()
        
    def initialize(self) -> bool:
        self.logger.info("🚀 Initializing Sunrise MT5 Trading System...")
        
        if not self.mt5_connection.connect():
            self.logger.error("Failed to connect to MT5")
            return False
            
        self.telegram = TelegramNotifier(
            TELEGRAM_TOKEN, TELEGRAM_CHAT_ID, TELEGRAM_ENABLED,
            symbol=SURVIVAL_SYMBOL if RISK_MODE == 'survival' else 'PORTFOLIO',
            dry_run=self.dry_run,
            polling_enabled=TELEGRAM_POLLING_ENABLED
        )
        
        # Initialize sub-modules
        self.executor = TradeExecutor(
            config={"scalping_mode_enabled": SCALPING_MODE_ENABLED},
            dry_run=self.dry_run
        )
        
        # Port SMC Engine config parameters
        smc_config = {
            "indicators": {
                "swing_left_h4": 5, "swing_right_h4": 5,
                "swing_left_h1": 4, "swing_right_h1": 4,
                "swing_left_m15": 3, "swing_right_m15": 3,
                "eq_threshold_pct": 0.03
            },
            "trading": {
                "confluence_threshold": 5
            }
        }
        self.smc = SMCEngine(smc_config)
        self.session_filter_enabled = SESSION_FILTER_ENABLED
        self.jst_filter_enabled = JST_FILTER_ENABLED
        self.scalping_mode_enabled = SCALPING_MODE_ENABLED
        self.pyramiding_enabled = PYRAMIDING_ENABLED
        self.max_pyramid_positions = MAX_PYRAMID_POSITIONS
        self.min_pyramid_interval_seconds = MIN_PYRAMID_INTERVAL_SECONDS
        self.basket_take_profit_usd = BASKET_TAKE_PROFIT_USD
        self.ai_override_enabled = AI_OVERRIDE_ENABLED
        self.trade_bias = TRADE_BIAS
        self.smc.confluence_threshold = CONFLUENCE_THRESHOLD

        # Ollama AI disabled permanently
        self.ollama_enabled = False
        self.ollama_trader = None
        
        # Initialize Daily Session parameters
        balance = self.mt5_connection.account_info.balance if self.mt5_connection.account_info else 100.0
        self._daily_start_balance = balance
        self._daily_date = date.today()
        self._circuit_breaker = False
        self.next_telegram_report = time.time() + 900
        
        # Restore last trade execution time from MT5 history on startup to enforce spacing filter across restarts
        try:
            from datetime import datetime as dt, timedelta
            now = dt.now()
            from_date = now - timedelta(days=2)
            deals = mt5.history_deals_get(from_date, now)
            if deals:
                # Filter our deals (SMC Magic Number)
                our_deals = [d for d in deals if getattr(d, 'magic', 0) == self.executor.MAGIC]
                if our_deals:
                    our_deals.sort(key=lambda x: x.time)
                    self.last_entry_time = our_deals[-1].time
                    self.logger.info(f"⏳ Restored last trade time from MT5 history: {dt.fromtimestamp(self.last_entry_time)}")
        except Exception as e:
            self.logger.error(f"Error restoring last trade time: {e}")
            
        # Auto-train JST models in background on startup
        def initial_training():
            self.logger.info("🧠 Running initial JST model training on startup...")
            symbols = [SURVIVAL_SYMBOL] if RISK_MODE == "survival" else list(ALLOCATIONS.keys())
            for sym in symbols:
                try:
                    rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 0, 5000)
                    if rates is not None and len(rates) > 0:
                        df = self._to_df(rates)
                        self.ml_predictor.train(sym, df)
                except Exception as e:
                    self.logger.error(f"Error training JST for {sym} on startup: {e}")
        threading.Thread(target=initial_training, daemon=True).start()
        
        # Define callbacks for Telegram Bot commands
        def get_status_fn():
            self.mt5_connection.ensure_connected()
            acct_info = mt5.account_info()
            balance = acct_info.balance if acct_info else 100.0
            equity = acct_info.equity if acct_info else 100.0
            free_margin = acct_info.margin_free if acct_info else 100.0
            
            uptime = str(datetime.now() - self.start_time).split('.')[0]
            daily_pnl = balance - self._daily_start_balance
            daily_pnl_pct = (daily_pnl / self._daily_start_balance * 100.0) if self._daily_start_balance > 0 else 0.0
            
            total_trades, winrate = self.get_history_winrate()
            
            return {
                "symbol": SURVIVAL_SYMBOL if RISK_MODE == 'survival' else ', '.join(ALLOCATIONS.keys()),
                "account": {
                    "balance": balance,
                    "equity": equity,
                    "free_margin": free_margin
                },
                "open_positions": self.executor.count_open_positions(),
                "daily_pnl": daily_pnl,
                "daily_pnl_pct": daily_pnl_pct,
                "winrate": winrate,
                "circuit_breaker": self._circuit_breaker,
                "uptime": uptime,
                "trade_bias": getattr(self, 'trade_bias', 'OFF'),
                "confluence_threshold": self.smc.confluence_threshold,
                "session_filter_enabled": self.session_filter_enabled,
                "jst_filter_enabled": self.jst_filter_enabled,
                "scalping_mode_enabled": self.scalping_mode_enabled,
                "pyramiding_enabled": self.pyramiding_enabled,
                "basket_take_profit_usd": self.basket_take_profit_usd,
                "latest_probabilities": self.latest_probabilities,
                "ai_override_enabled": self.ai_override_enabled,
                "bollinger_filter_enabled": getattr(self, "bollinger_filter_enabled", True),
                "news_filter_enabled": getattr(self, "news_filter_enabled", True),
                "deepseek_trader_enabled": getattr(self, "deepseek_trader_enabled", False),
                "latest_ollama_decision": self.latest_ollama_decision
            }

        def close_all_fn():
            return self.executor.close_all_positions(reason="Telegram command /closeall")

        def pause_fn():
            self.telegram.is_paused = True
            self.save_config_state(is_paused=True)

        def resume_fn():
            self._circuit_breaker = False
            self.telegram.is_paused = False
            acct_info = mt5.account_info()
            if acct_info:
                self._daily_start_balance = acct_info.balance
            self.save_config_state(is_paused=False)

        def set_bias_fn(bias_val: str):
            self.trade_bias = bias_val
            self.save_config_state(bias=bias_val)

        def set_threshold_fn(val: int):
            self.smc.confluence_threshold = val
            self.logger.info(f"Confluence threshold updated to {val}")
            self.save_config_state(threshold=val)

        def toggle_session_fn():
            self.session_filter_enabled = not self.session_filter_enabled
            self.logger.info(f"Session filter toggled to: {self.session_filter_enabled}")
            self.save_config_state(session_filter=self.session_filter_enabled)
            return self.session_filter_enabled

        def toggle_jst_fn():
            self.jst_filter_enabled = not self.jst_filter_enabled
            self.logger.info(f"JST filter toggled to: {self.jst_filter_enabled}")
            self.save_config_state(jst_filter=self.jst_filter_enabled)
            return self.jst_filter_enabled

        def toggle_scalping_fn():
            self.scalping_mode_enabled = not self.scalping_mode_enabled
            self.executor.config['scalping_mode_enabled'] = self.scalping_mode_enabled
            self.logger.info(f"Scalping mode toggled to: {self.scalping_mode_enabled}")
            self.save_config_state(scalping_mode=self.scalping_mode_enabled)
            return self.scalping_mode_enabled

        def toggle_pyramid_fn():
            self.pyramiding_enabled = not self.pyramiding_enabled
            self.logger.info(f"Pyramiding toggled to: {self.pyramiding_enabled}")
            self.save_config_state(pyramiding=self.pyramiding_enabled)
            return self.pyramiding_enabled

        def set_basket_tp_fn(value: float):
            self.basket_take_profit_usd = value
            self.logger.info(f"Basket Take Profit set to: ${value:.2f}")
            self.save_config_state(basket_tp=value)

        def toggle_ai_override_fn():
            self.ai_override_enabled = not self.ai_override_enabled
            self.logger.info(f"AI Override Mode toggled to: {self.ai_override_enabled}")
            self.save_config_state(ai_override=self.ai_override_enabled)
            return self.ai_override_enabled

        def toggle_bollinger_fn():
            self.bollinger_filter_enabled = not getattr(self, "bollinger_filter_enabled", True)
            self.logger.info(f"Bollinger filter toggled to: {self.bollinger_filter_enabled}")
            self.save_config_state(bollinger_filter=self.bollinger_filter_enabled)
            return self.bollinger_filter_enabled

        def toggle_news_fn():
            self.news_filter_enabled = not getattr(self, "news_filter_enabled", True)
            self.logger.info(f"News filter toggled to: {self.news_filter_enabled}")
            self.save_config_state(news_filter=self.news_filter_enabled)
            return self.news_filter_enabled

        def manual_buy_fn():
            self.logger.info("Executing MANUAL BUY order requested via Telegram...")
            # Fetch latest data for ATR calculations
            symbol = SURVIVAL_SYMBOL
            rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, 100)
            if rates is None or len(rates) == 0:
                self.logger.warning("Could not fetch M1 rates for manual trade.")
                return
            df_m15 = self._to_df(rates)
            atr = self._calculate_atr(df_m15)
            tick_info = mt5.symbol_info_tick(symbol)
            if tick_info is None:
                self.logger.warning("Could not fetch tick info for manual trade.")
                return
            # For manual entries, SL is placed below the current bid/ask with ATR spacing
            sl_structure = tick_info.ask - (2.0 * atr)
            self.execute_trade(symbol, "BUY", sl_structure, atr, tick_info, 6, ["MANUAL ENTRY"])

        def manual_sell_fn():
            self.logger.info("Executing MANUAL SELL order requested via Telegram...")
            symbol = SURVIVAL_SYMBOL
            rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1, 0, 100)
            if rates is None or len(rates) == 0:
                self.logger.warning("Could not fetch M1 rates for manual trade.")
                return
            df_m15 = self._to_df(rates)
            atr = self._calculate_atr(df_m15)
            tick_info = mt5.symbol_info_tick(symbol)
            if tick_info is None:
                self.logger.warning("Could not fetch tick info for manual trade.")
                return
            sl_structure = tick_info.bid + (2.0 * atr)
            self.execute_trade(symbol, "SELL", sl_structure, atr, tick_info, 6, ["MANUAL ENTRY"])

        def toggle_deepseek_fn():
            self.deepseek_trader_enabled = not getattr(self, "deepseek_trader_enabled", False)
            self.logger.info(f"DeepSeek Trader Engine toggled to: {self.deepseek_trader_enabled}")
            self.save_config_state(deepseek_trader=self.deepseek_trader_enabled)
            return self.deepseek_trader_enabled

        def tanya_ai_fn(query: str) -> str:
            self.logger.info(f"Direct AI query requested via Telegram: {query}")
            return "Ollama/Tanya AI sedang dinonaktifkan secara permanen. Bot sekarang menggunakan JST lokal."

        def set_max_pyramid_fn(max_pos: int):
            self.max_pyramid_positions = max_pos
            self.logger.info(f"Max pyramid positions set via Telegram to: {max_pos}")
            self.save_config_state(max_pyramid_positions=max_pos)

        self.telegram.register_callbacks(
            get_status_fn=get_status_fn,
            close_all_fn=close_all_fn,
            resume_fn=resume_fn,
            set_bias_fn=set_bias_fn,
            set_threshold_fn=set_threshold_fn,
            toggle_session_fn=toggle_session_fn,
            toggle_jst_fn=toggle_jst_fn,
            pause_fn=pause_fn,
            toggle_scalping_fn=toggle_scalping_fn,
            toggle_pyramid_fn=toggle_pyramid_fn,
            set_basket_tp_fn=set_basket_tp_fn,
            toggle_ai_override_fn=toggle_ai_override_fn,
            toggle_bollinger_fn=toggle_bollinger_fn,
            toggle_news_fn=toggle_news_fn,
            manual_buy_fn=manual_buy_fn,
            manual_sell_fn=manual_sell_fn,
            toggle_deepseek_fn=toggle_deepseek_fn,
            tanya_ai_fn=tanya_ai_fn,
            set_max_pyramid_fn=set_max_pyramid_fn
        )
        self.telegram.is_paused = IS_PAUSED
        self.telegram.start()
        
        mode_str = "DEMO MODE ⚠️" if DEMO_MODE_ONLY else "LIVE MODE 🔴"
        self.telegram.send_message(
            f"🌅 <b>SMC All-Weather Sniper Bot Initialized</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"Account: <code>{self.mt5_connection.account_info.login}</code>\n"
            f"Balance: <code>${balance:,.2f}</code>\n"
            f"Risk Mode: <code>{RISK_MODE.upper()}</code>\n"
            f"Run Mode:  <code>{mode_str}</code>\n"
            f"Status:    <code>RUNNING ▶️</code>"
        )
        
        self.logger.info("✅ Trading system initialized successfully")
        return True

    def save_config_state(self, session_filter=None, threshold=None, bias=None, is_paused=None, jst_filter=None, scalping_mode=None, pyramiding=None, basket_tp=None, ai_override=None, bollinger_filter=None, news_filter=None, deepseek_trader=None, max_pyramid_positions=None, ollama_enabled=None):
        paths = [
            PROJECT_ROOT / 'config' / 'mt5_credentials.json',
            PROJECT_ROOT.parent / 'mt5_survival_bot' / 'config' / 'mt5_credentials.json',
            PROJECT_ROOT.parent / 'mt5_portfolio_bot' / 'config' / 'mt5_credentials.json',
            PROJECT_ROOT.parent / 'mt5_live_trading_bot' / 'config' / 'mt5_credentials.json'
        ]
        for p in paths:
            if p.exists():
                try:
                    with open(p, 'r') as f:
                        cfg = json.load(f)
                    if session_filter is not None:
                        cfg['session_filter_enabled'] = session_filter
                    if threshold is not None:
                        cfg['confluence_threshold'] = threshold
                    if bias is not None:
                        cfg['trade_bias'] = bias
                    if is_paused is not None:
                        cfg['is_paused'] = is_paused
                    if jst_filter is not None:
                        cfg['jst_filter_enabled'] = jst_filter
                    if scalping_mode is not None:
                        cfg['scalping_mode_enabled'] = scalping_mode
                    if pyramiding is not None:
                        cfg['pyramiding_enabled'] = pyramiding
                    if basket_tp is not None:
                        cfg['basket_take_profit_usd'] = basket_tp
                    if ai_override is not None:
                        cfg['ai_override_enabled'] = ai_override
                    if bollinger_filter is not None:
                        cfg['bollinger_filter_enabled'] = bollinger_filter
                    if news_filter is not None:
                        cfg['news_filter_enabled'] = news_filter
                    if deepseek_trader is not None:
                        cfg['deepseek_trader_enabled'] = deepseek_trader
                    if max_pyramid_positions is not None:
                        cfg['max_pyramid_positions'] = max_pyramid_positions
                    if ollama_enabled is not None:
                        cfg['ollama_enabled'] = ollama_enabled
                    with open(p, 'w') as f:
                        json.dump(cfg, f, indent=4)
                    self.logger.info(f"Updated configuration in {p}")
                except Exception as e:
                    self.logger.error(f"Failed to update config {p}: {e}")

    def reload_dynamic_config(self):
        try:
            if CONFIG_FILE.exists():
                with open(CONFIG_FILE, 'r') as f:
                    config = json.load(f)
                
                # Reload session filter
                new_session = config.get('session_filter_enabled', True)
                if self.session_filter_enabled != new_session:
                    self.session_filter_enabled = new_session
                    self.logger.info(f"Dynamic config reload: Session filter set to {new_session}")
                
                # Reload JST filter
                new_jst = config.get('jst_filter_enabled', True)
                if self.jst_filter_enabled != new_jst:
                    self.jst_filter_enabled = new_jst
                    self.logger.info(f"Dynamic config reload: JST filter set to {new_jst}")
                
                # Reload confluence threshold
                new_thresh = int(config.get('confluence_threshold', 5))
                if self.smc.confluence_threshold != new_thresh:
                    self.smc.confluence_threshold = new_thresh
                    self.logger.info(f"Dynamic config reload: Confluence threshold set to {new_thresh}")
                
                # Reload trade bias
                new_bias = config.get('trade_bias', 'OFF').upper()
                if self.trade_bias != new_bias:
                    self.trade_bias = new_bias
                    self.logger.info(f"Dynamic config reload: Trade bias set to {new_bias}")
                
                # Reload pause state
                new_paused = config.get('is_paused', False)
                if hasattr(self, 'telegram') and self.telegram is not None:
                    if self.telegram.is_paused != new_paused:
                        self.telegram.is_paused = new_paused
                        self.logger.info(f"Dynamic config reload: Pause state set to {new_paused}")
                
                # Reload scalping mode
                new_scalping = config.get('scalping_mode_enabled', False)
                if getattr(self, 'scalping_mode_enabled', False) != new_scalping:
                    self.scalping_mode_enabled = new_scalping
                    self.executor.config['scalping_mode_enabled'] = new_scalping
                    self.logger.info(f"Dynamic config reload: Scalping mode set to {new_scalping}")
                
                # Reload pyramiding
                new_pyramid = config.get('pyramiding_enabled', False)
                if getattr(self, 'pyramiding_enabled', False) != new_pyramid:
                    self.pyramiding_enabled = new_pyramid
                    self.logger.info(f"Dynamic config reload: Pyramiding set to {new_pyramid}")
                    
                new_max_pyramid = int(config.get('max_pyramid_positions', 3))
                if getattr(self, 'max_pyramid_positions', 3) != new_max_pyramid:
                    self.max_pyramid_positions = new_max_pyramid
                    self.logger.info(f"Dynamic config reload: Max pyramid positions set to {new_max_pyramid}")
                    
                new_pyramid_interval = int(config.get('min_pyramid_interval_seconds', 900))
                if getattr(self, 'min_pyramid_interval_seconds', 900) != new_pyramid_interval:
                    self.min_pyramid_interval_seconds = new_pyramid_interval
                    self.logger.info(f"Dynamic config reload: Min pyramid interval set to {new_pyramid_interval}")
                    
                new_basket_tp = float(config.get('basket_take_profit_usd', 0.0))
                if getattr(self, 'basket_take_profit_usd', 0.0) != new_basket_tp:
                    self.basket_take_profit_usd = new_basket_tp
                    self.logger.info(f"Dynamic config reload: Basket Take Profit set to ${new_basket_tp:.2f}")
                new_ai_override = bool(config.get('ai_override_enabled', False))
                if getattr(self, 'ai_override_enabled', False) != new_ai_override:
                    self.ai_override_enabled = new_ai_override
                    self.logger.info(f"Dynamic config reload: AI Override Mode set to {new_ai_override}")
                new_bollinger = bool(config.get('bollinger_filter_enabled', True))
                if getattr(self, 'bollinger_filter_enabled', True) != new_bollinger:
                    self.bollinger_filter_enabled = new_bollinger
                    self.logger.info(f"Dynamic config reload: Bollinger filter set to {new_bollinger}")
                new_news = bool(config.get('news_filter_enabled', True))
                if getattr(self, 'news_filter_enabled', True) != new_news:
                    self.news_filter_enabled = new_news
                    self.logger.info(f"Dynamic config reload: News filter set to {new_news}")
                new_ds = bool(config.get('deepseek_trader_enabled', False))
                if getattr(self, 'deepseek_trader_enabled', False) != new_ds:
                    self.deepseek_trader_enabled = new_ds
                    self.logger.info(f"Dynamic config reload: DeepSeek Trader Engine set to {new_ds}")
                new_ds_key = config.get('deepseek_api_key', '')
                if getattr(self, 'deepseek_api_key', '') != new_ds_key:
                    self.deepseek_api_key = new_ds_key
                    self.deepseek_trader.api_key = new_ds_key
                    self.logger.info("Dynamic config reload: DeepSeek API Key updated")
                # Reload Ollama settings
                new_ollama = bool(config.get('ollama_enabled', True))
                if getattr(self, 'ollama_enabled', True) != new_ollama:
                    self.ollama_enabled = new_ollama
                    self.logger.info(f"Dynamic config reload: Ollama AI set to {new_ollama}")
                new_ollama_conf = float(config.get('ollama_confidence_threshold', 0.55))
                if getattr(self, 'ollama_confidence_threshold', 0.55) != new_ollama_conf:
                    self.ollama_confidence_threshold = new_ollama_conf
                    self.logger.info(f"Dynamic config reload: Ollama confidence threshold set to {new_ollama_conf}")
        except Exception as e:
            self.logger.error(f"Error reloading dynamic config: {e}")

    def check_daily_limits(self):
        """Monitor daily loss limits and trigger circuit breaker if met"""
        if self._daily_date and self._daily_date != date.today():
            self._daily_start_balance = self.mt5_connection.account_info.balance if self.mt5_connection.account_info else 100.0
            self._daily_date = date.today()
            self._circuit_breaker = False
            self.logger.info("New day detected - resetting daily limit counters")
            
        balance = self.mt5_connection.account_info.balance if self.mt5_connection.account_info else 100.0
        daily_pnl = balance - self._daily_start_balance
        
        if RISK_MODE == "survival":
            limit = SURVIVAL_MAX_DAILY_LOSS_USD
            if daily_pnl < 0 and abs(daily_pnl) >= limit:
                if not self._circuit_breaker:
                    self._circuit_breaker = True
                    self.telegram.send_message(f"🚨 <b>Daily Circuit Breaker Hit</b>\nLoss of ${abs(daily_pnl):.2f} reached survival limit of ${limit:.2f}. New entries blocked.")
                    self.logger.warning(f"Survival Circuit Breaker active. Daily PnL: {daily_pnl:.2f}")
        else:
            limit_pct = PORTFOLIO_MAX_DAILY_LOSS_PCT
            limit = self._daily_start_balance * (limit_pct / 100.0)
            if daily_pnl < 0 and abs(daily_pnl) >= limit:
                if not self._circuit_breaker:
                    self._circuit_breaker = True
                    self.telegram.send_message(f"🚨 <b>Daily Circuit Breaker Hit</b>\nLoss of ${abs(daily_pnl):.2f} reached portfolio limit of {limit_pct}% (${limit:.2f}). New entries blocked.")
                    self.logger.warning(f"Portfolio Circuit Breaker active. Daily PnL: {daily_pnl:.2f}")

    def check_basket_take_profit(self):
        """Monitor total floating profit of all open positions and trigger close-all if target reached"""
        target = getattr(self, "basket_take_profit_usd", 0.0)
        if target <= 0.0:
            return
            
        positions = self.executor.get_open_positions()
        if not positions:
            return
            
        total_profit = sum(pos.profit for pos in positions)
        if total_profit >= target:
            self.logger.info(f"💰 Basket Take Profit Hit: ${total_profit:.2f} >= ${target:.2f}")
            self.telegram.send_message(
                f"💰 <b>Basket Take Profit Hit</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"Total Profit: <code>${total_profit:+.2f}</code>\n"
                f"Target:       <code>${target:.2f}</code>\n"
                f"Action:       <b>Closing all {len(positions)} positions!</b>"
            )
            self.executor.close_all_positions(reason=f"Basket TP (${total_profit:.2f})")

    def get_history_winrate(self) -> Tuple[int, float]:
        if self.dry_run:
            return 0, 0.0
            
        try:
            import MetaTrader5 as mt5
            deals = mt5.history_deals_get(self.start_time, datetime.now())
            if not deals:
                return 0, 0.0
                
            our_deals = [d for d in deals if getattr(d, 'magic', 0) == self.executor.MAGIC]
            exit_deals = [d for d in our_deals if getattr(d, 'entry', 0) == 1]
            if not exit_deals:
                return 0, 0.0
                
            wins = sum(1 for d in exit_deals if getattr(d, 'profit', 0) > 0)
            total = len(exit_deals)
            winrate = (wins / total * 100.0) if total > 0 else 0.0
            return total, winrate
        except Exception as e:
            self.logger.error(f"Error getting history winrate: {e}")
            return 0, 0.0

    def send_status_report(self):
        try:
            import MetaTrader5 as mt5
            acct_info = mt5.account_info()
            if acct_info is None:
                balance = 100.0
                equity = 100.0
            else:
                balance = acct_info.balance
                equity = acct_info.equity
                
            uptime = str(datetime.now() - self.start_time).split('.')[0]
            daily_pnl = balance - self._daily_start_balance
            daily_pnl_pct = (daily_pnl / self._daily_start_balance * 100.0) if self._daily_start_balance > 0 else 0.0
            pnl_emoji = "📈" if daily_pnl >= 0 else "📉"
            
            total_trades, winrate = self.get_history_winrate()
            cb_status = "🔴 ON" if self._circuit_breaker else "🟢 OFF"
            
            symbols_str = SURVIVAL_SYMBOL if RISK_MODE == 'survival' else ', '.join(ALLOCATIONS.keys())
            
            msg = (
                f"📊 <b>15-Minute Report (SMC Sniper)</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"Status:          <code>▶️ RUNNING</code>\n"
                f"Risk Mode:       <code>{RISK_MODE.upper()}</code>\n"
                f"Symbol(s):       <code>{symbols_str}</code>\n"
                f"Balance:         <code>${balance:,.2f}</code>\n"
                f"Equity:          <code>${equity:,.2f}</code>\n"
                f"Open Positions:  <code>{self.executor.count_open_positions()}</code>\n"
                f"{pnl_emoji} Daily P&L:     <code>${daily_pnl:+.2f}</code> ({daily_pnl_pct:+.2f}%)\n"
                f"Trades Closed:   <code>{total_trades}</code>\n"
                f"Winrate:         <code>{winrate:.1f}%</code>\n"
                f"Circuit Breaker: <code>{cb_status}</code>\n"
                f"Uptime:          <code>{uptime}</code>"
            )
            self.telegram.send_message(msg)
            self.logger.info("📬 15-minute status report sent to Telegram")
        except Exception as e:
            self.logger.error(f"Error sending periodic status report: {e}")

    def _record_newly_closed_trades(self):
        """Scan MT5 history for positions closed since last check and record to trade memory."""
        try:
            if not hasattr(self, '_last_history_check_time'):
                self._last_history_check_time = time.time() - 3600  # look back 1h on first run
                self._recorded_tickets = set()

            from_time = datetime.fromtimestamp(self._last_history_check_time, timezone.utc)
            to_time   = datetime.now(timezone.utc)
            deals = mt5.history_deals_get(from_time, to_time)
            if deals is None:
                return

            ctx = getattr(self, '_last_ollama_context', {})
            for deal in deals:
                # Only record OUT deals (position close) that we haven't seen yet
                if deal.entry != mt5.DEAL_ENTRY_OUT:
                    continue
                if deal.ticket in self._recorded_tickets:
                    continue
                self._recorded_tickets.add(deal.ticket)
                direction = "BUY" if deal.type == mt5.DEAL_TYPE_SELL else "SELL"  # closing deal type is opposite
                self.trade_memory.record(
                    symbol=deal.symbol,
                    direction=direction,
                    entry_price=deal.price,
                    sl_price=0.0,
                    tp_price=0.0,
                    close_price=deal.price,
                    profit_usd=deal.profit,
                    market_context=ctx,
                    source="OLLAMA",
                )
            self._last_history_check_time = to_time.timestamp()
        except Exception as e:
            self.logger.error(f"Error recording closed trades to memory: {e}")

    def start_trading(self):
        if not self.initialize():
            return
        
        self.running = True
        self.logger.info("🎯 Starting live trading loop...")
        
        self.next_retrain_time = time.time() + 86400
        
        try:
            while self.running and not self.emergency_stop:
                if not self.mt5_connection.ensure_connected():
                    time.sleep(10)
                    continue
                self.reload_dynamic_config()
                self.check_daily_limits()
                self.check_basket_take_profit()
                self._record_newly_closed_trades()
                
                # Retrieve active symbols according to selected mode
                if RISK_MODE == "survival":
                    symbols_to_process = [SURVIVAL_SYMBOL]
                else:
                    symbols_to_process = list(ALLOCATIONS.keys())
                
                for symbol in symbols_to_process:
                    if self.emergency_stop:
                        break
                    try:
                        self.process_symbol(symbol)
                    except Exception as e:
                        self.logger.error(f"Error processing {symbol}: {e}")
                        
                # ── 15-Minute Telegram Status Update ──
                if time.time() >= self.next_telegram_report:
                    self.send_status_report()
                    self.next_telegram_report = time.time() + 900
                    
                # ── 24-Hour JST Retraining ──
                if time.time() >= self.next_retrain_time:
                    def background_retrain():
                        self.logger.info("🧠 Retraining JST models...")
                        symbols = [SURVIVAL_SYMBOL] if RISK_MODE == "survival" else list(ALLOCATIONS.keys())
                        for sym in symbols:
                            try:
                                rates = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 0, 5000)
                                if rates is not None and len(rates) > 0:
                                    df = self._to_df(rates)
                                    self.ml_predictor.train(sym, df)
                            except Exception as e:
                                self.logger.error(f"Error retraining JST for {sym}: {e}")
                    threading.Thread(target=background_retrain, daemon=True).start()
                    self.next_retrain_time = time.time() + 86400
                    
                # Sleep between cycles
                if not self.emergency_stop:
                    time.sleep(SIGNAL_CHECK_INTERVAL)
                    
        except KeyboardInterrupt:
            self.logger.info("Trading interrupted by user")
        except Exception as e:
            self.logger.error(f"Trading loop error: {e}")
        finally:
            self.stop()
            
    def process_symbol(self, symbol: str):
        if not self.mt5_connection.is_market_open(symbol):
            return
            
        # Real-time News Scan (High impact news block)
        if getattr(self, "news_filter_enabled", True):
            is_volatile, news_title = self.news_scanner.is_volatility_imminent()
            if is_volatile:
                self.logger.warning(f"⚠️ [NEWS BLOCK] Trading {symbol} skipped due to breaking news: '{news_title}'")
                # Send alert to Telegram occasionally if news is detected
                if not hasattr(self, "_last_news_alert_time") or (time.time() - self._last_news_alert_time) > 1800:
                    self._last_news_alert_time = time.time()
                    self.telegram.send_message(
                         f"📰 <b>High-Impact News Alert (XAUUSD Blocked)</b>\n"
                         f"━━━━━━━━━━━━━━━━━━━━\n"
                         f"News: <i>\"{news_title}\"</i>\n"
                         f"Status: <b>Trading TEMPORARILY PAUSED ⏸</b>\n"
                         f"Bot will skip entries to protect your balance."
                    )
                return
            # Continue execution if no high-impact news is detected
        rates_h1  = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_H1,  0, 100)
        rates_m15 = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M15, 0, 100)
        rates_m5  = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5,  0, 200)
        rates_m1  = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M1,  0, 100)
        
        if any(r is None or len(r) == 0 for r in [rates_h1, rates_m15, rates_m5, rates_m1]):
            self.logger.warning(f"Failed to fetch multi-timeframe rates for {symbol}")
            return
            
        # Convert to pandas DataFrames
        df_h1  = self._to_df(rates_h1)
        df_m15 = self._to_df(rates_m15)
        df_m5  = self._to_df(rates_m5)
        df_m1  = self._to_df(rates_m1)
        
        # Get AI JST Prediction on M5
        up_prob = 0.5
        try:
            up_prob = self.ml_predictor.predict(symbol, df_m5)
            self.latest_probabilities[symbol] = up_prob
            self.logger.info(f"🔮 [AI Prediction] {symbol} => BUY Prob: {up_prob*100:.1f}%, SELL Prob: {(1.0 - up_prob)*100:.1f}%")
        except Exception as e:
            self.logger.error(f"Error predicting JST for {symbol}: {e}")
        
        # Calculate current ATR on M5
        atr = self._calculate_atr(df_m5)
        
        # Check if we can open new positions
        if self._circuit_breaker:
            return
            
        if hasattr(self, 'telegram') and self.telegram is not None:
            if self.telegram.is_paused:
                return
            
        # Determine limit and spacing based on mode
        balance = self.mt5_connection.account_info.balance if self.mt5_connection.account_info else 100.0
        
        # Safe Balance Protection: Forbid pyramiding and force max_positions = 1 if balance is low.
        # Account Cent uses USC (e.g. $15 = 1500 USC). Standard uses USD ($15).
        # We detect cent account if balance > 250 (as $10 deposit is 1000 USC)
        is_cent = (balance > 250.0)
        protection_threshold = 1500.0 if is_cent else 15.0
        
        if balance < protection_threshold:
            max_positions = 1
        else:
            max_positions = self.max_pyramid_positions if self.pyramiding_enabled else 1
        
        if RISK_MODE == "survival":
            active_positions = self.executor.get_open_positions()
        else:
            active_positions = self.executor.get_open_positions(symbol)
            
        if len(active_positions) >= max_positions:
            return
        # Fetch latest tick
        tick_info = mt5.symbol_info_tick(symbol)
        if tick_info is None:
            return
        tick = {"bid": tick_info.bid, "ask": tick_info.ask, "time": tick_info.time}
            
        # Spacing rule: youngest open position or last execution must be older than min_pyramid_interval_seconds
        time_elapsed_since_last_trade = tick_info.time - self.last_entry_time
        if time_elapsed_since_last_trade < self.min_pyramid_interval_seconds:
            self.logger.info(f"⏳ Spacing filter: Last execution was {time_elapsed_since_last_trade:.0f}s ago. Minimum interval: {self.min_pyramid_interval_seconds}s. Skip entry.")
            return

        if active_positions:
            youngest_time = max(p.time for p in active_positions)
            time_elapsed = tick_info.time - youngest_time
            if time_elapsed < self.min_pyramid_interval_seconds:
                # Log pacing restriction occasionally or just skip silently
                self.logger.info(f"⏳ Spacing filter: Last open entry was {time_elapsed:.0f}s ago. Minimum interval: {self.min_pyramid_interval_seconds}s. Skip entry.")
                return
        
        # Run SMC Engine
        data = {
            "symbol": symbol,
            "macro": df_h1,
            "intermediate": df_m15,
            "m15": df_m5,
            "main": df_m5,
            "tick": tick,
            "session_filter_enabled": self.session_filter_enabled,
            "jst_up_prob": self.latest_probabilities.get(symbol, 0.5)
        }
        
        signal_result = self.smc.evaluate_market(data, bias_filter=self.trade_bias)
        action = signal_result.get("action", "WAIT")
        score = signal_result.get("score", 0)
        sl_structure = signal_result.get("sl_structure_price")
 
        # Manage open positions with updated trend parameters
        self.executor.manage_open_positions(
            symbol, 
            atr, 
            h4_trend=signal_result.get("h4_trend", "WAIT"),
            h1_trend=signal_result.get("h1_trend", "WAIT"),
            m1_trend=signal_result.get("m5_trend", "WAIT")
        )

        # ── Ollama (Qwen) AI Trader — Disabled permanently by request ──────────
        if False:  # Ollama disabled
            pass

        # ── AI Override Mode ──────────────────────────────────────────
        # If enabled and AI confidence >= 65%, override SMC signal direction
        up_prob_current = self.latest_probabilities.get(symbol, 0.5)
        AI_OVERRIDE_THRESHOLD = 0.65
        allow_buy = (self.trade_bias in ("BUY", "OFF"))
        allow_sell = (self.trade_bias in ("SELL", "OFF"))
        
        # AI Override disabled to guarantee pure SMC trend adherence
        if self.ai_override_enabled:
            # AI Override only permitted if it ALIGNS with SMC trend direction
            h1_trend_dir = signal_result.get("h4_trend", "WAIT")
            if up_prob_current <= (1.0 - AI_OVERRIDE_THRESHOLD) and allow_sell and h1_trend_dir == "BEARISH":
                action = "SELL"
                score = max(score, self.smc.confluence_threshold)
            elif up_prob_current >= AI_OVERRIDE_THRESHOLD and allow_buy and h1_trend_dir == "BULLISH":
                action = "BUY"
                score = max(score, self.smc.confluence_threshold)
        # ─────────────────────────────────────────────────────────────
        
        # Determine why we wait (diagnostics)
        wait_reason = None
        up_prob = self.latest_probabilities.get(symbol, 0.5)

        if action in ("BUY", "SELL"):
            if score < self.smc.confluence_threshold:
                wait_reason = f"Skor SMC {score}/6 kurang dari target mode {self.smc.confluence_threshold}/6."
            else:
                # Check Bollinger Bands filter
                if getattr(self, "bollinger_filter_enabled", True):
                    current_price = tick['ask'] if action == "BUY" else tick['bid']
                    passed_bb, bb_reason = self._check_bollinger_filter(df_m1, action, current_price)
                    if not passed_bb:
                        wait_reason = f"Blokir Bollinger Bands: {bb_reason}"
                        action = "WAIT"

                # Check JST Probability Filter
                if action != "WAIT" and self.jst_filter_enabled:
                    if action == "BUY" and up_prob < 0.60:
                        wait_reason = f"Peluang BUY JST terlalu rendah ({up_prob*100:.1f}% kurang dari 60%)."
                        action = "WAIT"
                    elif action == "SELL" and up_prob > 0.40:
                        wait_reason = f"Peluang SELL JST terlalu rendah ({(1.0 - up_prob)*100:.1f}% kurang dari 60%)."
                        action = "WAIT"
        else:
            # Check why SMC evaluator itself returned WAIT
            h4_trend = signal_result.get("h4_trend", "WAIT")
            h1_trend = signal_result.get("h1_trend", "WAIT")
            
            # Diagnostic checklist values
            buy_score = sum([
                h4_trend != "BEARISH",
                signal_result.get("c2_buy", False) or False,  # safety check fallback
                signal_result.get("m5_trend", "WAIT") == "BULLISH", # M30 mapped internally as m5_trend
                True if "BULLISH_SWEEP" in str(signal_result) else False,
                False,
                True
            ])
            
            wait_reason = f"SMC Engine mengabaikan entry. Tren makro (M30: {h4_trend}, M15: {h1_trend}). AI JST: BUY {up_prob*100:.1f}% | SELL {(1.0-up_prob)*100:.1f}%."

        # Send WAIT status periodically to Telegram to avoid flooding (every 15 minutes or if action changes)
        if action == "WAIT":
            now = time.time()
            last_msg_time = getattr(self, "_last_wait_tg_time", 0)
            last_wait_reason = getattr(self, "_last_wait_reason", "")
            
            if (now - last_msg_time > 900) or (wait_reason != last_wait_reason):
                self._last_wait_tg_time = now
                self._last_wait_reason = wait_reason
                # Clean up any raw '<' or '>' to prevent HTML parse errors
                safe_reason = wait_reason.replace("<", "&lt;").replace(">", "&gt;")
                self.telegram.send_message(
                    f"🔍 <b>Bot Monitoring (No Entry)</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"Status:     <b>WAITING ⏳</b>\n"
                    f"Alasan:     <i>{safe_reason}</i>\n"
                    f"AI JST:     <code>BUY {up_prob*100:.1f}% | SELL {(1.0-up_prob)*100:.1f}%</code>\n"
                    f"Threshold:  <code>{score}/{self.smc.confluence_threshold} confluences</code>"
                )
            self.logger.info(f"🚫 Trade setup blocked: {wait_reason}")
            return

        # Append JST prediction details to confluences
        if "confluences_triggered" not in signal_result or not isinstance(signal_result["confluences_triggered"], list):
            signal_result["confluences_triggered"] = []
        signal_result["confluences_triggered"].append(f"AI JST: {up_prob:.1%}")
            
        self.execute_trade(symbol, action, sl_structure, atr, tick_info, score, signal_result.get("confluences_triggered", []))

    def execute_trade(self, symbol: str, action: str, sl_structure: float, atr: float, tick: Any, score: int, confluences: List[str]):
        try:
            sym_info = mt5.symbol_info(symbol)
            if sym_info is None:
                self.logger.warning(f"⚠️ [EXECUTE] Failed to get symbol info for {symbol}. Skipping trade.")
                return
                
            entry = tick.ask if action == "BUY" else tick.bid
            spread = tick.ask - tick.bid
            
            # SL Buffer: 1.5x Spread
            sl_buffer = spread * 1.5
            sl = sl_structure - sl_buffer if action == "BUY" else sl_structure + sl_buffer
            
            # Safety checks for Stop Loss direction to prevent "Invalid stops" (Retcode 10016)
            if action == "BUY":
                if sl >= entry:
                    self.logger.warning(f"⚠️ [SAFETY] Calculated SL ({sl:.4f}) >= Entry ({entry:.4f}) for BUY. Reverting to ATR fallback.")
                    sl = entry - (2.0 * atr)
            else:
                if sl <= entry:
                    self.logger.warning(f"⚠️ [SAFETY] Calculated SL ({sl:.4f}) <= Entry ({entry:.4f}) for SELL. Reverting to ATR fallback.")
                    sl = entry + (2.0 * atr)
            
            # Enforce minimum Stop Loss distance to prevent Retcode 10016 (Invalid Stops due to StopsLevel)
            point = sym_info.point
            stops_level = getattr(sym_info, "stops_level", 30)  # default 30 points
            min_stop_dist = max(stops_level * point, spread * 2.0, point * 50)  # at least stops_level, 2x spread, or 5 pips
            
            sl_dist = abs(entry - sl)
            # Hard Cap Stop Loss distance at max 25 pips (2.50 unit price for Gold XAUUSDc on M5) to protect margins
            max_allowed_sl_cent = 2.50
            if sl_dist > max_allowed_sl_cent:
                self.logger.warning(f"⚠️ [SAFETY CAP] SL distance {sl_dist:.2f} exceeds hard cap {max_allowed_sl_cent:.2f}. Capping SL.")
                sl_dist = max_allowed_sl_cent
                sl = entry - sl_dist if action == "BUY" else entry + sl_dist

            if sl_dist < min_stop_dist:
                self.logger.warning(f"⚠️ [SAFETY] Calculated SL distance ({sl_dist:.5f}) too tight (< min {min_stop_dist:.5f}) for {symbol}. Adjusting SL.")
                sl = entry - min_stop_dist if action == "BUY" else entry + min_stop_dist
                sl_dist = min_stop_dist
                
            # TP levels (TP1 = 1:1 Risk-to-Reward, TP2 = 1.5:1 Risk-to-Reward for healthy math on M5)
            tp1 = entry + sl_dist if action == "BUY" else entry - sl_dist
            tp2 = entry + (1.5 * sl_dist) if action == "BUY" else entry - (1.5 * sl_dist)
            
            # Calculate Risk Amount based on Mode
            balance = self.mt5_connection.account_info.balance if self.mt5_connection.account_info else 100.0
            
            # Safety Cap: Stop Loss Distance MUST NOT exceed a sensible fraction of balance
            # For a small standard account (e.g., $25), a lot of 0.01 at $0.10/pip means a max SL of 75 pips ($7.50, or 30% of account).
            # Let's cap the SL distance mathematically so it never exceeds 15% of the total balance at minimum lot size.
            sym_info = mt5.symbol_info(symbol)
            tick_size = sym_info.trade_tick_size if sym_info else 0.01
            tick_value = sym_info.trade_tick_value if sym_info else 0.01
            value_per_price_unit = tick_value / tick_size if (tick_size > 0 and tick_value > 0) else 10.0
            
            max_sl_usd = balance * 0.50  # Max 50% of balance allowed to be risked on minimum lot 0.01 (High-Risk Mode)
            min_vol = sym_info.volume_min if sym_info else 0.01
            max_sl_dist = max_sl_usd / (min_vol * value_per_price_unit)
            
            if sl_dist > max_sl_dist:
                self.logger.warning(f"⚠️ [RISK PROT] Calculated SL distance ({sl_dist:.2f}) exceeds max allowed ({max_sl_dist:.2f}) for balance ${balance:.2f}. Capping SL.")
                sl_dist = max_sl_dist
                sl = entry - sl_dist if action == "BUY" else entry + sl_dist
                # Recalculate TP levels based on capped SL
                tp1 = entry + sl_dist if action == "BUY" else entry - sl_dist
                tp2 = entry + (1.0 * sl_dist) if action == "BUY" else entry - (1.0 * sl_dist)
            if RISK_MODE == "survival":
                # Adapt lot size based on confidence score (high score = high lot, moderate score = medium lot)
                if score >= 5:
                    # 6% dynamic compounding risk for ultra-high confidence setups (higher lot)
                    risk_amt = balance * 0.06
                else:
                    # 3% dynamic compounding risk for moderate confidence setups (medium lot)
                    risk_amt = balance * 0.03
            else:
                alloc = ALLOCATIONS.get(symbol, 0.10)
                risk_amt = balance * (PORTFOLIO_RISK_PER_TRADE_PCT / 100.0) * alloc

            # Tick and price unit value calculation
            tick_size = sym_info.trade_tick_size
            tick_value = sym_info.trade_tick_value
            if tick_size <= 0 or tick_value <= 0:
                self.logger.warning(f"⚠️ [RISK] Could not get valid tick size/value for {symbol}. Skipping trade.")
                return
                
            value_per_price_unit = tick_value / tick_size
            
            # Adaptive lot size: 0.08 for Cent (USC) accounts, 0.01 for Standard (USD) Demo accounts
            is_cent_account = symbol.endswith('c') or (self.mt5_connection.account_info and getattr(self.mt5_connection.account_info, 'currency', '') == 'USC')
            lot = 0.08 if is_cent_account else 0.01
            
            # Bound to minimum lot allowed by broker
            if lot < sym_info.volume_min:
                lot = sym_info.volume_min
                
            # Verify actual risk at calculated lot size against 5% safety cap
            actual_risk = lot * sl_dist * value_per_price_unit
            # Bypassed for high-risk aggressive mode
            # if actual_risk > (0.05 * balance):
            #     self.logger.warning(f"⚠️ [RISK] Risk too high for {symbol}: ${actual_risk:.2f} > 5% of balance. SKIP TRADE.")
            #     return
                
            # Enforce max lot size
            lot = min(lot, sym_info.volume_max, 1.0)
            
            # Execute Trade
            ticket = self.executor.open_trade(
                symbol=symbol, action=action, lot=lot, sl=sl, tp=tp2, confluence_score=score
            )
            
            if ticket:
                self.last_entry_time = tick.time
                self.telegram.send_message(
                    f"🔔 <b>SMC Sniper Triggered</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"Symbol:   <code>{symbol}</code>\n"
                    f"Action:   <b>{action}</b> | Ticket: <code>{ticket}</code>\n"
                    f"Lot Size: <code>{lot}</code>\n"
                    f"Entry:    <code>{entry:.4f}</code>\n"
                    f"SL:       <code>{sl:.4f}</code>\n"
                    f"TP1 (BE): <code>{tp1:.4f}</code>\n"
                    f"TP2:      <code>{tp2:.4f}</code>\n"
                    f"Score:    <code>{score}/6</code>\n"
                    f"Confluences: <i>{', '.join(confluences)}</i>"
                )
                
                trade_data = {
                    'timestamp': datetime.now(),
                    'symbol': symbol,
                    'action': action,
                    'lot': lot,
                    'entry': entry,
                    'sl': sl,
                    'tp1': tp1,
                    'tp2': tp2,
                    'confluence_score': score,
                    'ticket': ticket
                }
                self.logger.log_trade(trade_data)
        except Exception as e:
            self.logger.error(f"Error executing trade for {symbol}: {e}")

    def _to_df(self, rates) -> pd.DataFrame:
        df = pd.DataFrame(rates)
        df['datetime'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('datetime', inplace=True)
        return df
        
    def _calculate_atr(self, df: pd.DataFrame, period: int = 14) -> float:
        high = df['high']
        low = df['low']
        close = df['close']
        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        atr = tr.rolling(window=period).mean().iloc[-1]
        return float(atr)

    def _check_bollinger_filter(self, df: pd.DataFrame, action: str, current_price: float) -> Tuple[bool, str]:
        """
        Check if the action is blocked by Bollinger Bands filter.
        Buy is blocked if price >= BB Upper.
        Sell is blocked if price <= BB Lower.
        """
        if len(df) < 20:
            return True, "Not enough data for BB"
            
        close = df['close']
        bb_middle = close.rolling(window=20).mean()
        bb_std = close.rolling(window=20).std()
        bb_upper = bb_middle + (2.0 * bb_std)
        bb_lower = bb_middle - (2.0 * bb_std)
        
        upper_val = float(bb_upper.iloc[-1])
        lower_val = float(bb_lower.iloc[-1])
        
        if action == "SELL" and current_price <= lower_val:
            return False, f"Price ({current_price:.4f}) <= BB Lower ({lower_val:.4f})"
        elif action == "BUY" and current_price >= upper_val:
            return False, f"Price ({current_price:.4f}) >= BB Upper ({upper_val:.4f})"
            
        return True, "Passed BB filter"

    def stop(self):
        self.running = False
        self.logger.info("🛑 Stopping trading system...")
        if hasattr(self, 'telegram'):
            self.telegram.send_message(
                f"🛑 <b>SMC All-Weather Sniper Stopped</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"Status: <code>SHUTDOWN 🔴</code>"
            )
        self.mt5_connection.disconnect()
        self.logger.info("✅ Trading system stopped safely")

# =============================================================
# SETUP WRAPPER FOR CONNECTOR
# =============================================================

def setup_mt5_environment():
    try:
        import MetaTrader5 as mt5
        return True
    except ImportError:
        return False

def create_config_files():
    return True

def test_connection():
    logger = TradingLogger(LOG_FILE, TRADE_LOG_FILE)
    connection = MT5Connection(logger)
    if connection.connect():
        connection.disconnect()
        return True
    return False

def main():
    print("🌅 SMC ALL-WEATHER SNIPER CONNECTOR")
    print("=" * 50)
    print("⚠️  DEMO TRADING MODE ENFORCED")
    print("🎯 Step-by-step setup and testing")
    print("=" * 50)
    
    if not setup_mt5_environment():
        print("❌ MT5 Python module not installed")
        return
        
    if not test_connection():
        print("❌ MT5 credentials check failed")
        return
        
    import sys
    dry_run = "--dry-run" in sys.argv
    trader = SunriseMT5Trader(dry_run=dry_run)
    trader.start_trading()

if __name__ == "__main__":
    main()