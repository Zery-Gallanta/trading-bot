"""
src/bot_orchestrator.py
Master Autonomous Trading Engine.
Coordinates 10,000 candle Multi-Timeframe ML training, live data streaming, strategy evaluation, multi-stage trade execution, and interactive Telegram control.
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import time
import json
import logging
from pathlib import Path
from datetime import datetime, timezone
from market_structure import MarketStructureScanner
from strategy_silver_bullet import SilverBulletStrategy
from risk_manager import RiskManager
from mt5_executor import MT5Executor
from telegram_bot import TelegramBot
from news_engine import NewsEngine
from ml_trend_engine import MultiTimeframeMLEngine

class InstitutionalTradingBot:
    """Master Autonomous Institutional Trading Engine"""

    def __init__(self, config_path: str):
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        self.setup_logging()
        self.executor = MT5Executor(self.config, self.logger)
        self.news_engine = NewsEngine(self.config, self.logger)
        self.risk_manager = RiskManager(self.config, self.logger, news_engine=self.news_engine)
        self.strategy = SilverBulletStrategy(self.config)
        self.telegram = TelegramBot(self.config, self.logger, bot_engine=self)
        self.ml_engine = MultiTimeframeMLEngine(
            model_dir=str(Path(__file__).resolve().parent.parent / "models"),
            logger=self.logger
        )
        self.running = False
        self.is_paused = False
        self.symbol = self.config.get("trading", {}).get("symbol", "XAUUSD")

    def setup_logging(self):
        self.logger = logging.getLogger("InstitutionalBot")
        self.logger.setLevel(logging.INFO)
        if not self.logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
            self.logger.addHandler(handler)

    def train_ml_model_on_startup(self):
        """Fetches 10,000 historic candles across M5, M15, M30, H1 and trains the ML model."""
        self.logger.info("📚 Fetching 10,000 historic candles across M5, M15, M30, H1 for ML training...")
        df_h1 = self.executor.get_rates(self.symbol, "H1", 10000)
        df_m30 = self.executor.get_rates(self.symbol, "M30", 10000)
        df_m15 = self.executor.get_rates(self.symbol, "M15", 10000)
        df_m5 = self.executor.get_rates(self.symbol, "M5", 10000)

        if df_h1 is not None and df_m30 is not None and df_m15 is not None and df_m5 is not None:
            self.ml_engine.train_on_history(df_m5, df_m15, df_m30, df_h1)
        else:
            self.logger.warning("⚠️ Insufficient historical data for full 10k training, using existing weights.")

    def start(self):
        self.logger.info("🚀 Starting Institutional Top-Down Silver Bullet + 10k ML Bot...")
        if not self.executor.connect():
            self.logger.error("❌ Cannot connect to MT5. Halting.")
            return

        # Start interactive Telegram command poller
        self.telegram.start_polling()

        # Train 10,000 candle Multi-Timeframe Model
        self.train_ml_model_on_startup()

        acct = self.executor.get_account_info()
        self.telegram.send_message(
            f"🌅 <b>Institutional Silver Bullet Bot Started</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"Account: <code>{acct.login}</code> ({acct.server})\n"
            f"Balance: <code>${acct.balance:.2f} {acct.currency}</code>\n"
            f"Symbol:  <code>{self.symbol}</code>\n"
            f"AI Model: <b>10,000-Candle MTF Model (Active)</b>\n"
            f"Status:  <code>ACTIVE ▶️</code>\n\n"
            f"💡 Ketik <b>/help</b> di Telegram untuk melihat menu kontrol & cek status!"
        )

        upcoming_news = self.news_engine.get_upcoming_high_impact_events(hours_ahead=24.0)
        if upcoming_news:
            self.telegram.notify_news_schedule(upcoming_news)

        self.running = True
        try:
            while self.running:
                self.cycle()
                time.sleep(10)
        except KeyboardInterrupt:
            self.logger.info("Interrupted by user. Shutting down...")
        finally:
            self.stop()

    def cycle(self):
        try:
            self.executor.ensure_connected()

            # 1. Manage existing open positions (Breakeven, Partial TP, Trailing)
            open_positions = self.executor.get_open_positions(self.symbol)
            tick = self.executor.get_tick(self.symbol)
            if tick is None:
                return

            for pos in open_positions:
                mgmt = self.risk_manager.evaluate_position_management(pos, tick)
                if mgmt["set_breakeven"]:
                    if self.executor.modify_position_sl(pos.ticket, mgmt["new_sl"]):
                        self.telegram.notify_breakeven(pos.ticket, mgmt["new_sl"])

                if mgmt["close_partial"]:
                    if self.executor.close_partial_position(pos.ticket, mgmt["partial_volume"]):
                        self.telegram.notify_partial_tp(pos.ticket, mgmt["partial_volume"], tick["bid"])

            # 2. Check if bot is paused by Telegram command
            if self.is_paused:
                return

            # 3. Check if we can open a new position (Risk & News Freeze checks)
            sym_info = self.executor.get_account_info()
            can_trade, reason = self.risk_manager.can_open_trade(
                self.symbol, tick, open_positions, sym_info
            )
            if not can_trade:
                return

            # 4. Fetch Top-Down Multi-Timeframe Data (H1, M30, M15, M5)
            df_h1 = self.executor.get_rates(self.symbol, "H1", 200)
            df_m30 = self.executor.get_rates(self.symbol, "M30", 200)
            df_m15 = self.executor.get_rates(self.symbol, "M15", 200)
            df_m5 = self.executor.get_rates(self.symbol, "M5", 300)

            if df_h1 is None or df_m30 is None or df_m15 is None or df_m5 is None:
                return

            # 5. Generate 10,000-candle ML Model Prediction
            ml_pred = self.ml_engine.predict(df_m5, df_m15, df_m30, df_h1)

            # 6. Evaluate Top-Down Institutional Strategy with ML Synergy
            signal = self.strategy.evaluate(df_h1, df_m30, df_m15, df_m5, tick, ml_pred=ml_pred)
            action = signal["action"]

            if action in ("BUY", "SELL"):
                # Double-check stacking constraints with candidate direction
                can_stack, stack_reason = self.risk_manager.can_open_trade(
                    self.symbol, tick, open_positions, sym_info, candidate_action=action
                )
                if not can_stack:
                    self.logger.info(f"⏸️ [STACK FILTER] {stack_reason}")
                    return

                is_stack = len(open_positions) > 0
                layer_num = len(open_positions) + 1
                comment_tag = f"SB-STACK{layer_num}" if is_stack else f"SB-{signal['kz_name']}"
                display_reason = (f"🔥 [STACK LAYER #{layer_num}] " if is_stack else "") + signal["reason"]

                lot = self.risk_manager.get_lot_size(self.symbol, sym_info)
                ticket = self.executor.open_market_order(
                    symbol=self.symbol,
                    action=action,
                    lot=lot,
                    sl=signal["sl"],
                    tp=signal["tp2"],
                    comment=comment_tag
                )
                if ticket:
                    self.risk_manager.register_trade(
                        ticket=ticket,
                        entry_price=signal["entry"],
                        sl_price=signal["sl"],
                        tp1_price=signal["tp1"],
                        tp2_price=signal["tp2"],
                        action=action
                    )
                    self.telegram.notify_entry(
                        symbol=self.symbol,
                        action=action,
                        lot=lot,
                        entry=signal["entry"],
                        sl=signal["sl"],
                        tp1=signal["tp1"],
                        tp2=signal["tp2"],
                        reason=display_reason,
                        ticket=ticket
                    )
        except Exception as e:
            self.logger.error(f"Error in trading cycle: {e}")

    def stop(self):
        self.running = False
        self.telegram.stop_polling()
        self.executor.disconnect()
        self.logger.info("Bot stopped safely.")
