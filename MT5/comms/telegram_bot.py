"""
comms/telegram_bot.py

Telegram bot integration for the Smart Gambler trading bot.
Handles:
- Outbound notifications: trade open/close, daily summary, alerts
- Inbound commands: /status, /balance, /pause, /resume, /closeall
- Runs asynchronously on a separate thread alongside the main trading loop
"""

import asyncio
import threading
from datetime import datetime
from typing import Optional, Callable, Dict, Any

from utils.logger import logger

try:
    from telegram import Update, Bot
    from telegram.ext import (
        Application,
        CommandHandler,
        ContextTypes,
    )
    from telegram.error import TelegramError
    TELEGRAM_AVAILABLE = True
except ImportError:
    TELEGRAM_AVAILABLE = False
    logger.warning("python-telegram-bot not installed. Telegram features disabled.")


class TelegramNotifier:
    """
    Manages Telegram bot lifecycle and provides a clean API for sending
    notifications and receiving control commands from Telegram.
    """

    def __init__(self, config: Dict[str, Any], dry_run: bool = False):
        """
        Initialize the Telegram notifier.

        Args:
            config: Parsed configuration dictionary.
            dry_run: If True, log messages instead of sending to Telegram.
        """
        self.config = config
        self.dry_run = dry_run

        tg_cfg = config.get('telegram', {})
        self.token   = tg_cfg.get('token', '')
        self.chat_id = int(tg_cfg.get('chat_id', 0))
        self.enabled = bool(tg_cfg.get('enabled', True))

        # Shared state references (set by main.py after initialization)
        self.is_paused: bool = False
        self.get_status_callback: Optional[Callable[[], Dict]] = None
        self.close_all_callback:  Optional[Callable[[], int]]  = None

        self._app: Optional[Any] = None
        self._bot_thread: Optional[threading.Thread] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._ready: bool = False

    def register_callbacks(
        self,
        get_status_fn: Callable[[], Dict],
        close_all_fn:  Callable[[], int],
    ):
        """
        Register application-level callbacks for command handling.

        Args:
            get_status_fn: Function returning a status dict.
            close_all_fn: Function to close all open positions.
        """
        self.get_status_callback = get_status_fn
        self.close_all_callback  = close_all_fn

    # -----------------------------------------------------------------------
    # Bot Lifecycle
    # -----------------------------------------------------------------------

    def start(self):
        """Start the Telegram bot in a background thread."""
        if not self.enabled:
            logger.info("Telegram integration is disabled in config.")
            return

        if not TELEGRAM_AVAILABLE:
            logger.warning("Telegram library not available. Skipping Telegram bot.")
            return

        if self.dry_run:
            logger.info("[DRY-RUN] Telegram bot will only log messages (no real sends).")
            return

        if not self.token or self.chat_id == 0:
            logger.warning("Telegram token or chat_id not configured. Skipping Telegram bot.")
            return

        self._bot_thread = threading.Thread(
            target=self._run_bot_loop,
            name="TelegramBotThread",
            daemon=True
        )
        self._bot_thread.start()
        logger.info("Telegram bot thread started.")

    def stop(self):
        """Signal the bot to stop gracefully."""
        if self._app and self._loop:
            try:
                asyncio.run_coroutine_threadsafe(
                    self._app.stop(),
                    self._loop
                )
            except Exception as e:
                logger.warning(f"Error stopping Telegram app: {e}")

    def _run_bot_loop(self):
        """Thread target: runs the asyncio event loop for the bot."""
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._start_bot())
        except Exception as e:
            logger.exception(f"Telegram bot loop error: {e}")
        finally:
            self._loop.close()

    async def _start_bot(self):
        """Initialize and run the telegram application."""
        self._app = (
            Application.builder()
            .token(self.token)
            .build()
        )

        # Register command handlers
        self._app.add_handler(CommandHandler("status",   self._cmd_status))
        self._app.add_handler(CommandHandler("balance",  self._cmd_balance))
        self._app.add_handler(CommandHandler("pause",    self._cmd_pause))
        self._app.add_handler(CommandHandler("resume",   self._cmd_resume))
        self._app.add_handler(CommandHandler("closeall", self._cmd_closeall))
        self._app.add_handler(CommandHandler("start",    self._cmd_start))

        async with self._app:
            self._ready = True
            await self._app.start()
            logger.info("Telegram bot is polling for commands...")
            await self._app.updater.start_polling(drop_pending_updates=True)
            # Keep running until stopped
            await asyncio.Event().wait()  # Block forever (daemon thread)

    # -----------------------------------------------------------------------
    # Command Handlers
    # -----------------------------------------------------------------------

    async def _cmd_start(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        """Handle /start command."""
        await update.message.reply_text(
            "🤖 *Smart Gambler Bot* is running!\n\n"
            "Available commands:\n"
            "/status - Current bot status\n"
            "/balance - Account balance\n"
            "/pause - Pause trading\n"
            "/resume - Resume trading\n"
            "/closeall - Close all open positions",
            parse_mode="Markdown"
        )

    async def _cmd_status(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        """Handle /status command."""
        if not await self._is_authorized(update):
            return

        if self.get_status_callback:
            try:
                status = self.get_status_callback()
                msg = self._format_status(status)
            except Exception as e:
                msg = f"⚠️ Error getting status: {e}"
        else:
            state = "⏸ PAUSED" if self.is_paused else "▶️ RUNNING"
            msg = f"Bot Status: {state}"

        await update.message.reply_text(msg, parse_mode="Markdown")

    async def _cmd_balance(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        """Handle /balance command."""
        if not await self._is_authorized(update):
            return

        if self.get_status_callback:
            try:
                status = self.get_status_callback()
                acct = status.get('account', {})
                msg = (
                    f"💰 *Account Info*\n"
                    f"Balance:    `${acct.get('balance', 0):.2f}`\n"
                    f"Equity:     `${acct.get('equity', 0):.2f}`\n"
                    f"Free Margin: `${acct.get('free_margin', 0):.2f}`\n"
                    f"P&L Today:  `${status.get('daily_pnl', 0):.2f}` "
                    f"({status.get('daily_pnl_pct', 0):.2f}%)"
                )
            except Exception as e:
                msg = f"⚠️ Error fetching balance: {e}"
        else:
            msg = "⚠️ Balance callback not registered."

        await update.message.reply_text(msg, parse_mode="Markdown")

    async def _cmd_pause(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        """Handle /pause command - halts new trade entries."""
        if not await self._is_authorized(update):
            return
        self.is_paused = True
        await update.message.reply_text(
            "⏸ *Trading PAUSED.* No new positions will be opened.\n"
            "Use /resume to continue.",
            parse_mode="Markdown"
        )
        logger.warning("Trading PAUSED via Telegram command.")

    async def _cmd_resume(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        """Handle /resume command - re-enables trade entries."""
        if not await self._is_authorized(update):
            return
        self.is_paused = False
        await update.message.reply_text(
            "▶️ *Trading RESUMED.* Bot will open positions normally.",
            parse_mode="Markdown"
        )
        logger.info("Trading RESUMED via Telegram command.")

    async def _cmd_closeall(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        """Handle /closeall command - close all open positions immediately."""
        if not await self._is_authorized(update):
            return

        await update.message.reply_text(
            "⚠️ *Closing ALL open positions...* Please wait.",
            parse_mode="Markdown"
        )

        if self.close_all_callback:
            try:
                count = self.close_all_callback()
                await update.message.reply_text(
                    f"✅ Closed *{count}* position(s).",
                    parse_mode="Markdown"
                )
                logger.warning(f"Close-all executed via Telegram. Closed {count} positions.")
            except Exception as e:
                await update.message.reply_text(f"❌ Error during close-all: {e}")
                logger.exception(f"Error in /closeall command: {e}")
        else:
            await update.message.reply_text("⚠️ Close-all callback not registered.")

    # -----------------------------------------------------------------------
    # Authorization
    # -----------------------------------------------------------------------

    async def _is_authorized(self, update: Update) -> bool:
        """Check that the message comes from the configured chat_id."""
        if update.effective_chat.id != self.chat_id:
            logger.warning(
                f"Unauthorized command from chat_id={update.effective_chat.id}. "
                f"Expected: {self.chat_id}"
            )
            await update.message.reply_text("⛔ Unauthorized.")
            return False
        return True

    # -----------------------------------------------------------------------
    # Outbound Notifications
    # -----------------------------------------------------------------------

    def send_message(self, message: str):
        """
        Send a text message to the configured Telegram chat.
        Thread-safe: can be called from the main trading loop.

        Args:
            message: Message text (supports Markdown).
        """
        if not self.enabled:
            return

        if self.dry_run:
            logger.info(f"[DRY-RUN] Telegram message: {message}")
            return

        if not TELEGRAM_AVAILABLE or not self.token or self.chat_id == 0:
            return

        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(
                self._async_send(message),
                self._loop
            )
        else:
            # Fallback: create a temporary event loop
            try:
                asyncio.run(self._async_send(message))
            except Exception as e:
                logger.error(f"Failed to send Telegram message (no loop): {e}")

    async def _async_send(self, message: str):
        """Async helper to send a Telegram message."""
        try:
            bot = Bot(token=self.token)
            await bot.send_message(
                chat_id=self.chat_id,
                text=message,
                parse_mode="Markdown"
            )
        except TelegramError as e:
            logger.error(f"TelegramError sending message: {e}")
        except Exception as e:
            logger.error(f"Unexpected error sending Telegram message: {e}")

    # -----------------------------------------------------------------------
    # Formatted Notification Helpers
    # -----------------------------------------------------------------------

    def notify_trade_opened(self, action: str, ticket: int, lot: float,
                             entry: float, sl: float, tp: float,
                             confidence: int, reason: str):
        """Send trade-opened notification."""
        emoji = "🟢" if action == "BUY" else "🔴"
        msg = (
            f"{emoji} *TRADE OPENED*\n"
            f"Symbol:     `{self.config['trading']['symbol']}`\n"
            f"Action:     `{action}`\n"
            f"Ticket:     `{ticket}`\n"
            f"Lot:        `{lot}`\n"
            f"Entry:      `{entry}`\n"
            f"Stop Loss:  `{sl}`\n"
            f"Take Profit: `{tp}`\n"
            f"Confidence: `{confidence}%`\n"
            f"Reason:     _{reason}_\n"
            f"Time: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`"
        )
        self.send_message(msg)

    def notify_trade_closed(self, ticket: int, profit: float, reason: str = ""):
        """Send trade-closed notification."""
        emoji = "✅" if profit >= 0 else "❌"
        msg = (
            f"{emoji} *TRADE CLOSED*\n"
            f"Ticket: `{ticket}`\n"
            f"P&L:    `${profit:.2f}`\n"
            f"Reason: _{reason}_\n"
            f"Time: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`"
        )
        self.send_message(msg)

    def notify_daily_summary(self, summary: Dict):
        """Send end-of-day or periodic daily summary."""
        pnl_emoji = "📈" if summary.get('daily_pnl', 0) >= 0 else "📉"
        msg = (
            f"{pnl_emoji} *DAILY SUMMARY*\n"
            f"Date:          `{datetime.now().strftime('%Y-%m-%d')}`\n"
            f"Start Balance: `${summary.get('day_start_balance', 0):.2f}`\n"
            f"Current Balance: `${summary.get('current_balance', 0):.2f}`\n"
            f"Daily P&L:    `${summary.get('daily_pnl', 0):.2f}` "
            f"({summary.get('daily_pnl_pct', 0):+.2f}%)\n"
            f"Open Positions: `{summary.get('open_positions', 0)}`"
        )
        self.send_message(msg)

    def notify_circuit_breaker(self, reason: str, loss_pct: float):
        """Send emergency circuit breaker notification."""
        msg = (
            f"⚠️ *CIRCUIT BREAKER TRIGGERED*\n"
            f"Reason: _{reason}_\n"
            f"Loss: `{loss_pct:.2f}%`\n"
            f"Trading has been *PAUSED* for the rest of the day.\n"
            f"Time: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`"
        )
        self.send_message(msg)

    def notify_emergency_stop(self, drawdown_pct: float):
        """Send max drawdown emergency stop notification."""
        msg = (
            f"🚨 *EMERGENCY STOP ACTIVATED*\n"
            f"Max drawdown of `{drawdown_pct:.2f}%` reached!\n"
            f"ALL positions have been CLOSED.\n"
            f"Bot is now HALTED. Restart manually after review.\n"
            f"Time: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`"
        )
        self.send_message(msg)

    def notify_startup(self, balance: float, symbol: str, mode: str):
        """Send bot startup notification."""
        msg = (
            f"🤖 *Smart Gambler Bot Started*\n"
            f"Mode:    `{mode}`\n"
            f"Symbol:  `{symbol}`\n"
            f"Balance: `${balance:.2f}`\n"
            f"Time: `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`"
        )
        self.send_message(msg)

    def notify_error(self, error_msg: str):
        """Send error alert."""
        msg = f"❌ *BOT ERROR*\n```\n{error_msg[:500]}\n```"
        self.send_message(msg)

    # -----------------------------------------------------------------------
    # Status Formatting Helper
    # -----------------------------------------------------------------------

    def _format_status(self, status: Dict) -> str:
        """Format a status dictionary as a Telegram message."""
        state = "⏸ PAUSED" if self.is_paused else "▶️ RUNNING"
        acct = status.get('account', {})
        symbol = status.get('symbol', 'N/A')
        uptime = status.get('uptime', 'N/A')
        
        # P&L Today format
        pnl = status.get('daily_pnl', 0.0)
        pnl_pct = status.get('daily_pnl_pct', 0.0)
        pnl_sign = "+" if pnl_pct >= 0 else ""
        pnl_emoji = "📈" if pnl_pct >= 0 else "📉"
        
        # TradingView Info
        tv_bias = status.get('tv_bias', 'WAIT')
        tv_reason = status.get('tv_reason', 'N/A')
        tv_last_update = status.get('tv_last_update', 'N/A')
        tv_price = status.get('tv_price', 0.0)
        
        tv_emoji = "⚪"
        if tv_bias == "BUY":
            tv_emoji = "🟢"
        elif tv_bias == "SELL":
            tv_emoji = "🔴"
            
        bb = status.get('tv_bb') or {}
        bb_str = "N/A"
        if bb.get('Upper') is not None:
            bb_str = f"U: {bb.get('Upper'):.2f} | B: {bb.get('Basis'):.2f} | L: {bb.get('Lower'):.2f}"
            
        latest_sig = status.get('tv_latest_signal') or {}
        sig_str = "None"
        if latest_sig.get('text'):
            sig_str = f"{latest_sig.get('text')} @ {latest_sig.get('price')} (Bar X: {latest_sig.get('x')})"
            
        # AI Info
        ai_decision = status.get('ai_decision') or {}
        ai_action = ai_decision.get('action', 'WAIT')
        ai_conf = ai_decision.get('confidence', 0)
        ai_reason = ai_decision.get('reason', 'N/A')
        
        ai_emoji = "⚪"
        if ai_action == "BUY":
            ai_emoji = "🟢"
        elif ai_action == "SELL":
            ai_emoji = "🔴"
            
        # Circuit Breaker / Safeguards
        cb = "⚠️ TRIGGERED" if status.get('circuit_breaker') else "✅ OK"
        es = "🚨 ACTIVE" if status.get('emergency_stop') else "✅ OK"
        
        # Build beautiful layout
        msg = (
            f"📊 *SMART GAMBLER STATUS*\n"
            f"────────────────────────\n"
            f"🤖 *Bot State*: `{state}`\n"
            f"⏱ *Uptime*: `{uptime}`\n"
            f"🪙 *Symbol*: `{symbol}`\n"
            f"📅 *Last Update*: `{tv_last_update}`\n\n"
            
            f"💰 *Account Info*\n"
            f"├ Balance: `${acct.get('balance', 0.0):.2f}`\n"
            f"├ Equity: `${acct.get('equity', 0.0):.2f}`\n"
            f"└ P&L Today: {pnl_emoji} `${pnl:.2f}` ({pnl_sign}{pnl_pct:.2f}%)\n\n"
            
            f"📈 *TradingView Analysis*\n"
            f"├ Bias: {tv_emoji} `{tv_bias}`\n"
            f"├ Price: `{tv_price:.2f}`\n"
            f"├ BB Bands: `{bb_str}`\n"
            f"├ Signal: `{sig_str}`\n"
            f"└ Reason: _{tv_reason}_\n\n"
            
            f"🧠 *AI Prediction*\n"
            f"├ Decision: {ai_emoji} `{ai_action}`\n"
            f"├ Confidence: `{ai_conf}%`\n"
            f"└ Reason: _{ai_reason}_\n\n"
            
            f"🛡 *Safeguards & Risk*\n"
            f"├ Circuit Breaker: `{cb}`\n"
            f"├ Emergency Stop: `{es}`\n"
            f"└ Open Positions: `{status.get('open_positions', 0)}`"
        )
        return msg
