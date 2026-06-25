import logging
import threading
import asyncio
import json
import os
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from telegram import Bot, Update, InlineKeyboardButton, InlineKeyboardMarkup
    from telegram.ext import Application, CommandHandler, CallbackQueryHandler, ContextTypes
    from telegram.error import TelegramError
    TELEGRAM_AVAILABLE = True
except ImportError:
    TELEGRAM_AVAILABLE = False


class TelegramNotifier:
    """
    Manages the Telegram bot listener thread and dynamic output messaging.
    Supports interactive commands like /start, /info, /status, /balance, /pause, /resume, /closeall, /bias, /journal.
    Supports Inline Keyboard Buttons for interactive control.
    """
    
    def __init__(self, token: str, chat_id: int, enabled: bool = True, symbol: str = "XAUUSD", dry_run: bool = False, polling_enabled: bool = True):
        self.token = token
        try:
            self.chat_id = int(chat_id)
        except (ValueError, TypeError):
            self.chat_id = 0
        self.enabled = enabled
        self.symbol = symbol
        self.dry_run = dry_run
        self.polling_enabled = polling_enabled
        self.logger = logging.getLogger('TelegramNotifier')
        
        # Callback state
        self.is_paused: bool = False
        self._get_status_fn:    Optional[Callable[[], Dict]] = None
        self._close_all_fn:     Optional[Callable[[], int]]  = None
        self._resume_fn:        Optional[Callable[[], None]] = None
        self._set_bias_fn:      Optional[Callable[[str], None]] = None
        self._set_threshold_fn: Optional[Callable[[int], None]] = None
        self._toggle_session_fn: Optional[Callable[[], bool]] = None
        self._toggle_jst_fn:     Optional[Callable[[], bool]] = None
        self._pause_fn:          Optional[Callable[[], None]] = None
        self._toggle_scalping_fn: Optional[Callable[[], bool]] = None
        self._toggle_pyramid_fn:  Optional[Callable[[], bool]] = None

        self._app:    Optional[Any] = None
        self._loop:   Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None

    def register_callbacks(
        self,
        get_status_fn:   Callable[[], Dict],
        close_all_fn:    Callable[[], int],
        resume_fn:       Optional[Callable[[], None]] = None,
        set_bias_fn:     Optional[Callable[[str], None]] = None,
        set_threshold_fn: Optional[Callable[[int], None]] = None,
        toggle_session_fn: Optional[Callable[[], bool]] = None,
        toggle_jst_fn:     Optional[Callable[[], bool]] = None,
        pause_fn:          Optional[Callable[[], None]] = None,
        toggle_scalping_fn: Optional[Callable[[], bool]] = None,
        toggle_pyramid_fn:  Optional[Callable[[], bool]] = None,
    ):
        self._get_status_fn = get_status_fn
        self._close_all_fn  = close_all_fn
        self._resume_fn     = resume_fn
        self._set_bias_fn    = set_bias_fn
        self._set_threshold_fn = set_threshold_fn
        self._toggle_session_fn = toggle_session_fn
        self._toggle_jst_fn = toggle_jst_fn
        self._pause_fn = pause_fn
        self._toggle_scalping_fn = toggle_scalping_fn
        self._toggle_pyramid_fn = toggle_pyramid_fn

    # ── Lifecycle ──

    def start(self):
        if not self.enabled or self.dry_run:
            self.logger.info("Telegram bot disabled or dry-run — skipping listener thread.")
            return
        if not self.polling_enabled:
            self.logger.info("Telegram command polling disabled for this instance.")
            return
        if not TELEGRAM_AVAILABLE:
            self.logger.warning("python-telegram-bot not installed — Telegram listener disabled.")
            return
        if not self.token or self.chat_id == 0:
            self.logger.warning("Telegram token/chat_id not configured — skipping listener thread.")
            return

        self._thread = threading.Thread(
            target=self._run_loop, name="TelegramThread", daemon=True
        )
        self._thread.start()
        self.logger.info("Telegram bot listener thread started.")

    def stop(self):
        if self._app and self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self._shutdown_app(), self._loop)

    async def _shutdown_app(self):
        try:
            await self._app.stop()
            await self._app.shutdown()
        except Exception as exc:
            self.logger.debug(f"Telegram shutdown: {exc}")

    def _run_loop(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._start_app())
        except Exception as exc:
            self.logger.exception(f"Telegram event loop error: {exc}")
        finally:
            self._loop.close()

    async def _start_app(self):
        self._app = Application.builder().token(self.token).build()
        self._app.add_handler(CommandHandler("start",    self._cmd_start))
        self._app.add_handler(CommandHandler("info",     self._cmd_info))
        self._app.add_handler(CommandHandler("status",   self._cmd_status))
        self._app.add_handler(CommandHandler("balance",  self._cmd_balance))
        self._app.add_handler(CommandHandler("pause",    self._cmd_pause))
        self._app.add_handler(CommandHandler("resume",   self._cmd_resume))
        self._app.add_handler(CommandHandler("closeall", self._cmd_closeall))
        self._app.add_handler(CommandHandler("bias",     self._cmd_bias))
        self._app.add_handler(CommandHandler("journal",  self._cmd_journal))
        self._app.add_handler(CallbackQueryHandler(self._handle_callback))

        async with self._app:
            await self._app.start()
            self.logger.info("Telegram polling active.")
            await self._app.updater.start_polling(drop_pending_updates=True)
            await asyncio.Event().wait()

    # ── Auth ──

    async def _auth(self, update: Update) -> bool:
        chat_id = update.effective_chat.id if update.effective_chat else None
        if chat_id != self.chat_id:
            self.logger.warning(f"Unauthorized access attempt from chat ID {chat_id}")
            if update.message:
                await update.message.reply_text("⛔ Unauthorized.")
            elif update.callback_query and update.callback_query.message:
                await update.callback_query.message.reply_text("⛔ Unauthorized.")
            return False
        return True

    # ── Commands ──

    async def _cmd_start(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        await update.message.reply_text(
            "🤖 <b>SMC All-Weather Sniper Bot</b> — Active\n\n"
            "Commands:\n"
            "/info     — Show Command Dashboard with Buttons 🎛\n"
            "/status   — Balance, open positions, winrate, and active bias\n"
            "/balance  — Account balance & daily P&L details\n"
            "/bias [buy/sell/off] — Trade bias settings\n"
            "/journal  — Show last 10 trades from performance log\n"
            "/pause    — Pause new position entries\n"
            "/resume   — Resume trading / reset daily circuit breaker\n"
            "/closeall — Emergency close all positions",
            parse_mode="HTML",
        )

    async def _cmd_info(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
            
        keyboard = [
            [
                InlineKeyboardButton("📊 Status", callback_data="menu_status"),
                InlineKeyboardButton("💰 Balance", callback_data="menu_balance"),
            ],
            [
                InlineKeyboardButton("🔥 Aggressive (Thresh: 3)", callback_data="set_mode_aggressive"),
                InlineKeyboardButton("🛡️ Passive (Thresh: 5)", callback_data="set_mode_passive"),
            ],
            [
                InlineKeyboardButton("⏰ Toggle Session Filter", callback_data="toggle_session_filter"),
                InlineKeyboardButton("🧠 Toggle AI JST Filter", callback_data="toggle_jst_filter"),
            ],
            [
                InlineKeyboardButton("⚡ Toggle Scalping Mode", callback_data="toggle_scalping_mode"),
                InlineKeyboardButton("🧱 Toggle Pyramiding", callback_data="toggle_pyramiding"),
            ],
            [
                InlineKeyboardButton("⏸ Pause", callback_data="menu_pause"),
                InlineKeyboardButton("▶️ Resume / Reset CB", callback_data="menu_resume"),
            ],
            [
                InlineKeyboardButton("📁 Journal", callback_data="menu_journal"),
                InlineKeyboardButton("❌ Close All", callback_data="menu_closeall"),
            ],
        ]
        reply_markup = InlineKeyboardMarkup(keyboard)
        await update.message.reply_text(
            "🤖 <b>SMC Sniper Command Dashboard</b>\n"
            "Select an action from the options below:",
            reply_markup=reply_markup,
            parse_mode="HTML"
        )

    async def _cmd_status(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        if self._get_status_fn:
            try:
                s = self._get_status_fn()
                text = self._fmt_status(s)
            except Exception as exc:
                text = f"⚠️ Error: {exc}"
        else:
            text = f"Bot state: {'⏸ PAUSED' if self.is_paused else '▶️ RUNNING'}"
        await update.message.reply_text(text, parse_mode="HTML")

    async def _cmd_balance(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        if self._get_status_fn:
            try:
                s = self._get_status_fn()
                acct = s.get("account", {})
                text = (
                    f"💰 <b>Account Info</b>\n"
                    f"Balance:     <code>${acct.get('balance', 0):,.2f}</code>\n"
                    f"Equity:      <code>${acct.get('equity', 0):,.2f}</code>\n"
                    f"Free Margin: <code>${acct.get('free_margin', 0):,.2f}</code>\n"
                    f"Daily P&L:   <code>${s.get('daily_pnl', 0):+.2f}</code> "
                    f"({s.get('daily_pnl_pct', 0):+.2f}%)"
                )
            except Exception as exc:
                text = f"⚠️ {exc}"
        else:
            text = "⚠️ Callback not registered."
        await update.message.reply_text(text, parse_mode="HTML")

    async def _cmd_pause(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        self.is_paused = True
        if self._pause_fn:
            try:
                self._pause_fn()
            except Exception as exc:
                self.logger.error(f"Error calling pause callback: {exc}")
        self.logger.warning("Trading paused via Telegram.")
        await update.message.reply_text(
            "⏸ <b>Trading PAUSED.</b> Bot will not take any new setups.",
            parse_mode="HTML",
        )

    async def _cmd_resume(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        self.is_paused = False
        if self._resume_fn:
            try:
                self._resume_fn()
            except Exception as exc:
                self.logger.error(f"Error calling resume callback: {exc}")
        self.logger.info("Trading resumed via Telegram.")
        await update.message.reply_text("▶️ <b>Trading RESUMED (Circuit Breaker Reset).</b>", parse_mode="HTML")

    async def _cmd_closeall(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        await update.message.reply_text("⚠️ Closing ALL positions…", parse_mode="HTML")
        if self._close_all_fn:
            try:
                count = self._close_all_fn()
                await update.message.reply_text(
                    f"✅ Closed <b>{count}</b> position(s).", parse_mode="HTML"
                )
            except Exception as exc:
                await update.message.reply_text(f"❌ Error: {exc}")
        else:
            await update.message.reply_text("⚠️ Callback not registered.")

    async def _cmd_bias(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        if not ctx.args:
            await update.message.reply_text("❌ Format: `/bias buy`, `/bias sell`, or `/bias off`.", parse_mode="HTML")
            return

        bias_arg = ctx.args[0].lower()
        if bias_arg not in ("buy", "sell", "off"):
            await update.message.reply_text("❌ Invalid bias. Use: `buy`, `sell`, or `off`.", parse_mode="HTML")
            return

        bias_val = bias_arg.upper()
        if self._set_bias_fn:
            try:
                self._set_bias_fn(bias_val)
                await update.message.reply_text(f"🎯 <b>Bias trading diperbarui ke: {bias_val}</b>", parse_mode="HTML")
            except Exception as exc:
                await update.message.reply_text(f"❌ Error: {exc}")
        else:
            await update.message.reply_text("⚠️ Bias callback not registered.")

    async def _cmd_journal(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        async def reply(text, parse_mode):
            await update.message.reply_text(text, parse_mode=parse_mode)
        await self._send_journal_msg(reply)

    # ── Callback Keyboard Query Handler ──

    async def _handle_callback(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        await query.answer()
        
        if not await self._auth(update):
            return
            
        data = query.data
        if data == "menu_status":
            if self._get_status_fn:
                try:
                    s = self._get_status_fn()
                    text = self._fmt_status(s)
                except Exception as exc:
                    text = f"⚠️ Error: {exc}"
            else:
                text = f"Bot state: {'⏸ PAUSED' if self.is_paused else '▶️ RUNNING'}"
            await query.message.reply_text(text, parse_mode="HTML")
            
        elif data == "menu_balance":
            if self._get_status_fn:
                try:
                    s = self._get_status_fn()
                    acct = s.get("account", {})
                    text = (
                        f"💰 <b>Account Info</b>\n"
                        f"Balance:     <code>${acct.get('balance', 0):,.2f}</code>\n"
                        f"Equity:      <code>${acct.get('equity', 0):,.2f}</code>\n"
                        f"Free Margin: <code>${acct.get('free_margin', 0):,.2f}</code>\n"
                        f"Daily P&L:   <code>${s.get('daily_pnl', 0):+.2f}</code> "
                        f"({s.get('daily_pnl_pct', 0):+.2f}%)"
                    )
                except Exception as exc:
                    text = f"⚠️ {exc}"
            else:
                text = "⚠️ Callback not registered."
            await query.message.reply_text(text, parse_mode="HTML")

        elif data == "set_mode_aggressive":
            if self._set_threshold_fn:
                try:
                    self._set_threshold_fn(3)
                    await query.message.reply_text("🔥 <b>Mode Trading diperbarui ke: AGGRESSIVE (Threshold: 3)</b>", parse_mode="HTML")
                except Exception as exc:
                    await query.message.reply_text(f"❌ Error: {exc}")
            else:
                await query.message.reply_text("⚠️ Mode callback not registered.")
                
        elif data == "set_mode_passive":
            if self._set_threshold_fn:
                try:
                    self._set_threshold_fn(5)
                    await query.message.reply_text("🛡️ <b>Mode Trading diperbarui ke: PASSIVE (Threshold: 5)</b>", parse_mode="HTML")
                except Exception as exc:
                    await query.message.reply_text(f"❌ Error: {exc}")
            else:
                await query.message.reply_text("⚠️ Mode callback not registered.")
                
        elif data == "toggle_session_filter":
            if self._toggle_session_fn:
                try:
                    new_val = self._toggle_session_fn()
                    status_str = "ENABLED 🟢" if new_val else "DISABLED 🔴 (Trading 24h)"
                    await query.message.reply_text(f"⏰ <b>Session Filter updated: {status_str}</b>", parse_mode="HTML")
                except Exception as exc:
                    await query.message.reply_text(f"❌ Error: {exc}")
            else:
                await query.message.reply_text("⚠️ Toggle session callback not registered.")
                
        elif data == "toggle_jst_filter":
            if self._toggle_jst_fn:
                try:
                    new_val = self._toggle_jst_fn()
                    status_str = "ENABLED 🟢" if new_val else "DISABLED 🔴"
                    await query.message.reply_text(f"🧠 <b>AI JST Filter updated: {status_str}</b>", parse_mode="HTML")
                except Exception as exc:
                    await query.message.reply_text(f"❌ Error: {exc}")
            else:
                await query.message.reply_text("⚠️ Toggle JST callback not registered.")
                
        elif data == "toggle_scalping_mode":
            if self._toggle_scalping_fn:
                try:
                    new_val = self._toggle_scalping_fn()
                    status_str = "ENABLED 🟢 (100% close at TP1)" if new_val else "DISABLED 🔴 (BE + Trailing)"
                    await query.message.reply_text(f"⚡ <b>Scalping Mode updated: {status_str}</b>", parse_mode="HTML")
                except Exception as exc:
                    await query.message.reply_text(f"❌ Error: {exc}")
            else:
                await query.message.reply_text("⚠️ Toggle Scalping callback not registered.")
                
        elif data == "toggle_pyramiding":
            if self._toggle_pyramid_fn:
                try:
                    new_val = self._toggle_pyramid_fn()
                    status_str = "ENABLED 🟢 (Max 3 positions)" if new_val else "DISABLED 🔴"
                    await query.message.reply_text(f"🧱 <b>Pyramiding updated: {status_str}</b>", parse_mode="HTML")
                except Exception as exc:
                    await query.message.reply_text(f"❌ Error: {exc}")
            else:
                await query.message.reply_text("⚠️ Toggle Pyramiding callback not registered.")
                
        elif data == "menu_pause":
            self.is_paused = True
            if self._pause_fn:
                try:
                    self._pause_fn()
                except Exception as exc:
                    self.logger.error(f"Error calling pause callback: {exc}")
            self.logger.warning("Trading paused via Telegram button.")
            await query.message.reply_text("⏸ <b>Trading PAUSED.</b> Bot will not take any new setups.", parse_mode="HTML")
            
        elif data == "menu_resume":
            self.is_paused = False
            if self._resume_fn:
                try:
                    self._resume_fn()
                except Exception as exc:
                    self.logger.error(f"Error calling resume callback: {exc}")
            self.logger.info("Trading resumed via Telegram button.")
            await query.message.reply_text("▶️ <b>Trading RESUMED (Circuit Breaker Reset).</b>", parse_mode="HTML")
            
        elif data == "menu_closeall":
            await query.message.reply_text("⚠️ Closing ALL positions…", parse_mode="HTML")
            if self._close_all_fn:
                try:
                    count = self._close_all_fn()
                    await query.message.reply_text(f"✅ Closed <b>{count}</b> position(s).", parse_mode="HTML")
                except Exception as exc:
                    await query.message.reply_text(f"❌ Error: {exc}")
            else:
                await query.message.reply_text("⚠️ Callback not registered.")
                
        elif data == "menu_journal":
            async def reply(text, parse_mode):
                await query.message.reply_text(text, parse_mode=parse_mode)
            await self._send_journal_msg(reply)

    # ── Outbound Messages (Thread-Safe) ──

    def send_message(self, text: str):
        if not self.enabled:
            return
        if self.dry_run:
            self.logger.info(f"[DRY-RUN] TG Alert: {text}")
            return
        if not TELEGRAM_AVAILABLE or not self.token or self.chat_id == 0:
            return

        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self._async_send(text), self._loop)
        else:
            try:
                asyncio.run(self._async_send(text))
            except Exception as exc:
                self.logger.error(f"Telegram send fallback failed: {exc}")

    async def _async_send(self, text: str):
        try:
            bot = Bot(token=self.token)
            await bot.send_message(chat_id=self.chat_id, text=text, parse_mode="HTML")
        except TelegramError as exc:
            self.logger.error(f"TelegramError: {exc}")
        except Exception as exc:
            self.logger.error(f"Unexpected Telegram error: {exc}")

    async def _send_journal_msg(self, reply_fn: Callable[[str, str], Any]):
        log_path = os.path.join(os.getcwd(), 'logs', 'mt5_trades.log')
        if not os.path.exists(log_path):
            await reply_fn("📁 Jurnal trade belum dibuat (belum ada trade selesai).", "HTML")
            return

        try:
            trades = []
            with open(log_path, "r", encoding="utf-8") as f:
                for line in f:
                    if "TRADE: " in line:
                        try:
                            json_str = line.split("TRADE: ")[1].strip()
                            trade_data = json.loads(json_str)
                            trades.append(trade_data)
                        except Exception:
                            pass

            if not trades:
                await reply_fn("📁 Jurnal trade kosong.", "HTML")
                return

            last_trades = trades[-10:]
            report = "<b>📁 History 10 Trade Terakhir (SMC Sniper):</b>\n\n"
            for t in last_trades:
                action = t.get("action", "N/A")
                emoji = "🟢" if "BUY" in action.upper() else "🔴"
                report += (
                    f"{emoji} <b>{action} {t.get('lot')} lots</b> @ {t.get('entry'):.2f}\n"
                    f"   Time: {t.get('timestamp')}\n"
                    f"   SL: {t.get('sl'):.2f} | TP2: {t.get('tp2'):.2f}\n"
                    f"   Confluences Score: {t.get('confluence_score')}/6 | Ticket: {t.get('ticket')}\n\n"
                )
            await reply_fn(report, "HTML")
        except Exception as exc:
            await reply_fn(f"❌ Error membaca jurnal: {exc}", "HTML")

    # ── Status Formatter ──

    def _fmt_status(self, s: Dict) -> str:
        state = "⏸ PAUSED" if self.is_paused else "▶️ RUNNING"
        acct  = s.get("account", {})
        winrate = s.get("winrate", 0.0)
        bias = s.get("trade_bias", "OFF")
        thresh = s.get("confluence_threshold", 5)
        mode_label = "🔥 AGGRESSIVE (3)" if thresh <= 3 else "🛡️ PASSIVE (5)"
        session_filter = "ON 🟢" if s.get("session_filter_enabled", True) else "OFF 🔴 (24h)"
        jst_filter = "ON 🟢" if s.get("jst_filter_enabled", True) else "OFF 🔴"
        scalping_mode = "ON ⚡" if s.get("scalping_mode_enabled", False) else "OFF 🔴"
        pyramiding = "ON 🧱" if s.get("pyramiding_enabled", False) else "OFF 🔴"
        basket_tp = s.get("basket_take_profit_usd", 0.0)
        basket_tp_str = f"${basket_tp:.2f} 💰" if basket_tp > 0 else "DISABLED 🔴"
        
        return (
            f"📊 <b>Bot Status (SMC Sniper)</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"State:           <code>{state}</code>\n"
            f"Mode:            <code>{mode_label}</code>\n"
            f"AI JST Filter:   <code>{jst_filter}</code>\n"
            f"Session Filter:  <code>{session_filter}</code>\n"
            f"Scalping Mode:   <code>{scalping_mode}</code>\n"
            f"Pyramiding:      <code>{pyramiding}</code>\n"
            f"Basket TP:       <code>{basket_tp_str}</code>\n"
            f"Bias:            <code>{bias}</code>\n"
            f"Symbol:          <code>{s.get('symbol', 'N/A')}</code>\n"
            f"Balance:         <code>${acct.get('balance', 0):,.2f}</code>\n"
            f"Equity:          <code>${acct.get('equity', 0):,.2f}</code>\n"
            f"Open Positions:  <code>{s.get('open_positions', 0)}</code>\n"
            f"Daily P&L:       <code>${s.get('daily_pnl', 0):+.2f}</code> ({s.get('daily_pnl_pct', 0):+.2f}%)\n"
            f"Winrate:         <code>{winrate:.1f}%</code>\n"
            f"Circuit Breaker: <code>{'ON 🔴' if s.get('circuit_breaker') else 'OFF 🟢'}</code>\n"
            f"Uptime:          <code>{s.get('uptime', 'N/A')}</code>"
        )
