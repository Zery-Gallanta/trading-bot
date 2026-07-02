import logging
import threading
import asyncio
import json
import os
import sys
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

try:
    from telegram import Bot, Update, InlineKeyboardButton, InlineKeyboardMarkup
    from telegram.ext import Application, CommandHandler, CallbackQueryHandler, MessageHandler, filters, ContextTypes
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
        
        # Configure logging handlers for TelegramNotifier to output to mt5_trading.log
        if not self.logger.handlers:
            self.logger.setLevel(logging.INFO)
            # Find and reuse handlers from MT5Trader if possible, or create new ones
            try:
                main_logger = logging.getLogger('MT5Trader')
                if main_logger.handlers:
                    for h in main_logger.handlers:
                        self.logger.addHandler(h)
                else:
                    log_file = os.path.join(os.getcwd(), 'logs', 'mt5_trading.log')
                    os.makedirs(os.path.dirname(log_file), exist_ok=True)
                    fh = logging.FileHandler(log_file, encoding='utf-8')
                    sh = logging.StreamHandler(sys.stdout)
                    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
                    fh.setFormatter(formatter)
                    sh.setFormatter(formatter)
                    self.logger.addHandler(fh)
                    self.logger.addHandler(sh)
            except Exception:
                pass
        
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
        self._set_basket_tp_fn:   Optional[Callable[[float], None]] = None
        self._toggle_ai_override_fn: Optional[Callable[[], bool]] = None
        self._toggle_bollinger_fn:   Optional[Callable[[], bool]] = None
        self._toggle_news_fn:        Optional[Callable[[], bool]] = None
        self._manual_buy_fn:         Optional[Callable[[], None]] = None
        self._manual_sell_fn:        Optional[Callable[[], None]] = None
        self._toggle_deepseek_fn:     Optional[Callable[[], bool]] = None
        self._tanya_ai_fn:            Optional[Callable[[str], str]] = None
        self._set_max_pyramid_fn:     Optional[Callable[[int], None]] = None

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
        set_basket_tp_fn:   Optional[Callable[[float], None]] = None,
        toggle_ai_override_fn: Optional[Callable[[], bool]] = None,
        toggle_bollinger_fn:   Optional[Callable[[], bool]] = None,
        toggle_news_fn:        Optional[Callable[[], bool]] = None,
        manual_buy_fn:         Optional[Callable[[], None]] = None,
        manual_sell_fn:        Optional[Callable[[], None]] = None,
        toggle_deepseek_fn:    Optional[Callable[[], bool]] = None,
        tanya_ai_fn:           Optional[Callable[[str], str]] = None,
        set_max_pyramid_fn:    Optional[Callable[[int], None]] = None,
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
        self._set_basket_tp_fn = set_basket_tp_fn
        self._toggle_ai_override_fn = toggle_ai_override_fn
        self._toggle_bollinger_fn = toggle_bollinger_fn
        self._toggle_news_fn = toggle_news_fn
        self._manual_buy_fn = manual_buy_fn
        self._manual_sell_fn = manual_sell_fn
        self._toggle_deepseek_fn = toggle_deepseek_fn
        self._tanya_ai_fn = tanya_ai_fn
        self._set_max_pyramid_fn = set_max_pyramid_fn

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
        # Forced IPv4 patch: override socket.getaddrinfo to filter out IPv6 addresses
        import socket
        orig_getaddrinfo = socket.getaddrinfo
        def forced_getaddrinfo(*args, **kwargs):
            responses = orig_getaddrinfo(*args, **kwargs)
            # Filter to keep only IPv4 (AF_INET) connections
            filtered = [r for r in responses if r[0] == socket.AF_INET]
            return filtered if filtered else responses
        socket.getaddrinfo = forced_getaddrinfo

        from telegram.request import HTTPXRequest
        req = HTTPXRequest(connection_pool_size=8, connect_timeout=30.0, read_timeout=30.0)
        self._app = Application.builder().token(self.token).request(req).build()
        self._app.add_handler(CommandHandler("start",     self._cmd_start))
        self._app.add_handler(CommandHandler("info",      self._cmd_info))
        self._app.add_handler(CommandHandler("status",    self._cmd_status))
        self._app.add_handler(CommandHandler("balance",   self._cmd_balance))
        self._app.add_handler(CommandHandler("pause",     self._cmd_pause))
        self._app.add_handler(CommandHandler("resume",    self._cmd_resume))
        self._app.add_handler(CommandHandler("closeall",  self._cmd_closeall))
        self._app.add_handler(CommandHandler("bias",      self._cmd_bias))
        self._app.add_handler(CommandHandler("journal",   self._cmd_journal))
        self._app.add_handler(CommandHandler("baskettp",  self._cmd_baskettp))
        # Match text messages starting with "?" and map them to their corresponding command methods
        async def custom_prefix_handler(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
            if not update.message or not update.message.text:
                return
            text = update.message.text.strip()
            if not text.startswith("?"):
                return
            
            # Extract the command and arguments (e.g. ?baskettp 10 -> cmd="baskettp", args=["10"])
            parts = text[1:].split()
            if not parts:
                return
            cmd = parts[0].lower()
            ctx.args = parts[1:]
            
            # Map commands to their handler methods
            handlers = {
                "start": self._cmd_start,
                "info": self._cmd_info,
                "status": self._cmd_status,
                "balance": self._cmd_balance,
                "pause": self._cmd_pause,
                "resume": self._cmd_resume,
                "closeall": self._cmd_closeall,
                "bias": self._cmd_bias,
                "journal": self._cmd_journal,
                "baskettp": self._cmd_baskettp,
                "aioverride": self._cmd_toggle_ai_override,
                "pyramiding": self._cmd_toggle_pyramiding,
                "pyramid": self._cmd_toggle_pyramiding,
                "session": self._cmd_toggle_session,
                "jst": self._cmd_toggle_jst,
                "scalping": self._cmd_toggle_scalping,
                "mode": self._cmd_toggle_mode,
                "bollinger": self._cmd_toggle_bollinger,
                "news": self._cmd_toggle_news,
                "buy": self._cmd_manual_buy,
                "sell": self._cmd_manual_sell,
                "deepseek": self._cmd_toggle_deepseek,
                "tanya": self._cmd_tanya,
                "help": self._cmd_help
            }
            
            if cmd in handlers:
                await handlers[cmd](update, ctx)

        self._app.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), custom_prefix_handler))
        self._app.add_handler(CallbackQueryHandler(self._handle_callback))

        while True:
            try:
                async with self._app:
                    await self._app.start()
                    self.logger.info("Telegram polling active.")
                    await self._app.updater.start_polling(drop_pending_updates=True)
                    await asyncio.Event().wait()
            except Exception as exc:
                self.logger.error(f"Telegram polling encountered error: {exc}. Reconnecting in 5 seconds...")
                try:
                    await self._app.updater.stop()
                    await self._app.stop()
                    await self._app.shutdown()
                except Exception:
                    pass
                await asyncio.sleep(5.0)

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
            "/info              — Show Command Dashboard with Buttons 🎛\n"
            "/status            — Balance, open positions, winrate, and active bias\n"
            "/balance           — Account balance & daily P&L details\n"
            "/bias [buy/sell/off] — Trade bias settings\n"
            "/baskettp [amount] — Set Basket TP in USD (e.g. /baskettp 10)\n"
            "/baskettp 0        — Disable Basket TP\n"
            "/journal           — Show last 10 trades from performance log\n"
            "/pause             — Pause new position entries\n"
            "/resume            — Resume trading / reset daily circuit breaker\n"
            "/closeall          — Emergency close all positions",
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
                InlineKeyboardButton("🤖 Toggle AI Override", callback_data="toggle_ai_override"),
            ],
            [
                InlineKeyboardButton("💰 Basket TP $5", callback_data="set_basket_tp_5"),
                InlineKeyboardButton("💰 Basket TP $10", callback_data="set_basket_tp_10"),
                InlineKeyboardButton("💰 Basket TP $20", callback_data="set_basket_tp_20"),
            ],
            [
                InlineKeyboardButton("🚫 Disable Basket TP", callback_data="set_basket_tp_0"),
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
        try:
            await update.message.reply_text(
                "🤖 <b>SMC Sniper Command Dashboard</b>\n"
                "Select an action from the options below:",
                reply_markup=reply_markup,
                parse_mode="HTML"
            )
        except Exception as exc:
            self.logger.error(f"Error sending _cmd_info dashboard: {exc}")
            # Try to send a text-only fallback message if inline buttons timeout
            try:
                await update.message.reply_text("🤖 <b>SMC Sniper Bot Online.</b> Jaringan lambat, gagal memuat tombol dashboard menu.")
            except Exception:
                pass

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

    async def _cmd_baskettp(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        if not ctx.args:
            current = getattr(self, '_current_basket_tp', 0.0)
            if self._get_status_fn:
                try:
                    s = self._get_status_fn()
                    current = s.get('basket_take_profit_usd', 0.0)
                except Exception:
                    pass
            status_str = f"${current:.2f} 💰" if current > 0 else "DISABLED 🔴"
            await update.message.reply_text(
                f"💰 <b>Basket Take Profit</b>\n"
                f"Status saat ini: <code>{status_str}</code>\n\n"
                f"Gunakan: <code>/baskettp [jumlah]</code>\n"
                f"Contoh: <code>/baskettp 10</code> → tutup semua posisi saat profit total ≥ $10\n"
                f"Matikan: <code>/baskettp 0</code>",
                parse_mode="HTML"
            )
            return

        try:
            value = float(ctx.args[0])
            if value < 0:
                raise ValueError("Negative value")
        except (ValueError, IndexError):
            await update.message.reply_text("❌ Format salah. Gunakan: <code>/baskettp 10</code>", parse_mode="HTML")
            return

        if self._set_basket_tp_fn:
            try:
                self._set_basket_tp_fn(value)
                if value == 0:
                    await update.message.reply_text("🚫 <b>Basket Take Profit DISABLED.</b>", parse_mode="HTML")
                else:
                    await update.message.reply_text(
                        f"💰 <b>Basket Take Profit diset ke ${value:.2f}</b>\n"
                        f"Bot akan menutup SEMUA posisi saat total profit ≥ <code>${value:.2f}</code>",
                        parse_mode="HTML"
                    )
            except Exception as exc:
                await update.message.reply_text(f"❌ Error: {exc}")
        else:
            await update.message.reply_text("⚠️ Basket TP callback not registered.")

    async def _cmd_toggle_ai_override(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        if self._toggle_ai_override_fn:
            try:
                new_val = self._toggle_ai_override_fn()
                status_str = "ENABLED 🟢 (AI ≥ 65% Override)" if new_val else "DISABLED 🔴"
                await update.message.reply_text(f"🤖 <b>AI Override Mode updated: {status_str}</b>", parse_mode="HTML")
            except Exception as exc:
                await update.message.reply_text(f"❌ Error: {exc}")
        else:
            await update.message.reply_text("⚠️ AI Override callback not registered.")

    async def _cmd_toggle_pyramiding(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
            
        # Check if an argument is passed (e.g. ?pyramiding 3)
        if ctx.args:
            try:
                max_pos = int(ctx.args[0])
                if max_pos < 1 or max_pos > 10:
                    await update.message.reply_text("❌ <b>Batas posisi pyramiding harus di antara 1 dan 10.</b>", parse_mode="HTML")
                    return
                if self._set_max_pyramid_fn:
                    self._set_max_pyramid_fn(max_pos)
                    await update.message.reply_text(f"🧱 <b>Max Pyramid Positions diatur ke: {max_pos}</b>", parse_mode="HTML")
                else:
                    await update.message.reply_text("⚠️ Set Max Pyramid callback not registered.")
            except ValueError:
                await update.message.reply_text("❌ <b>Format salah.</b> Masukkan angka bulat. Contoh: <code>?pyramiding 3</code>", parse_mode="HTML")
            return

        if self._toggle_pyramid_fn:
            try:
                new_val = self._toggle_pyramid_fn()
                status_str = "ENABLED 🟢" if new_val else "DISABLED 🔴"
                await update.message.reply_text(f"🧱 <b>Pyramiding updated: {status_str}</b>", parse_mode="HTML")
            except Exception as exc:
                await update.message.reply_text(f"❌ Error: {exc}")
        else:
            await update.message.reply_text("⚠️ Pyramiding callback not registered.")

    async def _cmd_toggle_session(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        if self._toggle_session_fn:
            try:
                new_val = self._toggle_session_fn()
                status_str = "ENABLED 🟢" if new_val else "DISABLED 🔴 (Trading 24h)"
                await update.message.reply_text(f"⏰ <b>Session Filter updated: {status_str}</b>", parse_mode="HTML")
            except Exception as exc:
                await update.message.reply_text(f"❌ Error: {exc}")
        else:
            await update.message.reply_text("⚠️ Session callback not registered.")

    async def _cmd_toggle_jst(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        if self._toggle_jst_fn:
            try:
                new_val = self._toggle_jst_fn()
                status_str = "ENABLED 🟢" if new_val else "DISABLED 🔴"
                await update.message.reply_text(f"🧠 <b>AI JST Filter updated: {status_str}</b>", parse_mode="HTML")
            except Exception as exc:
                await update.message.reply_text(f"❌ Error: {exc}")
        else:
            await update.message.reply_text("⚠️ JST callback not registered.")

    async def _cmd_toggle_scalping(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        if self._toggle_scalping_fn:
            try:
                new_val = self._toggle_scalping_fn()
                status_str = "ENABLED 🟢 (100% close at TP1)" if new_val else "DISABLED 🔴 (BE + Trailing)"
                await update.message.reply_text(f"⚡ <b>Scalping Mode updated: {status_str}</b>", parse_mode="HTML")
            except Exception as exc:
                await update.message.reply_text(f"❌ Error: {exc}")
        else:
            await update.message.reply_text("⚠️ Scalping callback not registered.")

    async def _cmd_toggle_mode(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        if not ctx.args:
            await update.message.reply_text("❌ Format salah. Gunakan: <code>/mode aggressive</code> atau <code>/mode passive</code>", parse_mode="HTML")
            return
        mode_arg = ctx.args[0].lower()
        if mode_arg not in ("aggressive", "passive"):
            await update.message.reply_text("❌ Mode tidak dikenal. Gunakan: <code>aggressive</code> atau <code>passive</code>", parse_mode="HTML")
            return
        
        target_val = 3 if mode_arg == "aggressive" else 5
        if self._set_threshold_fn:
            try:
                self._set_threshold_fn(target_val)
                label = "AGGRESSIVE (Threshold: 3)" if target_val == 3 else "PASSIVE (Threshold: 5)"
                await update.message.reply_text(f"🔥 <b>Mode Trading diperbarui ke: {label}</b>", parse_mode="HTML")
            except Exception as exc:
                await update.message.reply_text(f"❌ Error: {exc}")
        else:
            await update.message.reply_text("⚠️ Mode callback not registered.")

    async def _cmd_toggle_bollinger(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        if self._toggle_bollinger_fn:
            try:
                new_val = self._toggle_bollinger_fn()
                status_str = "ENABLED 🟢" if new_val else "DISABLED 🔴"
                await update.message.reply_text(f"📊 <b>Bollinger Bands Filter updated: {status_str}</b>", parse_mode="HTML")
            except Exception as exc:
                await update.message.reply_text(f"❌ Error: {exc}")
        else:
            await update.message.reply_text("⚠️ Bollinger toggle callback not registered.")

    async def _cmd_toggle_news(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        if self._toggle_news_fn:
            try:
                new_val = self._toggle_news_fn()
                status_str = "ENABLED 🟢 (Auto-skip news)" if new_val else "DISABLED 🔴"
                await update.message.reply_text(f"📰 <b>Breaking News Filter updated: {status_str}</b>", parse_mode="HTML")
            except Exception as exc:
                await update.message.reply_text(f"❌ Error: {exc}")
        else:
            await update.message.reply_text("⚠️ News toggle callback not registered.")

    async def _cmd_manual_buy(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        await update.message.reply_text("📥 <b>Memproses order MANUAL BUY...</b>", parse_mode="HTML")
        if self._manual_buy_fn:
            try:
                self._manual_buy_fn()
            except Exception as exc:
                await update.message.reply_text(f"❌ Error: {exc}")
        else:
            await update.message.reply_text("⚠️ Manual BUY callback not registered.")

    async def _cmd_manual_sell(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        await update.message.reply_text("📤 <b>Memproses order MANUAL SELL...</b>", parse_mode="HTML")
        if self._manual_sell_fn:
            try:
                self._manual_sell_fn()
            except Exception as exc:
                await update.message.reply_text(f"❌ Error: {exc}")
        else:
            await update.message.reply_text("⚠️ Manual SELL callback not registered.")

    async def _cmd_toggle_deepseek(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        if self._toggle_deepseek_fn:
            try:
                new_val = self._toggle_deepseek_fn()
                status_str = "ENABLED 🟢 (DeepSeek Analyst Active)" if new_val else "DISABLED 🔴"
                await update.message.reply_text(f"🧠 <b>DeepSeek Trader Engine: {status_str}</b>", parse_mode="HTML")
            except Exception as exc:
                await update.message.reply_text(f"❌ Error: {exc}")
        else:
            await update.message.reply_text("⚠️ DeepSeek toggle callback not registered.")

    async def _cmd_tanya(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        if not ctx.args:
            await update.message.reply_text("⚠️ <b>Format salah.</b> Gunakan: <code>?tanya [pertanyaan Anda]</code>", parse_mode="HTML")
            return
            
        question = " ".join(ctx.args)
        await update.message.reply_text("🤔 <b>Sedang berpikir...</b> Mohon tunggu...", parse_mode="HTML")
        
        if self._tanya_ai_fn:
            try:
                response_text = self._tanya_ai_fn(question)
                await update.message.reply_text(f"🧠 <b>Jawaban AI:</b>\n\n{response_text}", parse_mode="HTML")
            except Exception as exc:
                await update.message.reply_text(f"❌ Error: {exc}")
        else:
            await update.message.reply_text("⚠️ Tanya AI callback not registered.")

    async def _cmd_help(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        help_text = (
            "📖 <b>SMC Sniper Command List & Help</b>\n"
            "Semua perintah di bawah ini mendukung awalan <b><code>/</code></b> atau <b><code>?</code></b>\n\n"
            "📌 <b>Dasar & Dashboard:</b>\n"
            "• <code>?info</code> - Menampilkan menu dashboard interaktif.\n"
            "• <code>?status</code> - Cek status bot saat ini secara mendetail.\n"
            "• <code>?balance</code> - Info saldo, equity, margin, dan keuntungan harian.\n"
            "• <code>?help</code> - Memunculkan panduan daftar perintah ini.\n\n"
            "⚡ <b>Eksekusi Manual Instan:</b>\n"
            "• <code>?buy</code> - Lakukan entri <b>BUY</b> manual saat ini secara instan.\n"
            "• <code>?sell</code> - Lakukan entri <b>SELL</b> manual saat ini secara instan.\n\n"
            "🧠 <b>Otak Kecerdasan Buatan (AI Cloud):</b>\n"
            "• <code>?deepseek</code> - Aktifkan/Matikan DeepSeek LLM Cloud Analyst.\n"
            "• <code>?tanya [pertanyaan]</code> - Ajukan pertanyaan langsung ke AI bot Anda.\n\n"
            "⚙️ <b>Kontrol Fitur (Toggle):</b>\n"
            "• <code>?aioverride</code> - Aktifkan/Matikan mode eksekusi AI langsung (≥65%).\n"
            "• <code>?bollinger</code> - Aktifkan/Matikan filter batas Bollinger Bands.\n"
            "• <code>?news</code> - Aktifkan/Matikan filter berita high-impact real-time.\n"
            "• <code>?pyramiding</code> - Aktifkan/Matikan mode bertumpuknya posisi.\n"
            "• <code>?session</code> - Aktifkan/Matikan filter waktu sesi market.\n"
            "• <code>?jst</code> - Aktifkan/Matikan filter neural network (JST).\n"
            "• <code>?scalping</code> - Aktifkan/Matikan mode penutupan instan posisi di TP1.\n\n"
            "🎯 <b>Konfigurasi Parameter:</b>\n"
            "• <code>?mode [aggressive/passive]</code> - Ubah sensitivitas (contoh: <code>?mode aggressive</code>).\n"
            "• <code>?baskettp [jumlah]</code> - Target profit keranjang (contoh: <code>?baskettp 8</code>, matikan dengan <code>?baskettp 0</code>).\n"
            "• <code>?bias [buy/sell/off]</code> - Paksa arah trading satu arah saja.\n\n"
            "⚠️ <b>Tindakan Darurat:</b>\n"
            "• <code>?pause</code> - Hentikan aktivitas trading (bot stand-aside).\n"
            "• <code>?resume</code> - Jalankan kembali trading (sekaligus reset circuit breaker).\n"
            "• <code>?closeall</code> - Tutup seluruh transaksi aktif di MT5 saat ini secara instan."
        )
        await update.message.reply_text(help_text, parse_mode="HTML")

    # ── Helpers ──

    async def _safe_reply(self, message, text: str, parse_mode: str = "HTML"):
        """Send a reply, truncating if over Telegram's 4096 char limit."""
        MAX_LEN = 4096
        if len(text) > MAX_LEN:
            text = text[:MAX_LEN - 50] + "\n\n<i>⚠️ Message truncated.</i>"
        try:
            await message.reply_text(text, parse_mode=parse_mode)
        except Exception as exc:
            self.logger.error(f"Failed to send Telegram reply: {exc}")
            try:
                await message.reply_text(f"⚠️ Error sending response: {exc}")
            except Exception:
                pass

    # ── Callback Keyboard Query Handler ──

    async def _handle_callback(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        try:
            await query.answer()
        except Exception:
            pass  # answer may fail if callback is stale, continue anyway

        if not await self._auth(update):
            return

        data = query.data
        try:
            # Helper to edit the active inline menu text
            async def edit_menu_text(text: str, reply_markup=None):
                try:
                    await query.edit_message_text(text=text, reply_markup=reply_markup, parse_mode="HTML")
                except Exception as exc:
                    self.logger.error(f"Failed to edit Telegram menu inline: {exc}")
                    # fallback to normal reply if message cannot be edited
                    await self._safe_reply(query.message, text)

            await self._dispatch_callback_inline(query, data, edit_menu_text)
        except Exception as exc:
            self.logger.exception(f"Unhandled error in callback '{data}': {exc}")
            try:
                await query.message.reply_text(f"❌ Internal error: {exc}")
            except Exception:
                pass

    async def _dispatch_callback_inline(self, query, data: str, edit_fn):
        """Dispatch callback query data and edit the inline message to show the results."""
        # For actions that return text, we edit the menu screen inline to show the results,
        # and provide a back button to return to the main dashboard menu.
        back_keyboard = InlineKeyboardMarkup([[InlineKeyboardButton("🔙 Back to Dashboard", callback_data="show_dashboard")]])
        
        if data == "show_dashboard":
            keyboard = [
                [InlineKeyboardButton("📊 Status", callback_data="menu_status"), InlineKeyboardButton("💰 Balance", callback_data="menu_balance")],
                [InlineKeyboardButton("🔥 Aggressive (Thresh: 3)", callback_data="set_mode_aggressive"), InlineKeyboardButton("🛡️ Passive (Thresh: 5)", callback_data="set_mode_passive")],
                [InlineKeyboardButton("⏰ Toggle Session Filter", callback_data="toggle_session_filter"), InlineKeyboardButton("🧠 Toggle AI JST Filter", callback_data="toggle_jst_filter")],
                [InlineKeyboardButton("⚡ Toggle Scalping Mode", callback_data="toggle_scalping_mode"), InlineKeyboardButton("🧱 Toggle Pyramiding", callback_data="toggle_pyramiding")],
                [InlineKeyboardButton("🤖 Toggle AI Override", callback_data="toggle_ai_override")],
                [InlineKeyboardButton("💰 Basket TP $5", callback_data="set_basket_tp_5"), InlineKeyboardButton("💰 Basket TP $10", callback_data="set_basket_tp_10"), InlineKeyboardButton("💰 Basket TP $20", callback_data="set_basket_tp_20")],
                [InlineKeyboardButton("🚫 Disable Basket TP", callback_data="set_basket_tp_0")],
                [InlineKeyboardButton("⏸ Pause", callback_data="menu_pause"), InlineKeyboardButton("▶️ Resume / Reset CB", callback_data="menu_resume")],
                [InlineKeyboardButton("📁 Journal", callback_data="menu_journal"), InlineKeyboardButton("❌ Close All", callback_data="menu_closeall")]
            ]
            await edit_fn("🤖 <b>SMC Sniper Command Dashboard</b>\nSelect an action from the options below:", InlineKeyboardMarkup(keyboard))
            return

        if data == "menu_status":
            if self._get_status_fn:
                try:
                    s = self._get_status_fn()
                    text = self._fmt_status(s)
                except Exception as exc:
                    text = f"⚠️ Error: {exc}"
            else:
                text = f"Bot state: {'⏸ PAUSED' if self.is_paused else '▶️ RUNNING'}"
            await edit_fn(text, back_keyboard)
            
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
            await edit_fn(text, back_keyboard)

        elif data == "set_mode_aggressive":
            if self._set_threshold_fn:
                try:
                    self._set_threshold_fn(3)
                    await edit_fn("🔥 <b>Mode Trading diperbarui ke: AGGRESSIVE (Threshold: 3)</b>", back_keyboard)
                except Exception as exc:
                    await edit_fn(f"❌ Error: {exc}", back_keyboard)
            else:
                await edit_fn("⚠️ Mode callback not registered.", back_keyboard)
                
        elif data == "set_mode_passive":
            if self._set_threshold_fn:
                try:
                    self._set_threshold_fn(5)
                    await edit_fn("🛡️ <b>Mode Trading diperbarui ke: PASSIVE (Threshold: 5)</b>", back_keyboard)
                except Exception as exc:
                    await edit_fn(f"❌ Error: {exc}", back_keyboard)
            else:
                await edit_fn("⚠️ Mode callback not registered.", back_keyboard)
                
        elif data == "toggle_session_filter":
            if self._toggle_session_fn:
                try:
                    new_val = self._toggle_session_fn()
                    status_str = "ENABLED 🟢" if new_val else "DISABLED 🔴 (Trading 24h)"
                    await edit_fn(f"⏰ <b>Session Filter updated: {status_str}</b>", back_keyboard)
                except Exception as exc:
                    await edit_fn(f"❌ Error: {exc}", back_keyboard)
            else:
                await edit_fn("⚠️ Toggle session callback not registered.", back_keyboard)
                
        elif data == "toggle_jst_filter":
            if self._toggle_jst_fn:
                try:
                    new_val = self._toggle_jst_fn()
                    status_str = "ENABLED 🟢" if new_val else "DISABLED 🔴"
                    await edit_fn(f"🧠 <b>AI JST Filter updated: {status_str}</b>", back_keyboard)
                except Exception as exc:
                    await edit_fn(f"❌ Error: {exc}", back_keyboard)
            else:
                await edit_fn("⚠️ Toggle JST callback not registered.", back_keyboard)
                
        elif data == "toggle_scalping_mode":
            if self._toggle_scalping_fn:
                try:
                    new_val = self._toggle_scalping_fn()
                    status_str = "ENABLED 🟢 (100% close at TP1)" if new_val else "DISABLED 🔴 (BE + Trailing)"
                    await edit_fn(f"⚡ <b>Scalping Mode updated: {status_str}</b>", back_keyboard)
                except Exception as exc:
                    await edit_fn(f"❌ Error: {exc}", back_keyboard)
            else:
                await edit_fn("⚠️ Toggle Scalping callback not registered.", back_keyboard)
                
        elif data == "toggle_pyramiding":
            if self._toggle_pyramid_fn:
                try:
                    new_val = self._toggle_pyramid_fn()
                    status_str = "ENABLED 🟢 (Max 3 positions)" if new_val else "DISABLED 🔴"
                    await edit_fn(f"🧱 <b>Pyramiding updated: {status_str}</b>", back_keyboard)
                except Exception as exc:
                    await edit_fn(f"❌ Error: {exc}", back_keyboard)
            else:
                await edit_fn("⚠️ Toggle Pyramiding callback not registered.", back_keyboard)

        elif data == "toggle_ai_override":
            if self._toggle_ai_override_fn:
                try:
                    new_val = self._toggle_ai_override_fn()
                    status_str = "ENABLED 🟢 (Bot entry berdasarkan AI ≥ 65%)" if new_val else "DISABLED 🔴 (Hanya SMC signal)"
                    await edit_fn(f"🤖 <b>AI Override Mode: {status_str}</b>", back_keyboard)
                except Exception as exc:
                    await edit_fn(f"❌ Error: {exc}", back_keyboard)
            else:
                await edit_fn("⚠️ Toggle AI Override callback not registered.", back_keyboard)
                
        elif data == "menu_pause":
            self.is_paused = True
            if self._pause_fn:
                try:
                    self._pause_fn()
                except Exception as exc:
                    self.logger.error(f"Error calling pause callback: {exc}")
            self.logger.warning("Trading paused via Telegram button.")
            await edit_fn("⏸ <b>Trading PAUSED.</b> Bot will not take any new setups.", back_keyboard)
            
        elif data == "menu_resume":
            self.is_paused = False
            if self._resume_fn:
                try:
                    self._resume_fn()
                except Exception as exc:
                    self.logger.error(f"Error calling resume callback: {exc}")
            self.logger.info("Trading resumed via Telegram button.")
            await edit_fn("▶️ <b>Trading RESUMED (Circuit Breaker Reset).</b>", back_keyboard)
            
        elif data == "menu_closeall":
            await edit_fn("⚠️ Closing ALL positions…", back_keyboard)
            if self._close_all_fn:
                try:
                    count = self._close_all_fn()
                    await edit_fn(f"✅ Closed <b>{count}</b> position(s).", back_keyboard)
                except Exception as exc:
                    await edit_fn(f"❌ Error: {exc}", back_keyboard)
            else:
                await edit_fn("⚠️ Callback not registered.", back_keyboard)
                
        elif data == "menu_journal":
            async def reply(text, parse_mode):
                await edit_fn(text, back_keyboard)
            await self._send_journal_msg(reply)

        elif data.startswith("set_basket_tp_"):
            try:
                value = float(data.replace("set_basket_tp_", ""))
            except ValueError:
                await edit_fn("❌ Nilai Basket TP tidak valid.", back_keyboard)
                return
            if self._set_basket_tp_fn:
                try:
                    self._set_basket_tp_fn(value)
                    if value == 0:
                        await edit_fn("🚫 <b>Basket Take Profit DISABLED.</b>", back_keyboard)
                    else:
                        await edit_fn(
                            f"💰 <b>Basket TP diset ke ${value:.2f}</b>\n"
                            f"Bot akan menutup semua posisi saat profit ≥ <code>${value:.2f}</code>",
                            back_keyboard
                        )
                except Exception as exc:
                    await edit_fn(f"❌ Error: {exc}", back_keyboard)
            else:
                await edit_fn("⚠️ Basket TP callback not registered.", back_keyboard)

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
        ai_override = "ON 🤖 (AI ≥ 65%)" if s.get("ai_override_enabled", False) else "OFF 🔴"
        bollinger = "ON 🟢" if s.get("bollinger_filter_enabled", True) else "OFF 🔴"
        news_val = "ON 🟢" if s.get("news_filter_enabled", True) else "OFF 🔴"
        deepseek_val = "ON 🧠 (DeepSeek)" if s.get("deepseek_trader_enabled", False) else "OFF 🔴"
        
        # AI Predictions Formatter
        prob_str = ""
        probs = s.get("latest_probabilities", {})
        if probs:
            prob_lines = []
            for sym, p in probs.items():
                prob_lines.append(f"<code>{sym}</code>: BUY {p*100:.1f}% | SELL {(1.0-p)*100:.1f}%")
            prob_str = "\n\n🔮 <b>AI Predictions:</b>\n" + "\n".join(prob_lines)

        return (
            f"📊 <b>Bot Status (SMC Sniper)</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"State:           <code>{state}</code>\n"
            f"Mode:            <code>{mode_label}</code>\n"
            f"DeepSeek Engine: <code>{deepseek_val}</code>\n"
            f"AI JST Filter:   <code>{jst_filter}</code>\n"
            f"AI Override:     <code>{ai_override}</code>\n"
            f"Bollinger Filter:<code>{bollinger}</code>\n"
            f"News Filter:     <code>{news_val}</code>\n"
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
            f"{prob_str}"
        )
