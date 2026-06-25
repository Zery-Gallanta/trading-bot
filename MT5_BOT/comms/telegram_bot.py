"""
comms/telegram_bot.py

Telegram integration for XAU Survival SMC Sniper bot:
  - Commands: /start /status /balance /pause /resume /closeall /bias /journal
  - Rich notifications for order entry with confluences checklist, SL, TP1, and TP2.
"""

import asyncio
import os
import csv
import threading
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional
from utils.logger import logger

try:
    from telegram import Bot, Update
    from telegram.ext import Application, CommandHandler, ContextTypes
    from telegram.error import TelegramError
    TELEGRAM_AVAILABLE = True
except ImportError:
    TELEGRAM_AVAILABLE = False
    logger.warning("python-telegram-bot not installed — Telegram disabled.")


class TelegramNotifier:
    """
    Manages the Telegram bot listener thread and dynamic output messaging.
    """

    def __init__(self, config: Dict[str, Any], dry_run: bool = False):
        self.config = config
        self.dry_run = dry_run

        tg = config.get("telegram", {})
        self.token   = tg.get("token", "")
        self.chat_id = int(tg.get("chat_id", 0))
        self.enabled = bool(tg.get("enabled", True))
        self.symbol  = config["trading"]["symbol"]

        # Callback state
        self.is_paused: bool = False
        self._get_status_fn:   Optional[Callable[[], Dict]] = None
        self._close_all_fn:    Optional[Callable[[], int]]  = None
        self._resume_fn:       Optional[Callable[[], None]] = None
        self._set_bias_fn:     Optional[Callable[[str], None]] = None

        self._app:    Optional[Any] = None
        self._loop:   Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[threading.Thread] = None

    def register_callbacks(
        self,
        get_status_fn:   Callable[[], Dict],
        close_all_fn:    Callable[[], int],
        resume_fn:       Optional[Callable[[], None]] = None,
        set_bias_fn:     Optional[Callable[[str], None]] = None,
    ):
        self._get_status_fn = get_status_fn
        self._close_all_fn  = close_all_fn
        self._resume_fn     = resume_fn
        self._set_bias_fn    = set_bias_fn

    # ── Lifecycle ──

    def start(self):
        if not self.enabled or self.dry_run:
            logger.info("Telegram bot disabled or dry-run — skipping.")
            return
        if not TELEGRAM_AVAILABLE:
            return
        if not self.token or self.chat_id == 0:
            logger.warning("Telegram token/chat_id not configured — skipping.")
            return

        self._thread = threading.Thread(
            target=self._run_loop, name="TelegramThread", daemon=True
        )
        self._thread.start()
        logger.info("Telegram bot thread started.")

    def stop(self):
        if self._app and self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self._shutdown_app(), self._loop)

    async def _shutdown_app(self):
        try:
            await self._app.stop()
            await self._app.shutdown()
        except Exception as exc:
            logger.debug(f"Telegram shutdown: {exc}")

    def _run_loop(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._start_app())
        except Exception as exc:
            logger.exception(f"Telegram event loop error: {exc}")
        finally:
            self._loop.close()

    async def _start_app(self):
        self._app = Application.builder().token(self.token).build()
        self._app.add_handler(CommandHandler("start",    self._cmd_start))
        self._app.add_handler(CommandHandler("status",   self._cmd_status))
        self._app.add_handler(CommandHandler("balance",  self._cmd_balance))
        self._app.add_handler(CommandHandler("pause",    self._cmd_pause))
        self._app.add_handler(CommandHandler("resume",   self._cmd_resume))
        self._app.add_handler(CommandHandler("closeall", self._cmd_closeall))
        self._app.add_handler(CommandHandler("bias",     self._cmd_bias))
        self._app.add_handler(CommandHandler("journal",  self._cmd_journal))

        async with self._app:
            await self._app.start()
            logger.info("Telegram polling active.")
            await self._app.updater.start_polling(drop_pending_updates=True)
            await asyncio.Event().wait()

    # ── Auth ──

    async def _auth(self, update: Update) -> bool:
        if update.effective_chat.id != self.chat_id:
            logger.warning(f"Unauthorized access attempt from chat ID {update.effective_chat.id}")
            await update.message.reply_text("⛔ Unauthorized.")
            return False
        return True

    # ── Commands ──

    async def _cmd_start(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        if not await self._auth(update):
            return
        await update.message.reply_text(
            "🤖 <b>XAU Survival SMC Sniper Bot</b> — Active\n\n"
            "Commands:\n"
            "/status   — Balance, open positions, winrate, and active bias\n"
            "/balance  — Account balance & daily P&L details\n"
            "/bias [buy/sell/off] — Trade bias settings\n"
            "/journal  — Show last 10 trades from performance log\n"
            "/pause    — Pause new position entries\n"
            "/resume   — Resume trading / reset daily circuit breaker\n"
            "/closeall — Emergency close all positions",
            parse_mode="HTML",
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
        logger.warning("Trading paused via Telegram.")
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
                logger.error(f"Error calling resume callback: {exc}")
        logger.info("Trading resumed via Telegram.")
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
        journal_path = "trades_journal.csv"
        if not os.path.exists(journal_path):
            await update.message.reply_text("📁 Jurnal trade belum dibuat (belum ada trade selesai).", parse_mode="HTML")
            return

        try:
            trades = []
            with open(journal_path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    trades.append(row)

            if not trades:
                await update.message.reply_text("📁 Jurnal trade kosong.", parse_mode="HTML")
                return

            last_trades = trades[-10:]
            report = "<b>📁 History 10 Trade Terakhir (Gold Sniper):</b>\n\n"
            for t in last_trades:
                outcome = t.get("outcome", "N/A")
                emoji = "✅" if outcome == "WIN" else "❌" if outcome == "LOSS" else "⚪"
                pnl = float(t.get("pnl", 0.0))
                pnl_str = f"+${pnl:.2f}" if pnl >= 0 else f"-${abs(pnl):.2f}"
                
                report += (
                    f"{emoji} <b>{t.get('action')} {t.get('lot')} lots</b> @ {t.get('entry_price')}\n"
                    f"   Time: {t.get('entry_time')} | P&L: <code>{pnl_str}</code>\n"
                    f"   Confluences: {t.get('confluence_score')}/6 | {outcome}\n\n"
                )
            await update.message.reply_text(report, parse_mode="HTML")
        except Exception as exc:
            await update.message.reply_text(f"❌ Error membaca jurnal: {exc}")

    # ── Outbound Messages (Thread-Safe) ──

    def send_message(self, text: str):
        if not self.enabled:
            return
        if self.dry_run:
            logger.info(f"[DRY-RUN] TG Alert: {text}")
            return
        if not TELEGRAM_AVAILABLE or not self.token or self.chat_id == 0:
            return

        if self._loop and self._loop.is_running():
            asyncio.run_coroutine_threadsafe(self._async_send(text), self._loop)
        else:
            try:
                asyncio.run(self._async_send(text))
            except Exception as exc:
                logger.error(f"Telegram send fallback failed: {exc}")

    async def _async_send(self, text: str):
        try:
            bot = Bot(token=self.token)
            await bot.send_message(chat_id=self.chat_id, text=text, parse_mode="HTML")
        except TelegramError as exc:
            logger.error(f"TelegramError: {exc}")
        except Exception as exc:
            logger.error(f"Unexpected Telegram error: {exc}")

    # ── Notification Formatting ──

    def notify_startup(self, balance: float, mode: str):
        self.send_message(
            f"🤖 <b>XAU Survival SMC Sniper Active</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"Mode:    <code>{mode}</code>\n"
            f"Symbol:  <code>{self.symbol}</code>\n"
            f"Balance: <code>${balance:,.2f}</code>\n"
            f"Time:    <code>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</code>"
        )

    def notify_trade_opened(
        self, action: str, ticket: int, lot: float,
        entry: float, sl: float, tp1: float, tp2: float, score: int, confluences: List[str]
    ):
        emoji = "🟢" if "BUY" in action.upper() else "🔴"
        confs_str = "\n".join([f"  ✅ {c}" for c in confluences])
        self.send_message(
            f"{emoji} <b>XAU SMC Sniper — Position Opened ({score}/6)</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"Symbol: <code>{self.symbol}</code> | <b>{action}</b>\n"
            f"Ticket: <code>{ticket}</code>\n"
            f"Lot:    <code>{lot}</code>\n"
            f"Entry:  <code>{entry:.2f}</code>\n"
            f"SL:     <code>{sl:.2f}</code>\n"
            f"TP1:    <code>{tp1:.2f}</code> (1:1 RR)\n"
            f"TP2:    <code>{tp2:.2f}</code> (2:1 RR)\n\n"
            f"<b>Confluence Factors Met:</b>\n"
            f"{confs_str}\n\n"
            f"<code>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</code>"
        )

    def notify_daily_summary(self, summary: Dict):
        pnl = summary.get("daily_pnl", 0)
        emoji = "📈" if pnl >= 0 else "📉"
        self.send_message(
            f"{emoji} <b>DAILY SUMMARY (SMC Sniper)</b>\n"
            f"Date:           <code>{datetime.now().strftime('%Y-%m-%d')}</code>\n"
            f"Start Balance:  <code>${summary.get('day_start_balance', 0):,.2f}</code>\n"
            f"Current Balance: <code>${summary.get('current_balance', 0):,.2f}</code>\n"
            f"Daily P&L:      <code>${pnl:+.2f}</code> ({summary.get('daily_pnl_pct', 0):+.2f}%)"
        )

    def notify_circuit_breaker(self, loss_usd: float):
        self.send_message(
            f"⚠️ <b>CIRCUIT BREAKER TRIGGERED</b>\n"
            f"Daily loss <code>${loss_usd:.2f}</code> reached the risk limit.\n"
            f"<b>No new trades will be taken today.</b>\n"
            f"<code>{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</code>"
        )

    def notify_error(self, msg: str):
        escaped_msg = msg.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.send_message(f"❌ <b>BOT ERROR</b>\n<pre>{escaped_msg[:400]}</pre>")

    # ── Status Formatter ──

    def _fmt_status(self, s: Dict) -> str:
        state = "⏸ PAUSED" if self.is_paused else "▶️ RUNNING"
        acct  = s.get("account", {})
        winrate = s.get("winrate", 0.0)
        bias = s.get("trade_bias", "OFF")
        
        return (
            f"📊 <b>Bot Status (SMC Sniper)</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"State:           <code>{state}</code>\n"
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
