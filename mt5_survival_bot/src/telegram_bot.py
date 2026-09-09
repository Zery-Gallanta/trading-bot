"""
src/telegram_bot.py
Full Two-Way Interactive Telegram Notifier & Remote Command Controller.
Allows user to monitor status, view today's PnL, change lot size, pause/resume, and close positions remotely.
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import urllib.request
import json
import logging
import threading
import time
from typing import Dict, Any, List, Optional, Callable

class TelegramBot:
    """Full Two-Way Interactive Telegram Notifier and Command Listener"""

    def __init__(self, config: Dict[str, Any], logger: logging.Logger, bot_engine: Optional[Any] = None):
        self.config = config.get("telegram", {})
        self.full_config = config
        self.logger = logger
        self.bot_engine = bot_engine # Reference to InstitutionalTradingBot for callbacks
        self.token = self.config.get("token")
        self.chat_id = str(self.config.get("chat_id"))
        self.enabled = bool(self.config.get("enabled", True))
        self.polling_enabled = bool(self.config.get("polling_enabled", True))
        self.base_url = f"https://api.telegram.org/bot{self.token}"

        self.last_update_id = 0
        self.polling_thread = None
        self.is_running = False

    def start_polling(self):
        """Starts background long-polling thread to receive user commands."""
        if not self.enabled or not self.polling_enabled or not self.token:
            return

        self.is_running = True
        self.polling_thread = threading.Thread(target=self._poll_loop, daemon=True)
        self.polling_thread.start()
        self.logger.info("📡 [TELEGRAM] Interactive command listener started.")

    def stop_polling(self):
        self.is_running = False

    def _poll_loop(self):
        while self.is_running:
            try:
                url = f"{self.base_url}/getUpdates?offset={self.last_update_id + 1}&timeout=15"
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=20) as resp:
                    if resp.status == 200:
                        data = json.loads(resp.read().decode("utf-8"))
                        for update in data.get("result", []):
                            self.last_update_id = update.get("update_id", self.last_update_id)
                            msg = update.get("message", {})
                            chat_id = str(msg.get("chat", {}).get("id", ""))
                            text = msg.get("text", "").strip()

                            # Only process commands from authorized user
                            if chat_id == self.chat_id and text.startswith("/"):
                                self._handle_command(text)
            except Exception as e:
                time.sleep(3)

    def _handle_command(self, cmd_text: str):
        parts = cmd_text.split()
        cmd = parts[0].lower()
        args = parts[1:] if len(parts) > 1 else []

        if cmd in ("/start", "/help"):
            help_msg = (
                "🤖 <b>INSTITUTIONAL BOT CONTROLLER</b>\n"
                "━━━━━━━━━━━━━━━━━━━━\n"
                "Available Commands:\n\n"
                "📊 <b>/status</b> - Cek saldo, floating profit, & posisi aktif\n"
                "📈 <b>/today</b> - Rekap hasil profit & winrate hari ini\n"
                "⚙️ <b>/setlot [nilai]</b> - Ubah lot (contoh: <code>/setlot 0.05</code>)\n"
                "⏸️ <b>/pause</b> - Jeda pembukaan order baru\n"
                "▶️ <b>/resume</b> - Lanjutkan trading aktif\n"
                "🚨 <b>/closeall</b> - Tutup semua posisi aktif saat ini\n"
                "📅 <b>/news</b> - Cek jadwal berita High Impact Forex Factory"
            )
            self.send_message(help_msg)

        elif cmd == "/status":
            if not self.bot_engine:
                self.send_message("⚠️ Bot engine not attached.")
                return

            acct = self.bot_engine.executor.get_account_info()
            positions = self.bot_engine.executor.get_open_positions(self.bot_engine.symbol)
            is_paused = getattr(self.bot_engine, "is_paused", False)
            lot_current = self.bot_engine.risk_manager.lot_standard

            pos_lines = []
            total_float = 0.0
            for p in positions:
                action = "BUY" if p.type == 0 else "SELL"
                total_float += p.profit
                pos_lines.append(f"• #{p.ticket} {action} {p.volume} @ {p.price_open:.2f} (PnL: <b>${p.profit:+.2f}</b>)")

            pos_text = "\n".join(pos_lines) if pos_lines else "<i>Tidak ada posisi terbuka.</i>"

            status_msg = (
                f"📊 <b>STATUS AKUN TRADING</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"Akun: <code>{acct.login}</code> ({acct.server})\n"
                f"Status Bot: <b>{'⏸️ PAUSED' if is_paused else '▶️ RUNNING'}</b>\n"
                f"Saldo (*Balance*): <b>${acct.balance:.2f}</b>\n"
                f"Ekuitas (*Equity*): <b>${acct.equity:.2f}</b>\n"
                f"Ukuran Lot Aktif: <code>{lot_current}</code>\n"
                f"Floating PnL: <b>${total_float:+.2f}</b>\n\n"
                f"<b>Posisi Aktif:</b>\n{pos_text}"
            )
            self.send_message(status_msg)

        elif cmd == "/today":
            if not self.bot_engine:
                return

            from datetime import datetime, timezone
            now = datetime.now(timezone.utc)
            start = datetime(now.year, now.month, now.day, 0, 0, tzinfo=timezone.utc)
            import MetaTrader5 as mt5
            deals = mt5.history_deals_get(start, now)

            wins, losses, net_pnl = 0, 0, 0.0
            if deals:
                for d in deals:
                    if d.profit != 0:
                        net_pnl += d.profit
                        if d.profit > 0:
                            wins += 1
                        else:
                            losses += 1

            total = wins + losses
            wr = (wins / total * 100) if total > 0 else 0

            today_msg = (
                f"📈 <b>REKAP HASIL TRADING HARI INI</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"Total Transaksi: <b>{total}</b>\n"
                f"🟢 Menang (*Win*): <b>{wins}</b>\n"
                f"🔴 Kalah (*Loss*): <b>{losses}</b>\n"
                f"🎯 Win Rate: <b>{wr:.1f}%</b>\n"
                f"💰 Total Profit Bersih: <b>${net_pnl:+.2f}</b>"
            )
            self.send_message(today_msg)

        elif cmd == "/setlot":
            if not args:
                self.send_message("⚠️ Format salah! Gunakan: <code>/setlot 0.05</code>")
                return

            try:
                new_lot = float(args[0])
                if new_lot < 0.01 or new_lot > 5.0:
                    self.send_message("⚠️ Ukuran lot harus antara 0.01 dan 5.0!")
                    return

                if self.bot_engine:
                    self.bot_engine.risk_manager.lot_standard = new_lot
                    self.bot_engine.risk_manager.lot_cent = new_lot
                    
                    # Persist to bot_config.json
                    cfg_path = Path(__file__).resolve().parent.parent / "config" / "bot_config.json"
                    if cfg_path.exists():
                        with open(cfg_path, "r", encoding="utf-8") as f:
                            cfg = json.load(f)
                        cfg["trading"]["lot_standard"] = new_lot
                        cfg["trading"]["lot_cent"] = new_lot
                        with open(cfg_path, "w", encoding="utf-8") as f:
                            json.dump(cfg, f, indent=4)

                    self.send_message(f"✅ <b>UKURAN LOT DIPERBARUI!</b>\nLot baru sekarang: <code>{new_lot}</code> Lots.")
            except ValueError:
                self.send_message("⚠️ Masukkan angka yang valid! Contoh: <code>/setlot 0.08</code>")

        elif cmd == "/pause":
            if self.bot_engine:
                self.bot_engine.is_paused = True
                self.send_message("⏸️ <b>BOT DIJEDA (*PAUSED*)</b>\nBot tidak akan membuka order baru. Posisi terbuka tetap diawasi.")

        elif cmd == "/resume":
            if self.bot_engine:
                self.bot_engine.is_paused = False
                self.send_message("▶️ <b>BOT DILANJUTKAN (*RESUMED*)</b>\nBot aktif kembali mencari peluang trading!")

        elif cmd == "/closeall":
            if not self.bot_engine:
                return

            positions = self.bot_engine.executor.get_open_positions(self.bot_engine.symbol)
            if not positions:
                self.send_message("ℹ️ Tidak ada posisi terbuka yang perlu ditutup.")
                return

            closed_count = 0
            for p in positions:
                if self.bot_engine.executor.close_partial_position(p.ticket, p.volume):
                    closed_count += 1

            self.send_message(f"🚨 <b>CLOSE ALL EXECUTED</b>\nBerhasil menutup <b>{closed_count}</b> posisi terbuka.")

        elif cmd == "/news":
            if self.bot_engine and self.bot_engine.news_engine:
                upcoming = self.bot_engine.news_engine.get_upcoming_high_impact_events(hours_ahead=24.0)
                if upcoming:
                    self.notify_news_schedule(upcoming)
                else:
                    self.send_message("📅 Tidak ada berita High Impact USD dalam 24 jam ke depan.")

    def send_message(self, message_html: str) -> bool:
        if not self.enabled or not self.token or not self.chat_id:
            return False

        def _send():
            try:
                url = f"{self.base_url}/sendMessage"
                payload = json.dumps({
                    "chat_id": self.chat_id,
                    "text": message_html,
                    "parse_mode": "HTML"
                }).encode("utf-8")
                req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=10) as resp:
                    return resp.status == 200
            except Exception as e:
                self.logger.error(f"Failed to send Telegram message: {e}")
                return False

        threading.Thread(target=_send, daemon=True).start()
        return True

    def notify_entry(self, symbol: str, action: str, lot: float, entry: float, sl: float, tp1: float, tp2: float, reason: str, ticket: int):
        msg = (
            f"🎯 <b>SILVER BULLET SIGNAL TRIGGERED</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"Symbol:   <code>{symbol}</code>\n"
            f"Action:   <b>{'🟢 BUY' if action == 'BUY' else '🔴 SELL'}</b> | Ticket: <code>{ticket}</code>\n"
            f"Volume:   <code>{lot} Lots</code>\n"
            f"Entry:    <code>{entry:.2f}</code>\n"
            f"SL:       <code>{sl:.2f}</code>\n"
            f"TP1 (1R): <code>{tp1:.2f}</code> <i>(50% Lock + BEP)</i>\n"
            f"TP2 (2R): <code>{tp2:.2f}</code> <i>(Runner Target)</i>\n"
            f"Confluence: <i>{reason}</i>"
        )
        self.send_message(msg)

    def notify_breakeven(self, ticket: int, new_sl: float):
        msg = (
            f"🛡️ <b>RISK NEUTRALIZED (BREAKEVEN)</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"Position: <code>#{ticket}</code>\n"
            f"Status:   <b>Risk-Free Trade ✨</b>\n"
            f"New SL:   <code>{new_sl:.2f}</code>\n"
            f"Target 1 achieved! Capital is 100% protected."
        )
        self.send_message(msg)

    def notify_partial_tp(self, ticket: int, volume: float, price: float):
        msg = (
            f"💰 <b>PARTIAL TAKE PROFIT SECURED!</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"Position: <code>#{ticket}</code>\n"
            f"Closed:   <code>{volume} Lots</code> @ <code>{price:.2f}</code>\n"
            f"50% cash banked! Runner position active towards TP2."
        )
        self.send_message(msg)

    def notify_news_schedule(self, events: List[Dict[str, Any]]):
        if not events:
            return
        lines = ["📅 <b>FOREX FACTORY ECONOMIC CALENDAR (24H)</b>", "━━━━━━━━━━━━━━━━━━━━"]
        for e in events[:5]:
            time_str = e["time_dt"].strftime("%H:%M UTC")
            lines.append(f"🔴 <b>{e['country']} - {e['title']}</b>")
            lines.append(f"   ⏰ {time_str} ({e['minutes_away']:.0f}m away) | Forecast: <code>{e['forecast']}</code>")
        lines.append("━━━━━━━━━━━━━━━━━━━━")
        lines.append("<i>Bot will auto-pause 20 mins before and 10 mins after high-impact events.</i>")
        self.send_message("\n".join(lines))

    def notify_news_freeze(self, reason: str):
        msg = (
            f"⚠️ <b>ECONOMIC NEWS VOLATILITY GUARD</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"{reason}\n"
            f"Status: <code>PAUSED FOR SAFETY ⏸️</code>"
        )
        self.send_message(msg)
