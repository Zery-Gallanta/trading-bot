"""
main.py — XAU Survival SMC Sniper
Pure rule-based autonomous trading bot for XAUUSD on MT5.
tailored for a $10 micro account with extreme survival risk controls.
"""

import argparse
import logging
import signal
import sys
import os
import json
import time
import math
from datetime import datetime, date
from typing import Dict, Optional, List

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False

import yaml

from utils.logger import setup_logger, logger
from core.market_data import MarketDataManager
from core.smc_engine   import SMCEngine
from core.risk_manager import RiskManager
from core.executor     import TradeExecutor
from comms.telegram_bot import TelegramNotifier
from utils.news_filter import NewsFilter

# ── Constants ─────────────────────────────────────────────────────────────────
TELEGRAM_REPORT_INTERVAL = 900   # 15 minutes
_RUNNING    = True
_START_TIME = datetime.now()


def uptime() -> str:
    delta = datetime.now() - _START_TIME
    h, rem = divmod(int(delta.total_seconds()), 3600)
    m, s   = divmod(rem, 60)
    return f"{h:02d}h {m:02d}m {s:02d}s"


def secs_until(next_ts: float) -> int:
    return max(0, int(next_ts - time.time()))


def load_config(path: str) -> Dict:
    try:
        with open(path, encoding="utf-8") as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        print(f"❌ Config file not found: {path}")
        sys.exit(1)
    except yaml.YAMLError as exc:
        print(f"❌ YAML parse error: {exc}")
        sys.exit(1)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="XAU Survival SMC Sniper — MetaTrader 5 Trading Bot",
    )
    p.add_argument("--dry-run",   action="store_true", help="Simulate without placing real orders.")
    p.add_argument("--config",    default="config.yaml", help="Config file path.")
    p.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default=None)
    return p.parse_args()


def on_signal(signum, frame):
    global _RUNNING
    print("\n⚠️  Shutdown signal received — stopping bot gracefully…")
    _RUNNING = False


# ── Status snapshot ────────────────────────────────────────────────────────────

def build_status(
    config:       Dict,
    account_info: Optional[Dict],
    executor:     TradeExecutor,
    risk_manager: RiskManager,
    telegram:     TelegramNotifier,
    next_report:  float,
    next_analysis: float,
) -> Dict:
    balance = account_info.get("balance", 0) if account_info else 0
    daily   = risk_manager.get_daily_summary(balance)
    return {
        "symbol":           config["trading"]["symbol"],
        "account":          account_info or {},
        "open_positions":   executor.count_open_positions(),
        "daily_pnl":        daily.get("daily_pnl", 0),
        "daily_pnl_pct":    daily.get("daily_pnl_pct", 0),
        "circuit_breaker":  risk_manager.is_circuit_breaker_active,
        "circuit_breaker_enabled": True,
        "emergency_stop":   False,
        "paused":           telegram.is_paused,
        "uptime":           uptime(),
        "next_report_in":   f"{secs_until(next_report)}s",
        "next_analysis_in": f"{secs_until(next_analysis)}s",
    }


def _fmt_status_extended(s: Dict) -> str:
    acct   = s.get("account", {})
    state  = "⏸ PAUSED" if s.get("paused") else "▶️ RUNNING"
    cb = "🔴 ON" if s.get("circuit_breaker") else "🟢 OFF"
    pnl    = s.get("daily_pnl", 0)
    pnl_e  = "📈" if pnl >= 0 else "📉"
    winrate = s.get("winrate", 0.0)
    bias = s.get("trade_bias", "OFF")
    
    return (
        f"📊 <b>15-Minute Report (SMC Sniper)</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"Status:          `{state}`\n"
        f"Bias:            `{bias}`\n"
        f"Symbol:          `{s.get('symbol', 'N/A')}`\n"
        f"Balance:         `${acct.get('balance', 0):,.2f}`\n"
        f"Equity:          `${acct.get('equity', 0):,.2f}`\n"
        f"Open Positions:  `{s.get('open_positions', 0)}`\n"
        f"{pnl_e} Daily P&L:     `${pnl:+.2f}` ({s.get('daily_pnl_pct', 0):+.2f}%)\n"
        f"Winrate:         `{winrate:.1f}%`\n"
        f"Circuit Breaker: `{cb}`\n"
        f"Uptime:          `{s.get('uptime', 'N/A')}`\n"
        f"Next Analysis:   `{s.get('next_analysis_in', 'N/A')}`"
    )


# ── Main Loop ──

def main():
    global _RUNNING

    args    = parse_args()
    dry_run = args.dry_run
    config  = load_config(args.config)

    # ── Logger ──
    bot_cfg  = config.get("bot", {})
    log_file = bot_cfg.get("log_file",  "logs/bot.log")
    log_lvl  = args.log_level or bot_cfg.get("log_level", "INFO")
    logger   = setup_logger(log_file=log_file, level=getattr(logging, log_lvl, logging.INFO))

    mode = "DRY-RUN 🧪" if dry_run else "LIVE 🔴"
    print("\n" + "═" * 65)
    print(f"  🤖  XAU Survival SMC Sniper Bot  |  Mode: {mode}")
    print("═" * 65 + "\n")
    logger.info(f"Bot starting | mode={mode}")

    # ── Signal handling ──
    signal.signal(signal.SIGINT,  on_signal)
    signal.signal(signal.SIGTERM, on_signal)

    # ── Config values ──
    symbol        = config["trading"]["symbol"]
    loop_interval = int(bot_cfg.get("loop_interval_sec", 30))
    
    # In memory state, loaded from state.json if exists
    state = {"trade_bias": "OFF", "win_count": 0, "loss_count": 0, "total_trades": 0}
    state_path = "state.json"
    if os.path.exists(state_path):
        try:
            with open(state_path, "r") as f:
                loaded = json.load(f)
                for k in state.keys():
                    if k in loaded:
                        state[k] = loaded[k]
            logger.info(f"Loaded runtime state: {state}")
        except Exception as exc:
            logger.error(f"Failed to load state.json: {exc}")

    # ── Initialize components ──
    market_data  = MarketDataManager(config, dry_run=dry_run)
    smc_engine   = SMCEngine(config)
    risk_manager = RiskManager(config, dry_run=dry_run)
    executor     = TradeExecutor(config, dry_run=dry_run)
    telegram     = TelegramNotifier(config, dry_run=dry_run)
    news_filter  = NewsFilter(config)

    # In-memory tracking of open positions to detect closes and write to CSV journal
    # maps: ticket (int) -> trade metadata (dict)
    active_trades = {}

    # Load active trades from current open positions at startup to prevent missing closes
    if not dry_run and MT5_AVAILABLE:
        # Connect to retrieve initial state
        if market_data.connect():
            initial_pos = executor.get_open_positions()
            for p in initial_pos:
                # Mock a journal entry if it was opened previously
                comment = getattr(p, "comment", "")
                sl_distance = abs(p.price_open - p.sl)
                score = 5
                if "SMC-" in comment:
                    try:
                        sl_distance = float(comment.split("SMC-")[1].split("-")[0])
                        score = int(comment.split("Conf")[1])
                    except Exception:
                        pass
                active_trades[p.ticket] = {
                    "entry_time": datetime.fromtimestamp(p.time).strftime("%Y-%m-%d %H:%M:%S"),
                    "symbol": p.symbol,
                    "action": "BUY" if p.type == 0 else "SELL",
                    "lot": p.volume,
                    "entry_price": p.price_open,
                    "sl": p.sl,
                    "tp1": p.price_open + sl_distance if p.type == 0 else p.price_open - sl_distance,
                    "tp2": p.tp,
                    "confluence_score": score,
                    "confluences_triggered": ["Imported Position"]
                }
            logger.info(f"Loaded {len(active_trades)} existing positions into tracker.")

    # Register Telegram callbacks
    def get_status_fn():
        acct = risk_manager.get_account_info()
        total = state.get("total_trades", 0)
        wins = state.get("win_count", 0)
        winrate = (wins / total * 100.0) if total > 0 else 0.0
        
        status_dict = build_status(config, acct, executor, risk_manager, telegram,
                             next_telegram_report, next_analysis_time)
        status_dict["winrate"] = winrate
        status_dict["trade_bias"] = state.get("trade_bias", "OFF")
        return status_dict

    def close_all_fn():
        return executor.close_all_positions(reason="Telegram command /closeall")

    def resume_fn():
        risk_manager.reset_circuit_breaker()

    def set_bias_fn(bias_val: str):
        state["trade_bias"] = bias_val
        try:
            with open(state_path, "w") as f:
                json.dump(state, f, indent=4)
        except Exception as exc:
            logger.error(f"Failed to write state: {exc}")

    telegram.register_callbacks(get_status_fn, close_all_fn, resume_fn, set_bias_fn)

    # ── MT5 Connection ────────────────────────────────────────────────────────
    if not dry_run:
        if not market_data.connect():
            print("❌ Failed to connect to MT5. Exiting.")
            sys.exit(1)

    # ── Session initialisation ────────────────────────────────────────────────
    account_info = risk_manager.get_account_info()
    if not account_info:
        print("❌ Cannot retrieve account info. Exiting.")
        market_data.shutdown()
        sys.exit(1)

    balance = account_info["balance"]
    risk_manager.initialize_session(balance)

    # ── Start Telegram Listener ──
    telegram.start()
    telegram.notify_startup(balance=balance, mode=mode)

    # ── Timing trackers ──
    now = time.time()
    next_telegram_report = now + TELEGRAM_REPORT_INTERVAL
    next_analysis_time   = now
    last_summary_date    = None
    cached_data          = None

    print(
        f"\n✅ XAU Sniper running | Symbol={symbol} | "
        f"Loop={loop_interval}s | News Filter={news_filter.enabled}\n"
    )
    logger.info(f"Main loop started | symbol={symbol} | loop={loop_interval}s")

    cycle = 0

    # ── MAIN CYCLE LOOP ──
    while _RUNNING:
        cycle += 1
        t_start = time.time()
        now     = t_start

        # Print cycle header
        next_report_in = secs_until(next_telegram_report)
        print(
            f"\n{'─' * 65}\n"
            f"⏱  Cycle {cycle} | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | "
            f"Uptime: {uptime()}\n"
            f"   📡 Re-evaluating market real-time (loop={loop_interval}s) | "
            f"📬 Next Telegram report in {next_report_in}s\n"
            f"{'─' * 65}"
        )

        try:
            # ── 1. Daily summary check ──
            today = datetime.now().date()
            if last_summary_date and last_summary_date != today:
                acct = risk_manager.get_account_info() or {}
                summary = risk_manager.get_daily_summary(acct.get("balance", 0))
                summary["open_positions"] = executor.count_open_positions()
                telegram.notify_daily_summary(summary)
                print("📅 [MAIN] New day — daily summary sent to Telegram.")
            last_summary_date = today

            # ── 2. Account snapshot & circuit breaker check ──
            account_info = risk_manager.get_account_info()
            if not account_info:
                logger.error("Could not fetch account info. Skipping cycle.")
                time.sleep(loop_interval)
                continue

            balance = account_info["balance"]
            
            # Check daily loss limit ($1.50)
            circuit_breaker_hit = risk_manager.check_circuit_breakers(account_info)
            if circuit_breaker_hit:
                # Send alert once
                telegram.notify_circuit_breaker(risk_manager.max_daily_loss_usd)
                print(f"🛑 [MAIN] Daily loss circuit breaker active. Blocking new entries.")

            print(f"💼 Balance=${balance:,.2f} | Equity=${account_info['equity']:,.2f} | Positions={executor.count_open_positions()} | Bias={state.get('trade_bias', 'OFF')}")

            # ── 3. Check for closed positions (journaling) ──
            open_pos = executor.get_open_positions()
            open_tickets = {p.ticket for p in open_pos}
            closed_tickets = [t for t in active_trades.keys() if t not in open_tickets]
            
            for ticket in closed_tickets:
                trade_info = active_trades.pop(ticket)
                exit_price = trade_info["tp1"] # fallback
                exit_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                pnl = 0.0
                outcome = "CLOSE"
                
                if not dry_run and MT5_AVAILABLE:
                    history_deals = mt5.history_deals_get(position=ticket)
                    if history_deals:
                        exit_deal = None
                        for deal in history_deals:
                            # DEAL_ENTRY_OUT = 1
                            if deal.entry == 1:
                                exit_deal = deal
                                break
                        if exit_deal:
                            exit_price = exit_deal.price
                            exit_time = datetime.fromtimestamp(exit_deal.time).strftime("%Y-%m-%d %H:%M:%S")
                            pnl = exit_deal.profit + exit_deal.commission + exit_deal.swap
                            outcome = "WIN" if pnl > 0.0 else "LOSS"
                else:
                    # Dry-run mock exit
                    current_bid = cached_data["tick"]["bid"] if cached_data else open_price
                    exit_price = current_bid
                    pnl = (exit_price - trade_info["entry_price"]) * trade_info["lot"] * 100.0 if trade_info["action"] == "BUY" else (trade_info["entry_price"] - exit_price) * trade_info["lot"] * 100.0
                    outcome = "WIN" if pnl > 0.0 else "LOSS"

                # Write to trades_journal.csv
                journal_path = "trades_journal.csv"
                file_exists = os.path.exists(journal_path)
                with open(journal_path, "a", newline="", encoding="utf-8") as csvfile:
                    fieldnames = [
                        "entry_time", "symbol", "action", "lot", "entry_price", "sl", "tp1", "tp2", 
                        "confluence_score", "confluences_triggered", "exit_time", "exit_price", "pnl", "outcome", "description"
                    ]
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    if not file_exists:
                        writer.writeheader()
                    writer.writerow({
                        "entry_time": trade_info["entry_time"],
                        "symbol": trade_info["symbol"],
                        "action": trade_info["action"],
                        "lot": trade_info["lot"],
                        "entry_price": f"{trade_info['entry_price']:.2f}",
                        "sl": f"{trade_info['sl']:.2f}",
                        "tp1": f"{trade_info['tp1']:.2f}",
                        "tp2": f"{trade_info['tp2']:.2f}",
                        "confluence_score": trade_info["confluence_score"],
                        "confluences_triggered": ", ".join(trade_info["confluences_triggered"]),
                        "exit_time": exit_time,
                        "exit_price": f"{exit_price:.2f}",
                        "pnl": f"{pnl:.2f}",
                        "outcome": outcome,
                        "description": f"Trade closed: {outcome} | PnL: ${pnl:.2f}"
                    })

                # Update winrate metrics in state
                state["total_trades"] = state.get("total_trades", 0) + 1
                if outcome == "WIN":
                    state["win_count"] = state.get("win_count", 0) + 1
                elif outcome == "LOSS":
                    state["loss_count"] = state.get("loss_count", 0) + 1

                try:
                    with open(state_path, "w") as f:
                        json.dump(state, f, indent=4)
                except Exception as exc:
                    logger.error(f"Failed to save state: {exc}")

                # Send closed Telegram message
                emoji = "✅" if outcome == "WIN" else "❌"
                pnl_str = f"+${pnl:.2f}" if pnl >= 0 else f"-${abs(pnl):.2f}"
                telegram.send_message(
                    f"{emoji} <b>XAU SMC Sniper — Position Closed</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"Ticket: <code>{ticket}</code>\n"
                    f"Action: <code>{trade_info['action']}</code> | Lot: <code>{trade_info['lot']}</code>\n"
                    f"Entry:  <code>${trade_info['entry_price']:.2f}</code> → Exit: <code>${exit_price:.2f}</code>\n"
                    f"P&L:    <b>{pnl_str}</b>\n"
                    f"Outcome: <b>{outcome}</b>\n"
                    f"Score:   <code>{trade_info['confluence_score']}/6</code>\n"
                    f"Time:    <code>{exit_time}</code>"
                )
                print(f"📁 [JOURNAL] Logged closed position #{ticket} | {outcome} | PnL: ${pnl:.2f}")

            # ── 4. Real-time market analysis & metrics ──
            cached_data = market_data.get_processed_data()

            if cached_data is None:
                print("⚠️  [MAIN] Market data unavailable this cycle.")
                logger.warning("Market data returned None.")
                time.sleep(loop_interval)
                continue

            # ── 5. Manage existing positions (trailing stop / breakeven checks) ──
            atr = market_data.get_current_atr(cached_data)
            if atr > 0:
                executor.manage_open_positions(atr)

            # ── 6. Safety checks for new entries ──
            can_trade = (
                not telegram.is_paused
                and not risk_manager.is_circuit_breaker_active
            )

            if not can_trade:
                reason = "Paused via Telegram" if telegram.is_paused else "Daily circuit breaker active"
                print(f"⛔ [MAIN] No new entries. Reason: {reason}")
            elif executor.count_open_positions() >= 1:
                # SMC Sniper only allows 1 active position at a time on $10 balance
                print(f"⛔ [MAIN] Position active. Skipping entry scanner.")
            else:
                # ── 7. Evaluate SMC Rules & Signals ──
                signal_result = smc_engine.evaluate_market(cached_data, bias_filter=state.get("trade_bias", "OFF"))
                action = signal_result.get("action", "WAIT")
                score  = signal_result.get("score", 0)
                reason = signal_result.get("reason", "")
                sl_structure = signal_result.get("sl_structure_price")

                if action in ("BUY", "SELL"):
                    # Check macroeconomic news calendar first
                    is_news_blocked, news_reason = news_filter.is_news_imminent()
                    if is_news_blocked:
                        print(f"⏸️  [MAIN] Entry blocked by News Filter: {news_reason}")
                        logger.warning(f"Entry blocked by News: {news_reason}")
                        telegram.send_message(f"⏸️ <b>Entry Blocked by USD News</b>\n{news_reason}")
                    else:
                        # Entry calculation
                        tick = cached_data["tick"]
                        entry = tick["ask"] if action == "BUY" else tick["bid"]
                        spread = tick["ask"] - tick["bid"]

                        # Calculate SL & TP (TP1 = 1:1 RR, TP2 = 2:1 RR)
                        sl, tp1, tp2 = risk_manager.calculate_sl_and_tp(action, entry, sl_structure, atr, spread)

                        # Calculate Survival Lot Size
                        lot, sl_dist, risk_amt = risk_manager.calculate_lot_size(balance, entry, sl)

                        if lot is None:
                            print(f"⛔ [MAIN] Sizing skipped: SL distance too wide (${sl_dist:.2f}) or risk cap exceeded.")
                            logger.warning(f"Trade sizing skipped: SL_dist={sl_dist:.2f}")
                        else:
                            # Execute Trade!
                            print(f"\n🔔 [MAIN] SMC SETUP TRIGGERED: {action} ({score}/6) | SL={sl:.2f} | TP1={tp1:.2f} | TP2={tp2:.2f}")
                            ticket = executor.open_trade(
                                action=action, lot=lot, sl=sl, tp=tp2, confluence_score=score
                            )

                            if ticket:
                                # Save position info for tracking closes
                                active_trades[ticket] = {
                                    "entry_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                    "symbol": symbol,
                                    "action": action,
                                    "lot": lot,
                                    "entry_price": entry,
                                    "sl": sl,
                                    "tp1": tp1,
                                    "tp2": tp2,
                                    "confluence_score": score,
                                    "confluences_triggered": signal_result.get("confluences_triggered", [])
                                }
                                # Telegram notification
                                telegram.notify_trade_opened(
                                    action=action, ticket=ticket, lot=lot,
                                    entry=entry, sl=sl, tp1=tp1, tp2=tp2,
                                    score=score, confluences=signal_result.get("confluences_triggered", [])
                                )
                            else:
                                logger.error("Trade entry execution failed.")
                                telegram.notify_error(f"Execution failed for {action} {lot} lots @ {entry:.2f}")

            # ── 8. 15-Minute Telegram Status Update ──
            if now >= next_telegram_report:
                status = get_status_fn()
                msg = _fmt_status_extended(status)
                telegram.send_message(msg)
                next_telegram_report = now + TELEGRAM_REPORT_INTERVAL
                print(f"\n📬 [TELEGRAM] 15-min status report sent.")

            # Cycle footer
            elapsed = time.time() - t_start
            print(f"\n⏱  Cycle {cycle} done in {elapsed:.1f}s | Next cycle in {max(0, loop_interval - elapsed):.0f}s")
            logger.info(f"Cycle {cycle} | elapsed={elapsed:.1f}s | balance={balance:.2f}")

            # Sleep
            sleep_sec = max(0.0, loop_interval - elapsed)
            if _RUNNING and sleep_sec > 0:
                time.sleep(sleep_sec)

        except KeyboardInterrupt:
            print("\n⚠️  KeyboardInterrupt — shutting down…")
            _RUNNING = False

        except Exception as exc:
            logger.exception(f"Unhandled error in cycle {cycle}: {exc}")
            telegram.notify_error(f"Cycle {cycle} crash: {str(exc)[:300]}")
            time.sleep(loop_interval)

    # ── Shutdown ──
    print("\n" + "═" * 65)
    print(f"  Bot stopped | Uptime: {uptime()}")
    print("═" * 65)

    telegram.stop()
    market_data.shutdown()
    logger.info(f"Bot shut down cleanly | uptime={uptime()}")


if __name__ == "__main__":
    main()
