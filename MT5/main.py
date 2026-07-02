"""
main.py - Smart Gambler Autonomous Trading Bot
Entry point for the HFM MT5 Demo trading bot.

Usage:
    python main.py                   # Live mode
    python main.py --dry-run         # Simulation mode (no real orders)
    python main.py --config custom.yaml  # Use a custom config file
"""

import argparse
import signal
import sys
import time
import threading
from datetime import datetime
from typing import Optional, Dict

import yaml

# ── Import our modules ──────────────────────────────────────────────────────
from utils.logger import setup_logger
from core.market_data import MarketDataManager
from core.ai_engine import AIEngine
from core.risk_manager import RiskManager
from core.executor import TradeExecutor
from comms.telegram_bot import TelegramNotifier
from core.tv_analyzer import TradingViewAnalyzer


# ── Global state ─────────────────────────────────────────────────────────────
_bot_running: bool = True
_start_time: datetime = datetime.now()
_latest_market_status: dict = {
    "tv_bias": "WAIT",
    "tv_reason": "Bot just started",
    "tv_bb": None,
    "tv_latest_signal": None,
    "ai_decision": None,
    "last_update": None,
    "last_price": 0.0
}


def load_config(path: str) -> Dict:
    """Load and return the YAML configuration file."""
    try:
        with open(path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        return config
    except FileNotFoundError:
        print(f"❌ Config file not found: {path}")
        sys.exit(1)
    except yaml.YAMLError as e:
        print(f"❌ YAML parse error in {path}: {e}")
        sys.exit(1)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Smart Gambler - Autonomous MT5 Trading Bot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                        Live trading mode
  python main.py --dry-run              Dry-run / simulation mode
  python main.py --config my.yaml       Custom config file
  python main.py --dry-run --log-level DEBUG  Verbose dry-run
        """
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run in simulation mode: no real trades are placed.",
    )
    parser.add_argument(
        "--config",
        default="config.yaml",
        help="Path to YAML configuration file. Default: config.yaml",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default=None,
        help="Override log level from config.",
    )
    return parser.parse_args()


def graceful_shutdown(signum, frame):
    """Handle SIGINT/SIGTERM for clean shutdown."""
    global _bot_running
    print("\n⚠️  Shutdown signal received. Stopping bot gracefully...")
    _bot_running = False


def uptime_str() -> str:
    """Return a human-readable uptime string."""
    delta = datetime.now() - _start_time
    hours, remainder = divmod(int(delta.total_seconds()), 3600)
    minutes, seconds = divmod(remainder, 60)
    return f"{hours:02d}h {minutes:02d}m {seconds:02d}s"


def build_status(
    symbol: str,
    account_info: Optional[Dict],
    executor: TradeExecutor,
    risk_manager: RiskManager,
    telegram: TelegramNotifier,
) -> Dict:
    """Build a status snapshot dictionary for /status and periodic logging."""
    daily_summary = risk_manager.get_daily_pnl_summary(
        account_info.get('balance', 0) if account_info else 0
    )
    
    global _latest_market_status
    
    status_dict = {
        "symbol":          symbol,
        "account":         account_info or {},
        "open_positions":  executor.count_open_positions(),
        "daily_pnl":       daily_summary.get('daily_pnl', 0),
        "daily_pnl_pct":   daily_summary.get('daily_pnl_pct', 0),
        "circuit_breaker": risk_manager.is_circuit_breaker_active,
        "emergency_stop":  risk_manager.is_emergency_stop_active,
        "paused":          telegram.is_paused,
        "uptime":          uptime_str(),
    }
    
    # Merge global TV and AI status
    status_dict.update({
        "tv_bias":          _latest_market_status.get("tv_bias", "WAIT"),
        "tv_reason":        _latest_market_status.get("tv_reason", "Not evaluated yet"),
        "tv_bb":            _latest_market_status.get("tv_bb"),
        "tv_latest_signal": _latest_market_status.get("tv_latest_signal"),
        "tv_price":         _latest_market_status.get("last_price", 0.0),
        "tv_last_update":   _latest_market_status.get("last_update") or "Never",
        "ai_decision":      _latest_market_status.get("ai_decision"),
    })
    
    return status_dict


def main():
    global _bot_running

    # ── Argument parsing ─────────────────────────────────────────────────────
    args = parse_args()
    dry_run = args.dry_run

    # ── Config loading ────────────────────────────────────────────────────────
    config = load_config(args.config)

    # ── Logger setup ──────────────────────────────────────────────────────────
    bot_cfg    = config.get('bot', {})
    log_file   = bot_cfg.get('log_file', 'logs/bot.log')
    log_level_str = args.log_level or bot_cfg.get('log_level', 'INFO')
    import logging
    log_level = getattr(logging, log_level_str.upper(), logging.INFO)
    logger = setup_logger(log_file=log_file, level=log_level)

    mode_label = "DRY-RUN" if dry_run else "LIVE"
    logger.info("=" * 60)
    logger.info(f"  Smart Gambler Bot Starting — Mode: {mode_label}")
    logger.info("=" * 60)

    if dry_run:
        logger.warning(
            "DRY-RUN MODE: No real orders will be placed. "
            "All MT5 calls are simulated."
        )

    # ── Signal handlers ───────────────────────────────────────────────────────
    signal.signal(signal.SIGINT,  graceful_shutdown)
    signal.signal(signal.SIGTERM, graceful_shutdown)

    # ── Component initialization ──────────────────────────────────────────────
    symbol        = config['trading']['symbol']
    loop_interval = int(bot_cfg.get('loop_interval_sec', 60))

    market_data  = MarketDataManager(config, dry_run=dry_run)
    ai_engine    = AIEngine(config)
    risk_manager = RiskManager(config, dry_run=dry_run)
    executor     = TradeExecutor(config, dry_run=dry_run)
    telegram     = TelegramNotifier(config, dry_run=dry_run)
    tv_analyzer  = TradingViewAnalyzer(config)

    # Register callbacks for Telegram commands
    def get_status_fn():
        acct = risk_manager.get_account_info()
        return build_status(symbol, acct, executor, risk_manager, telegram)

    def close_all_fn():
        return executor.close_all_positions(reason="Telegram /closeall command")

    telegram.register_callbacks(get_status_fn, close_all_fn)

    # ── MT5 Connection ────────────────────────────────────────────────────────
    if not market_data.connect():
        logger.critical("Failed to connect to MT5. Exiting.")
        sys.exit(1)

    # ── Initialize risk session ───────────────────────────────────────────────
    account_info = risk_manager.get_account_info()
    if not account_info:
        logger.critical("Cannot fetch account info. Exiting.")
        market_data.shutdown()
        sys.exit(1)

    balance = account_info['balance']
    risk_manager.initialize_session(balance)

    # ── Start Telegram Bot ────────────────────────────────────────────────────
    telegram.start()
    telegram.notify_startup(
        balance=balance,
        symbol=symbol,
        mode=mode_label,
    )

    logger.info(f"Bot running. Symbol: {symbol} | Balance: ${balance:.2f}")
    logger.info(f"Loop interval: {loop_interval}s | Press Ctrl+C to stop.")

    # ── Daily summary tracker ──────────────────────────────────────────────────
    last_summary_date = None

    # ── MAIN TRADING LOOP ─────────────────────────────────────────────────────
    cycle = 0
    while _bot_running:
        cycle += 1
        cycle_start = time.time()

        try:
            logger.info(f"── Cycle {cycle} | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} ──")

            # --- Check for new day (send daily summary) ---
            today = datetime.now().date()
            if last_summary_date and last_summary_date != today:
                acct = risk_manager.get_account_info() or {}
                day_summary = risk_manager.get_daily_pnl_summary(acct.get('balance', 0))
                day_summary['open_positions'] = executor.count_open_positions()
                telegram.notify_daily_summary(day_summary)
            last_summary_date = today

            # --- Fetch current account info ---
            account_info = risk_manager.get_account_info()
            if not account_info:
                logger.error("Failed to get account info this cycle. Skipping.")
                time.sleep(loop_interval)
                continue

            current_balance = account_info['balance']

            # --- Circuit Breaker & Emergency Stop Checks ---
            risk_result = risk_manager.check_circuit_breakers(account_info)

            if risk_result.get('drawdown_limit_hit'):
                # Emergency: close all & halt permanently
                logger.critical("Max drawdown hit! Closing all positions and halting bot.")
                executor.close_all_positions(reason="Emergency max drawdown stop")
                telegram.notify_emergency_stop(risk_manager.max_drawdown_pct)
                _bot_running = False
                break

            if risk_result.get('daily_limit_hit'):
                # Circuit breaker: no new trades today
                logger.warning("Daily loss limit hit. No new trades will be opened today.")
                telegram.notify_circuit_breaker(
                    reason="Daily loss limit reached",
                    loss_pct=risk_manager.max_daily_loss_pct
                )
                # Still manage existing positions (trailing stops, etc.)

            # --- Manage open positions (trailing stop / breakeven) ---
            market_summary = market_data.get_market_summary()
            if market_summary:
                atr = market_summary.get('atr', 0.0) or 0.0
                if atr > 0:
                    executor.manage_open_positions(atr)

            # --- Decide whether to look for new entries ---
            can_trade = (
                risk_result.get('can_trade', True)
                and not telegram.is_paused
                and not risk_manager.is_emergency_stop_active
                and not risk_manager.is_circuit_breaker_active
            )

            if not can_trade:
                reason = (
                    "Emergency stop"   if risk_manager.is_emergency_stop_active else
                    "Circuit breaker"  if risk_manager.is_circuit_breaker_active else
                    "Paused via Telegram"
                )
                logger.info(f"Skipping new entry this cycle. Reason: {reason}")

            elif market_summary is None:
                logger.warning("No market summary available. Skipping AI analysis.")

            elif executor.count_open_positions() >= config['risk'].get('max_open_positions', 1):
                logger.info(f"Max open positions reached. Skipping new entry.")

            else:
                # --- TradingView Analysis Confluence ---
                tv_result = tv_analyzer.get_market_bias()
                tv_bias = tv_result.get("bias", "WAIT")
                tv_reason = tv_result.get("reason", "")
                logger.info(f"[TradingView] Current Bias: {tv_bias} | Reason: {tv_reason}")

                global _latest_market_status
                _latest_market_status.update({
                    "tv_bias":          tv_bias,
                    "tv_reason":        tv_reason,
                    "tv_bb":            tv_result.get("bb"),
                    "tv_latest_signal": tv_result.get("latest_signal"),
                    "last_price":       tv_analyzer.get_last_price(),
                    "last_update":      datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                })

                # --- AI Decision ---
                decision = ai_engine.get_decision(
                    market_data=market_summary,
                    account_balance=current_balance,
                    dry_run=dry_run,
                )
                _latest_market_status["ai_decision"] = decision

                if decision and decision['action'] in ("BUY", "SELL"):
                    action = decision['action']
                    if action != tv_bias:
                        logger.warning(
                            f"[TV Block] AI suggested {action}, but TradingView "
                            f"Bias is {tv_bias}. Trade blocked. Reason: {tv_reason}"
                        )
                        decision['action'] = "WAIT"
                        decision['reason'] = f"Blocked by TradingView confluence (Bias={tv_bias}): {tv_reason}"
                    else:
                        logger.info(
                            f"[TV Confluence] AI suggested {action} matches "
                            f"TradingView Bias {tv_bias}. Proceeding to order execution."
                        )

                if decision and decision['action'] in ("BUY", "SELL"):
                    action     = decision['action']
                    entry      = decision['entry']
                    sl         = decision['sl']
                    tp         = decision['tp']
                    confidence = decision['confidence']
                    reason     = decision['reason']
                    atr        = market_summary.get('atr') or 0.0

                    # --- Final risk validation ---
                    if not risk_manager.validate_sl_tp(action, entry, sl, tp, atr):
                        logger.warning("SL/TP failed risk validation. Skipping trade.")
                    else:
                        # --- Calculate and normalize lot size ---
                        lot = risk_manager.calculate_lot_size(current_balance, entry, sl)

                        # --- Submit order ---
                        ticket = executor.open_trade(
                            action=action,
                            lot=lot,
                            sl=sl,
                            tp=tp,
                            entry=entry,
                            comment="SmartGambler",
                        )

                        if ticket:
                            telegram.notify_trade_opened(
                                action=action,
                                ticket=ticket,
                                lot=lot,
                                entry=entry,
                                sl=sl,
                                tp=tp,
                                confidence=confidence,
                                reason=reason,
                            )
                        else:
                            logger.error("Order submission failed.")
                            telegram.notify_error(
                                f"Order failed: {action} {lot} lots @ {entry} | "
                                f"SL={sl} | TP={tp}"
                            )

                elif decision and decision['action'] == "WAIT":
                    logger.info(f"AI says WAIT. Reason: {decision.get('reason', 'N/A')}")
                else:
                    logger.info("No actionable decision this cycle.")

            # --- Cycle complete: log status ---
            cycle_elapsed = time.time() - cycle_start
            logger.info(
                f"Cycle {cycle} done in {cycle_elapsed:.1f}s. "
                f"Balance=${current_balance:.2f} | "
                f"Positions={executor.count_open_positions()} | "
                f"Uptime={uptime_str()}"
            )

            # --- Sleep until next cycle ---
            sleep_time = max(0, loop_interval - cycle_elapsed)
            if _bot_running and sleep_time > 0:
                logger.debug(f"Sleeping {sleep_time:.1f}s until next cycle...")
                time.sleep(sleep_time)

        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt received. Shutting down...")
            _bot_running = False

        except Exception as e:
            logger.exception(f"Unhandled exception in main loop (cycle {cycle}): {e}")
            telegram.notify_error(f"Cycle {cycle} error: {str(e)[:200]}")
            time.sleep(loop_interval)  # Back-off before retrying

    # ── Shutdown ──────────────────────────────────────────────────────────────
    logger.info("Bot stopping. Cleaning up...")
    telegram.stop()
    market_data.shutdown()

    # Final status summary
    logger.info("=" * 60)
    logger.info(f"  Smart Gambler Bot STOPPED | Uptime: {uptime_str()}")
    logger.info("=" * 60)

    if account_info:
        final_summary = risk_manager.get_daily_pnl_summary(account_info.get('balance', 0))
        logger.info(
            f"Final P&L: ${final_summary.get('daily_pnl', 0):.2f} "
            f"({final_summary.get('daily_pnl_pct', 0):+.2f}%)"
        )


if __name__ == "__main__":
    main()
