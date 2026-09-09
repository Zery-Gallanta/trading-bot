"""
src/mt5_executor.py
MetaTrader 5 High-Reliability API Bridge.
Handles execution, auto-reconnects, partial position closing, and candle data streaming.
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import MetaTrader5 as mt5
import pandas as pd
import logging
from typing import Dict, Any, Optional, List, Tuple
from datetime import datetime, timezone, timedelta

class MT5Executor:
    """High-reliability execution engine for MT5"""

    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        self.config = config.get("mt5", {})
        self.logger = logger
        self.login = int(self.config.get("login"))
        self.password = self.config.get("password")
        self.server = self.config.get("server")
        self.timeout_ms = int(self.config.get("timeout_ms", 15000))
        self.demo_mode_only = bool(self.config.get("demo_mode_only", True))
        self.connected = False

    def connect(self) -> bool:
        try:
            if mt5.initialize(timeout=self.timeout_ms):
                acct = mt5.account_info()
                if acct is not None and acct.login == self.login:
                    self.connected = True
                    self.logger.info(f"✅ Connected to running MT5 terminal - Account: {acct.login} ({acct.server})")
                    return True

            if mt5.initialize(login=self.login, password=self.password, server=self.server, timeout=self.timeout_ms):
                acct = mt5.account_info()
                if acct is not None:
                    if self.demo_mode_only and acct.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
                        self.logger.error("🚨 SAFETY: Demo mode enforced but connected to real account! Halting.")
                        mt5.shutdown()
                        return False
                    self.connected = True
                    self.logger.info(f"✅ MT5 Initialized successfully - Account: {acct.login} | Balance: ${acct.balance:.2f} {acct.currency}")
                    return True

            self.logger.error(f"❌ MT5 initialization failed: {mt5.last_error()}")
            return False
        except Exception as e:
            self.logger.error(f"❌ Exception connecting to MT5: {e}")
            return False

    def disconnect(self):
        if self.connected:
            mt5.shutdown()
            self.connected = False
            self.logger.info("Disconnected from MT5")

    def ensure_connected(self) -> bool:
        acct = mt5.account_info()
        if acct is None:
            self.logger.warning("⚠️ MT5 connection dropped! Reconnecting...")
            self.connected = False
            return self.connect()
        return True

    def get_rates(self, symbol: str, timeframe: str, count: int = 150) -> Optional[pd.DataFrame]:
        tf_map = {
            "M1": mt5.TIMEFRAME_M1,
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "M30": mt5.TIMEFRAME_M30,
            "H1": mt5.TIMEFRAME_H1,
            "H4": mt5.TIMEFRAME_H4,
            "D1": mt5.TIMEFRAME_D1
        }
        mt5_tf = tf_map.get(timeframe, mt5.TIMEFRAME_M5)
        rates = mt5.copy_rates_from_pos(symbol, mt5_tf, 0, count)
        if rates is None or len(rates) == 0:
            return None

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        df.set_index("time", inplace=True)
        return df

    def get_tick(self, symbol: str) -> Optional[Dict[str, float]]:
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            return None
        return {"bid": float(tick.bid), "ask": float(tick.ask), "time": float(tick.time)}

    def open_market_order(self, symbol: str, action: str, lot: float, sl: float, tp: float, comment: str = "SilverBullet") -> Optional[int]:
        self.ensure_connected()
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            self.logger.error(f"❌ Failed to get tick for {symbol}")
            return None

        order_type = mt5.ORDER_TYPE_BUY if action == "BUY" else mt5.ORDER_TYPE_SELL
        price = tick.ask if action == "BUY" else tick.bid

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": float(lot),
            "type": order_type,
            "price": float(price),
            "sl": float(sl),
            "tp": float(tp),
            "deviation": 20,
            "magic": 202610,
            "comment": comment[:31],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }

        result = mt5.order_send(request)
        if result.retcode != mt5.TRADE_RETCODE_DONE:
            request["type_filling"] = mt5.ORDER_FILLING_FOK
            result = mt5.order_send(request)
            if result.retcode != mt5.TRADE_RETCODE_DONE:
                request["type_filling"] = mt5.ORDER_FILLING_RETURN
                result = mt5.order_send(request)

        if result.retcode == mt5.TRADE_RETCODE_DONE:
            self.logger.info(f"🚀 [EXECUTED] {action} {lot} {symbol} @ {price:.2f} | SL: {sl:.2f} | TP: {tp:.2f} | Ticket: {result.order}")
            return result.order
        else:
            self.logger.error(f"❌ [ORDER FAILED] Retcode: {result.retcode} | Comment: {result.comment}")
            return None

    def modify_position_sl(self, ticket: int, new_sl: float) -> bool:
        pos = self.get_position_by_ticket(ticket)
        if pos is None:
            return False

        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "position": ticket,
            "symbol": pos.symbol,
            "sl": float(new_sl),
            "tp": float(pos.tp),
        }
        res = mt5.order_send(request)
        return res.retcode == mt5.TRADE_RETCODE_DONE

    def close_partial_position(self, ticket: int, volume_to_close: float) -> bool:
        pos = self.get_position_by_ticket(ticket)
        if pos is None:
            return False

        tick = mt5.symbol_info_tick(pos.symbol)
        if tick is None:
            return False

        close_type = mt5.ORDER_TYPE_SELL if pos.type == mt5.POSITION_TYPE_BUY else mt5.ORDER_TYPE_BUY
        price = tick.bid if close_type == mt5.ORDER_TYPE_SELL else tick.ask

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "position": ticket,
            "symbol": pos.symbol,
            "volume": float(volume_to_close),
            "type": close_type,
            "price": float(price),
            "deviation": 20,
            "magic": 202610,
            "comment": "Partial-TP",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": mt5.ORDER_FILLING_IOC,
        }
        res = mt5.order_send(request)
        return res.retcode == mt5.TRADE_RETCODE_DONE

    def get_open_positions(self, symbol: str = None) -> List[Any]:
        self.ensure_connected()
        positions = mt5.positions_get(symbol=symbol) if symbol else mt5.positions_get()
        return list(positions) if positions else []

    def get_position_by_ticket(self, ticket: int) -> Optional[Any]:
        positions = self.get_open_positions()
        for p in positions:
            if p.ticket == ticket:
                return p
        return None

    def get_account_info(self) -> Optional[Any]:
        self.ensure_connected()
        return mt5.account_info()
