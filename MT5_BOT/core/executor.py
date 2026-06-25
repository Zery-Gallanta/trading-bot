"""
core/executor.py

Manages MetaTrader 5 order execution and position lifecycle operations:
  - Submitting market orders (BUY / SELL) with comments encoding SL distance
  - Real-time position tracking and rule enforcement:
    - 50% Partial Close at 1:1 Risk-to-Reward ratio (TP1)
    - Move Stop Loss to Breakeven immediately after partial close
    - Trail the remaining 50% position using 1.0x ATR(14)
  - Emergency close-all
"""

import math
import time
from typing import Any, Dict, List, Optional
import pandas as pd
from utils.logger import logger

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False


class TradeExecutor:
    """
    Handles all trading orders and manages open positions for the SMC strategy.
    """

    MAGIC = 202609   # Magic number for XAU Survival SMC Sniper

    def __init__(self, config: Dict[str, Any], dry_run: bool = False):
        self.config = config
        self.dry_run = dry_run
        self.symbol = config["trading"]["symbol"]

        # Track management state in memory
        self._partially_closed = set()
        self._be_set = set()

        if MT5_AVAILABLE:
            self._BUY          = mt5.ORDER_TYPE_BUY
            self._SELL         = mt5.ORDER_TYPE_SELL
            self._ACTION_DEAL  = mt5.TRADE_ACTION_DEAL
            self._ACTION_SLTP  = mt5.TRADE_ACTION_SLTP
            self._FOK          = mt5.ORDER_FILLING_FOK
            self._IOC          = mt5.ORDER_FILLING_IOC
            self._GTC          = mt5.ORDER_TIME_GTC
            self._DONE         = mt5.TRADE_RETCODE_DONE
        else:
            self._BUY = 0; self._SELL = 1
            self._ACTION_DEAL = 1; self._ACTION_SLTP = 6
            self._FOK = 0; self._IOC = 1; self._GTC = 1; self._DONE = 10009

    # ── Broker Info Helpers ──

    def _sym_info(self) -> Optional[Any]:
        if not MT5_AVAILABLE or self.dry_run:
            return None
        info = mt5.symbol_info(self.symbol)
        if info is None:
            logger.error(f"symbol_info('{self.symbol}'): {mt5.last_error()}")
        return info

    def _tick(self) -> Optional[Any]:
        if not MT5_AVAILABLE or self.dry_run:
            return None
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            logger.error(f"symbol_info_tick('{self.symbol}'): {mt5.last_error()}")
        return tick

    def _filling_mode(self) -> int:
        sym = self._sym_info()
        if sym is None:
            return self._IOC
        return self._FOK if (sym.filling_mode & 1) else self._IOC

    def _exec_price(self, order_type: int) -> Optional[float]:
        tick = self._tick()
        if tick is None:
            return None
        return tick.ask if order_type == self._BUY else tick.bid

    # ── Position Queries ──

    def get_open_positions(self) -> List[Any]:
        if self.dry_run or not MT5_AVAILABLE:
            return []
        pos = mt5.positions_get(symbol=self.symbol)
        if pos is None:
            err = mt5.last_error()
            if err[0] != 0:
                logger.error(f"positions_get() error: {err}")
            return []
        return list(pos)

    def count_open_positions(self) -> int:
        return len(self.get_open_positions())

    # ── Order Dispatcher ──

    def open_trade(
        self, action: str, lot: float, sl: float, tp: float, confluence_score: int
    ) -> Optional[int]:
        """
        Executes a market order, saving the initial SL distance in the order comment.
        """
        action = action.upper()
        if action not in ("BUY", "SELL"):
            logger.error(f"Invalid execution action: {action}")
            return None

        order_type = self._BUY if action == "BUY" else self._SELL

        # Calculate initial SL distance to encode in the position comment
        entry_price = self._exec_price(order_type) if not self.dry_run else 2300.00
        if entry_price is None:
            return None
            
        sl_distance = abs(entry_price - sl)
        comment = f"SMC-{sl_distance:.4f}-Conf{confluence_score}"

        # ── DRY RUN MODE ──
        if self.dry_run:
            fake_ticket = int(time.time())
            print(f"📝 [EXECUTOR] DRY-RUN | {action} {lot} lots | SL={sl:.2f} | TP={tp:.2f} | Score={confluence_score} | Comment={comment}")
            return fake_ticket

        if not MT5_AVAILABLE:
            logger.error("MT5 package missing. Cannot execute trade.")
            return None

        price = self._exec_price(order_type)
        sym = self._sym_info()
        if price is None or sym is None:
            return None

        request = {
            "action":       self._ACTION_DEAL,
            "symbol":       self.symbol,
            "volume":       float(lot),
            "type":         order_type,
            "price":        price,
            "sl":           float(sl),
            "tp":           float(tp),
            "deviation":    15,
            "magic":        self.MAGIC,
            "comment":      comment,
            "type_time":    self._GTC,
            "type_filling": self._filling_mode(),
        }

        print(f"\n🚀 [EXECUTOR] Submitting market order | {action} {lot} lots @ {price:.2f} | SL={sl:.2f} | TP={tp:.2f}")
        result = mt5.order_send(request)

        if result is None or result.retcode != self._DONE:
            retcode = getattr(result, "retcode", "Unknown")
            comment_err = getattr(result, "comment", "No comment")
            err_msg = f"Retcode={retcode} | Comment='{comment_err}' | MT5 error: {mt5.last_error()}"
            logger.error(f"Order FAILED | Action={action} | Lot={lot} | Symbol={self.symbol} | {err_msg}")
            print(f"❌ [EXECUTOR] Order failed! {err_msg}")
            return None

        print(f"✅ [EXECUTOR] Order FILLED | Ticket={result.order} | {action} {lot} lots @ {result.price:.2f} | SL={sl:.2f}")
        logger.info(f"Order FILLED | ticket={result.order} | {action} {lot} @ {result.price:.2f} | SL={sl:.2f}")
        return result.order

    # ── Position Lifecycles & Management ──

    def manage_open_positions(self, atr: float):
        """
        Iterates over all active positions and applies partial close, breakeven, and trailing stop rules.
        """
        positions = self.get_open_positions()
        for pos in positions:
            self._manage_position(pos, atr)

    def _manage_position(self, pos: Any, atr: float):
        ticket     = pos.ticket
        pos_type   = pos.type  # 0=BUY, 1=SELL
        open_price = pos.price_open
        current_sl = pos.sl
        current_tp = pos.tp

        # Fetch latest ticks
        tick = self._tick()
        if tick is None:
            # Fallback for dry-run
            current_price = open_price
            spread = 0.40
        else:
            current_price = tick.bid if pos_type == 0 else tick.ask
            spread = tick.ask - tick.bid

        # Parse initial SL distance from position comment
        comment = getattr(pos, "comment", "")
        sl_distance = 0.0
        if "SMC-" in comment:
            try:
                sl_distance = float(comment.split("SMC-")[1].split("-")[0])
            except Exception:
                sl_distance = abs(open_price - current_sl)
        else:
            sl_distance = abs(open_price - current_sl)

        if sl_distance <= 0:
            return

        tp1_target = open_price + sl_distance if pos_type == 0 else open_price - sl_distance
        new_sl = current_sl

        # ── 1. 50% Partial Close & Breakeven Trigger (TP1 at 1:1 RR) ──
        if ticket not in self._partially_closed:
            is_tp1_reached = False
            if pos_type == 0 and current_price >= tp1_target:
                is_tp1_reached = True
            elif pos_type == 1 and current_price <= tp1_target:
                is_tp1_reached = True

            if is_tp1_reached:
                print(f"🎯 [EXECUTOR] TP1 reached (1:1 RR). Triggering 50% partial close.")
                sym = self._sym_info()
                if sym is not None:
                    step = sym.volume_step
                    min_v = sym.volume_min
                    half_lot = pos.volume / 2.0
                    half_lot = math.floor(half_lot / step) * step
                    
                    if half_lot >= min_v:
                        if self._partial_close_one(pos, half_lot):
                            self._partially_closed.add(ticket)
                    else:
                        logger.warning(f"Position volume {pos.volume} too small to partition.")
                        self._partially_closed.add(ticket)  # skip to BE directly
                elif self.dry_run:
                    self._partially_closed.add(ticket)

                # Set Stop Loss to Breakeven (entry price)
                new_sl = open_price
                self._be_set.add(ticket)
                print(f"   📌 [EXECUTOR] Stop Loss moved to Breakeven | ticket={ticket} | SL→{new_sl:.2f}")
                logger.info(f"SL moved to Breakeven | ticket={ticket} | SL={new_sl:.2f}")

        # ── 2. Trailing Stop (After partial close has been completed) ──
        # Trailing buffer is 1.0x ATR(14)
        if ticket in self._be_set:
            if pos_type == 0:  # BUY
                proposed = current_price - atr
                if proposed > current_sl:
                    new_sl = proposed
            else:  # SELL
                proposed = current_price + atr
                if proposed < current_sl:
                    new_sl = proposed

        # ── 3. Apply Stop Loss Update ──
        if abs(new_sl - current_sl) > 1e-5:
            # Enforce minimum distance from market price (1.05x spread) to avoid invalid stops
            min_dist = spread * 1.05
            if pos_type == 0:
                if (current_price - new_sl) < min_dist:
                    new_sl = current_sl
            else:
                if (new_sl - current_price) < min_dist:
                    new_sl = current_sl

            if abs(new_sl - current_sl) > 1e-5:
                self._set_sl_tp(ticket, new_sl, current_tp)

    def _set_sl_tp(self, ticket: int, sl: float, tp: float):
        if self.dry_run:
            print(f"📝 [EXECUTOR] DRY-RUN | Modifying position #{ticket} | SL→{sl:.2f} | TP→{tp:.2f}")
            return True

        request = {
            "action":      self._ACTION_SLTP,
            "position":    ticket,
            "symbol":      self.symbol,
            "sl":          float(sl),
            "tp":          float(tp),
        }
        result = mt5.order_send(request)
        if result is None or result.retcode != self._DONE:
            retcode = getattr(result, "retcode", "Unknown")
            comment = getattr(result, "comment", "No comment")
            logger.error(f"SL/TP modification failed | ticket={ticket} | Retcode={retcode} | Comment='{comment}'")
            return False
        logger.info(f"Position SL/TP modified | ticket={ticket} | SL={sl:.2f} | TP={tp:.2f}")
        return True

    def close_all_positions(self, reason: str = "Manual Close") -> int:
        """Closes all open positions immediately."""
        positions = self.get_open_positions()
        count = 0
        for pos in positions:
            if self._close_one(pos):
                count += 1
        if count > 0:
            print(f"🚨 [EXECUTOR] Emergency close complete. Closed {count} positions. Reason: {reason}")
        return count

    def _close_one(self, pos: Any) -> bool:
        if self.dry_run:
            print(f"📝 [EXECUTOR] DRY-RUN | Closing position #{pos.ticket} | volume={pos.volume}")
            return True

        order_type = self._SELL if pos.type == 0 else self._BUY
        price = self._exec_price(order_type)
        if price is None:
            return False

        request = {
            "action":       self._ACTION_DEAL,
            "symbol":       self.symbol,
            "volume":       pos.volume,
            "type":         order_type,
            "position":     pos.ticket,
            "price":        price,
            "deviation":    15,
            "magic":        self.MAGIC,
            "comment":      "SMC-Close",
            "type_time":    self._GTC,
            "type_filling": self._filling_mode(),
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != self._DONE:
            retcode = getattr(result, "retcode", "Unknown")
            comment = getattr(result, "comment", "No comment")
            logger.error(f"Position close failed | ticket={pos.ticket} | Retcode={retcode} | Comment='{comment}'")
            return False
        logger.info(f"Position closed successfully | ticket={pos.ticket} | volume={pos.volume}")
        return True

    def _partial_close_one(self, pos: Any, volume: float) -> bool:
        if self.dry_run:
            print(f"📝 [EXECUTOR] DRY-RUN | Partially closing position #{pos.ticket} | volume={volume}")
            return True

        order_type = self._SELL if pos.type == 0 else self._BUY
        price = self._exec_price(order_type)
        if price is None:
            return False

        request = {
            "action":       self._ACTION_DEAL,
            "symbol":       self.symbol,
            "volume":       float(volume),
            "type":         order_type,
            "position":     pos.ticket,
            "price":        price,
            "deviation":    15,
            "magic":        self.MAGIC,
            "comment":      "SMC-PartialClose",
            "type_time":    self._GTC,
            "type_filling": self._filling_mode(),
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != self._DONE:
            retcode = getattr(result, "retcode", "Unknown")
            comment = getattr(result, "comment", "No comment")
            logger.error(f"Partial close failed | ticket={pos.ticket} | volume={volume} | Retcode={retcode} | Comment='{comment}'")
            return False
        logger.info(f"Position partially closed | ticket={pos.ticket} | closed_vol={volume} | remaining={pos.volume - volume}")
        return True
