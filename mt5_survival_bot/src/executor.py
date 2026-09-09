"""
src/executor.py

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
import logging
from typing import Any, Dict, List, Optional

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False

logger = logging.getLogger("TradeExecutor")

class TradeExecutor:
    """
    Handles all trading orders and manages open positions for the SMC strategy (Multi-Asset).
    """

    MAGIC = 202609   # Magic number for SMC Sniper

    def __init__(self, config: Dict[str, Any], dry_run: bool = False):
        self.config = config
        self.dry_run = dry_run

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

    def _sym_info(self, symbol: str) -> Optional[Any]:
        if not MT5_AVAILABLE or self.dry_run:
            return None
        info = mt5.symbol_info(symbol)
        if info is None:
            logger.error(f"symbol_info('{symbol}'): {mt5.last_error()}")
        return info

    def _tick(self, symbol: str) -> Optional[Any]:
        if not MT5_AVAILABLE or self.dry_run:
            return None
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            logger.error(f"symbol_info_tick('{symbol}'): {mt5.last_error()}")
        return tick

    def _filling_mode(self, symbol: str) -> int:
        sym = self._sym_info(symbol)
        if sym is None:
            return self._IOC
        return self._FOK if (sym.filling_mode & 1) else self._IOC

    def _exec_price(self, symbol: str, order_type: int) -> Optional[float]:
        tick = self._tick(symbol)
        if tick is None:
            return None
        return tick.ask if order_type == self._BUY else tick.bid

    # ── Position Queries ──

    def get_open_positions(self, symbol: Optional[str] = None) -> List[Any]:
        if self.dry_run or not MT5_AVAILABLE:
            return []
        if symbol:
            pos = mt5.positions_get(symbol=symbol)
        else:
            pos = mt5.positions_get()
        if pos is None:
            err = mt5.last_error()
            if err[0] != 0:
                logger.error(f"positions_get() error: {err}")
            return []
        # Filter by MAGIC number
        return [p for p in pos if getattr(p, "magic", 0) == self.MAGIC]

    def count_open_positions(self, symbol: Optional[str] = None) -> int:
        return len(self.get_open_positions(symbol))

    # ── Order Dispatcher ──

    def open_trade(
        self, symbol: str, action: str, lot: float, sl: float, tp: float, confluence_score: int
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
        entry_price = self._exec_price(symbol, order_type) if not self.dry_run else 1000.00
        if entry_price is None:
            return None
            
        sl_distance = abs(entry_price - sl)
        comment = f"SMC-{sl_distance:.4f}-Conf{confluence_score}"

        # ── DRY RUN MODE ──
        if self.dry_run:
            fake_ticket = int(time.time())
            print(f"📝 [EXECUTOR] DRY-RUN | {symbol} | {action} {lot} lots | SL={sl:.4f} | TP={tp:.4f} | Score={confluence_score} | Comment={comment}")
            return fake_ticket

        if not MT5_AVAILABLE:
            logger.error("MT5 package missing. Cannot execute trade.")
            return None

        price = self._exec_price(symbol, order_type)
        sym = self._sym_info(symbol)
        if price is None or sym is None:
            return None

        request = {
            "action":       self._ACTION_DEAL,
            "symbol":       symbol,
            "volume":       float(lot),
            "type":         order_type,
            "price":        price,
            "sl":           float(sl),
            "tp":           float(tp),
            "deviation":    15,
            "magic":        self.MAGIC,
            "comment":      comment,
            "type_time":    self._GTC,
            "type_filling": self._filling_mode(symbol),
        }

        print(f"\n🚀 [EXECUTOR] Submitting market order | {symbol} | {action} {lot} lots @ {price:.4f} | SL={sl:.4f} | TP={tp:.4f}")
        result = mt5.order_send(request)

        if result is None or result.retcode != self._DONE:
            retcode = getattr(result, "retcode", "Unknown")
            comment_err = getattr(result, "comment", "No comment")
            err_msg = f"Retcode={retcode} | Comment='{comment_err}' | MT5 error: {mt5.last_error()}"
            logger.error(f"Order FAILED | Action={action} | Lot={lot} | Symbol={symbol} | {err_msg}")
            print(f"❌ [EXECUTOR] Order failed! {err_msg}")
            return None

        print(f"✅ [EXECUTOR] Order FILLED | Ticket={result.order} | {symbol} | {action} {lot} lots @ {result.price:.4f} | SL={sl:.4f}")
        logger.info(f"Order FILLED | ticket={result.order} | {symbol} | {action} {lot} @ {result.price:.4f} | SL={sl:.4f}")
        return result.order

    # ── Position Lifecycles & Management ──

    def manage_open_positions(
        self, 
        symbol: str, 
        atr: float, 
        h4_trend: str = "WAIT", 
        h1_trend: str = "WAIT", 
        m1_trend: str = "WAIT"
    ):
        """
        Iterates over active positions for a symbol and applies rules.
        """
        positions = self.get_open_positions(symbol)
        for pos in positions:
            self._manage_position(pos, atr, h4_trend, h1_trend, m1_trend)

    def _manage_position(
        self, 
        pos: Any, 
        atr: float, 
        h4_trend: str = "WAIT", 
        h1_trend: str = "WAIT", 
        m1_trend: str = "WAIT"
    ):
        ticket     = pos.ticket
        symbol     = pos.symbol
        pos_type   = pos.type  # 0=BUY, 1=SELL
        open_price = pos.price_open
        current_sl = pos.sl
        current_tp = pos.tp

        # Fetch latest ticks
        tick = self._tick(symbol)
        if tick is None:
            current_price = open_price
            spread = 0.0001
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

        # ── 1. 50% Partial Close & Breakeven Trigger (Bypassed to allow full TP2 run without premature cuts) ──
        if False:  # Disabling partial close and breakeven adjustment
            if ticket not in self._partially_closed:
                is_tp1_reached = False
                if pos_type == 0 and current_price >= tp1_target:
                    is_tp1_reached = True
                elif pos_type == 1 and current_price <= tp1_target:
                    is_tp1_reached = True

                if is_tp1_reached:
                    if self.config.get("scalping_mode_enabled", False):
                        print(f"🎯 [EXECUTOR] {symbol} TP1 reached (1:1 RR) in SCALPING MODE. Closing entire position.")
                        if self._close_one(pos):
                            return

                    print(f"🎯 [EXECUTOR] {symbol} TP1 reached (1:1 RR). Triggering 50% partial close.")
                    sym = self._sym_info(symbol)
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

                    # Set Stop Loss to Secure Breakeven (entry price + small cushion to cover cost/spread)
                    secure_offset = 0.2 * atr
                    new_sl = open_price + secure_offset if pos_type == 0 else open_price - secure_offset
                    self._be_set.add(ticket)
                    print(f"   📌 [EXECUTOR] Stop Loss moved to Secure Breakeven | {symbol} | ticket={ticket} | SL→{new_sl:.4f}")
                    logger.info(f"SL moved to Secure Breakeven | ticket={ticket} | SL={new_sl:.4f}")



        # ── 1.5. Trend Reversal Early Close on Spike (Bypassed to allow 1:2 RR to run fully) ──
        is_trend_reversed = False
        if False:  # Disabling early close to let TP2 hit fully
            if pos_type == 0:  # BUY Position
                if m1_trend == "BEARISH":
                    is_trend_reversed = True
            else:  # SELL Position
                if m1_trend == "BULLISH":
                    is_trend_reversed = True

            if is_trend_reversed:
                # Posisikan exit threshold sedikit di zona hijau (profit)
                # BUY: entry + 0.05*ATR | SELL: entry - 0.05*ATR
                exit_threshold = open_price + (0.05 * atr) if pos_type == 0 else open_price - (0.05 * atr)
                can_early_close = False
                if pos_type == 0 and current_price >= exit_threshold:  # BUY position is in profit
                    can_early_close = True
                elif pos_type == 1 and current_price <= exit_threshold:  # SELL position is in profit
                    can_early_close = True

                if can_early_close:
                    pnl = pos.profit
                    print(f"🔄 [EXECUTOR] Trend reversal confirmed for {symbol} (#{ticket}). Spike to Profit/BE reached (PnL: ${pnl:+.2f}). Closing early to protect capital.")
                    logger.info(f"Trend reversal early close on spike | ticket={ticket} | PnL=${pnl:+.2f}")
                    if self._close_one(pos):
                        return  # Position closed, exit further management

        # ── 2. Trailing Stop (Bypassed to prevent tight premature stop-outs on M1 noise) ──
        if False:
            in_profit_buy  = (pos_type == 0 and current_price > (open_price + 0.5 * atr))
            in_profit_sell = (pos_type == 1 and current_price < (open_price - 0.5 * atr))
            
            if ticket in self._be_set or in_profit_buy or in_profit_sell:
                if pos_type == 0:  # BUY
                    proposed = current_price - (1.0 * atr)
                    if proposed > current_sl:
                        new_sl = proposed
                else:  # SELL
                    proposed = current_price + (1.0 * atr)
                    if proposed < current_sl:
                        new_sl = proposed

        # ── 3. Apply Stop Loss Update ──
        if abs(new_sl - current_sl) > 1e-5:
            min_dist = spread * 1.05
            if pos_type == 0:
                if (current_price - new_sl) < min_dist:
                    new_sl = current_sl
            else:
                if (new_sl - current_price) < min_dist:
                    new_sl = current_sl

            if abs(new_sl - current_sl) > 1e-5:
                self._set_sl_tp(symbol, ticket, new_sl, current_tp)

    def _set_sl_tp(self, symbol: str, ticket: int, sl: float, tp: float):
        if self.dry_run:
            print(f"📝 [EXECUTOR] DRY-RUN | Modify position #{ticket} | SL→{sl:.4f} | TP→{tp:.4f}")
            return True

        request = {
            "action":      self._ACTION_SLTP,
            "position":    ticket,
            "symbol":      symbol,
            "sl":          float(sl),
            "tp":          float(tp),
        }
        result = mt5.order_send(request)
        if result is None or result.retcode != self._DONE:
            retcode = getattr(result, "retcode", "Unknown")
            comment = getattr(result, "comment", "No comment")
            logger.error(f"SL/TP modification failed | ticket={ticket} | Retcode={retcode} | Comment='{comment}'")
            return False
        logger.info(f"Position SL/TP modified | ticket={ticket} | SL={sl:.4f} | TP={tp:.4f}")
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
        price = self._exec_price(pos.symbol, order_type)
        if price is None:
            return False

        request = {
            "action":       self._ACTION_DEAL,
            "symbol":       pos.symbol,
            "volume":       pos.volume,
            "type":         order_type,
            "position":     pos.ticket,
            "price":        price,
            "deviation":    15,
            "magic":        self.MAGIC,
            "comment":      "SMC-Close",
            "type_time":    self._GTC,
            "type_filling": self._filling_mode(pos.symbol),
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
        price = self._exec_price(pos.symbol, order_type)
        if price is None:
            return False

        request = {
            "action":       self._ACTION_DEAL,
            "symbol":       pos.symbol,
            "volume":       float(volume),
            "type":         order_type,
            "position":     pos.ticket,
            "price":        price,
            "deviation":    15,
            "magic":        self.MAGIC,
            "comment":      "SMC-PartialClose",
            "type_time":    self._GTC,
            "type_filling": self._filling_mode(pos.symbol),
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != self._DONE:
            retcode = getattr(result, "retcode", "Unknown")
            comment = getattr(result, "comment", "No comment")
            logger.error(f"Partial close failed | ticket={pos.ticket} | volume={volume} | Retcode={retcode} | Comment='{comment}'")
            return False
        logger.info(f"Position partially closed | ticket={pos.ticket} | closed_vol={volume} | remaining={pos.volume - volume}")
        return True
