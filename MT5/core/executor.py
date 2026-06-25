"""
core/executor.py

Handles all trade execution through MetaTrader 5:
- Order submission (Buy/Sell market orders)
- Trailing stop and breakeven management
- Emergency close-all functionality
- Detailed error logging via mt5.last_error()
"""

import time
from typing import Optional, Dict, List, Any

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False

from utils.logger import logger


class TradeExecutor:
    """
    Executes and manages trades on MetaTrader 5 with full error handling,
    trailing stop management, and breakeven shifting.
    """

    # MT5 order type constants (defined explicitly for safety if mt5 not installed)
    ORDER_TYPE_BUY  = 0
    ORDER_TYPE_SELL = 1

    TRADE_ACTION_DEAL    = 1
    TRADE_ACTION_SLTP    = 6
    TRADE_ACTION_CLOSE_BY = 10

    ORDER_FILLING_IOC = 1
    ORDER_FILLING_FOK = 0

    def __init__(self, config: Dict[str, Any], dry_run: bool = False):
        """
        Initialize the trade executor.

        Args:
            config: Parsed configuration dictionary.
            dry_run: If True, simulate orders without sending to MT5.
        """
        self.config = config
        self.dry_run = dry_run
        self.symbol = config['trading']['symbol']

        risk_cfg = config.get('risk', {})
        self.breakeven_atr_mult  = float(risk_cfg.get('breakeven_atr_multiplier', 1.0))
        self.trailing_enabled    = bool(risk_cfg.get('trailing_stop_enabled', True))
        self.max_positions       = int(risk_cfg.get('max_open_positions', 1))

        # Update MT5 constants if available
        if MT5_AVAILABLE:
            self.ORDER_TYPE_BUY       = mt5.ORDER_TYPE_BUY
            self.ORDER_TYPE_SELL      = mt5.ORDER_TYPE_SELL
            self.TRADE_ACTION_DEAL    = mt5.TRADE_ACTION_DEAL
            self.TRADE_ACTION_SLTP    = mt5.TRADE_ACTION_SLTP
            self.ORDER_FILLING_IOC    = mt5.ORDER_FILLING_IOC
            self.ORDER_FILLING_FOK    = mt5.ORDER_FILLING_FOK

        # Track positions that have had breakeven set (by ticket)
        self._breakeven_set: set = set()

    # -----------------------------------------------------------------------
    # Symbol Info & Pricing
    # -----------------------------------------------------------------------

    def _get_symbol_info(self) -> Optional[Any]:
        """Retrieve MT5 symbol specification."""
        if not MT5_AVAILABLE:
            return None
        info = mt5.symbol_info(self.symbol)
        if info is None:
            logger.error(f"symbol_info('{self.symbol}') failed. Error: {mt5.last_error()}")
        return info

    def _get_current_price(self, order_type: int) -> Optional[float]:
        """
        Get the current execution price (ask for BUY, bid for SELL).

        Args:
            order_type: MT5 ORDER_TYPE_BUY or ORDER_TYPE_SELL constant.

        Returns:
            Current price or None.
        """
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            logger.error(f"symbol_info_tick('{self.symbol}') failed. Error: {mt5.last_error()}")
            return None
        return tick.ask if order_type == self.ORDER_TYPE_BUY else tick.bid

    def _get_filling_mode(self) -> int:
        """Detect the supported order filling mode for this symbol."""
        sym = self._get_symbol_info()
        if sym is None:
            return self.ORDER_FILLING_IOC
        # Check bit flags: bit 1 = FOK, bit 2 = IOC, bit 3 = Return
        if sym.filling_mode & 1:
            return self.ORDER_FILLING_FOK
        if sym.filling_mode & 2:
            return self.ORDER_FILLING_IOC
        return self.ORDER_FILLING_IOC

    # -----------------------------------------------------------------------
    # Position Queries
    # -----------------------------------------------------------------------

    def get_open_positions(self) -> List[Any]:
        """
        Retrieve all open positions for the configured symbol.

        Returns:
            List of MT5 position objects, or empty list.
        """
        if self.dry_run or not MT5_AVAILABLE:
            return []

        positions = mt5.positions_get(symbol=self.symbol)
        if positions is None:
            err = mt5.last_error()
            if err[0] != 0:  # 0 = no error (just no positions)
                logger.error(f"positions_get() error: {err}")
            return []
        return list(positions)

    def count_open_positions(self) -> int:
        """Return the count of currently open positions for this symbol."""
        return len(self.get_open_positions())

    # -----------------------------------------------------------------------
    # Order Execution
    # -----------------------------------------------------------------------

    def open_trade(
        self,
        action: str,
        lot: float,
        sl: float,
        tp: float,
        entry: float,
        comment: str = "SmartGambler",
    ) -> Optional[int]:
        """
        Submit a market order to MT5.

        Args:
            action: 'BUY' or 'SELL'.
            lot: Volume in lots.
            sl: Stop loss price.
            tp: Take profit price.
            entry: AI-suggested entry price (used for comment/logging; actual fills at market).
            comment: Order comment tag.

        Returns:
            Order ticket number if successful, None otherwise.
        """
        action = action.upper()
        if action not in ("BUY", "SELL"):
            logger.error(f"open_trade() called with invalid action: '{action}'")
            return None

        order_type = self.ORDER_TYPE_BUY if action == "BUY" else self.ORDER_TYPE_SELL

        # --- DRY RUN ---
        if self.dry_run:
            fake_ticket = int(time.time())
            logger.info(
                f"[DRY-RUN] Would open {action} {lot} lots @ ~{entry} | "
                f"SL={sl} | TP={tp} | Fake ticket: {fake_ticket}"
            )
            return fake_ticket

        if not MT5_AVAILABLE:
            logger.error("MT5 not available. Cannot open trade.")
            return None

        # Check open position limit
        if self.count_open_positions() >= self.max_positions:
            logger.warning(
                f"Max open positions ({self.max_positions}) reached. "
                "Skipping new trade."
            )
            return None

        current_price = self._get_current_price(order_type)
        if current_price is None:
            return None

        sym = self._get_symbol_info()
        if sym is None:
            return None

        deviation = 20  # Max price deviation in points

        request = {
            "action":    self.TRADE_ACTION_DEAL,
            "symbol":    self.symbol,
            "volume":    float(lot),
            "type":      order_type,
            "price":     current_price,
            "sl":        float(sl),
            "tp":        float(tp),
            "deviation": deviation,
            "magic":     202601,  # Magic number to identify bot orders
            "comment":   comment,
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._get_filling_mode(),
        }

        logger.info(
            f"Sending order: {action} {lot} lots @ {current_price} | "
            f"SL={sl} | TP={tp} | Symbol={self.symbol}"
        )

        result = mt5.order_send(request)

        if result is None:
            err = mt5.last_error()
            logger.error(f"order_send() returned None. Error: {err}")
            return None

        if result.retcode != mt5.TRADE_RETCODE_DONE:
            logger.error(
                f"Order failed! retcode={result.retcode} | "
                f"comment='{result.comment}' | "
                f"MT5 error: {mt5.last_error()}"
            )
            return None

        logger.info(
            f"✅ Order placed! Ticket={result.order} | "
            f"{action} {lot} lots @ {result.price} | "
            f"SL={sl} | TP={tp}"
        )
        return result.order

    # -----------------------------------------------------------------------
    # Position Management (Trailing Stop & Breakeven)
    # -----------------------------------------------------------------------

    def manage_open_positions(self, atr: float):
        """
        Iterate over open positions and apply trailing stop / breakeven logic.

        Args:
            atr: Current ATR value for the main timeframe.
        """
        if self.dry_run or not MT5_AVAILABLE:
            return

        positions = self.get_open_positions()
        if not positions:
            return

        for pos in positions:
            try:
                self._manage_single_position(pos, atr)
            except Exception as e:
                logger.exception(f"Error managing position {pos.ticket}: {e}")

    def _manage_single_position(self, pos: Any, atr: float):
        """Apply breakeven and trailing stop logic to a single open position."""
        ticket  = pos.ticket
        pos_type = pos.type  # 0=BUY, 1=SELL
        open_price = pos.price_open
        current_sl = pos.sl
        current_tp = pos.tp
        lot = pos.volume

        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            logger.error(f"Cannot get tick for position {ticket}. Skipping.")
            return

        current_price = tick.bid if pos_type == self.ORDER_TYPE_BUY else tick.ask
        breakeven_trigger = self.breakeven_atr_mult * atr

        new_sl = current_sl  # Default: no change

        # --- Breakeven Logic ---
        if ticket not in self._breakeven_set:
            if pos_type == self.ORDER_TYPE_BUY:
                profit_dist = current_price - open_price
                if profit_dist >= breakeven_trigger and current_sl < open_price:
                    new_sl = open_price
                    logger.info(f"Moving ticket {ticket} to breakeven. New SL={new_sl:.5f}")
                    self._breakeven_set.add(ticket)
            else:  # SELL
                profit_dist = open_price - current_price
                if profit_dist >= breakeven_trigger and current_sl > open_price:
                    new_sl = open_price
                    logger.info(f"Moving ticket {ticket} to breakeven. New SL={new_sl:.5f}")
                    self._breakeven_set.add(ticket)

        # --- Trailing Stop Logic (after breakeven is set) ---
        if self.trailing_enabled and ticket in self._breakeven_set:
            trail_distance = atr  # Trail by 1x ATR

            if pos_type == self.ORDER_TYPE_BUY:
                proposed_sl = current_price - trail_distance
                if proposed_sl > current_sl:  # Only move SL up, never down
                    new_sl = proposed_sl
            else:  # SELL
                proposed_sl = current_price + trail_distance
                if proposed_sl < current_sl:  # Only move SL down, never up
                    new_sl = proposed_sl

        # --- Apply SL Modification if Changed ---
        if abs(new_sl - current_sl) > 0.00001:
            self._modify_position_sl(ticket, new_sl, current_tp, pos_type)

    def _modify_position_sl(self, ticket: int, new_sl: float, tp: float, pos_type: int):
        """Send a SLTP modification request for an open position."""
        sym = self._get_symbol_info()
        if sym is None:
            return

        request = {
            "action":   self.TRADE_ACTION_SLTP,
            "position": ticket,
            "symbol":   self.symbol,
            "sl":       round(new_sl, sym.digits),
            "tp":       tp,
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            err = mt5.last_error()
            logger.error(
                f"Failed to modify SL for ticket {ticket}. "
                f"retcode={result.retcode if result else 'None'} | Error: {err}"
            )
        else:
            logger.info(f"✅ SL modified for ticket {ticket}. New SL={new_sl:.5f}")

    # -----------------------------------------------------------------------
    # Close All Positions
    # -----------------------------------------------------------------------

    def close_all_positions(self, reason: str = "Manual close-all") -> int:
        """
        Close all open positions for the configured symbol.

        Args:
            reason: Reason string for logging.

        Returns:
            Number of positions successfully closed.
        """
        if self.dry_run:
            logger.info(f"[DRY-RUN] Would close all positions. Reason: {reason}")
            return 0

        if not MT5_AVAILABLE:
            return 0

        positions = self.get_open_positions()
        if not positions:
            logger.info("No open positions to close.")
            return 0

        logger.warning(f"Closing ALL {len(positions)} positions. Reason: {reason}")
        closed_count = 0

        for pos in positions:
            if self._close_position(pos):
                closed_count += 1
            time.sleep(0.2)  # Brief delay between closes

        logger.info(f"Closed {closed_count}/{len(positions)} positions.")
        return closed_count

    def _close_position(self, pos: Any) -> bool:
        """
        Close a single position by submitting a counter-direction market order.

        Args:
            pos: MT5 position object.

        Returns:
            True if closed successfully, False otherwise.
        """
        pos_type  = pos.type
        close_type = self.ORDER_TYPE_SELL if pos_type == self.ORDER_TYPE_BUY else self.ORDER_TYPE_BUY

        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            logger.error(f"Cannot get tick to close position {pos.ticket}.")
            return False

        close_price = tick.bid if close_type == self.ORDER_TYPE_SELL else tick.ask

        request = {
            "action":    self.TRADE_ACTION_DEAL,
            "symbol":    self.symbol,
            "volume":    pos.volume,
            "type":      close_type,
            "position":  pos.ticket,
            "price":     close_price,
            "deviation": 20,
            "magic":     202601,
            "comment":   "SmartGambler-Close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": self._get_filling_mode(),
        }

        result = mt5.order_send(request)
        if result is None or result.retcode != mt5.TRADE_RETCODE_DONE:
            err = mt5.last_error()
            logger.error(
                f"Failed to close position {pos.ticket}. "
                f"retcode={result.retcode if result else 'None'} | Error: {err}"
            )
            return False

        logger.info(f"✅ Closed position {pos.ticket} @ {close_price:.5f}")
        self._breakeven_set.discard(pos.ticket)
        return True
