"""
core/risk_manager.py

Manages all risk calculations and circuit breakers:
- Daily loss limit (15%)
- Maximum drawdown limit (25%)
- Dynamic lot sizing based on balance & SL distance
- Lot normalization according to MT5 symbol constraints
"""

import math
from datetime import datetime, date
from typing import Optional, Dict, Any

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False

from utils.logger import logger


class RiskManager:
    """
    Centralized risk governance for the Smart Gambler trading bot.
    Enforces daily loss limits, drawdown guards, and correct position sizing.
    """

    def __init__(self, config: Dict[str, Any], dry_run: bool = False):
        """
        Initialize the risk manager.

        Args:
            config: Parsed configuration dictionary.
            dry_run: If True, skip real MT5 queries.
        """
        self.config = config
        self.dry_run = dry_run
        self.symbol = config['trading']['symbol']

        risk_cfg = config.get('risk', {})
        self.risk_per_trade_pct  = float(risk_cfg.get('risk_per_trade_pct', 5.0))
        self.max_daily_loss_pct  = float(risk_cfg.get('max_daily_loss_pct', 15.0))
        self.max_drawdown_pct    = float(risk_cfg.get('max_drawdown_pct', 25.0))
        self.max_sl_atr_mult     = float(risk_cfg.get('max_sl_atr_multiplier', 1.5))
        self.min_rr_ratio        = float(risk_cfg.get('min_rr_ratio', 2.0))

        # Session state
        self._session_start_balance: Optional[float] = None
        self._daily_start_balance: Optional[float] = None
        self._daily_date: Optional[date] = None
        self._circuit_breaker_active: bool = False
        self._emergency_stop_active: bool = False

    # -----------------------------------------------------------------------
    # Balance & Account Info
    # -----------------------------------------------------------------------

    def get_account_info(self) -> Optional[Dict[str, float]]:
        """
        Retrieve current account balance, equity, and margin from MT5.

        Returns:
            Dict with 'balance', 'equity', 'margin', 'free_margin', or mock data.
        """
        if self.dry_run:
            return {
                "balance": 10000.0,
                "equity": 10000.0,
                "margin": 0.0,
                "free_margin": 10000.0,
                "profit": 0.0,
                "currency": "USD",
            }

        if not MT5_AVAILABLE:
            logger.error("MetaTrader5 not available.")
            return None

        info = mt5.account_info()
        if info is None:
            err = mt5.last_error()
            logger.error(f"account_info() returned None. Error: {err}")
            return None

        return {
            "balance":      info.balance,
            "equity":       info.equity,
            "margin":       info.margin,
            "free_margin":  info.margin_free,
            "profit":       info.profit,
            "currency":     info.currency,
        }

    def initialize_session(self, balance: float):
        """
        Record the starting balance for the trading session and reset daily tracking.

        Args:
            balance: Account balance at bot startup.
        """
        self._session_start_balance = balance
        self._reset_daily_tracking(balance)
        logger.info(
            f"Risk session initialized. Start balance: ${balance:.2f} | "
            f"Max daily loss: {self.max_daily_loss_pct}% (${balance * self.max_daily_loss_pct / 100:.2f}) | "
            f"Max drawdown: {self.max_drawdown_pct}% (${balance * self.max_drawdown_pct / 100:.2f})"
        )

    def _reset_daily_tracking(self, balance: float):
        """Reset daily loss tracking for a new trading day."""
        self._daily_start_balance = balance
        self._daily_date = date.today()
        self._circuit_breaker_active = False
        logger.info(f"Daily tracking reset. Day start balance: ${balance:.2f}")

    def _check_new_day(self, current_balance: float):
        """Reset daily counters if a new trading day has started."""
        today = date.today()
        if self._daily_date != today:
            logger.info("New trading day detected. Resetting daily loss counter.")
            self._reset_daily_tracking(current_balance)

    # -----------------------------------------------------------------------
    # Circuit Breakers
    # -----------------------------------------------------------------------

    def check_circuit_breakers(self, account_info: Dict) -> Dict[str, bool]:
        """
        Evaluate all risk circuit breakers against current account state.

        Args:
            account_info: Account data from get_account_info().

        Returns:
            Dict with keys 'daily_limit_hit', 'drawdown_limit_hit', 'can_trade'.
        """
        balance = account_info['balance']
        equity  = account_info['equity']

        self._check_new_day(balance)

        result = {
            "daily_limit_hit":    False,
            "drawdown_limit_hit": False,
            "can_trade":          True,
        }

        # --- Daily Loss Check ---
        if self._daily_start_balance and self._daily_start_balance > 0:
            daily_pnl = balance - self._daily_start_balance
            daily_loss_pct = (daily_pnl / self._daily_start_balance) * 100

            if daily_pnl < 0 and abs(daily_loss_pct) >= self.max_daily_loss_pct:
                logger.warning(
                    f"⚠️ CIRCUIT BREAKER: Daily loss limit reached! "
                    f"Loss: {daily_loss_pct:.2f}% >= limit {self.max_daily_loss_pct}%"
                )
                self._circuit_breaker_active = True
                result['daily_limit_hit'] = True
                result['can_trade'] = False

        # --- Max Drawdown Check ---
        if self._session_start_balance and self._session_start_balance > 0:
            drawdown_pct = ((self._session_start_balance - equity) / self._session_start_balance) * 100

            if drawdown_pct >= self.max_drawdown_pct:
                logger.critical(
                    f"🚨 EMERGENCY STOP: Max drawdown reached! "
                    f"Drawdown: {drawdown_pct:.2f}% >= limit {self.max_drawdown_pct}%"
                )
                self._emergency_stop_active = True
                result['drawdown_limit_hit'] = True
                result['can_trade'] = False

        if result['can_trade']:
            logger.debug(f"Risk checks passed. Balance: ${balance:.2f} | Equity: ${equity:.2f}")

        return result

    @property
    def is_circuit_breaker_active(self) -> bool:
        return self._circuit_breaker_active

    @property
    def is_emergency_stop_active(self) -> bool:
        return self._emergency_stop_active

    def reset_circuit_breaker(self):
        """Manually reset the daily circuit breaker (e.g., via Telegram /resume)."""
        self._circuit_breaker_active = False
        logger.info("Circuit breaker manually reset.")

    # -----------------------------------------------------------------------
    # Position Sizing
    # -----------------------------------------------------------------------

    def _get_symbol_info(self) -> Optional[Any]:
        """Fetch MT5 symbol specification for lot size normalization."""
        if not MT5_AVAILABLE or self.dry_run:
            return None
        info = mt5.symbol_info(self.symbol)
        if info is None:
            err = mt5.last_error()
            logger.error(f"symbol_info('{self.symbol}') failed. Error: {err}")
        return info

    def calculate_lot_size(
        self,
        balance: float,
        entry: float,
        sl: float,
    ) -> float:
        """
        Calculate the appropriate lot size based on risk percentage and SL distance.

        Formula:
            Risk Amount = Balance * risk_per_trade_pct / 100
            SL Distance (pips) = |entry - sl| / pip_size
            Lot = Risk Amount / (SL Distance * pip_value_per_lot)

        For ETHUSD (crypto CFD), 1 lot = 1 ETH typically.

        Args:
            balance: Current account balance.
            entry: Proposed entry price.
            sl: Proposed stop loss price.

        Returns:
            Normalized lot size clamped to MT5 symbol constraints.
        """
        risk_amount = balance * (self.risk_per_trade_pct / 100.0)
        sl_distance = abs(entry - sl)

        if sl_distance <= 0:
            logger.warning("SL distance is zero. Cannot calculate lot size. Defaulting to 0.01.")
            return 0.01

        sym_info = self._get_symbol_info()

        if sym_info is not None:
            # Use MT5 contract size for accurate calculation
            contract_size = sym_info.trade_contract_size  # e.g., 1 for crypto
            pip_value = contract_size  # Simplified: 1 unit movement on 1 lot = contract_size USD (for USD-denominated accounts)
            lot = risk_amount / (sl_distance * pip_value)

            # Normalize to MT5 volume step
            volume_step = sym_info.volume_step
            volume_min  = sym_info.volume_min
            volume_max  = sym_info.volume_max

            lot = math.floor(lot / volume_step) * volume_step
            lot = max(volume_min, min(lot, volume_max))
        else:
            # Fallback: assume 1 lot = 1 ETH, USD account
            lot = risk_amount / sl_distance
            lot = round(lot, 2)
            lot = max(0.01, min(lot, 10.0))

        logger.info(
            f"Lot sizing: Balance=${balance:.2f} | Risk={self.risk_per_trade_pct}% "
            f"(${risk_amount:.2f}) | SL dist={sl_distance:.5f} | Lot={lot:.4f}"
        )
        return lot

    def validate_sl_tp(
        self,
        action: str,
        entry: float,
        sl: float,
        tp: float,
        atr: Optional[float],
    ) -> bool:
        """
        Validate that SL and TP meet strategy constraints.

        Args:
            action: 'BUY' or 'SELL'.
            entry: Entry price.
            sl: Stop loss price.
            tp: Take profit price.
            atr: Current ATR value.

        Returns:
            True if constraints are satisfied, False otherwise.
        """
        sl_dist = abs(entry - sl)
        tp_dist = abs(tp - entry)

        # R:R check
        if sl_dist > 0:
            rr = tp_dist / sl_dist
            if rr < self.min_rr_ratio:
                logger.warning(f"R:R {rr:.2f} < minimum {self.min_rr_ratio}. Rejecting.")
                return False

        # ATR-based max SL check
        if atr and atr > 0:
            max_sl_dist = self.max_sl_atr_mult * atr
            if sl_dist > max_sl_dist:
                logger.warning(
                    f"SL distance {sl_dist:.5f} exceeds max allowed "
                    f"({self.max_sl_atr_mult}x ATR = {max_sl_dist:.5f}). Rejecting."
                )
                return False

        return True

    def get_daily_pnl_summary(self, current_balance: float) -> Dict:
        """Return a summary of today's P&L relative to day-start balance."""
        if not self._daily_start_balance:
            return {"daily_pnl": 0.0, "daily_pnl_pct": 0.0}
        pnl = current_balance - self._daily_start_balance
        pnl_pct = (pnl / self._daily_start_balance) * 100 if self._daily_start_balance else 0.0
        return {
            "day_start_balance": self._daily_start_balance,
            "current_balance":   current_balance,
            "daily_pnl":         round(pnl, 2),
            "daily_pnl_pct":     round(pnl_pct, 2),
        }
