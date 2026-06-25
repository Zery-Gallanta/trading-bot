"""
core/risk_manager.py

Risk governance engine for XAU Survival SMC Sniper.
Optimized for a $10 micro account with extreme survival constraints:
  - Fixed $0.50 risk per trade
  - Max $1.50 daily loss limit
  - Max $5.00 SL distance limit
  - Minimum lot size 0.01, skip if calculated lot is less
  - Enforce SL buffer of 1.5x current spread
"""

import math
from datetime import date, datetime
from typing import Dict, Any, Optional, Tuple
from utils.logger import logger

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False


class RiskManager:
    """
    Enforces the $10 micro account survival limits and computes contract sizing.
    """

    def __init__(self, config: Dict[str, Any], dry_run: bool = False):
        self.config = config
        self.dry_run = dry_run
        self.symbol = config["trading"]["symbol"]

        risk_cfg = config.get("risk", {})
        self.fixed_risk_amount   = float(risk_cfg.get("fixed_risk_amount", 0.50))
        self.max_daily_loss_usd  = float(risk_cfg.get("max_daily_loss_usd", 1.50))
        self.max_sl_distance_usd = float(risk_cfg.get("max_sl_distance_usd", 5.00))
        self.min_lot_size        = float(risk_cfg.get("min_lot_size", 0.01))
        self.max_lot_size        = float(risk_cfg.get("max_lot_size", 0.10))
        self.sl_spread_multiplier = float(risk_cfg.get("sl_buffer_spread_multiplier", 1.5))
        self.max_risk_pct_cap    = float(risk_cfg.get("max_risk_pct_cap", 15.0))

        # ── Session State ──
        self._daily_start_balance: Optional[float] = None
        self._daily_date:          Optional[date]  = None
        self._circuit_breaker:     bool = False

    # ── Account Info ──

    def get_account_info(self) -> Optional[Dict[str, float]]:
        if self.dry_run:
            return {
                "balance":     10.0,
                "equity":      10.0,
                "margin":      0.0,
                "free_margin": 10.0,
                "profit":      0.0,
                "currency":    "USD",
            }

        if not MT5_AVAILABLE:
            logger.error("MT5 package not available.")
            return None

        info = mt5.account_info()
        if info is None:
            logger.error(f"account_info() failed: {mt5.last_error()}")
            return None

        return {
            "balance":     info.balance,
            "equity":      info.equity,
            "margin":      info.margin,
            "free_margin": info.margin_free,
            "profit":      info.profit,
            "currency":    info.currency,
        }

    # ── Session Logic ──

    def initialize_session(self, balance: float):
        self._daily_start_balance = balance
        self._daily_date          = date.today()
        self._circuit_breaker     = False
        print(f"💼 [RISK] Session initialized | Balance=${balance:,.2f} | Max daily loss=${self.max_daily_loss_usd:.2f}")
        logger.info(f"Risk session started | balance={balance:.2f} | max_daily_loss={self.max_daily_loss_usd:.2f}")

    def _check_new_day(self, balance: float):
        if self._daily_date and self._daily_date != date.today():
            logger.info("New trading day detected — resetting daily limits.")
            self._daily_start_balance = balance
            self._daily_date          = date.today()
            self._circuit_breaker     = False

    def check_circuit_breakers(self, account: Dict[str, float]) -> bool:
        """
        Checks if the daily loss limit ($1.50) is reached.
        Returns True if trading is blocked.
        """
        balance = account["balance"]
        self._check_new_day(balance)

        if self._daily_start_balance and self._daily_start_balance > 0:
            daily_pnl = balance - self._daily_start_balance
            if daily_pnl < 0 and abs(daily_pnl) >= self.max_daily_loss_usd:
                print(f"⚠️  [RISK] CIRCUIT BREAKER — Daily loss ${abs(daily_pnl):.2f} >= limit ${self.max_daily_loss_usd:.2f}. Trading stopped.")
                logger.warning(f"CIRCUIT BREAKER ACTIVE | daily_pnl={daily_pnl:.2f} | limit={self.max_daily_loss_usd:.2f}")
                self._circuit_breaker = True
                return True

        return self._circuit_breaker

    @property
    def is_circuit_breaker_active(self) -> bool:
        return self._circuit_breaker

    def reset_circuit_breaker(self):
        self._circuit_breaker = False
        logger.info("Circuit breaker reset manually.")

    # ── Dynamic SL/TP and Lot Calculation ──

    def _get_symbol_info(self) -> Optional[Any]:
        if not MT5_AVAILABLE or self.dry_run:
            return None
        info = mt5.symbol_info(self.symbol)
        if info is None:
            logger.error(f"symbol_info('{self.symbol}') failed: {mt5.last_error()}")
        return info

    def calculate_sl_and_tp(
        self, action: str, entry_price: float, sl_structure: float, atr: float, spread: float
    ) -> Tuple[float, float, float]:
        """
        Calculates SL and TP levels:
          - SL incorporates the spread buffer: SL = structure +/- (spread * 1.5)
          - TP1 is at 1:1 Risk-to-Reward ratio
          - TP2 is at 2:1 Risk-to-Reward ratio
        Returns: (sl_price, tp1_price, tp2_price)
        """
        sym = self._get_symbol_info()
        digits = sym.digits if sym is not None else 2

        # Enforce minimum spread buffer for Stop Loss
        sl_buffer = spread * self.sl_spread_multiplier

        if action == "BUY":
            sl_price = sl_structure - sl_buffer
            # Ensure SL is below entry
            if sl_price >= entry_price:
                sl_price = entry_price - (spread * 1.5)
        else: # SELL
            sl_price = sl_structure + sl_buffer
            # Ensure SL is above entry
            if sl_price <= entry_price:
                sl_price = entry_price + (spread * 1.5)

        sl_distance = abs(entry_price - sl_price)

        # TP1 is 1:1 RR, TP2 is 2:1 RR
        if action == "BUY":
            tp1_price = entry_price + sl_distance
            tp2_price = entry_price + (2.0 * sl_distance)
        else:
            tp1_price = entry_price - sl_distance
            tp2_price = entry_price - (2.0 * sl_distance)

        return round(sl_price, digits), round(tp1_price, digits), round(tp2_price, digits)

    def calculate_lot_size(
        self, balance: float, entry: float, sl: float
    ) -> Tuple[Optional[float], float, float]:
        """
        Performs survival lot sizing:
          - Formula: Lot = Fixed_Risk_Amount / (SL_Distance_Points * Tick_Value)
          - Skip trade if calculated lot < 0.01
          - Skip trade if SL distance > $5.00
          - Skip trade if risk at 0.01 lot exceeds 15% of account balance
        Returns: (lot_size, sl_distance_price, risk_amount)
        """
        sl_distance = abs(entry - sl)

        # 1. Check max SL distance limit ($5.00)
        if sl_distance > self.max_sl_distance_usd:
            print(f"⛔ [RISK] SL too wide: ${sl_distance:.2f} > ${self.max_sl_distance_usd:.2f}. SKIP TRADE.")
            logger.warning(f"Trade skipped: SL distance {sl_distance:.2f} exceeds limit {self.max_sl_distance_usd:.2f}")
            return None, sl_distance, 0.0

        # Retrieve broker contract sizing metrics
        sym = self._get_symbol_info()
        if sym is not None:
            point = sym.point
            tick_size = sym.trade_tick_size
            tick_value = sym.trade_tick_value  # P&L per standard lot per tick
            
            if point <= 0 or tick_size <= 0 or tick_value <= 0:
                # Default back to standard Gold metrics if broker values are zero
                point_value = 100.0
            else:
                point_value = tick_value / tick_size
        else:
            # Gold default fallback: contract size = 100
            point_value = 100.0

        # Calculated lot size using dynamic points formula
        # sl_distance * point_value is the risk per standard lot (1.0 lot)
        risk_per_lot = sl_distance * point_value
        calculated_lot = self.fixed_risk_amount / risk_per_lot if risk_per_lot > 0 else 0.0

        # 2. Check if calculated lot < 0.01 (minimum lot size)
        # If the SL distance is wider than $0.50, the calculated lot size to maintain exactly $0.50 risk
        # will drop below 0.01.
        if calculated_lot < self.min_lot_size:
            # Check the actual risk at 0.01 lot size:
            actual_risk = self.min_lot_size * risk_per_lot
            max_allowed_risk = balance * (self.max_risk_pct_cap / 100.0)
            
            # If the actual risk at 0.01 lot exceeds our maximum risk cap (15% of account = $1.50)
            if actual_risk > max_allowed_risk:
                print(f"⛔ [RISK] Risk at minimum lot: ${actual_risk:.2f} > max cap ${max_allowed_risk:.2f} (15%). SKIP TRADE.")
                logger.warning(f"Trade skipped: Risk at min lot size {actual_risk:.2f} exceeds cap {max_allowed_risk:.2f}")
                return None, sl_distance, actual_risk
            
            # If it is within 15% cap, we can enter with 0.01 lot (survival buffer)
            lot = self.min_lot_size
            risk_amount = actual_risk
            print(f"⚠️  [RISK] SL is wider than $0.50. Using min lot 0.01 | Risk: ${risk_amount:.2f}")
        else:
            # Standard sizing, normalized to broker steps
            step = sym.volume_step if sym is not None else 0.01
            lot = math.floor(calculated_lot / step) * step
            lot = min(lot, self.max_lot_size)
            risk_amount = lot * risk_per_lot

        return lot, sl_distance, risk_amount

    # ── Reporting & Circuit Breaker checks ──

    def get_daily_summary(self, current_balance: float) -> Dict:
        """Return a P&L summary dict for the current day."""
        if not self._daily_start_balance:
            return {"daily_pnl": 0.0, "daily_pnl_pct": 0.0, "day_start_balance": 0.0}

        pnl     = current_balance - self._daily_start_balance
        pnl_pct = (pnl / self._daily_start_balance) * 100 if self._daily_start_balance else 0.0

        return {
            "day_start_balance": round(self._daily_start_balance, 2),
            "current_balance":   round(current_balance, 2),
            "daily_pnl":         round(pnl, 2),
            "daily_pnl_pct":     round(pnl_pct, 2),
        }

    def check_circuit_breaker(self, current_balance: float, start_balance: float) -> bool:
        """Check daily loss circuit breaker status. Returns True if blocked."""
        if start_balance <= 0:
            return False
        daily_loss_usd = start_balance - current_balance
        if daily_loss_usd >= self.max_daily_loss_usd:
            self._circuit_breaker = True
            return True
        return False

    def check_min_balance(self, balance: float) -> bool:
        """Safety check: don't trade if balance too low (e.g. less than fixed risk amount)"""
        if balance < self.fixed_risk_amount:
            logger.warning(f"Safety balance trigger | balance={balance:.2f} < min={self.fixed_risk_amount:.2f}")
            return False
        return True
