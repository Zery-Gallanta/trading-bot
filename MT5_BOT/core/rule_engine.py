"""
core/rule_engine.py

Pure, deterministic rule-based signal engine — the "brain" of the bot.
No LLM, no HTTP calls. Evaluates three independent setups every cycle
and returns a single consolidated signal.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SETUP 1 — Bollinger Mean Reversion (Counter-Trend)
  BUY  : M15 close ≤ BB_lower  AND M15 RSI < rsi_os  AND H1 close > H1 EMA_trend
  SELL : M15 close ≥ BB_upper  AND M15 RSI > rsi_ob  AND H1 close < H1 EMA_trend

SETUP 2 — EMA Crossover (Trend Following)
  BUY  : EMA_fast crosses ABOVE EMA_slow  AND M15 RSI > rsi_bull
  SELL : EMA_fast crosses BELOW EMA_slow  AND M15 RSI < rsi_bear

SETUP 3 — Breakout (Momentum)
  BUY  : M15 close > roll_high(20)  AND volume > avg_volume
  SELL : M15 close < roll_low(20)   AND volume > avg_volume

Priority: Setup 1 > Setup 2 > Setup 3.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
"""

from typing import Dict, Any, Optional

import pandas as pd

from utils.logger import logger

# ── Return-value sentinel ──────────────────────────────────────
WAIT_SIGNAL: Dict[str, Any] = {
    "action":     "WAIT",
    "setup":      None,
    "confidence": 0,
    "reason":     "No setup conditions met.",
    "mode":       "MACRO",
}


def _wait(reason: str) -> Dict[str, Any]:
    return {"action": "WAIT", "setup": None, "confidence": 0, "reason": reason, "mode": "MACRO"}


def _signal(action: str, setup: int, confidence: int, reason: str, mode: str = "MACRO") -> Dict[str, Any]:
    return {
        "action":     action.upper(),
        "setup":      setup,
        "confidence": confidence,
        "reason":     reason,
        "mode":       mode,
    }


class RuleEngine:
    """
    Stateless rule evaluator.  Call `evaluate(data)` each cycle with the
    dict returned by `MarketDataManager.get_processed_data()`.
    """

    def __init__(self, config: Dict[str, Any]):
        ind = config.get("indicators", {})
        self.rsi_os    = float(ind.get("rsi_os",   40))   # oversold  threshold
        self.rsi_ob    = float(ind.get("rsi_ob",   60))   # overbought threshold
        self.rsi_bull  = float(ind.get("rsi_bull", 50))   # bullish bias (Setup 2 BUY)
        self.rsi_bear  = float(ind.get("rsi_bear", 50))   # bearish bias (Setup 2 SELL)
        self.breakout_lookback = int(ind.get("breakout_lookback", 20))
        
        trading = config.get("trading", {})
        self.use_trend_filter = trading.get("use_trend_filter", True)
        self.tf_main_str      = trading.get("timeframe_main", "M5")
        self.tf_trend_str     = trading.get("timeframe_trend", "H1")
        self.setup1_enabled   = bool(trading.get("setup1_enabled", True))
        self.setup2_enabled   = bool(trading.get("setup2_enabled", True))
        self.setup3_enabled   = bool(trading.get("setup3_enabled", True))
        self.setup4_enabled   = bool(trading.get("setup4_enabled", True))
        self.setup5_enabled   = bool(trading.get("setup5_enabled", True))

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _safe(df: pd.DataFrame, col: str, idx: int = -1) -> Optional[float]:
        """Return a float value from a DataFrame column, or None if NaN/missing."""
        try:
            val = df[col].iloc[idx]
            return float(val) if not pd.isna(val) else None
        except (KeyError, IndexError):
            return None

    @staticmethod
    def _crossed_above(fast: pd.Series, slow: pd.Series) -> bool:
        """True if fast crossed above slow on the last completed bar."""
        try:
            prev_above = float(fast.iloc[-2]) <= float(slow.iloc[-2])
            now_above  = float(fast.iloc[-1]) >  float(slow.iloc[-1])
            return prev_above and now_above
        except (IndexError, TypeError, ValueError):
            return False

    @staticmethod
    def _crossed_below(fast: pd.Series, slow: pd.Series) -> bool:
        """True if fast crossed below slow on the last completed bar."""
        try:
            prev_below = float(fast.iloc[-2]) >= float(slow.iloc[-2])
            now_below  = float(fast.iloc[-1]) <  float(slow.iloc[-1])
            return prev_below and now_below
        except (IndexError, TypeError, ValueError):
            return False

    # ── Setup 1 ───────────────────────────────────────────────────────────────

    def _setup1(self, m15: pd.DataFrame, h1: pd.DataFrame) -> Optional[Dict]:
        """
        Bollinger Band Mean Reversion.
        Counter-trend: trade back toward the BB midline when price is stretched.
        """
        close_m15  = self._safe(m15, "close")
        bb_lower   = self._safe(m15, "bb_lower")
        bb_upper   = self._safe(m15, "bb_upper")
        rsi_m15    = self._safe(m15, "rsi")
        close_h1   = self._safe(h1,  "close")
        ema_h1     = self._safe(h1,  "ema_trend")
        bb_width   = self._safe(m15, "bb_width")
        bb_width_ma = self._safe(m15, "bb_width_ma")

        # Abort if any value is unavailable
        if any(v is None for v in [close_m15, bb_lower, bb_upper, rsi_m15, close_h1, ema_h1]):
            return None

        # Check H1 trend only if enabled
        h1_uptrend = True
        h1_downtrend = True
        if self.use_trend_filter:
            h1_uptrend = (close_h1 > ema_h1)
            h1_downtrend = (close_h1 < ema_h1)

        # ── BUY: price at or below lower band, RSI oversold, H1 trend up ────
        if close_m15 <= bb_lower and rsi_m15 < self.rsi_os and h1_uptrend:
            # Determine mode based on band width (volatility contraction vs expansion)
            mode = "MACRO"
            if bb_width is not None and bb_width_ma is not None and bb_width < bb_width_ma:
                mode = "MICRO"
            trend_str = f"H1 close {close_h1:.2f} > H1 EMA50 {ema_h1:.2f} (uptrend)" if self.use_trend_filter else "H1 filter disabled"
            reason = (
                f"SETUP 1 BUY ({mode}) ─ BB Mean Reversion: "
                f"M15 close {close_m15:.5f} ≤ BB_lower {bb_lower:.5f} | "
                f"RSI {rsi_m15:.1f} < {self.rsi_os} | "
                f"{trend_str} | BB Width={bb_width:.4f} (MA={bb_width_ma:.4f})"
            )
            print(f"✅ [RULE ENGINE] SETUP 1 TRIGGERED: BB Mean Reversion ({mode}). Action: BUY")
            print(f"   {reason}")
            logger.info(reason)
            return _signal("BUY", 1, 90, reason, mode=mode)

        # ── SELL: price at or above upper band, RSI overbought, H1 trend down
        if close_m15 >= bb_upper and rsi_m15 > self.rsi_ob and h1_downtrend:
            # Determine mode based on band width (volatility contraction vs expansion)
            mode = "MACRO"
            if bb_width is not None and bb_width_ma is not None and bb_width < bb_width_ma:
                mode = "MICRO"
            trend_str = f"H1 close {close_h1:.2f} < H1 EMA50 {ema_h1:.2f} (downtrend)" if self.use_trend_filter else "H1 filter disabled"
            reason = (
                f"SETUP 1 SELL ({mode}) ─ BB Mean Reversion: "
                f"M15 close {close_m15:.5f} ≥ BB_upper {bb_upper:.5f} | "
                f"RSI {rsi_m15:.1f} > {self.rsi_ob} | "
                f"{trend_str} | BB Width={bb_width:.4f} (MA={bb_width_ma:.4f})"
            )
            print(f"✅ [RULE ENGINE] SETUP 1 TRIGGERED: BB Mean Reversion ({mode}). Action: SELL")
            print(f"   {reason}")
            logger.info(reason)
            return _signal("SELL", 1, 90, reason, mode=mode)

        # ── Near-miss diagnostic ──────────────────────────────────────────────
        if close_m15 <= bb_lower or close_m15 >= bb_upper:
            side = "BUY" if close_m15 <= bb_lower else "SELL"
            needed_rsi = f"< {self.rsi_os}" if side == "BUY" else f"> {self.rsi_ob}"
            needed_h1  = ">" if side == "BUY" else "<"
            print(
                f"⏸️  [RULE ENGINE] Setup 1 partial: M15 price touches BB but RSI={rsi_m15:.1f} "
                f"(needs {needed_rsi}) or H1 trend filter failed."
            )

        return None

    # ── Setup 2 ───────────────────────────────────────────────────────────────

    def _setup2(self, m15: pd.DataFrame) -> Optional[Dict]:
        """
        EMA Crossover — trend-following entry on fast/slow EMA cross + RSI bias.
        """
        rsi = self._safe(m15, "rsi")
        if rsi is None:
            return None

        # Require at least 2 rows for crossover detection
        if len(m15) < 2:
            return None

        crossed_up   = self._crossed_above(m15["ema_fast"], m15["ema_slow"])
        crossed_down = self._crossed_below(m15["ema_fast"], m15["ema_slow"])

        ema_fast_now = self._safe(m15, "ema_fast")
        ema_slow_now = self._safe(m15, "ema_slow")

        # ── BUY: fast EMA just crossed above slow EMA, RSI bullish ──────────
        if crossed_up and rsi > self.rsi_bull:
            reason = (
                f"SETUP 2 BUY ─ EMA Crossover: "
                f"EMA{m15['ema_fast'].name if hasattr(m15['ema_fast'], 'name') else 'fast'} "
                f"crossed ABOVE EMA_slow | "
                f"RSI {rsi:.1f} > {self.rsi_bull}"
            )
            print(f"✅ [RULE ENGINE] SETUP 2 TRIGGERED: EMA Cross + RSI > {self.rsi_bull}. Action: BUY")
            print(f"   EMA_fast={ema_fast_now:.5f} | EMA_slow={ema_slow_now:.5f} | RSI={rsi:.1f}")
            logger.info(reason)
            return _signal("BUY", 2, 85, reason)

        # ── SELL: fast EMA just crossed below slow EMA, RSI bearish ─────────
        if crossed_down and rsi < self.rsi_bear:
            reason = (
                f"SETUP 2 SELL ─ EMA Crossover: "
                f"EMA_fast crossed BELOW EMA_slow | "
                f"RSI {rsi:.1f} < {self.rsi_bear}"
            )
            print(f"✅ [RULE ENGINE] SETUP 2 TRIGGERED: EMA Cross + RSI < {self.rsi_bear}. Action: SELL")
            print(f"   EMA_fast={ema_fast_now:.5f} | EMA_slow={ema_slow_now:.5f} | RSI={rsi:.1f}")
            logger.info(reason)
            return _signal("SELL", 2, 85, reason)

        # ── Near-miss diagnostic ──────────────────────────────────────────────
        if crossed_up:
            print(
                f"⏸️  [RULE ENGINE] Setup 2 partial: EMA crossed UP but RSI={rsi:.1f} "
                f"(needs > {self.rsi_bull} for BUY)."
            )
        elif crossed_down:
            print(
                f"⏸️  [RULE ENGINE] Setup 2 partial: EMA crossed DOWN but RSI={rsi:.1f} "
                f"(needs < {self.rsi_bear} for SELL)."
            )

        return None

    # ── Setup 3 ───────────────────────────────────────────────────────────────

    def _setup3(self, m15: pd.DataFrame) -> Optional[Dict]:
        """
        Breakout Momentum — close beyond rolling N-bar high/low with above-average volume.
        """
        close      = self._safe(m15, "close")
        roll_high  = self._safe(m15, "roll_high")
        roll_low   = self._safe(m15, "roll_low")
        volume     = self._safe(m15, "tick_volume")
        avg_volume = self._safe(m15, "avg_volume")

        if any(v is None for v in [close, roll_high, roll_low, volume, avg_volume]):
            return None

        vol_ok = volume > avg_volume  # volume filter

        # ── BUY: breakout above rolling high ─────────────────────────────────
        if close > roll_high and vol_ok:
            reason = (
                f"SETUP 3 BUY ─ Momentum Breakout: "
                f"M15 close {close:.5f} > {self.breakout_lookback}-bar high {roll_high:.5f} | "
                f"Volume {volume:.0f} > avg {avg_volume:.0f}"
            )
            print(f"✅ [RULE ENGINE] SETUP 3 TRIGGERED: Breakout HIGH + Volume. Action: BUY")
            print(f"   {reason}")
            logger.info(reason)
            return _signal("BUY", 3, 80, reason)

        # ── SELL: breakout below rolling low ─────────────────────────────────
        if close < roll_low and vol_ok:
            reason = (
                f"SETUP 3 SELL ─ Momentum Breakout: "
                f"M15 close {close:.5f} < {self.breakout_lookback}-bar low {roll_low:.5f} | "
                f"Volume {volume:.0f} > avg {avg_volume:.0f}"
            )
            print(f"✅ [RULE ENGINE] SETUP 3 TRIGGERED: Breakout LOW + Volume. Action: SELL")
            print(f"   {reason}")
            logger.info(reason)
            return _signal("SELL", 3, 80, reason)

        # ── Near-miss diagnostics ─────────────────────────────────────────────
        if close > roll_high and not vol_ok:
            print(
                f"⏸️  [RULE ENGINE] Setup 3 partial: Price broke high but "
                f"Volume={volume:.0f} ≤ avg={avg_volume:.0f} (volume filter failed)."
            )
        elif close < roll_low and not vol_ok:
            print(
                f"⏸️  [RULE ENGINE] Setup 3 partial: Price broke low but "
                f"Volume={volume:.0f} ≤ avg={avg_volume:.0f} (volume filter failed)."
            )

        return None

    # ── Setup 4 ───────────────────────────────────────────────────────────────

    def _setup4(self, m15: pd.DataFrame, h1: pd.DataFrame) -> Optional[Dict]:
        """
        Setup 4 — Trend Pullback Scalper (Tokocrypto Style).
        Buy the dip in an uptrend (between mid and lower BB, RSI 30-48).
        Sell the rip in a downtrend (between mid and upper BB, RSI 52-70).
        """
        close_m15  = self._safe(m15, "close")
        bb_mid     = self._safe(m15, "bb_mid")
        bb_lower   = self._safe(m15, "bb_lower")
        bb_upper   = self._safe(m15, "bb_upper")
        rsi_m15    = self._safe(m15, "rsi")
        close_h1   = self._safe(h1,  "close")
        ema_h1     = self._safe(h1,  "ema_trend")

        if any(v is None for v in [close_m15, bb_mid, bb_lower, bb_upper, rsi_m15, close_h1, ema_h1]):
            return None

        # Check H1 trend only if enabled
        h1_uptrend = True
        h1_downtrend = True
        if self.use_trend_filter:
            h1_uptrend = (close_h1 > ema_h1)
            h1_downtrend = (close_h1 < ema_h1)

        # ── BUY: trend up, M15 price is below BB Mid but above BB Lower, RSI in pullback range [30, 48]
        if h1_uptrend and close_m15 <= bb_mid and close_m15 > bb_lower and 30 <= rsi_m15 <= 48:
            reason = (
                f"SETUP 4 BUY (Tokocrypto Pullback) ─ Uptrend Buy Dip: "
                f"M15 close {close_m15:.5f} is below BB Mid {bb_mid:.5f} but above BB Lower {bb_lower:.5f} | "
                f"RSI {rsi_m15:.1f} in pullback range (30-48)"
            )
            print(f"✅ [RULE ENGINE] SETUP 4 TRIGGERED: Tokocrypto Pullback (Buy Dip). Action: BUY")
            print(f"   {reason}")
            logger.info(reason)
            return _signal("BUY", 4, 88, reason, mode="MACRO")

        # ── SELL: trend down, M15 price is above BB Mid but below BB Upper, RSI in pullback range [52, 70]
        if h1_downtrend and close_m15 >= bb_mid and close_m15 < bb_upper and 52 <= rsi_m15 <= 70:
            reason = (
                f"SETUP 4 SELL (Tokocrypto Pullback) ─ Downtrend Sell Rip: "
                f"M15 close {close_m15:.5f} is above BB Mid {bb_mid:.5f} but below BB Upper {bb_upper:.5f} | "
                f"RSI {rsi_m15:.1f} in pullback range (52-70)"
            )
            print(f"✅ [RULE ENGINE] SETUP 4 TRIGGERED: Tokocrypto Pullback (Sell Rip). Action: SELL")
            print(f"   {reason}")
            logger.info(reason)
            return _signal("SELL", 4, 88, reason, mode="MACRO")

        return None

    # ── Setup 5 ───────────────────────────────────────────────────────────────

    def _setup5(self, m5: pd.DataFrame, m1: pd.DataFrame, m30: pd.DataFrame, h1: pd.DataFrame) -> Optional[Dict]:
        """
        Setup 5 — Professional Gambler Ping-Pong (Bollinger Band reversal).
        Triggers BUY when M5 or M1 hits bb_lower.
        Triggers SELL when M5 or M1 hits bb_upper.
        Logs multi-timeframe micro-macro trend analysis for a professional gambler approach.
        """
        # Micro (M5)
        close_m5   = self._safe(m5, "close")
        bb_lower_m5 = self._safe(m5, "bb_lower")
        bb_upper_m5 = self._safe(m5, "bb_upper")

        # Micro (M1)
        close_m1   = self._safe(m1, "close")
        bb_lower_m1 = self._safe(m1, "bb_lower")
        bb_upper_m1 = self._safe(m1, "bb_upper")

        # Medium Trend (M30)
        close_m30  = self._safe(m30, "close")
        ema_m30    = self._safe(m30, "ema_slow")  # EMA 21 on M30 for medium trend
        
        # Macro/Trend Filter Timeframe
        close_h1   = self._safe(h1, "close")
        ema_h1     = self._safe(h1, "ema_trend")  # Trend Filter EMA on trend timeframe

        if any(v is None for v in [close_m5, bb_lower_m5, bb_upper_m5, close_m1, bb_lower_m1, bb_upper_m1, close_m30, ema_m30, close_h1, ema_h1]):
            return None

        # Macro analysis
        trend_h1 = "BULLISH 📈" if close_h1 > ema_h1 else "BEARISH 📉"
        trend_m30 = "BULLISH 📈" if close_m30 > ema_m30 else "BEARISH 📉"
        
        # Signal conditions
        is_buy_trigger = (close_m5 <= bb_lower_m5) or (close_m1 <= bb_lower_m1)
        is_sell_trigger = (close_m5 >= bb_upper_m5) or (close_m1 >= bb_upper_m1)

        # Check H1 trend only if enabled
        h1_uptrend = True
        h1_downtrend = True
        if self.use_trend_filter:
            h1_uptrend = (close_h1 > ema_h1)
            h1_downtrend = (close_h1 < ema_h1)

        # ── BUY: price is at or below lower Bollinger Band on M5 or M1 (oversold micro) and H1 trend is UP
        if is_buy_trigger and h1_uptrend:
            alignment = f"Macro (H1): {trend_h1} | Medium (M30): {trend_m30} | Micro M5 Close: {close_m5:.3f} (Lower BB: {bb_lower_m5:.3f}) | Micro M1 Close: {close_m1:.3f} (Lower BB: {bb_lower_m1:.3f})"
            reason = (
                f"SETUP 5 BUY (Gambler Ping-Pong) ─ Price hit BB Lower on Micro! "
                f"Analysis: {alignment}"
            )
            print(f"🔥 [RULE ENGINE] SETUP 5 TRIGGERED: Gambler Ping-Pong (Buy Low). Action: BUY")
            print(f"   {reason}")
            logger.info(reason)
            return _signal("BUY", 5, 95, reason, mode="MACRO")

        # ── SELL: price is at or above upper Bollinger Band on M5 or M1 (overbought micro) and H1 trend is DOWN
        if is_sell_trigger and h1_downtrend:
            alignment = f"Macro (H1): {trend_h1} | Medium (M30): {trend_m30} | Micro M5 Close: {close_m5:.3f} (Upper BB: {bb_upper_m5:.3f}) | Micro M1 Close: {close_m1:.3f} (Upper BB: {bb_upper_m1:.3f})"
            reason = (
                f"SETUP 5 SELL (Gambler Ping-Pong) ─ Price hit BB Upper on Micro! "
                f"Analysis: {alignment}"
            )
            print(f"🔥 [RULE ENGINE] SETUP 5 TRIGGERED: Gambler Ping-Pong (Sell High). Action: SELL")
            print(f"   {reason}")
            logger.info(reason)
            return _signal("SELL", 5, 95, reason, mode="MACRO")

        return None

    # ── Main Evaluator ────────────────────────────────────────────────────────

    def evaluate(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Run all three setups in priority order and return the first signal,
        or WAIT if none are met.

        Args:
            data: Dict from MarketDataManager.get_processed_data().
                  Must contain keys 'main' (M15 DataFrame) and 'trend' (H1 DataFrame).

        Returns:
            Signal dict: {"action": "BUY|SELL|WAIT", "setup": int|None,
                          "confidence": int, "reason": str}
        """
        print("\n📊 [RULE ENGINE] Evaluating market conditions...")

        m15 = data.get("main") # M5
        h1  = data.get("trend") # H1
        m30 = data.get("m30") # M30
        m1  = data.get("m1") # M1

        if m15 is None or h1 is None or m30 is None or m1 is None or m15.empty or h1.empty or m30.empty or m1.empty:
            logger.error("Rule engine received empty DataFrames.")
            return _wait("No market data available.")

        # ── Snapshot current indicator values for diagnostics ─────────────────
        close    = self._safe(m15, "close")  or 0.0
        rsi      = self._safe(m15, "rsi")    or 0.0
        ema_fast = self._safe(m15, "ema_fast") or 0.0
        ema_slow = self._safe(m15, "ema_slow") or 0.0
        atr      = self._safe(m15, "atr")    or 0.0
        bb_l     = self._safe(m15, "bb_lower") or 0.0
        bb_u     = self._safe(m15, "bb_upper") or 0.0

        close_h1 = self._safe(h1, "close")
        ema_h1   = self._safe(h1, "ema_trend")

        h1_trend = "UNKNOWN"
        if close_h1 is not None and ema_h1 is not None:
            if close_h1 < ema_h1:
                h1_trend = "SELL"
            elif close_h1 > ema_h1:
                h1_trend = "BUY"

        # Get M1, M30 details for printer
        close_m1 = self._safe(m1, "close") or 0.0
        close_m30 = self._safe(m30, "close") or 0.0
        print(
            f"   Micro → {self.tf_main_str}_Close={close:.3f} | M1_Close={close_m1:.3f} | {self.tf_main_str}_RSI={rsi:.1f} | "
            f"BB_{self.tf_main_str}=[{bb_l:.3f}, {bb_u:.3f}] | ATR_{self.tf_main_str}={atr:.3f}"
        )
        if close_h1 is not None and ema_h1 is not None:
            print(f"   Macro → {self.tf_trend_str}_Close={close_h1:.3f} | M30_Close={close_m30:.3f} | {self.tf_trend_str}_Trend={h1_trend}")

        # ── Priority 0.5: Professional Gambler Ping-Pong ────────────────────
        if self.setup5_enabled:
            sig = self._setup5(m15, m1, m30, h1)
            if sig:
                return sig
        else:
            print("⏸️  [RULE ENGINE] Setup 5 (Gambler Ping-Pong) is disabled.")

        # ── Priority 1: Bollinger Mean Reversion ─────────────────────────────
        if self.setup1_enabled:
            sig = self._setup1(m15, h1)
            if sig:
                return sig
        else:
            print("⏸️  [RULE ENGINE] Setup 1 (Mean Reversion) is disabled.")
            logger.info("Setup 1 (Mean Reversion) is disabled.")

        # ── Priority 1.5: Tokocrypto Pullback Scalper ────────────────────────
        if self.setup4_enabled:
            sig = self._setup4(m15, h1)
            if sig:
                return sig
        else:
            print("⏸️  [RULE ENGINE] Setup 4 (Tokocrypto Pullback) is disabled.")

        # ── Priority 2: EMA Crossover ─────────────────────────────────────────
        if self.setup2_enabled:
            sig = self._setup2(m15)
            if sig:
                if self.use_trend_filter and sig["action"] == "BUY" and h1_trend == "SELL":
                    print(f"⏸️  [RULE ENGINE] Setup 2 BUY blocked: H1 is in a downtrend (close_h1={close_h1:.2f} < EMA={ema_h1:.2f})")
                elif self.use_trend_filter and sig["action"] == "SELL" and h1_trend == "BUY":
                    print(f"⏸️  [RULE ENGINE] Setup 2 SELL blocked: H1 is in an uptrend (close_h1={close_h1:.2f} > EMA={ema_h1:.2f})")
                else:
                    return sig
        else:
            print("⏸️  [RULE ENGINE] Setup 2 (EMA Crossover) is disabled.")

        # ── Priority 3: Breakout Momentum ────────────────────────────────────
        if self.setup3_enabled:
            sig = self._setup3(m15)
            if sig:
                if self.use_trend_filter and sig["action"] == "BUY" and h1_trend == "SELL":
                    print(f"⏸️  [RULE ENGINE] Setup 3 BUY blocked: H1 is in a downtrend (close_h1={close_h1:.2f} < EMA={ema_h1:.2f})")
                elif self.use_trend_filter and sig["action"] == "SELL" and h1_trend == "BUY":
                    print(f"⏸️  [RULE ENGINE] Setup 3 SELL blocked: H1 is in an uptrend (close_h1={close_h1:.2f} > EMA={ema_h1:.2f})")
                else:
                    return sig
        else:
            print("⏸️  [RULE ENGINE] Setup 3 (Breakout) is disabled.")

        # ── No setup met ──────────────────────────────────────────────────────
        wait_reason = (
            f"No setup met. "
            f"(RSI={rsi:.1f} | "
            f"EMA_fast={'above' if ema_fast > ema_slow else 'below'} EMA_slow | "
            f"Price within BB range | "
            f"{self.tf_trend_str}_Trend={h1_trend})"
        )
        print(f"⏸️  [RULE ENGINE] No setup met. Action: WAIT. ({wait_reason})")
        logger.info(f"WAIT — {wait_reason}")
        return _wait(wait_reason)
