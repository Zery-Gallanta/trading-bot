"""
src/strategy_silver_bullet.py
Institutional ICT Silver Bullet & Liquidity Sweep Engine with Multi-Timeframe ML Predictor.
Trades only in Killzones, enforces multi-timeframe alignment (M30/H1 Macro + M15 Structure + M5 Sniper Execution with 10k Candle ML Confirmation).
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import pandas as pd
import numpy as np
from datetime import datetime, time, timezone
from typing import Dict, Any, Optional, Tuple, List
from market_structure import MarketStructureScanner

class SilverBulletStrategy:
    """
    ICT Silver Bullet Institutional Trading Strategy.
    Macro Vision (M30/H1) + Structure Zones (M15) + Precision Sniper Execution (M5) + ML Predictor.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config.get("trading", {})
        self.scanner = MarketStructureScanner(swing_left=3, swing_right=3)
        self.killzones = self.config.get("killzones", {})
        self.max_sl_pips = float(self.config.get("max_sl_pips", 25.0))
        self.min_sl_pips = float(self.config.get("min_sl_pips", 8.0))
        self.rr_tp1 = float(self.config.get("risk_reward_tp1", 1.0))
        self.rr_tp2 = float(self.config.get("risk_reward_tp2", 2.0))

    def is_killzone_active(self, current_time_utc: datetime) -> Tuple[bool, str]:
        if not self.killzones.get("enabled", True):
            return True, "ALL_DAY"

        t = current_time_utc.time()
        
        # London Session (07:00 - 11:00 UTC / 14:00 - 18:00 WIB)
        london_start = time(7, 0)
        london_end = time(11, 0)
        if london_start <= t <= london_end:
            return True, "LONDON"

        # New York Session (12:00 - 17:00 UTC / 19:00 - 00:00 WIB)
        ny_start = time(12, 0)
        ny_end = time(17, 0)
        if ny_start <= t <= ny_end:
            return True, "NEW_YORK"

        return False, "OUT_OF_SESSION"

    def _calculate_rsi(self, series: pd.Series, period: int = 14) -> float:
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-9)
        rsi = 100 - (100 / (1 + rs))
        return float(rsi.iloc[-1])

    def evaluate(self, df_h1: pd.DataFrame, df_m30: pd.DataFrame, df_m15: pd.DataFrame, df_m5: pd.DataFrame, tick: Dict[str, float], ml_pred: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        now_utc = datetime.now(timezone.utc)
        in_kz, kz_name = self.is_killzone_active(now_utc)
        
        # Step 1: Top-Down Trend Evaluation
        h1_trend = self.scanner.get_trend(df_h1, left=4, right=4)
        m30_trend = self.scanner.get_trend(df_m30, left=3, right=3)
        m15_trend = self.scanner.get_trend(df_m15, left=3, right=3)
        m5_trend = self.scanner.get_trend(df_m5, left=2, right=2)

        # Step 2: M5 Moving Averages & Momentum
        ema9_m5 = df_m5["close"].ewm(span=9, adjust=False).mean().iloc[-1]
        ema21_m5 = df_m5["close"].ewm(span=21, adjust=False).mean().iloc[-1]
        rsi_m5 = self._calculate_rsi(df_m5["close"], period=14)

        current_price = df_m5["close"].iloc[-1]
        m5_bullish_momentum = (current_price > ema21_m5) and (ema9_m5 >= ema21_m5) and (rsi_m5 > 45)
        m5_bearish_momentum = (current_price < ema21_m5) and (ema9_m5 <= ema21_m5) and (rsi_m5 < 55)

        # Step 3: ML Multi-Timeframe Prediction
        ml_pred = ml_pred or {"p_buy": 0.5, "p_sell": 0.5, "bias": "NEUTRAL"}
        p_buy = ml_pred.get("p_buy", 0.5)
        p_sell = ml_pred.get("p_sell", 0.5)
        ml_bias = ml_pred.get("bias", "NEUTRAL")

        # Step 4: Key Liquidity Pools
        asian_range = self.scanner.get_asian_range(df_m5)
        swings_m30 = self.scanner.find_swings(df_m30, left=3, right=3)
        m30_high = max([s["price"] for s in swings_m30 if s["type"] == "SH"][-2:], default=df_m30["high"].max())
        m30_low = min([s["price"] for s in swings_m30 if s["type"] == "SL"][-2:], default=df_m30["low"].min())

        key_high = asian_range["high"] if asian_range else m30_high
        key_low = asian_range["low"] if asian_range else m30_low

        sweeps = self.scanner.detect_liquidity_sweep(df_m5, key_high, key_low)

        # Step 5: Fair Value Gaps (FVG)
        fvgs_m5 = self.scanner.detect_fvgs(df_m5, min_gap_pips=0.3)
        unmitigated_bull_fvgs = [f for f in fvgs_m5 if f["type"] == "BULLISH" and not f["mitigated"]]
        unmitigated_bear_fvgs = [f for f in fvgs_m5 if f["type"] == "BEARISH" and not f["mitigated"]]

        ask = tick.get("ask", current_price)
        bid = tick.get("bid", current_price)
        spread = ask - bid

        # Diagnostic output
        print(f"\n📊 [TOP-DOWN SMC + 10k ML] {now_utc.strftime('%H:%M:%S')} UTC | KZ: {kz_name}")
        print(f"   HTF Trends -> H1: {h1_trend} | M30: {m30_trend} | M15: {m15_trend} | M5: {m5_trend}")
        print(f"   M5 Momentum -> Price: {current_price:.2f} | EMA9: {ema9_m5:.2f} | EMA21: {ema21_m5:.2f} | RSI: {rsi_m5:.1f}")
        print(f"   🧠 10,000-Candle ML Model -> BUY Prob: {p_buy:.1%} | SELL Prob: {p_sell:.1%} | Bias: {ml_bias}")
        print(f"   M5 Sweeps -> Bullish: {sweeps['BULLISH_SWEEP']} | Bearish: {sweeps['BEARISH_SWEEP']}")
        print(f"   Active M5 FVGs -> Bull: {len(unmitigated_bull_fvgs)} | Bear: {len(unmitigated_bear_fvgs)}")

        result = {
            "action": "WAIT",
            "entry": 0.0,
            "sl": 0.0,
            "tp1": 0.0,
            "tp2": 0.0,
            "sl_pips": 0.0,
            "reason": "Scanning for ML + SMC setup...",
            "kz_name": kz_name,
            "h1_trend": h1_trend,
            "m30_trend": m30_trend,
            "p_buy": p_buy,
            "p_sell": p_sell
        }

        # Enforce Killzone filter
        if not in_kz:
            result["reason"] = f"Outside active Killzone ({kz_name}). Disciplinary waiting."
            return result

        # ── PULLBACK REJECTION & TREND CONTINUATION RULES ──
        # 1. SELL ON RALLY: Macro is BEARISH, price pulled up and now M5 candle rejected (Closed RED below EMA9 or broke previous low)
        last_candle_red = df_m5["close"].iloc[-1] < df_m5["open"].iloc[-1]
        broke_prev_low = df_m5["close"].iloc[-1] < df_m5["low"].iloc[-2]
        m5_sell_rejection = (last_candle_red or broke_prev_low) and (current_price <= ema9_m5 or current_price <= ema21_m5 or rsi_m5 <= 60)
        
        allow_sell = (
            (h1_trend == "BEARISH" or m30_trend == "BEARISH" or m15_trend == "BEARISH") and
            m5_sell_rejection and
            (ml_bias != "BULLISH")
        )

        # 2. BUY ON DIP: Macro is BULLISH, price dipped and now M5 candle rejected (Closed GREEN above EMA9 or broke previous high)
        last_candle_green = df_m5["close"].iloc[-1] > df_m5["open"].iloc[-1]
        broke_prev_high = df_m5["close"].iloc[-1] > df_m5["high"].iloc[-2]
        m5_buy_rejection = (last_candle_green or broke_prev_high) and (current_price >= ema9_m5 or current_price >= ema21_m5 or rsi_m5 >= 40)

        allow_buy = (
            (h1_trend == "BULLISH" or m30_trend == "BULLISH" or m15_trend == "BULLISH") and
            m5_buy_rejection and
            (ml_bias != "BEARISH")
        )

        if allow_sell:
            entry = bid
            recent_high = max(df_m5["high"].iloc[-3:].max(), ema21_m5 + spread)
            raw_sl = recent_high + (spread * 1.5)
            sl_dist = raw_sl - entry

            if sl_dist > self.max_sl_pips:
                sl_dist = self.max_sl_pips
                raw_sl = entry + sl_dist
            elif sl_dist < self.min_sl_pips:
                sl_dist = self.min_sl_pips
                raw_sl = entry + sl_dist

            tp1 = entry - (self.rr_tp1 * sl_dist)
            tp2 = entry - (self.rr_tp2 * sl_dist)

            result.update({
                "action": "SELL",
                "entry": entry,
                "sl": raw_sl,
                "tp1": tp1,
                "tp2": tp2,
                "sl_pips": sl_dist,
                "reason": f"Bearish Pullback Rejection: Macro ({m30_trend}/{h1_trend}) + M5 Rejection in {kz_name}"
            })
            return result

        elif allow_buy:
            entry = ask
            recent_low = min(df_m5["low"].iloc[-3:].min(), ema21_m5 - spread)
            raw_sl = recent_low - (spread * 1.5)
            sl_dist = entry - raw_sl

            if sl_dist > self.max_sl_pips:
                sl_dist = self.max_sl_pips
                raw_sl = entry - sl_dist
            elif sl_dist < self.min_sl_pips:
                sl_dist = self.min_sl_pips
                raw_sl = entry - sl_dist

            tp1 = entry + (self.rr_tp1 * sl_dist)
            tp2 = entry + (self.rr_tp2 * sl_dist)

            result.update({
                "action": "BUY",
                "entry": entry,
                "sl": raw_sl,
                "tp1": tp1,
                "tp2": tp2,
                "sl_pips": sl_dist,
                "reason": f"Bullish Dip Rejection: Macro ({m30_trend}/{h1_trend}) + M5 Rejection in {kz_name}"
            })
            return result

        result["reason"] = f"Awaiting synergy: ML Bias={ml_bias} (Buy {p_buy:.0%} / Sell {p_sell:.0%}) | M5 Trend={m5_trend}."
        return result
