"""
src/market_structure.py
Vectorized SMC & Institutional Market Structure Scanner.
Detects Swings, BOS/CHoCH, Fair Value Gaps (FVG), Order Blocks (OB), and Liquidity Pools.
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
from typing import Dict, Any, List, Optional, Tuple

class MarketStructureScanner:
    """Institutional Market Structure & Liquidity Scanner"""

    def __init__(self, swing_left: int = 3, swing_right: int = 3):
        self.swing_left = swing_left
        self.swing_right = swing_right

    def find_swings(self, df: pd.DataFrame, left: int = None, right: int = None) -> List[Dict[str, Any]]:
        l = left or self.swing_left
        r = right or self.swing_right
        swings = []
        if len(df) < (l + r + 1):
            return swings

        highs = df["high"].values
        lows = df["low"].values
        times = df.index

        for i in range(l, len(df) - r):
            val_high = highs[i]
            val_low = lows[i]

            # Swing High
            if all(highs[i - k] < val_high for k in range(1, l + 1)) and all(highs[i + k] < val_high for k in range(1, r + 1)):
                swings.append({"index": i, "time": times[i], "type": "SH", "price": float(val_high)})

            # Swing Low
            if all(lows[i - k] > val_low for k in range(1, l + 1)) and all(lows[i + k] > val_low for k in range(1, r + 1)):
                swings.append({"index": i, "time": times[i], "type": "SL", "price": float(val_low)})

        return sorted(swings, key=lambda x: x["index"])

    def get_trend(self, df: pd.DataFrame, left: int = 3, right: int = 3) -> str:
        """Determines market trend based on swing higher-highs/higher-lows vs lower-lows/lower-highs."""
        swings = self.find_swings(df, left, right)
        if len(swings) < 4:
            ema50 = df["close"].ewm(span=50, adjust=False).mean().iloc[-1]
            ema200 = df["close"].ewm(span=200, adjust=False).mean().iloc[-1]
            return "BULLISH" if ema50 > ema200 else "BEARISH"

        shs = [s["price"] for s in swings if s["type"] == "SH"]
        sls = [s["price"] for s in swings if s["type"] == "SL"]

        if len(shs) >= 2 and len(sls) >= 2:
            if shs[-1] > shs[-2] and sls[-1] >= sls[-2]:
                return "BULLISH"
            elif shs[-1] <= shs[-2] and sls[-1] < sls[-2]:
                return "BEARISH"

        ema21 = df["close"].ewm(span=21, adjust=False).mean().iloc[-1]
        ema50 = df["close"].ewm(span=50, adjust=False).mean().iloc[-1]
        return "BULLISH" if ema21 > ema50 else "BEARISH"

    def detect_fvgs(self, df: pd.DataFrame, min_gap_pips: float = 0.3) -> List[Dict[str, Any]]:
        """Detects Fair Value Gaps (FVGs) and tracks whether they are unmitigated."""
        fvgs = []
        if len(df) < 3:
            return fvgs

        highs = df["high"].values
        lows = df["low"].values
        times = df.index

        for i in range(1, len(df) - 1):
            if lows[i + 1] > highs[i - 1]:
                gap_size = lows[i + 1] - highs[i - 1]
                if gap_size >= min_gap_pips:
                    mitigated = any(lows[k] <= highs[i - 1] for k in range(i + 2, len(df)))
                    fvgs.append({
                        "type": "BULLISH",
                        "top": float(lows[i + 1]),
                        "bottom": float(highs[i - 1]),
                        "mid": float((lows[i + 1] + highs[i - 1]) / 2.0),
                        "time": times[i],
                        "mitigated": mitigated
                    })

            elif highs[i + 1] < lows[i - 1]:
                gap_size = lows[i - 1] - highs[i + 1]
                if gap_size >= min_gap_pips:
                    mitigated = any(highs[k] >= lows[i - 1] for k in range(i + 2, len(df)))
                    fvgs.append({
                        "type": "BEARISH",
                        "top": float(lows[i - 1]),
                        "bottom": float(highs[i + 1]),
                        "mid": float((lows[i - 1] + highs[i + 1]) / 2.0),
                        "time": times[i],
                        "mitigated": mitigated
                    })

        return fvgs

    def get_asian_range(self, df_m5: pd.DataFrame) -> Optional[Dict[str, float]]:
        """Calculates Asian Session High & Low (00:00 - 06:00 UTC)."""
        if df_m5.empty or not isinstance(df_m5.index, pd.DatetimeIndex):
            return None

        today_date = df_m5.index[-1].date()
        asian_candles = df_m5[(df_m5.index.date == today_date) & (df_m5.index.hour >= 0) & (df_m5.index.hour < 6)]
        if asian_candles.empty:
            return None

        return {
            "high": float(asian_candles["high"].max()),
            "low": float(asian_candles["low"].min()),
            "mid": float((asian_candles["high"].max() + asian_candles["low"].min()) / 2.0)
        }

    def detect_liquidity_sweep(self, df_m5: pd.DataFrame, key_level_high: float, key_level_low: float) -> Dict[str, bool]:
        """Detects if recent M5 candles pierced a key liquidity level and closed back inside."""
        if len(df_m5) < 3:
            return {"BULLISH_SWEEP": False, "BEARISH_SWEEP": False}

        recent = df_m5.iloc[-3:]
        bullish_sweep = any(recent["low"] < key_level_low) and (recent["close"].iloc[-1] > key_level_low)
        bearish_sweep = any(recent["high"] > key_level_high) and (recent["close"].iloc[-1] < key_level_high)

        return {"BULLISH_SWEEP": bool(bullish_sweep), "BEARISH_SWEEP": bool(bearish_sweep)}
