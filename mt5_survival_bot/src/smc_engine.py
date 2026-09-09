"""
core/smc_engine.py

Smart Money Concepts (SMC) analysis engine.
Pure algorithmic price action analyzer. Computes:
  - Swing Highs / Lows
  - BOS (Break of Structure) & CHoCH (Change of Character)
  - Order Blocks (OB) and mitigation tracking
  - Fair Value Gaps (FVG) and mitigation tracking
  - Equal Highs / Lows (EQH / EQL)
  - Liquidity Sweeps (Stop Hunts)
  - Candle Patterns (Engulfing / Pin Bar)
  - Confluence Scoring (London/NY overlap sessions)
"""

import pandas as pd
import numpy as np
from datetime import datetime, time
from typing import Dict, Any, List, Optional, Tuple
import logging
logger = logging.getLogger("SMCEngine")


class SMCEngine:
    """
    Stateless SMC market structure scanner.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        ind = config.get("indicators", {})
        self.swing_left_h4   = int(ind.get("swing_left_h4", 5))
        self.swing_right_h4  = int(ind.get("swing_right_h4", 5))
        self.swing_left_h1   = int(ind.get("swing_left_h1", 4))
        self.swing_right_h1  = int(ind.get("swing_right_h1", 4))
        self.swing_left_m15  = int(ind.get("swing_left_m15", 3))
        self.swing_right_m15 = int(ind.get("swing_right_m15", 3))
        self.eq_threshold    = float(ind.get("eq_threshold_pct", 0.03)) / 100.0
        self.confluence_threshold = int(config.get("trading", {}).get("confluence_threshold", 5))

    # ── Swing High / Low Detection ────────────────────────────────────────────

    def detect_swings(self, df: pd.DataFrame, left: int, right: int) -> List[Dict[str, Any]]:
        """
        Scan a DataFrame and identify confirmed local peak (Fractal) swings.
        Returns sorted list of dicts: {"index": t, "time": timestamp, "type": "SH|SL", "price": val}
        """
        swings = []
        if len(df) < (left + right + 1):
            return swings

        highs = df["high"].values
        lows  = df["low"].values
        times = df.index

        for i in range(left, len(df) - right):
            val_high = highs[i]
            val_low  = lows[i]

            # Check Swing High (fractal peak)
            is_sh = True
            for k in range(1, left + 1):
                if highs[i - k] >= val_high:
                    is_sh = False
                    break
            for k in range(1, right + 1):
                if highs[i + k] >= val_high:
                    is_sh = False
                    break
            if is_sh:
                swings.append({
                    "index": i,
                    "time":  times[i],
                    "type":  "SH",
                    "price": float(val_high)
                })

            # Check Swing Low (fractal trough)
            is_sl = True
            for k in range(1, left + 1):
                if lows[i - k] <= val_low:
                    is_sl = False
                    break
            for k in range(1, right + 1):
                if lows[i + k] <= val_low:
                    is_sl = False
                    break
            if is_sl:
                swings.append({
                    "index": i,
                    "time":  times[i],
                    "type":  "SL",
                    "price": float(val_low)
                })

        return sorted(swings, key=lambda x: x["index"])

    # ── BOS and CHoCH Detection ───────────────────────────────────────────────

    def detect_structure(self, df: pd.DataFrame, swings: List[Dict[str, Any]]) -> Tuple[str, Optional[Dict[str, Any]]]:
        """
        Determines current structural bias (BULLISH/BEARISH) and detects the latest BOS/CHoCH.
        Uses EMA-based fallback bias when swings are insufficient, instead of defaulting to BULLISH.
        """
        if not swings or len(df) < 20:
            # EMA fallback: use EMA9 vs EMA21 to determine bias
            closes = df["close"].values
            if len(closes) >= 21:
                ema9  = pd.Series(closes).ewm(span=9,  adjust=False).mean().iloc[-1]
                ema21 = pd.Series(closes).ewm(span=21, adjust=False).mean().iloc[-1]
                return ("BULLISH" if ema9 > ema21 else "BEARISH"), None
            return "NEUTRAL", None

        # Track the last swings
        sh_swings = [s for s in swings if s["type"] == "SH"]
        sl_swings = [s for s in swings if s["type"] == "SL"]

        if not sh_swings or not sl_swings:
            return "BULLISH", None

        last_sh = sh_swings[-1]
        last_sl = sl_swings[-1]

        closes = df["close"].values
        times  = df.index
        last_close = closes[-1]

        # Initial baseline bias check:
        # If last swing high is higher than prior swing high and last low is higher than prior low -> BULLISH
        bias = "BULLISH"
        if len(sh_swings) >= 2 and len(sl_swings) >= 2:
            if sh_swings[-1]["price"] < sh_swings[-2]["price"] and sl_swings[-1]["price"] < sl_swings[-2]["price"]:
                bias = "BEARISH"

        last_break = None

        # Check for break of structure at current close
        # CHoCH = Break of opposite trend swing structure
        # BOS = Break of current trend swing structure (continuation)
        if bias == "BULLISH":
            if last_close > last_sh["price"]:
                last_break = {"type": "BOS", "direction": "BULLISH", "price": last_sh["price"], "time": times[-1]}
            elif last_close < last_sl["price"]:
                last_break = {"type": "CHoCH", "direction": "BEARISH", "price": last_sl["price"], "time": times[-1]}
                bias = "BEARISH"
        else: # BEARISH
            if last_close < last_sl["price"]:
                last_break = {"type": "BOS", "direction": "BEARISH", "price": last_sl["price"], "time": times[-1]}
            elif last_close > last_sh["price"]:
                last_break = {"type": "CHoCH", "direction": "BULLISH", "price": last_sh["price"], "time": times[-1]}
                bias = "BULLISH"

        return bias, last_break

    # ── Order Block (OB) Mapping ──────────────────────────────────────────────

    def find_order_blocks(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Locates unmitigated Order Blocks (OB).
        Bullish OB: Last bearish candle before a strong upward expansion.
        Bearish OB: Last bullish candle before a strong downward expansion.
        """
        obs = []
        if len(df) < 5:
            return obs

        opens   = df["open"].values
        highs   = df["high"].values
        lows    = df["low"].values
        closes  = df["close"].values
        volumes = df["tick_volume"].values if "tick_volume" in df.columns else np.ones(len(df))
        times   = df.index

        # Average candle body size for impulse definition
        bodies = np.abs(closes - opens)
        avg_body = np.mean(bodies[-50:]) if len(bodies) >= 50 else np.mean(bodies)

        for i in range(1, len(df) - 1):
            # Threshold lowered from 1.5x to 1.2x for M1 sensitivity (candle bodies are smaller on M1)
            is_bullish_impulse = (closes[i] > opens[i]) and (bodies[i] >= avg_body * 1.2)
            is_bearish_impulse = (closes[i] < opens[i]) and (bodies[i] >= avg_body * 1.2)

            # Bullish Order Block (look at candle i-1 if it was bearish)
            if is_bullish_impulse and closes[i-1] < opens[i-1]:
                # OB zone: [low, high] of candle i-1
                obs.append({
                    "index": i - 1,
                    "time":  times[i - 1],
                    "type":  "BULLISH",
                    "high":  float(highs[i - 1]),
                    "low":   float(lows[i - 1]),
                    "mitigated": False,
                    "broken": False
                })

            # Bearish Order Block (look at candle i-1 if it was bullish)
            if is_bearish_impulse and closes[i-1] > opens[i-1]:
                obs.append({
                    "index": i - 1,
                    "time":  times[i - 1],
                    "type":  "BEARISH",
                    "high":  float(highs[i - 1]),
                    "low":   float(lows[i - 1]),
                    "mitigated": False,
                    "broken": False
                })

        # Mitigation Check: Check if subsequent candles (after index of OB) penetrated the OB zone
        current_close = closes[-1]
        for ob in obs:
            idx = ob["index"]
            ob_type = ob["type"]
            ob_high = ob["high"]
            ob_low  = ob["low"]

            # Scan from idx+2 to end of dataframe
            for j in range(idx + 2, len(df)):
                low_j  = lows[j]
                high_j = highs[j]
                close_j = closes[j]

                if ob_type == "BULLISH":
                    # Mitigated if price dips into the OB high level
                    if low_j <= ob_high:
                        ob["mitigated"] = True
                    # Broken if price closes below the OB low level
                    if close_j < ob_low:
                        ob["broken"] = True
                        break
                else: # BEARISH
                    # Mitigated if price spikes into the OB low level
                    if high_j >= ob_low:
                        ob["mitigated"] = True
                    # Broken if price closes above the OB high level
                    if close_j > ob_high:
                        ob["broken"] = True
                        break

        # Return only unmitigated and unbroken OBs
        return [ob for ob in obs if not ob["mitigated"] and not ob["broken"]]

    # ── Fair Value Gaps (FVG) Tracker ──────────────────────────────────────────

    def find_fvgs(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        Locates unmitigated Fair Value Gaps (FVG / Imbalances).
        Bullish FVG: low[t] > high[t-2]
        Bearish FVG: high[t] < low[t-2]
        """
        fvgs = []
        if len(df) < 3:
            return fvgs

        highs  = df["high"].values
        lows   = df["low"].values
        closes = df["close"].values
        times  = df.index

        for i in range(2, len(df)):
            # Bullish FVG
            if lows[i] > highs[i - 2]:
                fvgs.append({
                    "index": i - 1,
                    "time":  times[i - 1],
                    "type":  "BULLISH",
                    "top":   float(lows[i]),
                    "bottom": float(highs[i - 2]),
                    "mitigated": False
                })
            # Bearish FVG
            elif highs[i] < lows[i - 2]:
                fvgs.append({
                    "index": i - 1,
                    "time":  times[i - 1],
                    "type":  "BEARISH",
                    "top":   float(lows[i - 2]),
                    "bottom": float(highs[i]),
                    "mitigated": False
                })

        # Mitigation Check: Check if subsequent candles (after index) cover the FVG range
        for fvg in fvgs:
            idx = fvg["index"]
            fvg_type = fvg["type"]
            fvg_top = fvg["top"]
            fvg_bottom = fvg["bottom"]

            for j in range(idx + 2, len(df)):
                low_j  = lows[j]
                high_j = highs[j]

                if fvg_type == "BULLISH":
                    # Fully filled/mitigated if price dips below or equal to the bottom of the gap
                    if low_j <= fvg_bottom:
                        fvg["mitigated"] = True
                        break
                else: # BEARISH
                    # Fully filled/mitigated if price spikes above or equal to the top of the gap
                    if high_j >= fvg_top:
                        fvg["mitigated"] = True
                        break

        # Return only unmitigated FVGs
        return [f for f in fvgs if not f["mitigated"]]

    # ── Equal Highs / Lows (EQH / EQL) ────────────────────────────────────────

    def find_liquidity_pools(self, swings: List[Dict[str, Any]]) -> Dict[str, List[float]]:
        """
        Identifies liquidity pools (Equal Highs and Equal Lows) from swing points.
        """
        eqh_levels = []
        eql_levels = []
        
        sh_swings = [s for s in swings if s["type"] == "SH"]
        sl_swings = [s for s in swings if s["type"] == "SL"]

        # Find Equal Highs (EQH)
        for i in range(len(sh_swings)):
            for j in range(i + 1, len(sh_swings)):
                p1 = sh_swings[i]["price"]
                p2 = sh_swings[j]["price"]
                diff = abs(p1 - p2) / min(p1, p2)
                if diff <= self.eq_threshold:
                    eqh_levels.append(max(p1, p2))

        # Find Equal Lows (EQL)
        for i in range(len(sl_swings)):
            for j in range(i + 1, len(sl_swings)):
                p1 = sl_swings[i]["price"]
                p2 = sl_swings[j]["price"]
                diff = abs(p1 - p2) / min(p1, p2)
                if diff <= self.eq_threshold:
                    eql_levels.append(min(p1, p2))

        return {
            "EQH": list(set(eqh_levels)),
            "EQL": list(set(eql_levels))
        }

    # ── Liquidity Sweep (Stop Hunt) Detector ──────────────────────────────────

    def detect_liquidity_sweep(
        self, df: pd.DataFrame, swings: List[Dict[str, Any]], pools: Dict[str, List[float]]
    ) -> Dict[str, bool]:
        """
        Detects if the recent candles swept EQH/EQL or major recent swing levels.
        Swept means: high went above level but close went below it (Bearish Stop Hunt), 
        or low went below level but close went above it (Bullish Stop Hunt).
        """
        result = {"BULLISH_SWEEP": False, "BEARISH_SWEEP": False}
        if len(df) < 5:
            return result

        closes = df["close"].values
        highs  = df["high"].values
        lows   = df["low"].values

        # Expanded to 5 candles (= 5 minutes on M1) to catch more valid sweeps
        lookback_bars = 5
        
        # Collect recent structural levels to check
        eqh = pools.get("EQH", [])
        eql = pools.get("EQL", [])
        
        # Add recent swing highs/lows to levels
        sh_levels = [s["price"] for s in swings if s["type"] == "SH"][-3:]
        sl_levels = [s["price"] for s in swings if s["type"] == "SL"][-3:]

        # 1. Bullish Sweep (low sweeps EQL or recent swing lows, then wicks back up)
        all_low_levels = eql + sl_levels
        if all_low_levels:
            for i in range(len(df) - lookback_bars, len(df)):
                low_i = lows[i]
                close_i = closes[i]
                for lvl in all_low_levels:
                    # Low is below support, close is back above support (wick check)
                    if low_i < lvl and close_i > lvl:
                        result["BULLISH_SWEEP"] = True
                        break

        # 2. Bearish Sweep (high sweeps EQH or recent swing highs, then wicks back down)
        all_high_levels = eqh + sh_levels
        if all_high_levels:
            for i in range(len(df) - lookback_bars, len(df)):
                high_i = highs[i]
                close_i = closes[i]
                for lvl in all_high_levels:
                    # High is above resistance, close is back below resistance
                    if high_i > lvl and close_i < lvl:
                        result["BEARISH_SWEEP"] = True
                        break

        return result

    # ── Candle Pattern Confirmations ──────────────────────────────────────────

    def detect_candle_patterns(self, df: pd.DataFrame) -> Dict[str, bool]:
        """
        Detects Bullish/Bearish Engulfing or Pin Bars on the last closed candle.
        """
        result = {"BULLISH_ENGULFING": False, "BEARISH_ENGULFING": False, "BULLISH_PINBAR": False, "BEARISH_PINBAR": False}
        if len(df) < 3:
            return result

        opens  = df["open"].values
        highs  = df["high"].values
        lows   = df["low"].values
        closes = df["close"].values

        # Last closed candle is at index -2
        idx = -2
        
        o_curr, h_curr, l_curr, c_curr = opens[idx], highs[idx], lows[idx], closes[idx]
        o_prev, h_prev, l_prev, c_prev = opens[idx - 1], highs[idx - 1], lows[idx - 1], closes[idx - 1]

        body_curr = abs(c_curr - o_curr)
        body_prev = abs(c_prev - o_prev)
        rng_curr  = h_curr - l_curr
        
        if rng_curr <= 0:
            return result

        # 1. Engulfing checks
        # Bullish Engulfing: previous bearish, current bullish, current body engulfs previous body
        if c_prev < o_prev and c_curr > o_curr:
            if c_curr >= o_prev and o_curr <= c_prev:
                result["BULLISH_ENGULFING"] = True
        
        # Bearish Engulfing: previous bullish, current bearish, current body engulfs previous body
        if c_prev > o_prev and c_curr < o_curr:
            if c_curr <= o_prev and o_curr >= c_prev:
                result["BEARISH_ENGULFING"] = True

        # 2. Pin Bar checks (Pin bar wick size >= 60% of total range, body <= 25% of range)
        body_pct = body_curr / rng_curr
        if body_pct <= 0.25:
            # Bullish Pin Bar: long lower wick (body in top 35% of range)
            lower_wick = min(o_curr, c_curr) - l_curr
            if lower_wick >= 0.60 * rng_curr:
                result["BULLISH_PINBAR"] = True
            
            # Bearish Pin Bar: long upper wick (body in bottom 35% of range)
            upper_wick = h_curr - max(o_curr, c_curr)
            if upper_wick >= 0.60 * rng_curr:
                result["BEARISH_PINBAR"] = True

        return result

    # ── Session Filter ────────────────────────────────────────────────────────

    def check_session(self, current_time_utc: datetime) -> Tuple[bool, bool]:
        """
        Returns (is_active_session, is_overlap_session).
        Active sessions: Asia (00:00-08:00 UTC), London (07:00-15:00 UTC), New York (12:00-21:00 UTC).
        'Overlap' (c6 point) = any of the 3 named sessions is active (generous for M1 scalping).
        WIB reference: Asia = 07:00-15:00 WIB, London = 14:00-22:00 WIB, NY = 19:00-04:00 WIB.
        """
        # Convert datetime to time object
        t = current_time_utc.time()
        
        # Asia session: 00:00 to 08:00 UTC (07:00–15:00 WIB)
        asia_start  = time(0, 0)
        asia_end    = time(8, 0)
        is_asia = (asia_start <= t < asia_end)

        # London: 07:00 to 15:00 UTC (14:00–22:00 WIB)
        london_start = time(7, 0)
        london_end   = time(15, 0)
        is_london = (london_start <= t < london_end)
        
        # New York: 12:00 to 21:00 UTC (19:00–04:00 WIB)
        ny_start = time(12, 0)
        ny_end   = time(21, 0)
        is_ny = (ny_start <= t < ny_end)

        is_active = is_asia or is_london or is_ny
        # c6 point is awarded whenever ANY named session is active (not just overlap)
        is_overlap = is_active
        
        # Friday afternoon filter: Avoid new trades after 19:00 UTC on Friday
        if current_time_utc.weekday() == 4 and t >= time(19, 0):
            return False, False

        return is_active, is_overlap

    # ── Confluence & Strategy Evaluator ────────────────────────────────────────

    def evaluate_market(self, data: Dict[str, Any], bias_filter: str = "OFF") -> Dict[str, Any]:
        """
        Main entry point for evaluating confluences.
        
        Args:
            data: Dict containing:
                "macro": H4 DataFrame
                "intermediate": H1 DataFrame
                "main": M15 DataFrame
                "tick": Dict with latest bid/ask
            bias_filter: Current Telegram bias ("BUY", "SELL", or "OFF")
        """
        symbol = data["symbol"]
        df_h4  = data["macro"]
        df_h1  = data["intermediate"]
        df_m15 = data["main"]
        df_m15_real = data.get("m15")
        tick   = data["tick"]
        jst_up_prob = data.get("jst_up_prob", 0.5)

        # ── Swing structure ──
        swings_h4  = self.detect_swings(df_h4,  self.swing_left_h4,  self.swing_right_h4)
        swings_h1  = self.detect_swings(df_h1,  self.swing_left_h1,  self.swing_right_h1)
        swings_m1  = self.detect_swings(df_m15, self.swing_left_m15, self.swing_right_m15)
        
        # ── Swing structure for real M15 if available ──
        if df_m15_real is not None:
            swings_m15 = self.detect_swings(df_m15_real, self.swing_left_m15, self.swing_right_m15)
            m15_trend, _ = self.detect_structure(df_m15_real, swings_m15)
        else:
            m15_trend = "WAIT"

        # ── Trend direction ──
        h4_trend, _ = self.detect_structure(df_h4, swings_h4)
        h1_trend, h1_break = self.detect_structure(df_h1, swings_h1)
        m1_trend, m1_break = self.detect_structure(df_m15, swings_m1)

        # ── Key Levels: OB & FVG ──
        h1_obs  = self.find_order_blocks(df_h1)
        h1_fvgs = self.find_fvgs(df_h1)

        # ── Liquidity & Stop Hunts ──
        pools_h1  = self.find_liquidity_pools(swings_h1)
        pools_m1  = self.find_liquidity_pools(swings_m1)
        m1_sweeps = self.detect_liquidity_sweep(df_m15, swings_m1, pools_m1)

        # ── Candlestick Patterns ──
        m1_patterns = self.detect_candle_patterns(df_m15)

        # ── Session & Timing ──
        now_utc = datetime.utcnow()
        is_session_active, is_overlap = self.check_session(now_utc)

        # ── CONFLUENCE CHECKLIST: BUY ──
        # 1. H4 Trend Alignment
        c1_buy = (h4_trend == "BULLISH")
        
        # 2. H1 OB/FVG hit (Current Ask price touching unmitigated H1 Bullish OB or FVG)
        ask_price = tick["ask"]
        c2_buy = False
        bullish_ob_zone = None
        
        # Check H1 Bullish OBs
        bull_obs = [ob for ob in h1_obs if ob["type"] == "BULLISH"]
        for ob in bull_obs:
            if ob["low"] <= ask_price <= ob["high"] * 1.0005:
                c2_buy = True
                bullish_ob_zone = ob
                break
                
        # Check H1 Bullish FVGs
        if not c2_buy:
            bull_fvgs = [f for f in h1_fvgs if f["type"] == "BULLISH"]
            for f in bull_fvgs:
                if f["bottom"] <= ask_price <= f["top"] * 1.0005:
                    c2_buy = True
                    break

        # 3. M1 Reversal (CHoCH in BUY direction)
        c3_buy = (m1_break is not None and m1_break["type"] == "CHoCH" and m1_break["direction"] == "BULLISH")
        # Alternative: if structure is already bullish on M1
        if not c3_buy:
            c3_buy = (m1_trend == "BULLISH")

        # 4. Liquidity Sweep
        c4_buy = m1_sweeps["BULLISH_SWEEP"]

        # 5. Candle Confirmation
        c5_buy = m1_patterns["BULLISH_ENGULFING"] or m1_patterns["BULLISH_PINBAR"]

        # 6. Session Timing
        c6_buy = is_overlap

        # Calculate BUY Score (Force to 0 if macro trend is BEARISH to prevent buying in downtrend)
        if h4_trend == "BEARISH":
            buy_score = 0
        else:
            buy_score = sum([c1_buy, c2_buy, c3_buy, c4_buy, c5_buy, c6_buy])

        # ── CONFLUENCE CHECKLIST: SELL ──
        # 1. H4 Trend Alignment
        c1_sell = (h4_trend == "BEARISH")
        
        # 2. H1 OB/FVG hit (Current Bid price touching unmitigated H1 Bearish OB or FVG)
        bid_price = tick["bid"]
        c2_sell = False
        bearish_ob_zone = None
        
        # Check H1 Bearish OBs
        bear_obs = [ob for ob in h1_obs if ob["type"] == "BEARISH"]
        for ob in bear_obs:
            if ob["low"] * 0.9995 <= bid_price <= ob["high"]:
                c2_sell = True
                bearish_ob_zone = ob
                break
                
        # Check H1 Bearish FVGs
        if not c2_sell:
            bear_fvgs = [f for f in h1_fvgs if f["type"] == "BEARISH"]
            for f in bear_fvgs:
                if f["bottom"] * 0.9995 <= bid_price <= f["top"]:
                    c2_sell = True
                    break

        # 3. M1 Reversal (CHoCH in SELL direction)
        c3_sell = (m1_break is not None and m1_break["type"] == "CHoCH" and m1_break["direction"] == "BEARISH")
        # Alternative: if structure is already bearish on M1
        if not c3_sell:
            c3_sell = (m1_trend == "BEARISH")

        # 4. Liquidity Sweep
        c4_sell = m1_sweeps["BEARISH_SWEEP"]

        # 5. Candle Confirmation
        c5_sell = m1_patterns["BEARISH_ENGULFING"] or m1_patterns["BEARISH_PINBAR"]

        # 6. Session Timing
        c6_sell = is_overlap

        # Calculate SELL Score (Force to 0 if macro trend is BULLISH to prevent selling in uptrend)
        if h4_trend == "BULLISH":
            sell_score = 0
        else:
            sell_score = sum([c1_sell, c2_sell, c3_sell, c4_sell, c5_sell, c6_sell])

        # ── Print diagnostic logs ──
        print(f"\n📊 [SMC ENGINE] Evaluating {symbol} at {now_utc.strftime('%H:%M:%S')} UTC...")
        print(f"   H1 Trend: {h4_trend} | M15 Trend: {h1_trend} | M5 Trend: {m1_trend}")
        print(f"   M15 unmitigated OBs: {len(h1_obs)} | FVGs: {len(h1_fvgs)}")
        print(f"   M5 Liquidity Sweep: {m1_sweeps}")
        print(f"   M5 Patterns: {m1_patterns}")
        print(f"   Session active: {is_session_active} (Overlap={is_overlap})")
        print(f"   🔮 JST Prediction: BUY Prob = {jst_up_prob*100:.1f}% | SELL Prob = {(1.0-jst_up_prob)*100:.1f}%")
        print(f"   👉 BUY Score: {buy_score}/6 | Checklist: {[int(x) for x in [c1_buy, c2_buy, c3_buy, c4_buy, c5_buy, c6_buy]]}")
        print(f"   👉 SELL Score: {sell_score}/6 | Checklist: {[int(x) for x in [c1_sell, c2_sell, c3_sell, c4_sell, c5_sell, c6_sell]]}")

        # ── Determine Execution Signals ──
        # Check time restriction (must trade only in London/NY session hours unless score >= 5)
        # However, score threshold itself is 5, so if we hit 5/6, we can trade anytime.
        # If score < 5, but we are inside session hours, we still can't trade (needs 5/6 anyway).
        # So we check if score is >= 5.
        
        action = "WAIT"
        score = 0
        reason = "No confluences met."
        target_sl_structure = None
        confluences_list = []

        # Enforce bias overrides from Telegram
        allow_buy = (bias_filter in ("BUY", "OFF"))
        allow_sell = (bias_filter in ("SELL", "OFF"))

        # MANDATORY RULE: Never trade against the macro trend!
        # BUY requires H1 Trend == BULLISH (c1_buy == True)
        # SELL requires H1 Trend == BEARISH (c1_sell == True)
        if buy_score >= self.confluence_threshold and c1_buy and buy_score >= sell_score and allow_buy:
            action = "BUY"
            score = buy_score
            confluences_list = ["H4 Trend UP", "H1 Zone Hit", "M1 Trend UP", "Liq Sweep", "M1 Candle", "Session Overlap"]
            confluences_triggered = [confluences_list[idx] for idx, val in enumerate([c1_buy, c2_buy, c3_buy, c4_buy, c5_buy, c6_buy]) if val]
            reason = f"BUY setup triggered with {buy_score}/6 confluences: {', '.join(confluences_triggered)}"
            
            # SL placement structure level:
            # Below M1 Swing Low or below H1 Order Block (whichever is tighter/closer to entry)
            sl_list = [s for s in swings_m1 if s["type"] == "SL"]
            m1_sl = sl_list[-1]["price"] if sl_list else df_m15["low"].iloc[-20:].min()
            h1_ob_low = bullish_ob_zone["low"] if bullish_ob_zone else m1_sl
            # Closer to entry = higher value (tighter SL)
            target_sl_structure = max(m1_sl, h1_ob_low)

        elif sell_score >= self.confluence_threshold and c1_sell and allow_sell:
            action = "SELL"
            score = sell_score
            confluences_list = ["H4 Trend DOWN", "H1 Zone Hit", "M1 Trend DOWN", "Liq Sweep", "M1 Candle", "Session Overlap"]
            confluences_triggered = [confluences_list[idx] for idx, val in enumerate([c1_sell, c2_sell, c3_sell, c4_sell, c5_sell, c6_sell]) if val]
            reason = f"SELL setup triggered with {sell_score}/6 confluences: {', '.join(confluences_triggered)}"
            
            # SL placement structure level:
            # Above M1 Swing High or above H1 Order Block (whichever is tighter/closer to entry)
            sh_list = [s for s in swings_m1 if s["type"] == "SH"]
            m1_sh = sh_list[-1]["price"] if sh_list else df_m15["high"].iloc[-20:].max()
            h1_ob_high = bearish_ob_zone["high"] if bearish_ob_zone else m1_sh
            # Closer to entry = lower value (tighter SL)
            target_sl_structure = min(m1_sh, h1_ob_high)

        # Session block safety check
        if action != "WAIT" and data.get("session_filter_enabled", True) and not is_session_active and score < 5:
            # Block trade if outside London/NY hours and confluence is less than 5
            action = "WAIT"
            reason = f"Blocked by Session Filter (Outside London/NY sessions and score={score} < 5)"

        return {
            "action": action,
            "score": score,
            "confluences_triggered": [confluences_list[idx] for idx, val in enumerate([c1_buy, c2_buy, c3_buy, c4_buy, c5_buy, c6_buy] if action == "BUY" else [c1_sell, c2_sell, c3_sell, c4_sell, c5_sell, c6_sell]) if val] if action != "WAIT" else [],
            "reason": reason,
            "sl_structure_price": target_sl_structure,
            "h4_trend": h4_trend,
            "h1_trend": h1_trend,
            "m15_trend": m15_trend,
            "m5_trend": m1_trend
        }
