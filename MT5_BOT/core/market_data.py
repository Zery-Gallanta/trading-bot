"""
core/market_data.py

Manages MetaTrader 5 connection lifecycle and fetches multi-timeframe candle data (H4, H1, M15) 
for the XAU Survival SMC Sniper bot.
"""

import time
from typing import Optional, Dict, Any, Tuple

import numpy as np
import pandas as pd
import pandas_ta as ta

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False

from utils.logger import logger

# ── Timeframe string → MT5 constant mapping ───────────────────────────────────
def _build_tf_map() -> Dict[str, int]:
    if MT5_AVAILABLE:
        return {
            "M1":   mt5.TIMEFRAME_M1,
            "M5":   mt5.TIMEFRAME_M5,
            "M15":  mt5.TIMEFRAME_M15,
            "M30":  mt5.TIMEFRAME_M30,
            "H1":   mt5.TIMEFRAME_H1,
            "H4":   mt5.TIMEFRAME_H4,
            "D1":   mt5.TIMEFRAME_D1,
        }
    return {"M1": 1, "M5": 5, "M15": 15, "M30": 30, "H1": 16385, "H4": 16388, "D1": 16408}

TF_MAP = _build_tf_map()


class MarketDataManager:
    """
    Handles all MT5 connectivity and candle data retrieval for H4, H1, and M15.
    """

    MAX_RECONNECT_ATTEMPTS = 4
    RECONNECT_BASE_DELAY   = 3     # seconds

    def __init__(self, config: Dict[str, Any], dry_run: bool = False):
        self.config = config
        self.dry_run = dry_run
        self._connected = False

        mt5_cfg = config["mt5"]
        self.login      = int(mt5_cfg["login"])
        self.password   = str(mt5_cfg["password"])
        self.server     = str(mt5_cfg["server"])
        self.path       = mt5_cfg.get("path") or None
        self.timeout_ms = int(mt5_cfg.get("timeout_ms", 10000))

        trading = config["trading"]
        self.symbol     = trading["symbol"]
        self.tf_main_str  = trading.get("timeframe_main", "M15")
        self.tf_inter_str = trading.get("timeframe_intermediate", "H1")
        self.tf_macro_str = trading.get("timeframe_macro", "H4")

        self.tf_main  = TF_MAP.get(self.tf_main_str,  TF_MAP["M15"])
        self.tf_inter = TF_MAP.get(self.tf_inter_str, TF_MAP["H1"])
        self.tf_macro = TF_MAP.get(self.tf_macro_str, TF_MAP["H4"])

        bot = config.get("bot", {})
        self.candles_h4  = int(bot.get("candles_h4",  200))
        self.candles_h1  = int(bot.get("candles_h1",  200))
        self.candles_m15 = int(bot.get("candles_m15", 200))

        ind = config.get("indicators", {})
        self.atr_period  = int(ind.get("atr_period", 14))

    # ── Connection Management ──────────────────────────────────────────────────

    def connect(self) -> bool:
        """Initialise and authenticate with the MT5 terminal."""
        if self.dry_run:
            logger.info("[DRY-RUN] MT5 connection skipped.")
            self._connected = True
            return True

        if not MT5_AVAILABLE:
            logger.critical("MetaTrader5 package missing. Cannot connect.")
            return False

        logger.info(f"Connecting → MT5 | server={self.server} | login={self.login}")
        kwargs: Dict[str, Any] = dict(
            login=self.login, password=self.password,
            server=self.server, timeout=self.timeout_ms,
        )
        if self.path:
            kwargs["path"] = self.path

        if not mt5.initialize(**kwargs):
            logger.error(f"mt5.initialize() failed: {mt5.last_error()}")
            return False

        if not mt5.symbol_select(self.symbol, True):
            logger.error(f"symbol_select('{self.symbol}') failed: {mt5.last_error()}")
            mt5.shutdown()
            return False

        info = mt5.terminal_info()
        logger.info(f"MT5 connected ✔ | terminal={info.name} | build={info.build}")
        self._connected = True
        return True

    def ensure_connected(self) -> bool:
        """Verify MT5 is active, attempting reconnect if disconnected."""
        if self.dry_run:
            return True
        if not MT5_AVAILABLE:
            return False

        info = mt5.terminal_info()
        if info is not None and info.connected:
            return True

        logger.warning("MT5 disconnected — attempting reconnect...")
        mt5.shutdown()

        for attempt in range(1, self.MAX_RECONNECT_ATTEMPTS + 1):
            delay = self.RECONNECT_BASE_DELAY * attempt
            logger.info(f"Reconnect attempt {attempt}/{self.MAX_RECONNECT_ATTEMPTS} in {delay}s…")
            time.sleep(delay)
            if self.connect():
                return True

        logger.critical("All reconnect attempts failed.")
        return False

    def shutdown(self):
        if not self.dry_run and MT5_AVAILABLE and self._connected:
            mt5.shutdown()
            self._connected = False
            logger.info("MT5 connection closed.")

    # ── Rates Fetching ────────────────────────────────────────────────────────

    def _fetch_rates(self, timeframe: int, count: int) -> Optional[pd.DataFrame]:
        """Fetch OHLCV candles from MT5 into a DataFrame."""
        if not self.ensure_connected():
            logger.error("Cannot fetch rates — MT5 not connected.")
            return None

        rates = mt5.copy_rates_from_pos(self.symbol, timeframe, 0, count)
        if rates is None or len(rates) == 0:
            logger.error(f"copy_rates_from_pos() empty: {mt5.last_error()}")
            return None

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        df.set_index("time", inplace=True)
        return df

    def _mock_rates(self, count: int, seed: int = 0, tf_str: str = "M15") -> pd.DataFrame:
        """Generate synthetic OHLCV data for dry-run testing."""
        rng = np.random.default_rng(seed)
        close = 2300.0 + np.cumsum(rng.normal(0, 2.0, count))
        spread = np.abs(rng.normal(0.40, 0.10, count))
        df = pd.DataFrame({
            "open":        close - rng.uniform(-1.0, 1.0, count),
            "high":        close + spread + rng.uniform(0.1, 1.5, count),
            "low":         close - spread - rng.uniform(0.1, 1.5, count),
            "close":       close,
            "tick_volume": rng.integers(100, 1000, count),
        })
        df.index = pd.date_range(end=pd.Timestamp.now(), periods=count, freq=tf_str)
        return df

    # ── Public API ────────────────────────────────────────────────────────────

    def get_processed_data(self) -> Optional[Dict[str, Any]]:
        """
        Fetch & process candles for H4, H1, and M15 timeframes.
        """
        try:
            if self.dry_run:
                df_h4_raw  = self._mock_rates(self.candles_h4,  seed=10, tf_str="4h")
                df_h1_raw  = self._mock_rates(self.candles_h1,  seed=20, tf_str="1h")
                df_m15_raw = self._mock_rates(self.candles_m15, seed=30, tf_str="15min")
            else:
                df_h4_raw  = self._fetch_rates(self.tf_macro, self.candles_h4)
                df_h1_raw  = self._fetch_rates(self.tf_inter, self.candles_h1)
                df_m15_raw = self._fetch_rates(self.tf_main,  self.candles_m15)

            if df_h4_raw is None or df_h1_raw is None or df_m15_raw is None:
                logger.error("Failed to retrieve rates from broker.")
                return None

            df_h4  = df_h4_raw.copy()
            df_h1  = df_h1_raw.copy()
            df_m15 = df_m15_raw.copy()

            # Compute ATR only on Main entry timeframe (M15) for trailing stop / risk checks
            df_m15["atr"] = ta.atr(df_m15["high"], df_m15["low"], df_m15["close"], length=self.atr_period)

            # Latest tick
            if self.dry_run:
                close = df_m15["close"].iloc[-1]
                tick_data = {"bid": close, "ask": close + 0.40}
            else:
                tick = mt5.symbol_info_tick(self.symbol)
                if tick is None:
                    logger.error(f"symbol_info_tick() failed: {mt5.last_error()}")
                    return None
                tick_data = {"bid": tick.bid, "ask": tick.ask}

            return {
                "symbol":       self.symbol,
                "macro":        df_h4,
                "intermediate": df_h1,
                "main":         df_m15,
                "tick":         tick_data,
            }

        except Exception as exc:
            logger.exception(f"get_processed_data() error: {exc}")
            return None

    def get_current_atr(self, data: Dict[str, Any]) -> float:
        """Extract the latest ATR value from processed data."""
        try:
            val = data["main"]["atr"].iloc[-1]
            return float(val) if not pd.isna(val) else 0.0
        except Exception:
            return 0.0
