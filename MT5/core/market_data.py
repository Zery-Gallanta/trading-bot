"""
core/market_data.py

Handles all MT5 connection management and market data fetching with technical indicator
calculation (EMA, RSI, MACD, ATR) for the Smart Gambler trading bot.
"""

import time
from typing import Optional, Dict, Any

import pandas as pd
import pandas_ta as ta

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False

from utils.logger import logger


# Map human-readable timeframe strings to MT5 constants
TIMEFRAME_MAP = {
    "M1":  1,   # mt5.TIMEFRAME_M1
    "M5":  5,
    "M15": 15,
    "M30": 30,
    "H1":  16385,
    "H4":  16388,
    "D1":  16408,
}

if MT5_AVAILABLE:
    TIMEFRAME_MAP = {
        "M1":  mt5.TIMEFRAME_M1,
        "M5":  mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1":  mt5.TIMEFRAME_H1,
        "H4":  mt5.TIMEFRAME_H4,
        "D1":  mt5.TIMEFRAME_D1,
    }


class MarketDataManager:
    """
    Manages MetaTrader 5 connection lifecycle and provides processed
    market data with technical indicators for trading decisions.
    """

    def __init__(self, config: Dict[str, Any], dry_run: bool = False):
        """
        Initialize the market data manager.

        Args:
            config: Parsed configuration dictionary from config.yaml.
            dry_run: If True, skip real MT5 connections and return mock data.
        """
        self.config = config
        self.dry_run = dry_run
        self._connected = False

        mt5_cfg = config['mt5']
        self.login = int(mt5_cfg['login'])
        self.password = str(mt5_cfg['password'])
        self.server = str(mt5_cfg['server'])
        self.path = mt5_cfg.get('path', None)
        self.timeout_ms = int(mt5_cfg.get('timeout_ms', 10000))

        trading_cfg = config['trading']
        self.symbol = trading_cfg['symbol']
        self.tf_main_str = trading_cfg['timeframe_main']
        self.tf_trend_str = trading_cfg['timeframe_trend']
        self.tf_main = TIMEFRAME_MAP.get(self.tf_main_str, TIMEFRAME_MAP["M15"])
        self.tf_trend = TIMEFRAME_MAP.get(self.tf_trend_str, TIMEFRAME_MAP["H1"])

        bot_cfg = config.get('bot', {})
        self.candles_main = int(bot_cfg.get('candles_main', 150))
        self.candles_trend = int(bot_cfg.get('candles_trend', 100))

    # -----------------------------------------------------------------------
    # Connection Management
    # -----------------------------------------------------------------------

    def connect(self) -> bool:
        """
        Initialize and authenticate the MT5 terminal connection.

        Returns:
            True if connected successfully, False otherwise.
        """
        if self.dry_run:
            logger.info("[DRY-RUN] Skipping real MT5 connection.")
            self._connected = True
            return True

        if not MT5_AVAILABLE:
            logger.error("MetaTrader5 package is not installed. Cannot connect.")
            return False

        logger.info(f"Connecting to MT5 | Server: {self.server} | Login: {self.login}")

        kwargs = {
            "login": self.login,
            "password": self.password,
            "server": self.server,
            "timeout": self.timeout_ms,
        }
        if self.path:
            kwargs["path"] = self.path

        if not mt5.initialize(**kwargs):
            err = mt5.last_error()
            logger.error(f"MT5 initialize() failed. Error: {err}")
            return False

        # Activate the target symbol in Market Watch
        if not mt5.symbol_select(self.symbol, True):
            err = mt5.last_error()
            logger.error(f"Failed to select symbol '{self.symbol}'. Error: {err}")
            mt5.shutdown()
            return False

        info = mt5.terminal_info()
        logger.info(
            f"MT5 connected. Terminal: {info.name} | "
            f"Build: {info.build} | Connected: {info.connected}"
        )
        self._connected = True
        return True

    def ensure_connected(self) -> bool:
        """
        Verify connection is active; attempt reconnect if not.

        Returns:
            True if connected (or reconnected), False on failure.
        """
        if self.dry_run:
            return True

        if not MT5_AVAILABLE:
            return False

        info = mt5.terminal_info()
        if info is not None and info.connected:
            return True

        logger.warning("MT5 connection lost. Attempting to reconnect...")
        mt5.shutdown()
        time.sleep(3)

        for attempt in range(1, 4):
            logger.info(f"Reconnect attempt {attempt}/3...")
            if self.connect():
                logger.info("Reconnection successful.")
                return True
            time.sleep(5 * attempt)

        logger.error("All reconnection attempts failed.")
        return False

    def shutdown(self):
        """Gracefully shut down the MT5 connection."""
        if not self.dry_run and MT5_AVAILABLE and self._connected:
            mt5.shutdown()
            self._connected = False
            logger.info("MT5 connection shut down.")

    # -----------------------------------------------------------------------
    # Data Fetching
    # -----------------------------------------------------------------------

    def _fetch_candles(self, timeframe, count: int) -> Optional[pd.DataFrame]:
        """
        Fetch OHLCV candles from MT5 for the configured symbol.

        Args:
            timeframe: MT5 timeframe constant.
            count: Number of candles to retrieve.

        Returns:
            DataFrame with OHLCV columns, or None on error.
        """
        if not self.ensure_connected():
            logger.error("Cannot fetch candles: MT5 is not connected.")
            return None

        rates = mt5.copy_rates_from_pos(self.symbol, timeframe, 0, count)
        if rates is None or len(rates) == 0:
            err = mt5.last_error()
            logger.error(
                f"copy_rates_from_pos() returned no data for {self.symbol} "
                f"TF={timeframe}. Error: {err}"
            )
            return None

        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def _mock_candles(self, count: int = 100) -> pd.DataFrame:
        """Generate fake OHLCV candles for dry-run testing."""
        import numpy as np
        np.random.seed(42)
        base_price = 3000.0
        closes = base_price + np.cumsum(np.random.randn(count) * 10)
        df = pd.DataFrame({
            'open': closes - np.abs(np.random.randn(count) * 5),
            'high': closes + np.abs(np.random.randn(count) * 8),
            'low': closes - np.abs(np.random.randn(count) * 8),
            'close': closes,
            'tick_volume': np.random.randint(100, 1000, count),
        })
        idx = pd.date_range(end=pd.Timestamp.now(), periods=count, freq='15min')
        df.index = idx
        return df

    # -----------------------------------------------------------------------
    # Indicator Calculation
    # -----------------------------------------------------------------------

    def _calculate_indicators(self, df: pd.DataFrame) -> Optional[pd.DataFrame]:
        """
        Compute EMA (9, 21, 50), RSI (14), MACD (12,26,9), and ATR (14).

        Args:
            df: Raw OHLCV DataFrame.

        Returns:
            DataFrame with indicator columns appended, or None on error.
        """
        if df is None or df.empty:
            logger.error("Cannot calculate indicators: DataFrame is empty or None.")
            return None

        df = df.copy()

        try:
            df['ema_9']  = ta.ema(df['close'], length=9)
            df['ema_21'] = ta.ema(df['close'], length=21)
            df['ema_50'] = ta.ema(df['close'], length=50)
            df['rsi']    = ta.rsi(df['close'], length=14)
            df['atr']    = ta.atr(df['high'], df['low'], df['close'], length=14)

            macd_result = ta.macd(df['close'], fast=12, slow=26, signal=9)
            if macd_result is not None and not macd_result.empty:
                df['macd']        = macd_result.iloc[:, 0]  # MACD line
                df['macd_signal'] = macd_result.iloc[:, 1]  # Signal line
                df['macd_hist']   = macd_result.iloc[:, 2]  # Histogram
            else:
                df['macd'] = df['macd_signal'] = df['macd_hist'] = None
                logger.warning("MACD calculation returned no data.")

        except Exception as e:
            logger.exception(f"Exception during indicator calculation: {e}")
            return None

        return df

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def _safe_float(self, series, idx=-1):
        """Safely extract a float value from a series, returning None if NaN."""
        try:
            val = series.iloc[idx]
            return float(val) if not pd.isna(val) else None
        except Exception:
            return None

    def get_market_summary(self) -> Optional[Dict[str, Any]]:
        """
        Fetch, process, and summarize market data for both timeframes.
        This is the main public method called by the trading loop.

        Returns:
            A dictionary of market context ready to be passed to the AI engine,
            or None if data retrieval fails.
        """
        try:
            if self.dry_run:
                df_raw = self._mock_candles(self.candles_main)
            else:
                df_raw = self._fetch_candles(self.tf_main, self.candles_main)

            df_main = self._calculate_indicators(df_raw)
            if df_main is None:
                return None

            if self.dry_run:
                df_trend_raw = self._mock_candles(self.candles_trend)
            else:
                df_trend_raw = self._fetch_candles(self.tf_trend, self.candles_trend)

            df_trend = self._calculate_indicators(df_trend_raw)
            if df_trend is None:
                return None

            # --- Extract current tick ---
            if not self.dry_run and MT5_AVAILABLE:
                tick = mt5.symbol_info_tick(self.symbol)
                if tick is None:
                    err = mt5.last_error()
                    logger.error(f"Failed to get tick for {self.symbol}. Error: {err}")
                    return None
                bid, ask = tick.bid, tick.ask
            else:
                bid = ask = float(df_main['close'].iloc[-1])

            # --- Build summary for AI prompt ---
            atr_value = self._safe_float(df_main['atr'])
            summary = {
                "symbol": self.symbol,
                "bid": round(bid, 5),
                "ask": round(ask, 5),
                "atr": round(atr_value, 5) if atr_value else None,
                "timeframe_main": {
                    "tf": self.tf_main_str,
                    "close":       round(float(df_main['close'].iloc[-1]), 5),
                    "ema_9":       round(self._safe_float(df_main['ema_9']), 5)  if self._safe_float(df_main['ema_9'])  else None,
                    "ema_21":      round(self._safe_float(df_main['ema_21']), 5) if self._safe_float(df_main['ema_21']) else None,
                    "ema_50":      round(self._safe_float(df_main['ema_50']), 5) if self._safe_float(df_main['ema_50']) else None,
                    "rsi":         round(self._safe_float(df_main['rsi']), 2)    if self._safe_float(df_main['rsi'])    else None,
                    "macd":        round(self._safe_float(df_main['macd']), 5)   if self._safe_float(df_main['macd'])   else None,
                    "macd_signal": round(self._safe_float(df_main['macd_signal']), 5) if self._safe_float(df_main['macd_signal']) else None,
                    "macd_hist":   round(self._safe_float(df_main['macd_hist']), 5)   if self._safe_float(df_main['macd_hist'])   else None,
                    "atr":         round(atr_value, 5) if atr_value else None,
                },
                "timeframe_trend": {
                    "tf": self.tf_trend_str,
                    "close":  round(float(df_trend['close'].iloc[-1]), 5),
                    "ema_50": round(self._safe_float(df_trend['ema_50']), 5) if self._safe_float(df_trend['ema_50']) else None,
                    "rsi":    round(self._safe_float(df_trend['rsi']), 2)    if self._safe_float(df_trend['rsi'])    else None,
                },
                "last_5_candles_m15": df_main[['open', 'high', 'low', 'close', 'tick_volume']].tail(5).round(5).to_dict(orient='records'),
            }

            logger.debug(f"Market summary generated. Bid={bid} | ATR={atr_value}")
            return summary

        except Exception as e:
            logger.exception(f"Unexpected error in get_market_summary: {e}")
            return None
