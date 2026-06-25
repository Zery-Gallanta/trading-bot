import time
import pandas as pd
import pandas_ta as ta
import MetaTrader5 as mt5
from utils.logger import logger

class MarketDataManager:
    def __init__(self, config):
        self.config = config
        self.symbol = config['trading']['symbol']
        self.tf_main_str = config['trading']['timeframe_main']
        self.tf_trend_str = config['trading']['timeframe_trend']
        
        # Map timeframe strings to MT5 constants
        self.tf_mapping = {
            "M1": mt5.TIMEFRAME_M1,
            "M5": mt5.TIMEFRAME_M5,
            "M15": mt5.TIMEFRAME_M15,
            "M30": mt5.TIMEFRAME_M30,
            "H1": mt5.TIMEFRAME_H1,
            "H4": mt5.TIMEFRAME_H4,
            "D1": mt5.TIMEFRAME_D1,
        }
        
        self.tf_main = self.tf_mapping.get(self.tf_main_str, mt5.TIMEFRAME_M15)
        self.tf_trend = self.tf_mapping.get(self.tf_trend_str, mt5.TIMEFRAME_H1)
        
    def connect_mt5(self):
        """Establish connection to MT5 terminal with auto-reconnect/retry logic."""
        if mt5.terminal_info() is not None:
            # Already connected
            return True
            
        logger.info("Initializing MetaTrader 5 connection...")
        
        login = int(self.config['mt5']['login'])
        password = self.config['mt5']['password']
        server = self.config['mt5']['server']
        path = self.config['mt5'].get('path', None)
        
        # Try connecting
        success = False
        if path:
            success = mt5.initialize(path=path, login=login, password=password, server=server)
        else:
            success = mt5.initialize(login=login, password=password, server=server)
            
        if not success:
            logger.error(f"MT5 initialization failed. Error code: {mt5.last_error()}")
            return False
            
        # Select the symbol
        if not mt5.symbol_select(self.symbol, True):
            logger.error(f"Failed to select symbol {self.symbol}. Error code: {mt5.last_error()}")
            mt5.shutdown()
            return False
            
        logger.info("Successfully connected to MetaTrader 5 and selected symbol.")
        return True

    def ensure_connected(self):
        """Ensure connection is active. Reconnects if disconnected."""
        if mt5.terminal_info() is None or not mt5.terminal_info().connected:
            logger.warning("MT5 terminal disconnected. Attempting to reconnect...")
            mt5.shutdown()
            time.sleep(2)
            return self.connect_mt5()
        return True

    def fetch_candles(self, timeframe, count=100):
        """Fetch historical candles for the configured symbol and timeframe."""
        if not self.ensure_connected():
            raise ConnectionError("MT5 is not connected.")
            
        # Fetch rates
        rates = mt5.copy_rates_from_pos(self.symbol, timeframe, 0, count)
        if rates is None or len(rates) == 0:
            error_code = mt5.last_error()
            logger.error(f"Failed to copy rates for {self.symbol} ({timeframe}). Error code: {error_code}")
            return None
            
        # Convert to pandas DataFrame
        df = pd.DataFrame(rates)
        df['time'] = pd.to_datetime(df['time'], unit='s')
        df.set_index('time', inplace=True)
        return df

    def calculate_indicators(self, df):
        """Calculate technical indicators using pandas-ta."""
        if df is None or len(df) == 0:
            return None
            
        # Standardize columns for pandas-ta
        # pandas_ta expects columns like open, high, low, close, volume
        # copy_rates_from_pos returns columns like open, high, low, close, tick_volume, spread, real_volume
        df = df.copy()
        
        # Calculate EMAs
        df['ema_9'] = ta.ema(df['close'], length=9)
        df['ema_21'] = ta.ema(df['close'], length=21)
        df['ema_50'] = ta.ema(df['close'], length=50)
        
        # Calculate RSI
        df['rsi'] = ta.rsi(df['close'], length=14)
        
        # Calculate MACD
        macd_df = ta.macd(df['close'], fast=12, slow=26, signal=9)
        if macd_df is not None:
            df['macd'] = macd_df['MACD_12_26_9']
            df['macd_signal'] = macd_df['MACDs_12_26_9']
            df['macd_hist'] = macd_df['MACDh_12_26_9']
        else:
            df['macd'] = 0.0
            df['macd_signal'] = 0.0
            df['macd_hist'] = 0.0
            
        # Calculate ATR (Average True Range)
        df['atr'] = ta.atr(df['high'], df['low'], df['close'], length=14)
        
        return df

    def get_market_summary(self):
        """Fetch and analyze data for main and trend timeframes, then build summary context."""
        try:
            if not self.ensure_connected():
                logger.error("Unable to gather market data: MT5 not connected.")
                return None
                
            # Fetch and process Main Timeframe (M15)
            df_main_raw = self.fetch_candles(self.tf_main, count=100)
            df_main = self.calculate_indicators(df_main_raw)
            
            # Fetch and process Trend Timeframe (H1)
            df_trend_raw = self.fetch_candles(self.tf_trend, count=100)
            df_trend = self.calculate_indicators(df_trend_raw)
            
            if df_main is None or df_trend is None:
                logger.error("Failed to calculate indicators (insufficient data).")
                return None
                
            # Extract latest bar data
            latest_main = df_main.iloc[-1]
            prev_main = df_main.iloc[-2]
            latest_trend = df_trend.iloc[-1]
            
            # Get current bid/ask prices
            tick = mt5.symbol_info_tick(self.symbol)
            if tick is None:
                logger.error(f"Failed to get symbol tick info for {self.symbol}. Error code: {mt5.last_error()}")
                return None
                
            summary = {
                "symbol": self.symbol,
                "bid": tick.bid,
                "ask": tick.ask,
                "timeframe_main": {
                    "tf": self.tf_main_str,
                    "close": float(latest_main['close']),
                    "prev_close": float(prev_main['close']),
                    "ema_9": float(latest_main['ema_9']) if not pd.isna(latest_main['ema_9']) else None,
                    "ema_21": float(latest_main['ema_21']) if not pd.isna(latest_main['ema_21']) else None,
                    "ema_50": float(latest_main['ema_50']) if not pd.isna(latest_main['ema_50']) else None,
                    "rsi": float(latest_main['rsi']) if not pd.isna(latest_main['rsi']) else None,
                    "macd": float(latest_main['macd']) if not pd.isna(latest_main['macd']) else None,
                    "macd_sig": float(latest_main['macd_signal']) if not pd.isna(latest_main['macd_signal']) else None,
                    "macd_hist": float(latest_main['macd_hist']) if not pd.isna(latest_main['macd_hist']) else None,
                    "atr": float(latest_main['atr']) if not pd.isna(latest_main['atr']) else None,
                },
                "timeframe_trend": {
                    "tf": self.tf_trend_str,
                    "close": float(latest_trend['close']),
                    "ema_50": float(latest_trend['ema_50']) if not pd.isna(latest_trend['ema_50']) else None,
                    "rsi": float(latest_trend['rsi']) if not pd.isna(latest_trend['rsi']) else None,
                },
                "recent_candles_m15": df_main[['open', 'high', 'low', 'close', 'tick_volume']].tail(5).to_dict(orient='index')
            }
            return summary
            
        except Exception as e:
            logger.exception(f"Exception error in get_market_summary: {e}")
            return None
            
    def shutdown(self):
        """Gracefully shut down MT5 connection."""
        logger.info("Shutting down MT5 connection...")
        mt5.shutdown()
