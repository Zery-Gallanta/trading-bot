import os
import sys
import joblib
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional
from sklearn.neural_network import MLPClassifier
from utils.logger import logger

try:
    import MetaTrader5 as mt5
    MT5_AVAILABLE = True
except ImportError:
    MT5_AVAILABLE = False

FEATURES_LIST = [
    'rsi', 'stoch_rsi_k', 'stoch_rsi_d', 'adx',
    'atr_ratio', 'bb_width', 'price_to_bb_lower',
    'ema_9_21_ratio', 'ema_50_200_ratio', 'volume_ratio', 'return_3c'
]

class AIEngine:
    def __init__(self, config: Dict[str, Any]):
        """
        Initialize local MLP Classifier predictor.
        """
        self.config = config
        
        # Determine symbol
        trading_cfg = config.get('trading', {})
        self.symbol = trading_cfg.get('symbol', '#ETHUSD')
        
        # Risk management multipliers
        risk_cfg = config.get('risk', {})
        self.max_sl_atr = float(risk_cfg.get('max_sl_atr_multiplier', 1.5))
        self.min_rr = float(risk_cfg.get('min_rr_ratio', 2.0))
        self.risk_pct = float(risk_cfg.get('risk_per_trade_pct', 5.0))
        
        ai_cfg = config.get('ai', {})
        self.confidence_threshold = int(ai_cfg.get('confidence_threshold', 55))
        
        # Directory where model will be saved
        self.model_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
        os.makedirs(self.model_dir, exist_ok=True)
        
        # Safe symbol name for filename
        safe_sym = self.symbol.replace("/", "_").replace(".", "_").replace("#", "")
        self.model_path = os.path.join(self.model_dir, f"model_{safe_sym}.joblib")
        
        # Train model on initialization if it doesn't exist
        self.ensure_model_trained()

    def get_model_path(self) -> str:
        return self.model_path

    def calculate_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if 'tick_volume' in df.columns and 'volume' not in df.columns:
            df['volume'] = df['tick_volume']
            
        # EMA
        df['ema9'] = df['close'].ewm(span=9, adjust=False).mean()
        df['ema21'] = df['close'].ewm(span=21, adjust=False).mean()
        df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
        df['ema200'] = df['close'].ewm(span=200, adjust=False).mean()

        # RSI(14)
        delta = df["close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.ewm(alpha=1/14, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1/14, adjust=False).mean()
        rs = avg_gain / (avg_loss + 1e-8)
        df['rsi'] = 100.0 - (100.0 / (1.0 + rs))

        # Stochastic RSI (14, 3, 3)
        rsi_min = df['rsi'].rolling(window=14).min()
        rsi_max = df['rsi'].rolling(window=14).max()
        stoch_rsi = np.where((rsi_max - rsi_min) > 0, (df['rsi'] - rsi_min) / (rsi_max - rsi_min), 0.5)
        stoch_rsi = pd.Series(stoch_rsi, index=df.index)
        df['stoch_rsi_k'] = stoch_rsi.rolling(window=3).mean() * 100
        df['stoch_rsi_d'] = df['stoch_rsi_k'].rolling(window=3).mean()

        # ADX(14) & ATR(14)
        high = df['high']
        low = df['low']
        close = df['close']

        tr1 = high - low
        tr2 = (high - close.shift(1)).abs()
        tr3 = (low - close.shift(1)).abs()
        tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

        df['atr'] = tr.ewm(alpha=1/14, adjust=False).mean()

        up_move = high.diff()
        down_move = -low.diff()

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

        plus_dm = pd.Series(plus_dm, index=df.index)
        minus_dm = pd.Series(minus_dm, index=df.index)

        plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean() / (df['atr'] + 1e-8)
        minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / (df['atr'] + 1e-8)

        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di + 1e-8)
        df['adx'] = dx.ewm(alpha=1/14, adjust=False).mean()

        # Bollinger Bands
        df['bb_middle'] = df['close'].rolling(window=20).mean()
        df['bb_std'] = df['close'].rolling(window=20).std()
        df['bb_upper'] = df['bb_middle'] + (2 * df['bb_std'])
        df['bb_lower'] = df['bb_middle'] - (2 * df['bb_std'])

        # MACD
        df['macd_fast'] = df['close'].ewm(span=12, adjust=False).mean()
        df['macd_slow'] = df['close'].ewm(span=26, adjust=False).mean()
        df['macd'] = df['macd_fast'] - df['macd_slow']
        df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
        df['macd_hist'] = df['macd'] - df['macd_signal']

        return df

    def calculate_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        if 'tick_volume' in df.columns and 'volume' not in df.columns:
            df['volume'] = df['tick_volume']
        df['atr_ratio'] = df['atr'] / (df['close'] + 1e-8)
        df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / (df['bb_middle'] + 1e-8)
        df['price_to_bb_lower'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-8)
        df['ema_9_21_ratio'] = df['ema9'] / (df['ema21'] + 1e-8)
        df['ema_50_200_ratio'] = df['ema50'] / (df['ema200'] + 1e-8)
        df['volume_sma20'] = df['volume'].rolling(window=20).mean()
        df['volume_ratio'] = df['volume'] / (df['volume_sma20'] + 1e-8)
        df['return_3c'] = df['close'].pct_change(periods=3)
        return df

    def train_model(self, ohlcv_df: pd.DataFrame) -> bool:
        """Trains the JST MLP model and saves it."""
        logger.info(f"🧠 Training JST model for {self.symbol} with {len(ohlcv_df)} bars...")
        try:
            if len(ohlcv_df) < 200:
                logger.warning(f"Not enough candles to train JST for {self.symbol} (need >= 200, got {len(ohlcv_df)})")
                return False

            df = self.calculate_indicators(ohlcv_df)
            df = self.calculate_features(df)

            # Target: 1 if close price increases in the next 4 bars, else 0
            df['target'] = (df['close'].shift(-4) > df['close']).astype(int)
            df_clean = df[FEATURES_LIST + ['target']].dropna()

            if len(df_clean) < 150:
                logger.warning(f"Not enough clean training samples for {self.symbol} after dropna")
                return False

            X = df_clean[FEATURES_LIST].values
            y = df_clean['target'].values

            # Initialize MLP Classifier
            mlp = MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation='relu',
                solver='adam',
                max_iter=500,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.1
            )
            mlp.fit(X, y)

            # Save the trained model
            joblib.dump(mlp, self.model_path)
            logger.info(f"✅ JST model for {self.symbol} trained successfully and saved to {self.model_path}")
            return True
        except Exception as e:
            logger.exception(f"❌ Failed to train JST model for {self.symbol}: {e}")
            return False

    def ensure_model_trained(self):
        """Train model if not already present."""
        if os.path.exists(self.model_path):
            logger.info(f"🧠 Found existing JST model for {self.symbol} at {self.model_path}")
            return

        logger.info(f"🧠 JST model not found for {self.symbol}. Attempting to pull historical data to train model...")
        try:
            import MetaTrader5 as mt5
            # Ensure initialized
            if mt5.terminal_info() is None:
                if not mt5.initialize(
                    login=int(self.config['mt5']['login']),
                    password=str(self.config['mt5']['password']),
                    server=str(self.config['mt5']['server'])
                ):
                    logger.error("Failed to initialize MT5 for training.")
                    return

            rates = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_M15, 0, 1000)
            if rates is not None and len(rates) > 0:
                df = pd.DataFrame(rates)
                df['time'] = pd.to_datetime(df['time'], unit='s')
                df.set_index('time', inplace=True)
                self.train_model(df)
            else:
                logger.warning(f"Could not copy rates from MT5 for {self.symbol} training. Will load root model.joblib if available.")
        except Exception as e:
            logger.error(f"Error during initial JST model training: {e}")

    def predict(self, ohlcv_df: pd.DataFrame) -> float:
        """
        Predicts upward probability for the latest closed candle (index -2).
        Returns probability of increase (0.0 to 1.0), or 0.5 on error/missing model.
        """
        try:
            model_path = self.model_path
            # Fallback to root model.joblib if specific one doesn't exist
            if not os.path.exists(model_path):
                root_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "model.joblib")
                if os.path.exists(root_path):
                    model_path = root_path
                    logger.info(f"🧠 Loading fallback root model from {model_path}")
                else:
                    logger.warning(f"Model file not found. Returning default probability 0.5")
                    return 0.5

            df = self.calculate_indicators(ohlcv_df.tail(250))
            df = self.calculate_features(df)

            # Latest closed candle is at index -2
            features_row = df[FEATURES_LIST].iloc[[-2]]
            if features_row.isnull().values.any():
                logger.warning(f"NaN features found in latest closed candle for {self.symbol}. Returning 0.5")
                return 0.5

            mlp = joblib.load(model_path)
            probs = mlp.predict_proba(features_row.values)[0]
            up_prob = float(probs[1])
            logger.info(f"🔮 JST Prediction for {self.symbol}: BUY Prob = {up_prob:.2%}")
            return up_prob

        except Exception as e:
            logger.error(f"Error predicting JST for {self.symbol}: {e}")
            return 0.5

    def get_decision(
        self,
        market_data: Dict,
        account_balance: float,
        dry_run: bool = False
    ) -> Optional[Dict]:
        """
        Generate a trading decision using local MLP model.
        """
        try:
            # 1. Fetch 250 candles from MT5 to compute indicators
            import MetaTrader5 as mt5
            
            rates = None
            if not dry_run or (MT5_AVAILABLE and mt5.terminal_info() is not None):
                # MT5 is initialized
                rates = mt5.copy_rates_from_pos(self.symbol, mt5.TIMEFRAME_M15, 0, 250)
                
            if rates is not None and len(rates) > 0:
                df_raw = pd.DataFrame(rates)
                df_raw['time'] = pd.to_datetime(df_raw['time'], unit='s')
                df_raw.set_index('time', inplace=True)
            else:
                # Generate mock candles if MT5 is offline/dry_run
                logger.debug("Generating mock candles for MLP prediction.")
                closes = market_data.get('ask', 3000.0) + np.cumsum(np.random.randn(250) * 10)
                df_raw = pd.DataFrame({
                    'open': closes - np.abs(np.random.randn(250) * 5),
                    'high': closes + np.abs(np.random.randn(250) * 8),
                    'low': closes - np.abs(np.random.randn(250) * 8),
                    'close': closes,
                    'tick_volume': np.random.randint(100, 1000, 250),
                })
                idx = pd.date_range(end=pd.Timestamp.now(), periods=250, freq='15min')
                df_raw.index = idx

            # 2. Get prediction probability
            up_prob = self.predict(df_raw)
            
            # 3. Determine action
            # Standard threshold: 55% for BUY, 45% for SELL (1 - up_prob >= 55%)
            action = "WAIT"
            confidence = 50
            reason = f"Neutral JST Probability: BUY {up_prob:.2%} | SELL {1.0 - up_prob:.2%}"
            
            if up_prob >= 0.55:
                action = "BUY"
                confidence = int(up_prob * 100)
                reason = f"Bullish JST Probability: BUY {up_prob:.2%} (>= 55%)"
            elif up_prob <= 0.45:
                action = "SELL"
                confidence = int((1.0 - up_prob) * 100)
                reason = f"Bearish JST Probability: SELL {1.0 - up_prob:.2%} (>= 55%)"

            # Downgrade to WAIT if confidence below threshold
            if action != "WAIT" and confidence < self.confidence_threshold:
                logger.info(f"Signal confidence {confidence}% < threshold {self.confidence_threshold}%. Downgraded to WAIT.")
                action = "WAIT"

            # 4. Calculate entry, sl, tp
            bid = market_data.get('bid', 0.0)
            ask = market_data.get('ask', 0.0)
            entry = ask if action == "BUY" else bid
            
            atr = market_data.get('atr')
            if not atr:
                # Fallback ATR if missing
                df_ind = self.calculate_indicators(df_raw)
                atr = float(df_ind['atr'].iloc[-2]) if not df_ind.empty else 10.0
                
            sl = 0.0
            tp = 0.0
            
            if action == "BUY":
                sl_dist = atr * self.max_sl_atr
                sl = entry - sl_dist
                tp = entry + (sl_dist * self.min_rr)
            elif action == "SELL":
                sl_dist = atr * self.max_sl_atr
                sl = entry + sl_dist
                tp = entry - (sl_dist * self.min_rr)

            decision = {
                "action": action,
                "entry": round(entry, 5),
                "sl": round(sl, 5),
                "tp": round(tp, 5),
                "lot": 0.01,
                "confidence": confidence,
                "reason": reason
            }
            
            logger.info(
                f"🧠 MLP Prediction Decision: {action} | "
                f"Entry={entry} | SL={sl} | TP={tp} | "
                f"Confidence={confidence}% | Reason: {reason}"
            )
            return decision

        except Exception as e:
            logger.error(f"Error in MLP get_decision: {e}")
            return {
                "action": "WAIT",
                "entry": market_data.get('ask', 0.0),
                "sl": 0.0,
                "tp": 0.0,
                "lot": 0.0,
                "confidence": 0,
                "reason": f"MLP Exception: {e}"
            }
