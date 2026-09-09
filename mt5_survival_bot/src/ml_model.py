import os
import joblib
import pandas as pd
import numpy as np
import logging
from sklearn.neural_network import MLPClassifier

FEATURES_LIST = [
    'rsi', 'stoch_rsi_k', 'stoch_rsi_d', 'adx',
    'atr_ratio', 'bb_width', 'price_to_bb_lower',
    'ema_9_21_ratio', 'ema_50_200_ratio', 'volume_ratio', 'return_3c',
    'macd_ratio', 'macd_hist_ratio'
]

class MLPPredictor:
    """
    Manages lightweight local Multi-Layer Perceptron (MLP) model lifecycle
    for trade signal validation.
    """
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        os.makedirs(model_dir, exist_ok=True)
        self.logger = logging.getLogger("MLPPredictor")

    def get_model_path(self, symbol: str) -> str:
        safe_sym = symbol.replace("/", "_").replace(".", "_")
        return os.path.join(self.model_dir, f"model_{safe_sym}.joblib")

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
        # MACD Trend features (normalized)
        df['macd_ratio'] = df['macd'] / (df['close'] + 1e-8)
        df['macd_hist_ratio'] = df['macd_hist'] / (df['close'] + 1e-8)
        return df

    def train(self, symbol: str, ohlcv_df: pd.DataFrame) -> bool:
        """Trains the JST MLP model and saves it."""
        self.logger.info(f"🧠 Training JST model for {symbol} with {len(ohlcv_df)} bars...")
        try:
            if len(ohlcv_df) < 200:
                self.logger.warning(f"Not enough candles to train JST for {symbol} (need >= 200, got {len(ohlcv_df)})")
                return False

            df = self.calculate_indicators(ohlcv_df)
            df = self.calculate_features(df)

            # Target: 1 jika harga naik dalam 15 bar ke depan (sekitar 15 menit untuk M1), 0 jika turun/tetap
            df['target'] = (df['close'].shift(-15) > df['close']).astype(int)
            df_clean = df[FEATURES_LIST + ['target']].dropna()

            if len(df_clean) < 3000:
                self.logger.warning(f"Not enough clean training samples for {symbol} after dropna (need 3000, got {len(df_clean)})")
                return False

            X_raw = df_clean[FEATURES_LIST].values
            y = df_clean['target'].values

            # Terapkan scaling secara manual agar JST stabil belajar
            # (Mean normalization)
            means = X_raw.mean(axis=0)
            stds = X_raw.std(axis=0) + 1e-8
            X = (X_raw - means) / stds

            # Inisialisasi JST Classifier dengan layer yang lebih dalam (pinter)
            mlp = MLPClassifier(
                hidden_layer_sizes=(128, 64, 32),
                activation='relu',
                solver='adam',
                max_iter=1000,
                learning_rate_init=0.001,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.15
            )
            mlp.fit(X, y)

            # Simpan model bersama dengan metadata scalingnya
            model_data = {
                "mlp": mlp,
                "means": means,
                "stds": stds
            }

            # Save the trained model_data dict
            model_path = self.get_model_path(symbol)
            joblib.dump(model_data, model_path)
            self.logger.info(f"✅ JST model for {symbol} trained successfully and saved to {model_path}")
            return True
        except Exception as e:
            self.logger.exception(f"❌ Failed to train JST model for {symbol}: {e}")
            return False

    def predict(self, symbol: str, ohlcv_df: pd.DataFrame) -> float:
        """
        Predicts upward probability for the latest closed candle (index -2).
        Returns probability of increase (0.0 to 1.0), or 0.5 on error/missing model.
        """
        try:
            model_path = self.get_model_path(symbol)
            if not os.path.exists(model_path):
                self.logger.warning(f"Model file not found for {symbol} at {model_path}. Returning default probability 0.5")
                return 0.5

            df = self.calculate_indicators(ohlcv_df.tail(250))
            df = self.calculate_features(df)

            # Latest closed candle is at index -2
            features_row = df[FEATURES_LIST].iloc[[-2]]
            if features_row.isnull().values.any():
                self.logger.warning(f"NaN features found in latest closed candle for {symbol}. Returning 0.5")
                return 0.5

            # Muat model_data dict
            model_data = joblib.load(model_path)
            
            # Jika file model lama yang tipenya langsung MLPClassifier, bypass scaling
            if isinstance(model_data, dict):
                mlp = model_data["mlp"]
                means = model_data["means"]
                stds = model_data["stds"]
                
                # Lakukan normalisasi fitur yang sama sebelum prediksi
                X_raw = features_row.values
                X_scaled = (X_raw - means) / stds
            else:
                mlp = model_data
                X_scaled = features_row.values

            probs = mlp.predict_proba(X_scaled)[0]
            up_prob = float(probs[1])
            self.logger.info(f"🔮 JST Prediction for {symbol}: BUY Prob = {up_prob:.2%}")
            return up_prob

        except Exception as e:
            self.logger.error(f"Error predicting JST for {symbol}: {e}")
            return 0.5
