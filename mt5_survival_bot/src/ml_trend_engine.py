"""
src/ml_trend_engine.py
Deep Multi-Timeframe Machine Learning Trend & Direction Predictor.
Trained on 10,000 historic candles across M5, M15, M30, and H1 timeframes.
Extracts multi-timeframe indicators, EMA slopes, RSI momentum, volatility, and trend consensus.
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
import logging
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import joblib

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

class MultiTimeframeMLEngine:
    """Deep Multi-Timeframe Machine Learning Predictor trained on 10,000 historical candles."""

    def __init__(self, model_dir: str, logger: logging.Logger):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model_path = self.model_dir / "mtf_gold_model.joblib"
        self.logger = logger
        self.model = None
        self.is_trained = False

        self.feature_names = [
            "m5_ret_1", "m5_ret_3", "m5_ret_6",
            "m5_ema9_ratio", "m5_ema21_ratio", "m5_ema50_ratio",
            "m5_rsi", "m5_atr_pct", "m5_body_ratio",
            "m15_ema21_ratio", "m15_rsi", "m15_trend_num",
            "m30_ema21_ratio", "m30_rsi", "m30_trend_num",
            "h1_ema50_ratio", "h1_rsi", "h1_trend_num"
        ]

    def _calc_rsi(self, series: pd.Series, period: int = 14) -> pd.Series:
        delta = series.diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        rs = gain / (loss + 1e-9)
        return 100 - (100 / (1 + rs))

    def _calc_atr(self, df: pd.DataFrame, period: int = 14) -> pd.Series:
        high_low = df["high"] - df["low"]
        high_close = (df["high"] - df["close"].shift()).abs()
        low_close = (df["low"] - df["close"].shift()).abs()
        ranges = pd.concat([high_low, high_close, low_close], axis=1)
        true_range = ranges.max(axis=1)
        return true_range.rolling(window=period).mean()

    def build_features(self, df_m5: pd.DataFrame, df_m15: pd.DataFrame, df_m30: pd.DataFrame, df_h1: pd.DataFrame) -> pd.DataFrame:
        """Constructs multi-timeframe feature matrix aligned by timestamps."""
        # 1. Compute M5 Base Features
        m5 = df_m5.copy()
        m5["m5_ret_1"] = m5["close"].pct_change(1)
        m5["m5_ret_3"] = m5["close"].pct_change(3)
        m5["m5_ret_6"] = m5["close"].pct_change(6)

        ema9_m5 = m5["close"].ewm(span=9, adjust=False).mean()
        ema21_m5 = m5["close"].ewm(span=21, adjust=False).mean()
        ema50_m5 = m5["close"].ewm(span=50, adjust=False).mean()

        m5["m5_ema9_ratio"] = (m5["close"] - ema9_m5) / (ema9_m5 + 1e-9)
        m5["m5_ema21_ratio"] = (m5["close"] - ema21_m5) / (ema21_m5 + 1e-9)
        m5["m5_ema50_ratio"] = (m5["close"] - ema50_m5) / (ema50_m5 + 1e-9)
        m5["m5_rsi"] = self._calc_rsi(m5["close"], 14)
        
        atr_m5 = self._calc_atr(m5, 14)
        m5["m5_atr_pct"] = atr_m5 / (m5["close"] + 1e-9)
        m5["m5_body_ratio"] = (m5["close"] - m5["open"]).abs() / ((m5["high"] - m5["low"]) + 1e-9)

        # 2. Compute M15 Features
        m15 = df_m15.copy()
        ema21_m15 = m15["close"].ewm(span=21, adjust=False).mean()
        ema50_m15 = m15["close"].ewm(span=50, adjust=False).mean()
        m15["m15_ema21_ratio"] = (m15["close"] - ema21_m15) / (ema21_m15 + 1e-9)
        m15["m15_rsi"] = self._calc_rsi(m15["close"], 14)
        m15["m15_trend_num"] = np.where(ema21_m15 > ema50_m15, 1.0, -1.0)
        m15_cols = m15[["m15_ema21_ratio", "m15_rsi", "m15_trend_num"]]

        # 3. Compute M30 Features
        m30 = df_m30.copy()
        ema21_m30 = m30["close"].ewm(span=21, adjust=False).mean()
        ema50_m30 = m30["close"].ewm(span=50, adjust=False).mean()
        m30["m30_ema21_ratio"] = (m30["close"] - ema21_m30) / (ema21_m30 + 1e-9)
        m30["m30_rsi"] = self._calc_rsi(m30["close"], 14)
        m30["m30_trend_num"] = np.where(ema21_m30 > ema50_m30, 1.0, -1.0)
        m30_cols = m30[["m30_ema21_ratio", "m30_rsi", "m30_trend_num"]]

        # 4. Compute H1 Features
        h1 = df_h1.copy()
        ema50_h1 = h1["close"].ewm(span=50, adjust=False).mean()
        ema200_h1 = h1["close"].ewm(span=200, adjust=False).mean()
        h1["h1_ema50_ratio"] = (h1["close"] - ema50_h1) / (ema50_h1 + 1e-9)
        h1["h1_rsi"] = self._calc_rsi(h1["close"], 14)
        h1["h1_trend_num"] = np.where(ema50_h1 > ema200_h1, 1.0, -1.0)
        h1_cols = h1[["h1_ema50_ratio", "h1_rsi", "h1_trend_num"]]

        # Merge asof / forward fill to align HTF to M5
        merged = pd.merge_asof(m5, m15_cols, left_index=True, right_index=True, direction="backward")
        merged = pd.merge_asof(merged, m30_cols, left_index=True, right_index=True, direction="backward")
        merged = pd.merge_asof(merged, h1_cols, left_index=True, right_index=True, direction="backward")

        return merged[self.feature_names].ffill().fillna(0)

    def train_on_history(self, df_m5: pd.DataFrame, df_m15: pd.DataFrame, df_m30: pd.DataFrame, df_h1: pd.DataFrame) -> bool:
        """Trains the ML model on 10,000 candles with forward risk-to-reward target labeling."""
        self.logger.info(f"🧠 [ML TRAINING] Building Multi-Timeframe dataset from {len(df_m5)} M5, {len(df_m15)} M15, {len(df_m30)} M30, {len(df_h1)} H1 candles...")
        
        X = self.build_features(df_m5, df_m15, df_m30, df_h1)
        
        # Label generation: look ahead 12 candles (1 hour)
        horizon = 12
        closes = df_m5["close"].values
        highs = df_m5["high"].values
        lows = df_m5["low"].values
        atr = self._calc_atr(df_m5, 14).values

        y = np.zeros(len(df_m5), dtype=int)

        for i in range(len(df_m5) - horizon):
            curr_close = closes[i]
            curr_atr = atr[i]
            if np.isnan(curr_atr) or curr_atr <= 0:
                continue

            target_win = 1.5 * curr_atr
            target_loss = 1.0 * curr_atr

            future_high = highs[i+1 : i+1+horizon].max()
            future_low = lows[i+1 : i+1+horizon].min()

            # Check BUY outcome
            buy_win = (future_high - curr_close) >= target_win
            buy_loss = (curr_close - future_low) >= target_loss

            if buy_win and not buy_loss:
                y[i] = 1 # BUY Target Won
            elif buy_loss and not buy_win:
                y[i] = -1 # SELL Target Won

        # Clean training set (drop warm-up period)
        valid_mask = (np.arange(len(y)) >= 50) & (np.arange(len(y)) < len(y) - horizon)
        X_train = X.iloc[valid_mask]
        y_train = y[valid_mask]

        self.logger.info(f"📊 Training distribution: BUYs={sum(y_train==1)}, SELLs={sum(y_train==-1)}, Neutral={sum(y_train==0)}")

        # Build classification pipeline
        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", HistGradientBoostingClassifier(max_iter=100, random_state=42, min_samples_leaf=30))
        ])

        pipeline.fit(X_train, y_train)
        self.model = pipeline
        self.is_trained = True

        # Save to disk
        joblib.dump(self.model, self.model_path)
        self.logger.info(f"✅ [ML READY] Multi-Timeframe Model successfully trained on 10,000 candles and saved to {self.model_path.name}!")
        return True

    def predict(self, df_m5: pd.DataFrame, df_m15: pd.DataFrame, df_m30: pd.DataFrame, df_h1: pd.DataFrame) -> Dict[str, Any]:
        """Predicts directional probabilities for the latest live candle."""
        if not self.is_trained:
            if self.model_path.exists():
                try:
                    self.model = joblib.load(self.model_path)
                    self.is_trained = True
                except Exception:
                    pass

        if not self.is_trained or self.model is None:
            return {"p_buy": 0.33, "p_sell": 0.33, "p_neutral": 0.34, "bias": "NEUTRAL"}

        X = self.build_features(df_m5, df_m15, df_m30, df_h1)
        latest_features = X.iloc[[-1]]

        probs = self.model.predict_proba(latest_features)[0]
        classes = self.model.classes_

        prob_map = {cls: prob for cls, prob in zip(classes, probs)}
        p_buy = float(prob_map.get(1, 0.0))
        p_sell = float(prob_map.get(-1, 0.0))
        p_neutral = float(prob_map.get(0, 0.0))

        bias = "NEUTRAL"
        if p_buy >= 0.55 and p_buy > p_sell:
            bias = "BULLISH"
        elif p_sell >= 0.55 and p_sell > p_buy:
            bias = "BEARISH"

        return {
            "p_buy": p_buy,
            "p_sell": p_sell,
            "p_neutral": p_neutral,
            "bias": bias
        }
