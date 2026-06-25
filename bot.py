"""
Smart Autonomous Trading Bot ETH/USDT - Tokocrypto
Versi Pro-Elite JST: Multi-Regime Strategy, Jaringan Saraf Tiruan (MLP Classifier),
Dry-Run Mode (Modal Bayangan), Dynamic TP/SL (ATR), Trailing Stop Loss (TSL) w/ Break-Even,
Multi-Timeframe (1H) Trend Filter, Emergency Circuit Breaker, dan Cooldown Period.
Mendukung State Management, Self-Learning, dan Notifikasi Telegram Pro.
"""

import os
import sys
import time
import json
import logging
from logging.handlers import RotatingFileHandler
import requests
from datetime import datetime, timezone, timedelta
import threading


import ccxt
import pandas as pd
import numpy as np
import joblib
from sklearn.neural_network import MLPClassifier

# ── Konfigurasi ──────────────────────────────────────────────────────────────

SYMBOL = "ETH/USDT"
TIMEFRAME = "15m"
RSI_PERIOD = 14
CANDLE_LIMIT = 100
SIGNAL_CHECK_INTERVAL = 60           # Cek sinyal setiap 1 menit (60 detik)
TELEGRAM_REPORT_INTERVAL = 15 * 60   # Kirim update Telegram setiap 15 menit
API_DELAY = 5                       # Jeda antar API call (detik)
COOLDOWN_MINUTES = 15               # Cooldown period setelah sell (15 menit / 1 candle)

# MODE SIMULASI (Dry-Run / Modal Bayangan)
DRY_RUN = True                      # Setel ke False untuk live trading riil

LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "log.txt")
STATE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "state.json")
PANIC_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "panic.txt")
EVALUATION_LOG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "evaluation_log.json")
MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model.joblib")

# Load environment variables
from dotenv import load_dotenv
env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(env_path)

API_KEY = os.getenv("TOKOCRYPTO_API_KEY") or os.getenv("BINANCE_API_KEY")
SECRET_KEY = os.getenv("TOKOCRYPTO_SECRET_KEY") or os.getenv("BINANCE_SECRET_KEY")
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID")

# List features untuk Jaringan Saraf Tiruan (MLP)
FEATURES_LIST = [
    'rsi', 'stoch_rsi_k', 'stoch_rsi_d', 'adx',
    'atr_ratio', 'bb_width', 'price_to_bb_lower',
    'ema_9_21_ratio', 'ema_50_200_ratio', 'volume_ratio', 'return_3c'
]

# ── Logging Setup dengan Formatter WIB & RotatingFileHandler ──────────────────

class WIBFormatter(logging.Formatter):
    """Formatter kustom untuk mencetak waktu log dalam WIB (UTC+7)."""
    def formatTime(self, record, datefmt=None):
        tz_wib = timezone(timedelta(hours=7))
        dt = datetime.fromtimestamp(record.created, tz=tz_wib)
        if datefmt:
            return dt.strftime(datefmt)
        return dt.strftime("%Y-%m-%d %H:%M:%S")

logger = logging.getLogger("AutonomousTradingBot")
logger.setLevel(logging.INFO)

# Rotating File Handler (Batas 5 MB per file, simpan maksimal 5 file cadangan)
file_handler = RotatingFileHandler(LOG_FILE, maxBytes=5 * 1024 * 1024, backupCount=5, encoding="utf-8")
file_handler.setFormatter(WIBFormatter("[%(asctime)s] %(message)s"))
logger.addHandler(file_handler)

# Handler Konsol
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setFormatter(WIBFormatter("[%(asctime)s] %(message)s"))
logger.addHandler(console_handler)

# ── Helper WIB Time ──────────────────────────────────────────────────────────

def get_wib_time() -> datetime:
    """Mengembalikan waktu saat ini dalam objek datetime WIB (UTC+7)."""
    return datetime.now(timezone(timedelta(hours=7)))

def get_wib_time_str(fmt: str = "%d/%m/%Y %H:%M WIB") -> str:
    """Mengembalikan waktu saat ini dalam format string WIB (UTC+7)."""
    return get_wib_time().strftime(fmt)

# ── State Management ─────────────────────────────────────────────────────────

def load_state() -> dict:
    """Muat status bot dari state.json."""
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r") as f:
                state = json.load(f)
                
                # Pastikan semua key pro ada
                keys_to_verify = {
                    "saldo_usdt": 10.0,
                    "jumlah_btc": 0.0,  # Digunakan untuk saldo ETH riil
                    "harga_beli": 0.0,
                    "waktu_beli": "",
                    "highest_price_since_buy": 0.0,
                    "tsl_activated": False,
                    "target_tp_price": 0.0,
                    "target_sl_price": 0.0,
                    "total_trade": 0,
                    "win_count": 0,
                    "loss_count": 0,
                    "win_rate_3hari": [],
                    "stop_loss_count_hari_ini": 0,
                    "parameter_sl_aktif": 0.03,
                    "parameter_tp_aktif": 0.05,
                    "last_evaluation_time": "",
                    "pause_until": "",
                    "cooldown_until": "",
                    # Parameter Simulasi (Modal Bayangan Rp 500.000 / 30 USDT)
                    "saldo_usdt_simulasi": 30.0,
                    "jumlah_eth_simulasi": 0.0,
                    "harga_beli_simulasi": 0.0,
                    "waktu_beli_simulasi": "",
                    "highest_price_since_buy_simulasi": 0.0,
                    "tsl_activated_simulasi": False,
                    "target_tp_price_simulasi": 0.0,
                    "target_sl_price_simulasi": 0.0,
                    "total_trade_simulasi": 0,
                    "win_count_simulasi": 0,
                    "loss_count_simulasi": 0
                }
                updated = False
                for k, v in keys_to_verify.items():
                    if k not in state:
                        state[k] = v
                        updated = True
                
                if updated:
                    save_state(state)
                return state
        except Exception as e:
            logger.error(f"Gagal membaca state.json: {e}. Menggunakan default.")

    default_state = {
        "saldo_usdt": 10.0,
        "jumlah_btc": 0.0,
        "harga_beli": 0.0,
        "waktu_beli": "",
        "highest_price_since_buy": 0.0,
        "tsl_activated": False,
        "target_tp_price": 0.0,
        "target_sl_price": 0.0,
        "total_trade": 0,
        "win_count": 0,
        "loss_count": 0,
        "win_rate_3hari": [],
        "stop_loss_count_hari_ini": 0,
        "parameter_sl_aktif": 0.03,
        "parameter_tp_aktif": 0.05,
        "last_evaluation_time": "",
        "pause_until": "",
        "cooldown_until": "",
        "saldo_usdt_simulasi": 30.0,
        "jumlah_eth_simulasi": 0.0,
        "harga_beli_simulasi": 0.0,
        "waktu_beli_simulasi": "",
        "highest_price_since_buy_simulasi": 0.0,
        "tsl_activated_simulasi": False,
        "target_tp_price_simulasi": 0.0,
        "target_sl_price_simulasi": 0.0,
        "total_trade_simulasi": 0,
        "win_count_simulasi": 0,
        "loss_count_simulasi": 0
    }
    save_state(default_state)
    return default_state

def save_state(state: dict) -> None:
    """Simpan status bot ke state.json."""
    try:
        with open(STATE_FILE, "w") as f:
            json.dump(state, f, indent=4)
    except Exception as e:
        logger.error(f"Gagal menulis state.json: {e}")

# ── Koneksi Exchange ─────────────────────────────────────────────────────────

def create_exchange() -> ccxt.tokocrypto:
    """Buat koneksi ke Tokocrypto via ccxt dengan sinkronisasi jam NTP."""
    if not API_KEY or not SECRET_KEY:
        raise ValueError(
            "API Key dan Secret Key (TOKOCRYPTO_API_KEY / BINANCE_API_KEY) harus diisi di file .env"
        )

    exchange = ccxt.tokocrypto(
        {
            "apiKey": API_KEY,
            "secret": SECRET_KEY,
            "enableRateLimit": True,
            "options": {
                "defaultType": "spot",
                "adjustForTimeDifference": True,  # Sinkronisasi jam otomatis dengan server
                "recvWindow": 10000               # Toleransi pergeseran waktu 10 detik
            },
            "urls": {
                "api": {
                    "rest": {
                        "binance": "https://www.tokocrypto.site/api/v3",
                    }
                }
            },
        }
    )

    exchange.load_markets()
    logger.info("✅ Berhasil terhubung ke Tokocrypto (SPOT)")
    return exchange

# ── Notifikasi Telegram ──────────────────────────────────────────────────────

def send_telegram(message: str) -> None:
    """Kirim pesan notifikasi ke Telegram dengan parse_mode='HTML'."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        logger.warning("Telegram credentials tidak lengkap, skip notifikasi.")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {"chat_id": TELEGRAM_CHAT_ID, "text": message, "parse_mode": "HTML"}

    try:
        resp = requests.post(url, json=payload, timeout=10)
        if resp.status_code != 200:
            logger.error(f"Telegram API error: {resp.status_code} - {resp.text}")
    except Exception as e:
        logger.error(f"Gagal kirim Telegram: {e}")


def telegram_listener_loop(token: str, allowed_chat_id: str) -> None:
    """Loop untuk mendengarkan command dari Telegram secara real-time (long-polling)."""
    offset = 0
    url = f"https://api.telegram.org/bot{token}/getUpdates"
    
    # Inisialisasi offset agar tidak memproses pesan-pesan lama sebelum bot aktif
    try:
        resp = requests.get(url, params={"timeout": 0}, timeout=10)
        if resp.status_code == 200:
            result = resp.json().get("result", [])
            if result:
                offset = result[-1]["update_id"] + 1
    except Exception as e:
        logger.error(f"Gagal inisialisasi offset Telegram: {e}")
        
    logger.info(f"🤖 Telegram Listener aktif mendengarkan di chat_id: {allowed_chat_id}")
    
    while True:
        try:
            params = {"offset": offset, "timeout": 20}
            resp = requests.get(url, params=params, timeout=25)
            if resp.status_code != 200:
                time.sleep(5)
                continue
                
            updates = resp.json().get("result", [])
            for update in updates:
                offset = update["update_id"] + 1
                
                message = update.get("message")
                if not message:
                    continue
                    
                chat = message.get("chat", {})
                chat_id = str(chat.get("id"))
                
                # Filter chat id
                if chat_id != str(allowed_chat_id):
                    logger.warning(f"Pesan diabaikan dari chat_id tidak terdaftar: {chat_id}")
                    continue
                    
                text = message.get("text", "").strip()
                if not text:
                    continue
                
                if text == "/entry":
                    logger.info("Menerima command /entry dari Telegram. Menulis force_buy.txt...")
                    force_buy_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "force_buy.txt")
                    with open(force_buy_path, "w") as f:
                        f.write("1")
                    send_telegram("📥 <b>Command /entry diterima.</b> Memproses pembelian manual...")
                    
                elif text == "/sell":
                    logger.info("Menerima command /sell dari Telegram. Menulis force_sell.txt...")
                    force_sell_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "force_sell.txt")
                    with open(force_sell_path, "w") as f:
                        f.write("1")
                    send_telegram("📥 <b>Command /sell diterima.</b> Memproses penjualan manual...")
                    
                elif text == "/panic":
                    logger.info("Menerima command /panic dari Telegram. Menulis panic.txt...")
                    panic_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "panic.txt")
                    with open(panic_path, "w") as f:
                        f.write("1")
                    send_telegram("🚨 <b>Command /panic diterima.</b> Mengaktifkan Emergency Circuit Breaker...")

        except Exception as e:
            logger.error(f"Error pada Telegram listener loop: {e}")
            time.sleep(5)


def start_telegram_listener(token: str, allowed_chat_id: str) -> None:
    """Memulai listener Telegram di thread terpisah."""
    if not token or not allowed_chat_id:
        logger.warning("Token Telegram atau Chat ID tidak lengkap. Telegram Listener dinonaktifkan.")
        return
    
    t = threading.Thread(target=telegram_listener_loop, args=(token, allowed_chat_id), daemon=True)
    t.start()

# ── Pengambilan Data ─────────────────────────────────────────────────────────

def fetch_ohlcv(exchange: ccxt.tokocrypto, timeframe: str = TIMEFRAME, limit: int = CANDLE_LIMIT) -> pd.DataFrame:
    """Ambil data candlestick untuk symbol, timeframe, dan limit tertentu."""
    logger.info(f"Mengambil {limit} candle {SYMBOL} {timeframe} ...")
    ohlcv = exchange.fetch_ohlcv(SYMBOL, timeframe=timeframe, limit=limit)

    df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)

    logger.info(f"Data {timeframe} diterima: {len(df)} candle (terakhir: {df.index[-1]})")
    return df

# ── Kalkulasi Indikator Natively (Tanpa pandas-ta) ───────────────────────────

def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Hitung RSI, EMA(9), EMA(21), EMA(50), EMA(200), ADX(14), ATR(14), Bollinger Bands, Stochastic RSI, dan MACD menggunakan standard pandas/numpy."""
    # EMA
    df['ema9'] = df['close'].ewm(span=9, adjust=False).mean()
    df['ema21'] = df['close'].ewm(span=21, adjust=False).mean()
    df['ema50'] = df['close'].ewm(span=50, adjust=False).mean()
    df['ema200'] = df['close'].ewm(span=200, adjust=False).mean()

    # RSI(14)
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1/RSI_PERIOD, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/RSI_PERIOD, adjust=False).mean()
    rs = avg_gain / avg_loss
    df['rsi'] = 100.0 - (100.0 / (1.0 + rs))

    # Stochastic RSI (14, 3, 3)
    rsi_min = df['rsi'].rolling(window=14).min()
    rsi_max = df['rsi'].rolling(window=14).max()
    # Hindari pembagian dengan nol jika rsi_max == rsi_min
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

    atr = tr.ewm(alpha=1/14, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1/14, adjust=False).mean() / atr
    minus_di = 100 * minus_dm.ewm(alpha=1/14, adjust=False).mean() / atr

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
    df['adx'] = dx.ewm(alpha=1/14, adjust=False).mean()

    # Bollinger Bands (Period: 20, StdDev: 2)
    df['bb_middle'] = df['close'].rolling(window=20).mean()
    df['bb_std'] = df['close'].rolling(window=20).std()
    df['bb_upper'] = df['bb_middle'] + (2 * df['bb_std'])
    df['bb_lower'] = df['bb_middle'] - (2 * df['bb_std'])

    # MACD (12, 26, 9)
    df['macd_fast'] = df['close'].ewm(span=12, adjust=False).mean()
    df['macd_slow'] = df['close'].ewm(span=26, adjust=False).mean()
    df['macd'] = df['macd_fast'] - df['macd_slow']
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    return df


def calculate_features(df: pd.DataFrame) -> pd.DataFrame:
    """Hitung fitur-fitur untuk dimasukkan ke model prediksi MLP."""
    df = df.copy()
    df['atr_ratio'] = df['atr'] / df['close']
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_middle']
    df['price_to_bb_lower'] = (df['close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'] + 1e-8)
    df['ema_9_21_ratio'] = df['ema9'] / df['ema21']
    df['ema_50_200_ratio'] = df['ema50'] / df['ema200']
    df['volume_sma20'] = df['volume'].rolling(window=20).mean()
    df['volume_ratio'] = df['volume'] / (df['volume_sma20'] + 1e-8)
    df['return_3c'] = df['close'].pct_change(periods=3)
    return df

# ── Pelatihan Jaringan Saraf Tiruan (MLP) ────────────────────────────────────

def train_ml_model(exchange: ccxt.tokocrypto) -> MLPClassifier:
    """Download 2000 candle 15m, hitung fitur, latih MLP Neural Network, dan simpan."""
    logger.info("🧠 Memulai pelatihan Jaringan Saraf Tiruan (MLP) secara mandiri...")
    try:
        # Paginasi Tokocrypto untuk mengambil 2000 candle (limit 1000 per request)
        since = int((datetime.now(timezone.utc) - timedelta(days=21)).timestamp() * 1000)
        ohlcv1 = exchange.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, since=since, limit=1000)
        time.sleep(API_DELAY)
        
        since2 = ohlcv1[-1][0] + (15 * 60 * 1000)
        ohlcv2 = exchange.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, since=since2, limit=1000)
        
        all_ohlcv = ohlcv1 + ohlcv2
        df = pd.DataFrame(all_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        df.set_index("timestamp", inplace=True)
        df = df[~df.index.duplicated(keep='first')]

        df = calculate_indicators(df)
        df = calculate_features(df)
        
        df['target'] = (df['close'].shift(-4) > df['close']).astype(int)
        df_clean = df[FEATURES_LIST + ['target']].dropna()
        
        X = df_clean[FEATURES_LIST]
        y = df_clean['target']
        
        # Jaringan Saraf Tiruan dengan 2 hidden layer (64 dan 32 neuron)
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=200, random_state=42)
        mlp.fit(X, y)
        
        joblib.dump(mlp, MODEL_FILE)
        logger.info(f"✅ Pelatihan AI Selesai! Model disimpan ke {os.path.basename(MODEL_FILE)}. Data Latihan: {len(X)} sampel.")
        return mlp
    except Exception as e:
        logger.error(f"❌ Gagal melatih AI model: {e}")
        return None

def load_ml_model(exchange: ccxt.tokocrypto) -> MLPClassifier:
    """Muat model yang ada, atau latih baru jika file tidak ditemukan."""
    if os.path.exists(MODEL_FILE):
        try:
            return joblib.load(MODEL_FILE)
        except Exception as e:
            logger.error(f"Gagal membaca model.joblib, melatih ulang: {e}")
    return train_ml_model(exchange)

# ── Deteksi Sinyal Cross ─────────────────────────────────────────────────────

def check_ema_crossover(df: pd.DataFrame) -> bool:
    """Cek apakah EMA(9) memotong ke atas EMA(21) dalam 3 candle terakhir yang closed (index -2, -3, -4)."""
    ema9 = df['ema9']
    ema21 = df['ema21']
    for idx in [-2, -3, -4]:
        if ema9.iloc[idx] > ema21.iloc[idx] and ema9.iloc[idx - 1] <= ema21.iloc[idx - 1]:
            return True
    return False

def check_ema_crossdown(df: pd.DataFrame) -> bool:
    """Cek apakah EMA(9) memotong ke bawah EMA(21) pada candle terakhir yang closed (index -2)."""
    ema9 = df['ema9']
    ema21 = df['ema21']
    return ema9.iloc[-2] < ema21.iloc[-2] and ema9.iloc[-3] >= ema21.iloc[-3]


def check_1h_filters(df_1h: pd.DataFrame, current_price: float) -> tuple[bool, dict, str]:
    """
    Memeriksa filter 1H.
    Mengembalikan (passed, status_dict, skip_reason)
    """
    bb_lower_1h = df_1h['bb_lower'].iloc[-2]
    rsi_1h = df_1h['rsi'].iloc[-2]
    macd_hist_1h = df_1h['macd_hist']
    ema9_1h = df_1h['ema9'].iloc[-2]
    ema21_1h = df_1h['ema21'].iloc[-2]
    
    # 1. Harga di bawah BB Lower 1H atau menyentuhnya
    cond_bb = current_price <= bb_lower_1h
    
    # 2. RSI 1H < 40
    cond_rsi = rsi_1h < 40
    
    # 3. MACD 1H histogram berbalik naik minimal 2 candle
    cond_macd = (macd_hist_1h.iloc[-2] > macd_hist_1h.iloc[-3]) and (macd_hist_1h.iloc[-3] > macd_hist_1h.iloc[-4])
    
    # 4. Trend 1H: EMA9 tidak boleh jauh di bawah EMA21 (< 1.5%)
    if ema9_1h < ema21_1h:
        gap_pct = ((ema21_1h - ema9_1h) / ema21_1h) * 100
        cond_ema = gap_pct <= 1.5
    else:
        gap_pct = 0.0
        cond_ema = True

    passed = cond_bb and cond_rsi and cond_macd and cond_ema
    
    status_dict = {
        "bb_lower_1h": bb_lower_1h,
        "price_vs_bb": "✅ DI BAWAH" if cond_bb else "❌ DI ATAS",
        "rsi_1h": rsi_1h,
        "rsi_ok": "✅ &lt; 40" if cond_rsi else "❌ &gt; 40",
        "macd_ok": "✅ NAIK 2 CANDLE" if cond_macd else "❌ BELUM KONFIRMASI",
        "ema_gap": gap_pct,
        "ema_ok": "✅ &lt; 1.5%" if cond_ema else "❌ GAP TERLALU BESAR",
        "passed": passed
    }
    
    # Tentukan alasan skip spesifik jika gagal
    skip_reasons = []
    if not cond_bb:
        skip_reasons.append(f"Harga di atas BB Lower 1H, belum zona murah")
    elif not cond_rsi:
        skip_reasons.append(f"RSI 1H masih {rsi_1h:.2f}, belum oversold")
    elif not cond_macd:
        skip_reasons.append("MACD 1H histogram belum konfirmasi naik 2 candle")
    elif not cond_ema:
        skip_reasons.append(f"EMA Gap terlalu besar ({gap_pct:.2f}% > 1.5%)")
        
    skip_reason = skip_reasons[0] if skip_reasons else ""
    return passed, status_dict, skip_reason


def check_exit_signals(df_1h: pd.DataFrame, current_price: float, harga_beli: float) -> tuple[bool, str]:
    """
    Memeriksa sinyal exit.
    Mengembalikan (should_sell, reason)
    """
    # 1. Stop Loss: -3% dari harga beli
    target_sl = harga_beli * 0.97
    if current_price <= target_sl:
        return True, f"STOP LOSS (-3.0% reached: {current_price:,.2f} <= {target_sl:,.2f})"
        
    # 2. Target Utama: Harga menyentuh BB Upper 1H
    bb_upper_1h = df_1h['bb_upper'].iloc[-2]
    if current_price >= bb_upper_1h:
        return True, f"TAKE PROFIT (BB UPPER 1H reached: {current_price:,.2f} >= {bb_upper_1h:,.2f})"
        
    # 3. RSI 1H > 70 DAN MACD 1H mulai turun
    rsi_1h = df_1h['rsi'].iloc[-2]
    macd_hist_1h = df_1h['macd_hist']
    macd_falling = macd_hist_1h.iloc[-2] < macd_hist_1h.iloc[-3]
    if rsi_1h > 70 and macd_falling:
        return True, f"RSI 1H OVERBOUGHT & MACD 1H FALLING (RSI: {rsi_1h:.2f})"
        
    # 4. EMA9 1H cross below EMA21 1H
    ema9_1h = df_1h['ema9']
    ema21_1h = df_1h['ema21']
    ema_crossdown_1h = (ema9_1h.iloc[-2] < ema21_1h.iloc[-2]) and (ema9_1h.iloc[-3] >= ema21_1h.iloc[-3])
    if ema_crossdown_1h:
        return True, "EMA9 1H CROSS BELOW EMA21 1H"
        
    return False, ""

# ── Cek Balance Real-time ────────────────────────────────────────────────────

def get_balances(exchange: ccxt.tokocrypto) -> tuple[float, float]:
    """Ambil saldo USDT dan ETH yang tersedia."""
    balance = exchange.fetch_balance()
    usdt_free = float(balance.get("USDT", {}).get("free", 0))
    eth_free = float(balance.get("ETH", {}).get("free", 0))
    return usdt_free, eth_free

# ── Eksekusi Order (Live vs Simulasi) ────────────────────────────────────────

def execute_buy(exchange: ccxt.tokocrypto, rsi: float, market_condition: str, state: dict, df: pd.DataFrame) -> bool:
    """Eksekusi market BUY (Live ke bursa atau Simulasi/Dry-Run)."""
    waktu_wib = get_wib_time_str()
    ticker = exchange.fetch_ticker(SYMBOL)
    time.sleep(API_DELAY)
    price = ticker["last"]
    
    # ── A. Mode Simulasi (Paper Trading / Modal Bayangan) ──
    if DRY_RUN:
        try:
            usdt_free = state.get("saldo_usdt_simulasi", 30.0)
            usdt_to_spend = usdt_free * 0.95
            
            amount = usdt_to_spend / price
            amount = float(exchange.amount_to_precision(SYMBOL, amount))
            total_cost = price * amount
            
            if total_cost < 10.0:
                logger.warning(f"Simulasi order terlalu kecil: {total_cost:.2f} < 10 USDT. Reset saldo simulasi.")
                state["saldo_usdt_simulasi"] = 30.0
                save_state(state)
                return False
                
            sl_price = price * 0.97
            
            state["harga_beli_simulasi"] = price
            state["jumlah_eth_simulasi"] = amount
            state["waktu_beli_simulasi"] = waktu_wib
            state["highest_price_since_buy_simulasi"] = price
            state["tsl_activated_simulasi"] = False
            state["target_tp_price_simulasi"] = 0.0
            state["target_sl_price_simulasi"] = sl_price
            state["saldo_usdt_simulasi"] = usdt_free - total_cost
            save_state(state)
            
            log_msg = f"[SIMULASI BUY] Price: {price:.2f} | Amount: {amount:.8f} | Total: {total_cost:.2f}"
            logger.info(f"✅ {log_msg}")
            
            buy_msg = (
                f"🟢 <b>[SIMULASI] ENTRY SIGNAL — {SYMBOL}</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"💰 <b>Harga Beli</b>  : {price:,.2f} USDT\n"
                f"📊 <b>RSI</b>         : {rsi:.2f}\n"
                f"🌊 <b>Kondisi</b>     : {market_condition} (Simulasi)\n"
                f"🛒 <b>Amount</b>      : {amount:.8f} ETH\n"
                f"🎯 <b>Take Profit</b> : Dynamic (BB Upper 1H)\n"
                f"🛡 <b>Stop Loss</b>   : {sl_price:,.2f} USDT (-3.0%)\n"
                f"⏰ <b>Waktu</b>       : {waktu_wib}\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"🚀 [SIMULASI] Bot masuk posisi — TP/SL aktif"
            )
            send_telegram(buy_msg)
            return True
        except Exception as e:
            logger.error(f"Gagal melakukan eksekusi SIMULASI BUY: {e}")
            return False
            
    # ── B. Mode Live Trading Riil ──
    else:
        try:
            usdt_free, eth_free = get_balances(exchange)
            time.sleep(API_DELAY)

            market = exchange.market(SYMBOL)
            min_cost = market.get('limits', {}).get('cost', {}).get('min', 10.0) or 10.0
            usdt_to_spend = usdt_free * 0.95

            if usdt_to_spend < min_cost <= usdt_free:
                usdt_to_spend = usdt_free * 0.99
                logger.info(f"Menyesuaikan alokasi menjadi 99% ({usdt_to_spend:.2f} USDT) agar memenuhi batas minimum order")

            if usdt_to_spend < min_cost:
                logger.warning(f"Saldo USDT tidak mencukupi untuk memenuhi batas minimum order: {usdt_to_spend:.2f} < {min_cost} USDT")
                return False

            amount = usdt_to_spend / price
            amount = float(exchange.amount_to_precision(SYMBOL, amount))
            min_amount = market.get('limits', {}).get('amount', {}).get('min', 0.0001) or 0.0001

            if amount < min_amount:
                logger.warning(f"Jumlah ETH terlalu kecil untuk diorder: {amount:.8f} < {min_amount} ETH")
                return False

            logger.info(f"📤 Mengirim BUY order riil: {amount} ETH @ ~{price:.2f} USDT")
            order = exchange.create_market_buy_order(SYMBOL, amount)

            filled_price = float(order.get("average", price) or price)
            filled_amount = float(order.get("filled", amount) or amount)
            total_cost = filled_price * filled_amount

            sl_price = filled_price * 0.97

            state["harga_beli"] = filled_price
            state["jumlah_btc"] = filled_amount
            state["waktu_beli"] = waktu_wib
            state["highest_price_since_buy"] = filled_price
            state["tsl_activated"] = False
            state["target_tp_price"] = tp_price
            state["target_sl_price"] = sl_price
            state["saldo_usdt"] = usdt_free - total_cost
            state["cooldown_until"] = ""
            save_state(state)

            log_msg = f"BUY | Price: {filled_price:.2f} | Amount: {filled_amount:.8f} | Total: {total_cost:.2f}"
            logger.info(f"✅ {log_msg}")

            buy_msg = (
                f"🟢 <b>ENTRY SIGNAL (PRO LIVE) — {SYMBOL}</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"💰 <b>Harga Beli</b>  : {filled_price:,.2f} USDT\n"
                f"📊 <b>RSI</b>         : {rsi:.2f}\n"
                f"🌊 <b>Kondisi</b>     : {market_condition}\n"
                f"🛒 <b>Amount</b>      : {filled_amount:.8f} ETH\n"
                f"🎯 <b>Take Profit</b> : Dynamic (BB Upper 1H)\n"
                f"🛡 <b>Stop Loss</b>   : {sl_price:,.2f} USDT (-3.0%)\n"
                f"⏰ <b>Waktu</b>       : {waktu_wib}\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"🚀 Bot masuk posisi riil — TP/SL aktif"
            )
            send_telegram(buy_msg)
            return True

        except Exception as e:
            logger.error(f"Gagal melakukan eksekusi LIVE BUY order: {e}")
            return False

def execute_sell(exchange: ccxt.tokocrypto, rsi: float, reason: str, state: dict) -> bool:
    """Eksekusi market SELL (Live ke bursa atau Simulasi/Dry-Run)."""
    waktu_wib = get_wib_time_str()
    ticker = exchange.fetch_ticker(SYMBOL)
    time.sleep(API_DELAY)
    price = ticker["last"]
    
    # ── A. Mode Simulasi (Paper Trading / Modal Bayangan) ──
    if DRY_RUN:
        try:
            usdt_free = state.get("saldo_usdt_simulasi", 30.0)
            eth_amount = state.get("jumlah_eth_simulasi", 0.0)
            
            if eth_amount <= 0.0001:
                logger.info("⏸ Tidak ada ETH simulasi untuk dijual, skip sell.")
                return False
                
            total_revenue = price * eth_amount
            harga_beli = state.get("harga_beli_simulasi", price)
            cost_basis = harga_beli * eth_amount
            profit_usdt = total_revenue - cost_basis
            profit_pct = (profit_usdt / cost_basis) * 100 if cost_basis > 0 else 0.0
            
            state["total_trade_simulasi"] += 1
            if profit_usdt > 0:
                state["win_count_simulasi"] += 1
                profit_sign = "+"
            else:
                state["loss_count_simulasi"] += 1
                profit_sign = ""
                
            waktu_sekarang = get_wib_time()
            cooldown_dt = waktu_sekarang + timedelta(minutes=COOLDOWN_MINUTES)
            state["cooldown_until"] = cooldown_dt.isoformat()
            
            state["jumlah_eth_simulasi"] = 0.0
            state["harga_beli_simulasi"] = 0.0
            state["waktu_beli_simulasi"] = ""
            state["highest_price_since_buy_simulasi"] = 0.0
            state["tsl_activated_simulasi"] = False
            state["target_tp_price_simulasi"] = 0.0
            state["target_sl_price_simulasi"] = 0.0
            state["saldo_usdt_simulasi"] = usdt_free + total_revenue
            save_state(state)
            
            log_msg = f"[SIMULASI SELL] Price: {price:.2f} | Amount: {eth_amount:.8f} | Profit: {profit_usdt:.2f} | Pct: {profit_pct:.2f}% | Reason: {reason}"
            logger.info(f"🔴 {log_msg}")
            
            sell_msg = (
                f"🔴 <b>[SIMULASI] EXIT SIGNAL (AI) — {SYMBOL}</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"💰 <b>Harga Jual</b>  : {price:,.2f} USDT\n"
                f"💰 <b>Harga Beli</b>  : {harga_beli:,.2f} USDT\n"
                f"📊 <b>RSI</b>         : {rsi:.2f}\n"
                f"📦 <b>Amount</b>      : {eth_amount:.8f} ETH\n"
                f"💵 <b>Profit/Loss</b> : {profit_sign}{profit_usdt:,.2f} USDT ({profit_sign}{profit_pct:.2f}%)\n"
                f"📋 <b>Alasan Exit</b> : {reason}\n"
                f"⏰ <b>Waktu</b>       : {waktu_wib}\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"⏳ <b>Cooldown</b>    : Aktif s.d {cooldown_dt.strftime('%H:%M WIB')}\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"✅ [SIMULASI] Posisi ditutup — kembali hunting sinyal"
            )
            send_telegram(sell_msg)
            return True
            
        except Exception as e:
            logger.error(f"Gagal melakukan eksekusi SIMULASI SELL: {e}")
            return False
            
    # ── B. Mode Live Trading Riil ──
    else:
        try:
            usdt_free, eth_free = get_balances(exchange)
            time.sleep(API_DELAY)

            eth_amount = state["jumlah_btc"] if state["jumlah_btc"] > 0 else eth_free
            if eth_amount <= 0.0001:
                logger.info("⏸ Tidak ada ETH riil untuk dijual, skip sell.")
                return False

            amount = float(exchange.amount_to_precision(SYMBOL, eth_amount))

            logger.info(f"📤 Mengirim SELL order riil: {amount} ETH @ ~{price:.2f} USDT")
            order = exchange.create_market_sell_order(SYMBOL, amount)

            filled_price = float(order.get("average", price) or price)
            filled_amount = float(order.get("filled", amount) or amount)
            total_revenue = filled_price * filled_amount

            harga_beli = state["harga_beli"]
            if harga_beli <= 0:
                harga_beli = price
            
            cost_basis = harga_beli * filled_amount
            profit_usdt = total_revenue - cost_basis
            profit_pct = (profit_usdt / cost_basis) * 100 if cost_basis > 0 else 0.0

            state["total_trade"] += 1
            if profit_usdt > 0:
                state["win_count"] += 1
                profit_sign = "+"
            else:
                state["loss_count"] += 1
                profit_sign = ""

            if "STOP LOSS" in reason:
                state["stop_loss_count_hari_ini"] += 1

            waktu_sekarang = get_wib_time()
            cooldown_dt = waktu_sekarang + timedelta(minutes=COOLDOWN_MINUTES)
            state["cooldown_until"] = cooldown_dt.isoformat()

            state["jumlah_btc"] = 0.0
            state["harga_beli"] = 0.0
            state["waktu_beli"] = ""
            state["highest_price_since_buy"] = 0.0
            state["tsl_activated"] = False
            state["target_tp_price"] = 0.0
            state["target_sl_price"] = 0.0
            state["saldo_usdt"] = usdt_free + total_revenue
            save_state(state)

            log_msg = f"SELL | Price: {filled_price:.2f} | Amount: {filled_amount:.8f} | Profit: {profit_usdt:.2f} | Pct: {profit_pct:.2f}% | Reason: {reason}"
            logger.info(f"🔴 {log_msg}")

            sell_msg = (
                f"🔴 <b>EXIT SIGNAL (PRO LIVE) — {SYMBOL}</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"💰 <b>Harga Jual</b>  : {filled_price:,.2f} USDT\n"
                f"💰 <b>Harga Beli</b>  : {harga_beli:,.2f} USDT\n"
                f"📊 <b>RSI</b>         : {rsi:.2f}\n"
                f"📦 <b>Amount</b>      : {filled_amount:.8f} ETH\n"
                f"💵 <b>Profit/Loss</b> : {profit_sign}{profit_usdt:,.2f} USDT ({profit_sign}{profit_pct:.2f}%)\n"
                f"📋 <b>Alasan Exit</b> : {reason}\n"
                f"⏰ <b>Waktu</b>       : {waktu_wib}\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"⏳ <b>Cooldown</b>    : Aktif s.d {cooldown_dt.strftime('%H:%M WIB')}\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"✅ Posisi ditutup riil — kembali hunting sinyal"
            )
            send_telegram(sell_msg)
            return True

        except Exception as e:
            logger.error(f"Gagal melakukan eksekusi LIVE SELL order: {e}")
            return False

# ── Self-Evaluation Otomatis & AI Retraining (Setiap 24 Jam) ────────────────

def run_self_evaluation(state: dict, exchange: ccxt.tokocrypto) -> None:
    """Evaluasi harian dan latih ulang model AI Jaringan Saraf Tiruan (MLP)."""
    logger.info("🧠 Menjalankan Self-Evaluation & AI Retraining...")
    waktu_sekarang = get_wib_time()
    
    total_trade_hari_ini = 0
    win_count_hari_ini = 0
    loss_count_hari_ini = 0
    profit_usdt_hari_ini = 0.0
    gross_profit = 0.0
    gross_loss = 0.0
    sl_triggered = 0
    tp_triggered = 0

    if os.path.exists(LOG_FILE):
        try:
            with open(LOG_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    if not (line.startswith("[") and "]" in line):
                        continue
                    ts_str = line[1:20]
                    try:
                        ts = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
                    except:
                        continue
                    
                    if waktu_sekarang - ts.replace(tzinfo=timezone(timedelta(hours=7))) <= timedelta(hours=24):
                        # Periksa sell simulasi atau riil
                        target_keyword = "SELL] " if DRY_RUN else "SELL | "
                        if target_keyword in line:
                            parts = line.split(" | ") if not DRY_RUN else line.split(" ] ")[1].split(" | ")
                            p_usdt = 0.0
                            reason = "UNKNOWN"
                            for part in parts:
                                if part.startswith("Profit:") or part.startswith("Profit: "):
                                    p_usdt = float(part.split(":")[1].strip().replace(" USDT", ""))
                                elif part.startswith("Reason:") or part.startswith("Reason: "):
                                    reason = part.split(":")[1].strip()

                            total_trade_hari_ini += 1
                            profit_usdt_hari_ini += p_usdt
                            if p_usdt > 0:
                                win_count_hari_ini += 1
                                gross_profit += p_usdt
                            else:
                                loss_count_hari_ini += 1
                                gross_loss += abs(p_usdt)

                            if "STOP LOSS" in reason or "SL" in reason:
                                sl_triggered += 1
                            elif "TAKE PROFIT" in reason or "TP" in reason:
                                tp_triggered += 1
        except Exception as e:
            logger.error(f"Error parsing log.txt saat evaluasi: {e}")

    # Latih Ulang AI JST
    train_ml_model(exchange)

def run_bot() -> None:
    """Loop utama autonomous trading bot dengan Jaringan Saraf Tiruan & Dry-Run Mode."""
    print()
    print("=" * 60)
    print("  🤖  AUTONOMOUS TRADING BOT ETH/USDT (PRO-ELITE JST)")
    print(f"  📌  Mode: {'SIMULASI (Paper Trading)' if DRY_RUN else 'LIVE REAL SPOT'}")
    print("  📈  Cek Sinyal: 1 Menit | Laporan TG: 15 Menit")
    print("  🧠  AI Predictor: MLP Neural Network (JST) Aktif")
    print("=" * 60)
    print()

    state = load_state()
    start_telegram_listener(TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID)

    try:
        exchange = create_exchange()
    except Exception as e:
        error_msg = f"Gagal koneksi ke exchange: {e}"
        logger.error(f"❌ {error_msg}")
        waktu_wib = get_wib_time_str()
        err_msg_tg = (
            f"⚠️ <b>ERROR — Trading Bot</b>\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"❌ <b>Error</b>    : {error_msg}\n"
            f"🔁 <b>Action</b>   : Bot terhenti (Gagal koneksi)\n"
            f"⏰ <b>Waktu</b>    : {waktu_wib}\n"
            f"━━━━━━━━━━━━━━━━━━━━\n"
            f"Bot terhenti — monitoring tidak aktif"
        )
        send_telegram(err_msg_tg)
        sys.exit(1)

    # Memuat atau melatih AI JST
    model = load_ml_model(exchange)

    # Fetch initial data for startup notification
    try:
        df_1h_init = fetch_ohlcv(exchange, timeframe="1h", limit=CANDLE_LIMIT)
        time.sleep(API_DELAY)
        df_1h_init = calculate_indicators(df_1h_init)
        df_15m_init = fetch_ohlcv(exchange, timeframe=TIMEFRAME, limit=CANDLE_LIMIT)
        time.sleep(API_DELAY)
        df_15m_init = calculate_indicators(df_15m_init)
        
        current_price_init = df_15m_init["close"].iloc[-1]
        passed_1h_init, status_1h_init, skip_reason_1h_init = check_1h_filters(df_1h_init, current_price_init)
        
        filter_section_init = (
            f"🔍 <b>STATUS FILTER 1H:</b>\n"
            f"   BB Lower 1H : {status_1h_init['bb_lower_1h']:,.2f} | Harga: {status_1h_init['price_vs_bb']}\n"
            f"   RSI 1H      : {status_1h_init['rsi_1h']:.2f} | {status_1h_init['rsi_ok']}\n"
            f"   MACD 1H     : {status_1h_init['macd_ok']}\n"
            f"   EMA Gap 1H  : {status_1h_init['ema_gap']:.2f}% | {status_1h_init['ema_ok']}\n\n"
            f"   🚦 <b>Filter 1H</b> : {'✅ LOLOS — CEK 15M' if status_1h_init['passed'] else '❌ GAGAL — SKIP ENTRY'}"
        )
        if not status_1h_init['passed']:
            filter_section_init += f"\n   ❌ <b>SKIP</b> — {skip_reason_1h_init}"
    except Exception as e:
        logger.warning(f"Gagal mengambil data inisiasi untuk start msg: {e}")
        filter_section_init = "🔍 <b>STATUS FILTER 1H:</b>\n   Data belum terambil."

    start_time_wib = get_wib_time_str()
    start_msg = (
        f"🤖 <b>TRADING BOT JST AKTIF — {SYMBOL}</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"⚙️ <b>SISTEM UTAMA</b>\n"
        f"  • <b>Pair Trading</b> : <code>{SYMBOL}</code>\n"
        f"  • <b>Mode Eksekusi</b>: <b>{'⚠️ SIMULASI (Dry-Run / Modal Bayangan)' if DRY_RUN else '🟢 LIVE REAL SPOT'}</b>\n"
        f"  • <b>Modal Awal</b>   : <code>{state.get('saldo_usdt_simulasi'):.2f} USDT</code> (Simulasi)\n"
        f"  • <b>Exchange</b>     : <code>Tokocrypto Spot</code>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🧠 <b>OTAK AI JST (NEURAL NETWORK)</b>\n"
        f"  • <b>Predictor</b>    : <code>MLP Classifier (Jaringan Saraf Tiruan)</code>\n"
        f"  • <b>Arsitektur</b>   : <code>Input (11 Fitur) → Hidden (64, 32) → Output (1h Dir)</code>\n"
        f"  • <b>Data Latih</b>    : <code>2.000 Candle 15m (~20 Hari)</code>\n"
        f"  • <b>Siklus Belajar</b>: Otomatis setiap 24 Jam sekali\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"{filter_section_init}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"🛡️ <b>RISK MANAGEMENT</b>\n"
        f"  • <b>Stop Loss</b>    : <code>-3.0% (Hard SL)</code>\n"
        f"  • <b>Take Profit</b>  : <code>Dinamis (BB Upper 1H)</code>\n"
        f"  • <b>Cooldown</b>     : <code>{COOLDOWN_MINUTES} Menit</code> setelah jual (anti-overtrade)\n"
        f"  • <b>Circuit</b>      : <code>panic.txt</code> detektor aktif\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"⏱️ <b>INTERVAL LOOP</b>\n"
        f"  • <b>Cek Sinyal</b>   : Setiap 1 Menit\n"
        f"  • <b>Laporan TG</b>   : Setiap 15 Menit\n"
        f"  • <b>Waktu Mulai</b>  : <code>{start_time_wib}</code>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"✅ <b>Sistem PRO JST diaktifkan — bot siap berburu sinyal!</b>"
    )
    send_telegram(start_msg)
    logger.info("Bot dimulai — menunggu sinyal trading ...\n")

    cycle = 0
    last_telegram_time = datetime.now()

    try:
        while True:
            cycle += 1
            waktu_sekarang = get_wib_time()

            # ── A. Emergency Circuit Breaker (Panic Button) ──
            if os.path.exists(PANIC_FILE):
                logger.warning("🚨 PANIC BUTTON DETECTED! Menutup semua posisi dan menghentikan bot...")
                
                # Cek balance terupdate & jual jika punya posisi
                usdt_free, eth_free = get_balances(exchange)
                has_pos = state.get("jumlah_eth_simulasi", 0.0) > 0.0001 if DRY_RUN else eth_free > 0.0001
                if has_pos:
                    execute_sell(exchange, rsi=50.0, reason="EMERGENCY PANIC BUTTON", state=state)
                
                panic_msg = (
                    f"🚨 <b>EMERGENCY CIRCUIT BREAKER DETECTED</b> 🚨\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"⚠️ <b>Status</b>   : File panic.txt terdeteksi!\n"
                    f"❌ <b>Tindakan</b> : Menjual semua posisi & shutdown aman.\n"
                    f"⏰ <b>Waktu</b>    : {get_wib_time_str()}\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"🛑 Bot dimatikan. Hapus file panic.txt sebelum menyalakan kembali."
                )
                send_telegram(panic_msg)
                
                try:
                    os.remove(PANIC_FILE)
                except Exception as e:
                    logger.error(f"Gagal menghapus panic.txt: {e}")
                    
                sys.exit(0)

            # ── B. Pengecekan Pause Evaluasi Kritis ──
            if state["pause_until"]:
                try:
                    pause_dt = datetime.fromisoformat(state["pause_until"])
                    if waktu_sekarang < pause_dt:
                        remaining_time = pause_dt - waktu_sekarang
                        logger.info(f"⏸ Bot sedang di-pause akibat win rate kritis. Sisa waktu: {remaining_time}")
                        time.sleep(SIGNAL_CHECK_INTERVAL)
                        continue
                    else:
                        logger.info("▶ Masa pause bot selesai. Kembali aktif berburu sinyal.")
                        state["pause_until"] = ""
                        save_state(state)
                except Exception as e:
                    logger.error(f"Error parsing pause_until: {e}")

            # ── C. Pengecekan Evaluasi Harian (24 Jam) ──
            if state["last_evaluation_time"]:
                try:
                    last_eval = datetime.fromisoformat(state["last_evaluation_time"])
                    last_eval = last_eval.replace(tzinfo=timezone(timedelta(hours=7)))
                    if waktu_sekarang - last_eval >= timedelta(hours=24):
                        run_self_evaluation(state, exchange)
                except Exception as e:
                    logger.error(f"Error parsing last_evaluation_time: {e}")
            else:
                state["last_evaluation_time"] = waktu_sekarang.isoformat()
                save_state(state)

            try:
                # ── D. Cek Sinyal Trading (Setiap 1 Menit) ──
                # 1. Ambil data OHLCV 1H
                df_1h = fetch_ohlcv(exchange, timeframe="1h", limit=CANDLE_LIMIT)
                time.sleep(API_DELAY)
                df_1h = calculate_indicators(df_1h)

                # 2. Ambil data OHLCV 15m
                df = fetch_ohlcv(exchange, timeframe=TIMEFRAME, limit=CANDLE_LIMIT)
                time.sleep(API_DELAY)

                # 3. Hitung Indikator & Fitur untuk 15m
                df = calculate_indicators(df)
                df_features = calculate_features(df)
                
                # Sinyal pada closed candle terakhir (index -2)
                rsi = df["rsi"].iloc[-2]
                stoch_k = df["stoch_rsi_k"].iloc[-2]
                stoch_d = df["stoch_rsi_d"].iloc[-2]
                adx = df["adx"].iloc[-2]
                current_price = df["close"].iloc[-1]
                bb_upper = df["bb_upper"].iloc[-2]
                bb_lower = df["bb_lower"].iloc[-2]
                
                # Prediksi probabilitas AI JST (pada closed candle terakhir)
                if model is not None:
                    try:
                        features_row = df_features[FEATURES_LIST].iloc[[-2]]
                        ai_up_prob = float(model.predict_proba(features_row)[0][1])
                    except Exception as e:
                        logger.warning(f"Gagal melakukan prediksi AI: {e}. Menggunakan fallback.")
                        ai_up_prob = 0.60
                else:
                    ai_up_prob = 0.60

                # ADX Market Regime Detector
                if adx > 25:
                    market_regime = "TRENDING"
                elif adx < 20:
                    market_regime = "SIDEWAYS"
                else:
                    market_regime = "TRANSISI"

                # Trend EMA 15m
                ema_trend = "BULLISH" if df["ema9"].iloc[-2] > df["ema21"].iloc[-2] else "BEARISH"
                
                # Trend Makro 15m
                macro_trend = "BULLISH" if df["close"].iloc[-1] > df["ema200"].iloc[-1] else "BEARISH"

                # Update saldo riil/simulasi
                usdt_free, eth_free = get_balances(exchange)
                time.sleep(API_DELAY)
                
                usdt_bal_display = state.get("saldo_usdt_simulasi") if DRY_RUN else usdt_free
                eth_bal_display = state.get("jumlah_eth_simulasi") if DRY_RUN else eth_free
                has_position = eth_bal_display > 0.0001
                
                # Pengecekan Filter 1H
                passed_1h, status_1h, skip_reason_1h = check_1h_filters(df_1h, current_price)

                # Clean up invalid/out-of-order manual command files
                force_buy_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "force_buy.txt")
                force_sell_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "force_sell.txt")
                if has_position:
                    if os.path.exists(force_buy_file):
                        try:
                            os.remove(force_buy_file)
                            logger.info("🗑️ Menghapus force_buy.txt karena bot sedang memiliki posisi.")
                        except:
                            pass
                else:
                    if os.path.exists(force_sell_file):
                        try:
                            os.remove(force_sell_file)
                            logger.info("🗑️ Menghapus force_sell.txt karena bot tidak memiliki posisi.")
                        except:
                            pass

                position_status = "HOLD ETH" if has_position else "CASH"

                # Bollinger Bands Status
                if current_price >= bb_upper:
                    bb_status = "UPPER BAND"
                elif current_price <= bb_lower:
                    bb_status = "LOWER BAND"
                else:
                    bb_status = "MID BAND"

                logger.info(
                    f"[Siklus {cycle}] Harga: {current_price:.2f} | RSI 15m: {rsi:.2f} | ADX 15m: {adx:.2f} ({market_regime}) | "
                    f"EMA 15m: {ema_trend} | BB 15m: {bb_status} | Trend (15m): {macro_trend} | AI Prob Naik: {ai_up_prob*100:.1f}% | Posisi: {position_status}"
                )

                executed_action = False

                # ── D.1 Logika EXIT (Sell) ──
                if has_position:
                    harga_beli = state.get("harga_beli_simulasi" if DRY_RUN else "harga_beli", current_price)
                    
                    # Cek exit signals
                    should_sell, sell_reason = check_exit_signals(df_1h, current_price, harga_beli)

                    # Pengecekan FORCE SELL MANUAL via file force_sell.txt
                    if os.path.exists(force_sell_file):
                        sell_reason = "FORCE SELL MANUAL"
                        should_sell = True
                        try:
                            os.remove(force_sell_file)
                        except Exception as e:
                            logger.error(f"Gagal menghapus force_sell.txt: {e}")

                    if should_sell:
                        logger.info(f"🔴 Sinyal SELL terdeteksi. Alasan: {sell_reason}")
                        executed_action = execute_sell(exchange, rsi, sell_reason, state)

                # ── D.2 Logika ENTRY (Buy) ──
                else:
                    cooldown_active = False
                    if state.get("cooldown_until"):
                        try:
                            cooldown_dt = datetime.fromisoformat(state["cooldown_until"])
                            cooldown_dt = cooldown_dt.replace(tzinfo=timezone(timedelta(hours=7)))
                            if waktu_sekarang < cooldown_dt:
                                remaining = cooldown_dt - waktu_sekarang
                                logger.info(f"⏳ Cooldown aktif pasca-sell. Sisa waktu: {remaining}")
                                cooldown_active = True
                            else:
                                state["cooldown_until"] = ""
                                save_state(state)
                        except Exception as e:
                            logger.error(f"Error parsing cooldown_until: {e}")

                    # Pengecekan FORCE BUY MANUAL via file force_buy.txt
                    if os.path.exists(force_buy_file):
                        logger.info("⚡ FORCE BUY MANUAL DETECTED! Bypassing all strategy rules and indicators to buy now.")
                        try:
                            os.remove(force_buy_file)
                        except Exception as e:
                            logger.error(f"Gagal menghapus force_buy.txt: {e}")
                        executed_action = execute_buy(exchange, rsi, "FORCE BUY MANUAL", state, df)

                    if not executed_action and not cooldown_active:
                        if not passed_1h:
                            logger.info(f"1H FILTER GAGAL — skip entry ({skip_reason_1h})")
                        else:
                            # Jika filter 1H lolos, jalankan aturan 15m untuk timing entry
                            
                            # 1. Harga 15m di BB Lower 15m atau di bawahnya
                            bb_touch_15m = (current_price <= df['bb_lower'].iloc[-2]) or (df['close'].iloc[-2] <= df['bb_lower'].iloc[-2]) or (df['low'].iloc[-2] <= df['bb_lower'].iloc[-2])
                            
                            # 2. RSI 15m < 45
                            rsi_15m_cond = df['rsi'].iloc[-2] < 45
                            
                            # 3. Stochastic K cross above D
                            k_vals = df['stoch_rsi_k']
                            d_vals = df['stoch_rsi_d']
                            stoch_cross = (
                                (k_vals.iloc[-2] > d_vals.iloc[-2] and k_vals.iloc[-3] <= d_vals.iloc[-3]) or
                                (k_vals.iloc[-3] > d_vals.iloc[-3] and k_vals.iloc[-4] <= d_vals.iloc[-4])
                            )
                            
                            # 4. MACD 15m histogram naik minimal 2 candle berturut-turut
                            macd_hist_15m = df['macd_hist']
                            macd_hist_15m_cond = (macd_hist_15m.iloc[-2] > macd_hist_15m.iloc[-3]) and (macd_hist_15m.iloc[-3] > macd_hist_15m.iloc[-4])
                            
                            # 5. Volume candle 15m saat ini > rata-rata volume 20 candle terakhir
                            volume_15m = df['volume'].iloc[-2]
                            volume_sma20 = df['volume_sma20'].iloc[-2]
                            volume_cond = volume_15m > volume_sma20
                            
                            # ── MARKET CONTEXT CHECK ──
                            # - Apakah harga sekarang lebih tinggi dari harga 4 jam lalu? Jika ya dan RSI tinggi -> late entry -> SKIP
                            price_4h_ago = df_1h['close'].iloc[-5]
                            rsi_1h = df_1h['rsi'].iloc[-2]
                            rsi_15m = df['rsi'].iloc[-2]
                            late_entry = False
                            if current_price > price_4h_ago:
                                if rsi_1h > 35 or rsi_15m > 40:
                                    late_entry = True
                                    
                            # - Apakah ada 3 candle merah berturut-turut di 1H sebelum sinyal? Jika ya -> tunggu 1 candle konfirmasi hijau
                            three_red_1h = (
                                (df_1h['close'].iloc[-2] < df_1h['open'].iloc[-2]) and
                                (df_1h['close'].iloc[-3] < df_1h['open'].iloc[-3]) and
                                (df_1h['close'].iloc[-4] < df_1h['open'].iloc[-4])
                            )
                            
                            logger.info(
                                f"Timing 15m check: BB Touch={bb_touch_15m}, RSI<45={rsi_15m_cond}, "
                                f"Stoch Cross={stoch_cross}, MACD Hist Up={macd_hist_15m_cond}, "
                                f"Volume OK={volume_cond}, Late Entry={late_entry}, 3 Red 1H={three_red_1h}"
                            )
                            
                            if bb_touch_15m and rsi_15m_cond and stoch_cross and macd_hist_15m_cond and volume_cond:
                                if late_entry:
                                    logger.info("⚠️ Sinyal BUY 15m terdeteksi, tetapi di-SKIP karena LATE ENTRY check (harga > 4 jam lalu & RSI tinggi).")
                                elif three_red_1h:
                                    logger.info("⚠️ Sinyal BUY 15m terdeteksi, tetapi di-SKIP karena terdeteksi 3 candle merah berturut-turut di 1H (menunggu konfirmasi hijau).")
                                else:
                                    logger.info("🟢 Sinyal BUY lolos semua filter 1H dan timing 15m!")
                                    executed_action = execute_buy(exchange, rsi, "1H + 15m Multi-Timeframe", state, df)

                # ── E. Pengecekan Pengiriman Laporan Status Rutin (Setiap 15 Menit) ──
                now_datetime = datetime.now()
                if (now_datetime - last_telegram_time) >= timedelta(seconds=TELEGRAM_REPORT_INTERVAL):
                    # Persiapkan visual status portfolio Pro
                    if has_position:
                        harga_beli = state.get("harga_beli_simulasi" if DRY_RUN else "harga_beli", 0)
                        target_sl = state.get("target_sl_price_simulasi" if DRY_RUN else "target_sl_price", 0)
                        
                        pos_desc = f"HOLD ETH (Avg: {harga_beli:,.2f})"
                        sl_desc = f"{target_sl:,.2f} USDT (-3.0%)"
                        tp_desc = "Dynamic (BB Upper 1H)"
                    else:
                        if state.get("cooldown_until"):
                            try:
                                cooldown_dt = datetime.fromisoformat(state["cooldown_until"])
                                cooldown_dt = cooldown_dt.replace(tzinfo=timezone(timedelta(hours=7)))
                                if waktu_sekarang < cooldown_dt:
                                    pos_desc = f"COOLDOWN (s.d {cooldown_dt.strftime('%H:%M WIB')})"
                                else:
                                    pos_desc = "CASH"
                            except:
                                pos_desc = "CASH"
                        else:
                            pos_desc = "CASH"
                        sl_desc = "N/A"
                        tp_desc = "N/A"

                    # Buat section filter 1H untuk Telegram
                    passed_1h, status_dict, skip_reason = check_1h_filters(df_1h, current_price)
                    
                    filter_section = (
                        f"🔍 <b>STATUS FILTER 1H:</b>\n"
                        f"   BB Lower 1H : {status_dict['bb_lower_1h']:,.2f} | Harga: {status_dict['price_vs_bb']}\n"
                        f"   RSI 1H      : {status_dict['rsi_1h']:.2f} | {status_dict['rsi_ok']}\n"
                        f"   MACD 1H     : {status_dict['macd_ok']}\n"
                        f"   EMA Gap 1H  : {status_dict['ema_gap']:.2f}% | {status_dict['ema_ok']}\n\n"
                        f"   🚦 <b>Filter 1H</b> : {'✅ LOLOS — CEK 15M' if status_dict['passed'] else '❌ GAGAL — SKIP ENTRY'}"
                    )
                    if not status_dict['passed']:
                        filter_section += f"\n   ❌ <b>SKIP</b> — {skip_reason}"

                    hold_msg = (
                        f"🤖 <b>BOT UPDATE — {SYMBOL} (PRO-JST)</b>\n"
                        f"━━━━━━━━━━━━━━━━━━━━\n"
                        f"📌 <b>Mode Bot</b>   : <b>{'SIMULASI (Dry-Run)' if DRY_RUN else 'LIVE REAL SPOT'}</b>\n"
                        f"💰 <b>Harga</b>      : {current_price:,.2f} USDT\n"
                        f"📊 <b>RSI</b>        : {rsi:.2f} | 🌊 <b>Stoch</b>: K {stoch_k:.1f} / D {stoch_d:.1f}\n"
                        f"📈 <b>EMA9/21</b>    : {ema_trend}\n"
                        f"🌐 <b>BB</b>         : {bb_status}\n"
                        f"🌊 <b>Regime</b>     : {market_regime} (ADX: {adx:.1f})\n"
                        f"🗺️ <b>Trend (15m)</b> : {macro_trend}\n"
                        f"🧠 <b>AI Prob Naik</b>: <b>{ai_up_prob*100:.1f}%</b>\n"
                        f"━━━━━━━━━━━━━━━━━━━━\n"
                        f"{filter_section}\n"
                        f"━━━━━━━━━━━━━━━━━━━━\n"
                        f"📍 <b>Posisi</b>     : {pos_desc}\n"
                        f"🎯 <b>Target TP</b>   : {tp_desc}\n"
                        f"🛡️ <b>Stop Loss</b>   : {sl_desc}\n"
                        f"🔄 <b>Siklus ke</b>  : {cycle} | {waktu_sekarang.strftime('%H:%M WIB')}\n"
                        f"━━━━━━━━━━━━━━━━━━━━\n"
                        f"💼 <b>Saldo</b>      : {usdt_bal_display:,.2f} USDT | {eth_bal_display:.8f} ETH"
                    )
                    send_telegram(hold_msg)
                    last_telegram_time = now_datetime
                    logger.info("✉️ Laporan rutin 15 menit berhasil dikirim ke Telegram.")

                # ── F. Tunggu 1 Menit Sebelum Cek Ulang Sinyal ──
                force_buy_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "force_buy.txt")
                force_sell_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "force_sell.txt")
                for _ in range(SIGNAL_CHECK_INTERVAL):
                    if os.path.exists(force_buy_file) or os.path.exists(force_sell_file) or os.path.exists(PANIC_FILE):
                        break
                    time.sleep(1)

            except ccxt.NetworkError as e:
                error_msg = f"Network error: {e}"
                logger.error(f"⚠️ {error_msg}")
                waktu_wib = get_wib_time_str()
                err_msg_tg = (
                    f"⚠️ <b>ERROR — Trading Bot</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"❌ <b>Error</b>    : {error_msg}\n"
                    f"🔁 <b>Action</b>   : Retry dalam 30 detik\n"
                    f"⏰ <b>Waktu</b>    : {waktu_wib}\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"Bot tetap berjalan — monitoring aktif"
                )
                send_telegram(err_msg_tg)
                time.sleep(30)

            except ccxt.ExchangeError as e:
                error_msg = f"Exchange error: {e}"
                logger.error(f"⚠️ {error_msg}")
                waktu_wib = get_wib_time_str()
                err_msg_tg = (
                    f"⚠️ <b>ERROR — Trading Bot</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"❌ <b>Error</b>    : {error_msg}\n"
                    f"🔁 <b>Action</b>   : Retry dalam 30 detik\n"
                    f"⏰ <b>Waktu</b>    : {waktu_wib}\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"Bot tetap berjalan — monitoring aktif"
                )
                send_telegram(err_msg_tg)
                time.sleep(30)

            except Exception as e:
                error_msg = f"Unexpected error: {e}"
                logger.error(f"⚠️ {error_msg}")
                waktu_wib = get_wib_time_str()
                err_msg_tg = (
                    f"⚠️ <b>ERROR — Trading Bot</b>\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"❌ <b>Error</b>    : {error_msg}\n"
                    f"🔁 <b>Action</b>   : Retry dalam 30 detik\n"
                    f"⏰ <b>Waktu</b>    : {waktu_wib}\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"Bot tetap berjalan — monitoring aktif"
                )
                send_telegram(err_msg_tg)
                time.sleep(30)

    except KeyboardInterrupt:
        try:
            logger.info("\n🛑 Bot dihentikan oleh pengguna (Ctrl+C).")
            waktu_wib = get_wib_time_str()
            stop_msg = (
                f"🛑 <b>BOT DIHENTIKAN MANUAL</b>\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"⏰ <b>Waktu</b>    : {waktu_wib}\n"
                f"🔄 <b>Total siklus</b>: {cycle}\n"
                f"━━━━━━━━━━━━━━━━━━━━\n"
                f"Bot telah berhenti — sampai jumpa!"
            )
            send_telegram(stop_msg)
        except KeyboardInterrupt:
            pass
        sys.exit(0)

# ── Entry Point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except AttributeError:
            pass

    run_bot()
