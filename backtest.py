"""
Backtesting & Self-Analysis Script for BTC/USDT Trading Bot
Menggunakan data historis 1H dari Tokocrypto (via CCXT) untuk 6 bulan terakhir.
"""

import os
import sys
import time
import math
from datetime import datetime, timedelta, timezone

import ccxt
import pandas as pd
import numpy as np

# ── Konfigurasi ──────────────────────────────────────────────────────────────

SYMBOL = "BTC/USDT"
TIMEFRAME = "1h"
RSI_PERIOD = 14
RSI_BUY_THRESHOLD = 30
RSI_SELL_THRESHOLD = 70
INITIAL_BALANCE = 1000.0   # Modal awal USDT
ORDER_PCT = 0.10          # 10% balance per transaksi
FEE_RATE = 0.001          # 0.1% Spot Fee

DATA_FILE = "backtest_data.csv"
RESULT_FILE = "backtest_result.csv"
SUMMARY_FILE = "backtest_summary.txt"

# ── 1. Pengambilan Data ───────────────────────────────────────────────────────

def fetch_historical_data() -> pd.DataFrame:
    """Ambil data historis 6 bulan terakhir dan simpan ke cache lokal."""
    if os.path.exists(DATA_FILE):
        print(f"📂 Menggunakan cache data lokal: {DATA_FILE}")
        df = pd.read_csv(DATA_FILE)
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df.set_index("timestamp", inplace=True)
        return df

    print(f"📥 Mengunduh data historis {SYMBOL} {TIMEFRAME} untuk 6 bulan terakhir...")
    
    # Inisialisasi exchange Tokocrypto dengan url alternatif bebas blokir
    exchange = ccxt.tokocrypto({
        'enableRateLimit': True,
        'urls': {
            'api': {
                'rest': {
                    'binance': 'https://www.tokocrypto.site/api/v3'
                }
            }
        }
    })
    
    # Hitung waktu mulai (6 bulan lalu)
    since = int((datetime.now(timezone.utc) - timedelta(days=180)).timestamp() * 1000)
    all_ohlcv = []
    
    while since < int(datetime.now(timezone.utc).timestamp() * 1000):
        try:
            print(f"  Fetching sejak: {datetime.fromtimestamp(since / 1000, tz=timezone.utc).strftime('%Y-%m-%d %H:%M:%S')} UTC...")
            ohlcv = exchange.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, since=since, limit=1000)
            if not ohlcv:
                break
            
            all_ohlcv.extend(ohlcv)
            # Update since ke timestamp lilin terakhir + 1 jam (dalam ms)
            since = ohlcv[-1][0] + (60 * 60 * 1000)
            
            time.sleep(1.0)  # Rate limit safety
        except Exception as e:
            print(f"⚠️ Error fetching data: {e}. Retry dalam 5 detik...")
            time.sleep(5.0)

    if not all_ohlcv:
        raise ValueError("Gagal mengambil data historis dari exchange.")

    # Parsing ke DataFrame
    df = pd.DataFrame(all_ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("timestamp", inplace=True)
    
    # Simpan ke CSV untuk cache
    df.to_csv(DATA_FILE)
    print(f"✅ Data berhasil disimpan ke {DATA_FILE} ({len(df)} candle)")
    return df

# ── 2. Kalkulasi RSI ─────────────────────────────────────────────────────────

def calculate_rsi(df: pd.DataFrame) -> pd.Series:
    """Hitung RSI periode 14 dengan Wilder's Smoothing."""
    delta = df["close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    
    avg_gain = gain.ewm(alpha=1/RSI_PERIOD, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1/RSI_PERIOD, adjust=False).mean()
    
    rs = avg_gain / avg_loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi

# ── 3. Simulasi Backtest ──────────────────────────────────────────────────────

def run_backtest(df: pd.DataFrame):
    """Simulasikan strategi RSI(14) pada data historis."""
    df["rsi"] = calculate_rsi(df)
    df = df.dropna().copy()
    
    usdt_balance = INITIAL_BALANCE
    btc_balance = 0.0
    
    # Log transaksi
    trades = []
    round_trip_trades = [] # Untuk menghitung win rate per pasang buy-sell
    
    # Portfolio value tracker untuk max drawdown & Sharpe
    portfolio_history = []
    timestamps = []
    
    last_buy_info = None  # Untuk tracking detail transaksi buy terakhir
    
    print("\n🚀 Memulai Simulasi Trading...")
    
    for i in range(len(df)):
        current_time = df.index[i]
        current_close = df["close"].iloc[i]
        current_rsi = df["rsi"].iloc[i]
        
        # Pengecekan sinyal berdasarkan candle terakhir yang sudah closed (i.e. baris saat ini)
        # Sinyal dieksekusi di akhir/penutupan candle saat itu
        
        # Sinyal BUY
        if current_rsi < RSI_BUY_THRESHOLD and btc_balance <= 0.00001:
            spend = usdt_balance * ORDER_PCT
            if spend >= 1.0: # Minimal transaksi 1 USDT
                fee = spend * FEE_RATE
                btc_bought = (spend - fee) / current_close
                btc_balance += btc_bought
                usdt_balance -= spend
                
                trade_log = {
                    "time": current_time,
                    "type": "BUY",
                    "price": current_close,
                    "amount": btc_bought,
                    "usdt_value": spend,
                    "fee": fee,
                    "rsi": current_rsi,
                    "balance_usdt": usdt_balance,
                    "balance_btc": btc_balance,
                    "portfolio_value": usdt_balance + (btc_balance * current_close)
                }
                trades.append(trade_log)
                last_buy_info = trade_log
                
        # Sinyal SELL
        elif current_rsi > RSI_SELL_THRESHOLD and btc_balance > 0.00001:
            revenue = btc_balance * current_close
            fee = revenue * FEE_RATE
            usdt_gained = revenue - fee
            btc_sold = btc_balance
            
            btc_balance = 0.0
            usdt_balance += usdt_gained
            
            trade_log = {
                "time": current_time,
                "type": "SELL",
                "price": current_close,
                "amount": btc_sold,
                "usdt_value": usdt_gained,
                "fee": fee,
                "rsi": current_rsi,
                "balance_usdt": usdt_balance,
                "balance_btc": btc_balance,
                "portfolio_value": usdt_balance + (btc_balance * current_close)
            }
            trades.append(trade_log)
            
            # Catat transaksi berpasangan (round-trip)
            if last_buy_info is not None:
                profit_usdt = usdt_gained - last_buy_info["usdt_value"]
                profit_pct = (profit_usdt / last_buy_info["usdt_value"]) * 100
                round_trip_trades.append({
                    "buy_time": last_buy_info["time"],
                    "sell_time": current_time,
                    "buy_price": last_buy_info["price"],
                    "sell_price": current_close,
                    "profit_usdt": profit_usdt,
                    "profit_pct": profit_pct
                })
                last_buy_info = None

        # Track nilai portfolio setiap jam
        port_val = usdt_balance + (btc_balance * current_close)
        portfolio_history.append(port_val)
        timestamps.append(current_time)

    # DataFrame untuk visualisasi portofolio historis
    port_df = pd.DataFrame(portfolio_history, index=timestamps, columns=["value"])
    
    return trades, round_trip_trades, port_df, df

# ── 4. Kalkulasi Metrik & Analisis ───────────────────────────────────────────

def analyze_results(trades, round_trip_trades, port_df, df):
    # Total Data
    total_candles = len(df)
    
    # Sideways vs Trending (RSI di 30-70 vs Keluar)
    sideways_candles = len(df[(df["rsi"] >= 30) & (df["rsi"] <= 70)])
    trending_candles = total_candles - sideways_candles
    sideways_pct = (sideways_candles / total_candles) * 100
    trending_pct = (trending_candles / total_candles) * 100
    
    # Final Portfolio Value
    final_value = port_df["value"].iloc[-1]
    total_profit_usdt = final_value - INITIAL_BALANCE
    total_profit_pct = (total_profit_usdt / INITIAL_BALANCE) * 100
    
    total_trades_count = len(trades)
    round_trip_count = len(round_trip_trades)
    
    # Win rate & Profit statistics
    if round_trip_count > 0:
        profitable_trades = [t for t in round_trip_trades if t["profit_usdt"] > 0]
        win_rate = (len(profitable_trades) / round_trip_count) * 100
        
        profits_usdt = [t["profit_usdt"] for t in round_trip_trades]
        profits_pct = [t["profit_pct"] for t in round_trip_trades]
        
        avg_profit_trade = np.mean(profits_usdt)
        avg_profit_pct = np.mean(profits_pct)
        
        best_trade_idx = np.argmax(profits_pct)
        best_trade = round_trip_trades[best_trade_idx]
        
        worst_trade_idx = np.argmin(profits_pct)
        worst_trade = round_trip_trades[worst_trade_idx]
    else:
        win_rate = 0.0
        avg_profit_trade = 0.0
        avg_profit_pct = 0.0
        best_trade = {"profit_usdt": 0, "profit_pct": 0, "buy_price": 0, "sell_price": 0}
        worst_trade = {"profit_usdt": 0, "profit_pct": 0, "buy_price": 0, "sell_price": 0}

    # Max Drawdown
    peaks = port_df["value"].cummax()
    drawdowns = (port_df["value"] - peaks) / peaks
    max_drawdown = drawdowns.min() * 100  # Dalam persen negatif
    max_drawdown_abs = abs(max_drawdown)
    
    # Sharpe Ratio (Hourly Sharpe Ratio annualized)
    returns = port_df["value"].pct_change().dropna()
    if len(returns) > 1 and returns.std() > 0:
        hourly_sharpe = returns.mean() / returns.std()
        # Annualized Sharpe (8760 jam dalam setahun)
        sharpe_ratio = hourly_sharpe * math.sqrt(8760)
    else:
        sharpe_ratio = 0.0

    # ── LOGIKA VERDICT OTOMATIS ──
    if win_rate > 55.0 and max_drawdown_abs < 15.0:
        verdict = "✅ LAYAK LIVE TRADING"
        suitability_reason = "Win rate kuat (>55%) disertai dengan risiko drawdown yang rendah (<15%). Strategi stabil."
    elif win_rate >= 45.0 or (15.0 <= max_drawdown_abs <= 25.0):
        verdict = "⚠️ PERLU OPTIMASI"
        suitability_reason = "Win rate sedang (45-55%) atau drawdown moderat (15-25%). Perlu penyetelan parameter atau stop-loss."
    else:
        verdict = "❌ JANGAN LIVE TRADING DULU"
        suitability_reason = "Win rate sangat rendah (<45%) atau risiko drawdown terlalu tinggi (>25%). Strategi berbahaya dalam kondisi saat ini."

    # ── SELF ANALYSIS CONCLUSSION ──
    is_profitable = "Ya" if total_profit_usdt > 0 else "Tidak"
    profit_reason = f"Menghasilkan total return sebesar {total_profit_usdt:.2f} USDT ({total_profit_pct:.2f}%) dalam 6 bulan." if total_profit_usdt > 0 else f"Mengalami kerugian bersih sebesar {total_profit_usdt:.2f} USDT ({total_profit_pct:.2f}%) dalam 6 bulan."
    
    works_well = (
        "Strategi bekerja optimal pada kondisi market *Sideways / Range-bound* (RSI osilasi naik turun di area 30-70). "
        "Di sini, bot dapat dengan mudah membeli saat harga murah (oversold) dan menjual saat harga jenuh (overbought)."
    )
    fails_well = (
        "Strategi ini gagal/mengalami kerugian besar saat terjadi *Strong Trending* (baik uptrend kuat atau downtrend kuat). "
        "Pada downtrend kuat, RSI cepat drop ke <30 (Buy) namun harga terus jatuh tanpa menyentuh >70 untuk waktu lama, "
        "menyebabkan modal tertahan pada aset yang didepresiasi."
    )
    
    recommendation = (
        "1. Disarankan menambahkan modul Stop-Loss (SL) dan Take-Profit (TP) dinamis (misal ATR) agar tidak terjebak hold aset saat downtrend panjang.\n"
        "2. Coba lakukan optimalisasi threshold RSI (misal Buy < 25 dan Sell > 75) untuk menyaring sinyal palsu pada timeframe 1H.\n"
        "3. Pertimbangkan integrasi dengan indikator Trend-Following (seperti EMA 200) untuk membatasi buy hanya saat market sedang bullish."
    )

    # ── 5. Output Files ───────────────────────────────────────────────────────
    
    # Simpan hasil transaksi detail ke CSV
    if trades:
        trades_df = pd.DataFrame(trades)
        trades_df.to_csv(RESULT_FILE, index=False)
        print(f"📊 Detail transaksi lengkap disimpan ke: {RESULT_FILE}")
    
    # Buat format ringkasan teks untuk backtest_summary.txt dan cetak ke terminal
    summary_text = f"""============================================================
           📊 HASIL BACKTEST & SELF-ANALYSIS BOT 📊
============================================================
Pair Trading       : {SYMBOL}
Timeframe          : {TIMEFRAME}
Periode            : 6 Bulan Terakhir
Jumlah Lilin (1H)  : {total_candles} candle

--- KINERJA PORTOFOLIO ---
Modal Awal         : {INITIAL_BALANCE:.2f} USDT
Nilai Akhir        : {final_value:.2f} USDT
Total Profit/Loss  : {total_profit_usdt:.2f} USDT ({total_profit_pct:.2f}%)
Max Drawdown       : -{max_drawdown_abs:.2f}%
Sharpe Ratio (Ann) : {sharpe_ratio:.2f}

--- STATISTIK TRANSAKSI ---
Total Transaksi    : {total_trades_count} (Buy: {len([t for t in trades if t['type'] == 'BUY'])}, Sell: {len([t for t in trades if t['type'] == 'SELL'])})
Round-Trip Selesai : {round_trip_count} kali transaksi bolak-balik
Win Rate           : {win_rate:.2f}%
Average Profit/Trade: {avg_profit_trade:.2f} USDT ({avg_profit_pct:.2f}%)
Best Trade         : +{best_trade['profit_pct']:.2f}% ({best_trade['profit_usdt']:.2f} USDT)
Worst Trade        : {worst_trade['profit_pct']:.2f}% ({worst_trade['profit_usdt']:.2f} USDT)

--- KLASIFIKASI KONDISI PASAR ---
Sideways (RSI 30-70): {sideways_candles} jam ({sideways_pct:.2f}%)
Trending (RSI <30/>70): {trending_candles} jam ({trending_pct:.2f}%)

============================================================
                  🤖 SELF-ANALYSIS REPORT 🤖
============================================================
1. Apakah strategi ini profitable?
   👉 {is_profitable}. {profit_reason}

2. Kapan strategi ini bekerja dengan baik?
   👉 {works_well}

3. Kapan strategi ini gagal?
   👉 {fails_well}

4. Rekomendasi perbaikan:
   {recommendation}

============================================================
                   🎯 VERDICT AKHIR 🎯
============================================================
Keputusan: {verdict}
Alasan   : {suitability_reason}
============================================================
"""
    
    # Tulis ke file summary
    with open(SUMMARY_FILE, "w", encoding="utf-8") as f:
        f.write(summary_text)
    print(f"📝 Ringkasan laporan disimpan ke: {SUMMARY_FILE}")
    
    # Cetak langsung ke terminal
    print("\n" + summary_text)

# ── Main Execution ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    # Ensure UTF-8 encoding for standard output/error on Windows to prevent UnicodeEncodeError with emojis
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8")
            sys.stderr.reconfigure(encoding="utf-8")
        except AttributeError:
            pass

    try:
        df = fetch_historical_data()
        trades, round_trip_trades, port_df, df = run_backtest(df)
        analyze_results(trades, round_trip_trades, port_df, df)
    except KeyboardInterrupt:
        print("\n🛑 Proses backtest dihentikan oleh pengguna.")
        sys.exit(0)
    except Exception as e:
        print(f"\n❌ Terjadi kesalahan fatal: {e}")
        import traceback
        traceback.print_exc()
