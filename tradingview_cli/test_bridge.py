# test_bridge.py - Script to test the Python to TradingView Bridge
import os
import sys
import time

# Add MT5 directory to system path to import core modules
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "MT5"))

from core.tv_bridge import TradingViewBridge

def main():
    print("Initializing TradingView Python Bridge...")
    bridge = TradingViewBridge()
    
    print("Connecting to TradingView Desktop...")
    if not bridge.connect():
        print("[X] Failed to connect! Please make sure TradingView Desktop is running in debug mode (use your shortcut).")
        return
        
    print("[OK] Connected successfully!")
    
    # 1. Get current chart state
    state = bridge.get_state()
    if state:
        print("--- Current Chart State ---")
        print(f"   Symbol: {state.get('symbol')}")
        print(f"   Timeframe: {state.get('resolution')}")
        print(f"   Indicators: {[s.get('name') for s in state.get('studies', [])]}")
    else:
        print("[Warning] Could not read chart state.")
        return
        
    # 2. Get last price of active symbol to base our setup prices
    symbol = state.get('symbol', 'OANDA:XAUUSD')
    last_price_js = f"{bridge.api_path}.symbolExt().last_price"
    last_price = bridge.evaluate(last_price_js)
    
    if not last_price:
        last_price = 4083.0 # Fallback
    print(f"Last Price: {last_price}")
    
    # Calculate SL and TP based on last price
    sl = round(last_price - 10.0, 2)
    tp = round(last_price + 20.0, 2)
    entry = round(last_price, 2)
    
    print("\n--- Drawing Trade Setup ---")
    print(f"   Entry: {entry}")
    print(f"   Stop Loss (SL): {sl}")
    print(f"   Take Profit (TP): {tp}")
    
    # Draw setup
    bridge.draw_trade_setup(entry, sl, tp)
    time.sleep(1.0)
    
    # 4. Draw Prediction Label
    print("\n--- Drawing AI JST Prediction Label ---")
    bridge.draw_prediction_label(
        buy_prob=72.8, 
        sell_prob=27.2, 
        text_msg="Confluences: EMA Crossover + Bollinger Bands Bounce"
    )
    
    print("\n[OK] Test completed! Look at your TradingView screen to see the lines and label.")
    bridge.close()

if __name__ == "__main__":
    main()
