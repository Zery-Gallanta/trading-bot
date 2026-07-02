# test_analyzer.py - Script to test the TradingView Analyzer
import os
import sys

# Add MT5 directory to system path
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "MT5"))

from core.tv_analyzer import TradingViewAnalyzer

def main():
    print("Initializing TradingView Analyzer Test...")
    
    # Mock config
    config = {
        "trading": {
            "symbol": "OANDA:XAUUSD",
            "timeframe": "15"
        }
    }
    
    analyzer = TradingViewAnalyzer(config)
    
    print("\nEvaluating TradingView chart (ICT Concepts + Bollinger Bands)...")
    result = analyzer.get_market_bias()
    
    print("\n--- Evaluation Results ---")
    print(f"Bias: {result['bias']}")
    print(f"Reason: {result['reason']}")
    
    if result['bb']:
        print("\nBollinger Bands:")
        for k, v in result['bb'].items():
            print(f"   {k}: {v}")
            
    if result['latest_signal']:
        print("\nLatest ICT Signal:")
        for k, v in result['latest_signal'].items():
            print(f"   {k}: {v}")
            
    print("\nDone!")

if __name__ == "__main__":
    main()
