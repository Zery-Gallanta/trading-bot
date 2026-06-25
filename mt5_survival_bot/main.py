import sys
import os

# Reconfigure stdout/stderr to UTF-8 to prevent encoding errors on Windows console
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# Add the 'src' directory to Python path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

# Import and execute the connector
import mt5_live_trading_connector

if __name__ == "__main__":
    mt5_live_trading_connector.main()
