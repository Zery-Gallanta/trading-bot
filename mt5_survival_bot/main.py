"""
main.py
Main entry point for Institutional ICT Silver Bullet Trading Bot.
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR / "src"))

from bot_orchestrator import InstitutionalTradingBot

if __name__ == "__main__":
    config_file = str(BASE_DIR / "config" / "bot_config.json")
    bot = InstitutionalTradingBot(config_file)
    bot.start()
