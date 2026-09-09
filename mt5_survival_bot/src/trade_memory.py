"""
src/trade_memory.py

Trade Memory & Feedback System for Ollama AI Integration.

Records every closed trade with its market conditions and outcome.
Provides recent trade context to the Ollama prompt so Qwen can learn
from historical patterns without requiring model fine-tuning.
"""

import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


class TradeMemory:
    """
    Persistent trade memory that feeds historical context into Ollama prompts.

    Each entry records:
    - symbol, direction, entry/sl/tp prices
    - market context at entry (H4/H1/M1 trend, SMC score, ATR)
    - outcome: PROFIT or LOSS with USD amount
    """

    MAX_ENTRIES = 200    # Maximum records kept in JSON
    CONTEXT_ENTRIES = 10 # How many recent trades to include in prompt

    def __init__(self, memory_file: Path, logger=None):
        self.memory_file = Path(memory_file)
        self.logger = logger or logging.getLogger("TradeMemory")
        self._records: List[Dict] = []
        self._load()

    # ------------------------------------------------------------------ #
    #  Persistence                                                         #
    # ------------------------------------------------------------------ #

    def _load(self):
        """Load existing memory from disk."""
        if self.memory_file.exists():
            try:
                with open(self.memory_file, "r", encoding="utf-8") as f:
                    self._records = json.load(f)
                self.logger.info(
                    f"📚 Trade memory loaded: {len(self._records)} records"
                )
            except Exception as e:
                self.logger.error(f"Failed to load trade memory: {e}")
                self._records = []
        else:
            self.logger.info("📚 No existing trade memory — starting fresh.")
            self._records = []

    def _save(self):
        """Persist memory to disk."""
        try:
            self.memory_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.memory_file, "w", encoding="utf-8") as f:
                json.dump(self._records, f, indent=2, default=str)
        except Exception as e:
            self.logger.error(f"Failed to save trade memory: {e}")

    # ------------------------------------------------------------------ #
    #  Recording                                                           #
    # ------------------------------------------------------------------ #

    def record(
        self,
        symbol: str,
        direction: str,       # "BUY" | "SELL"
        entry_price: float,
        sl_price: float,
        tp_price: float,
        close_price: float,
        profit_usd: float,
        market_context: Dict[str, Any],
        source: str = "OLLAMA",
    ):
        """Record a completed trade into memory."""
        outcome = "PROFIT" if profit_usd >= 0 else "LOSS"
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "symbol": symbol,
            "direction": direction,
            "entry_price": round(entry_price, 5),
            "sl_price": round(sl_price, 5),
            "tp_price": round(tp_price, 5),
            "close_price": round(close_price, 5),
            "profit_usd": round(profit_usd, 4),
            "outcome": outcome,
            "source": source,
            "context": {
                "h4_trend": market_context.get("h4_trend", "UNKNOWN"),
                "h1_trend": market_context.get("h1_trend", "UNKNOWN"),
                "m1_trend": market_context.get("m1_trend", "UNKNOWN"),
                "smc_score": market_context.get("smc_score", 0),
                "atr": round(float(market_context.get("atr", 0)), 5),
                "session": market_context.get("session", "UNKNOWN"),
            },
        }
        self._records.append(entry)
        if len(self._records) > self.MAX_ENTRIES:
            self._records = self._records[-self.MAX_ENTRIES:]
        self._save()
        self.logger.info(
            f"💾 Trade memory: {outcome} {direction} {symbol} P&L=${profit_usd:+.4f} saved"
        )

    # ------------------------------------------------------------------ #
    #  Context Generation for Prompt                                       #
    # ------------------------------------------------------------------ #

    def get_context_prompt(self, symbol: Optional[str] = None) -> str:
        """Build a natural-language summary of recent trades for Ollama prompt injection."""
        records = self._records
        if symbol:
            records = [r for r in records if r.get("symbol") == symbol]

        recent = records[-self.CONTEXT_ENTRIES:]
        if not recent:
            return ""

        profits = [r for r in recent if r["outcome"] == "PROFIT"]
        losses  = [r for r in recent if r["outcome"] == "LOSS"]
        win_rate   = len(profits) / len(recent) * 100 if recent else 0
        avg_profit = sum(r["profit_usd"] for r in profits) / len(profits) if profits else 0
        avg_loss   = sum(r["profit_usd"] for r in losses)  / len(losses)  if losses  else 0

        lines = []
        for r in recent[-5:]:
            ctx  = r.get("context", {})
            sign = "✅" if r["outcome"] == "PROFIT" else "❌"
            lines.append(
                f"  {sign} {r['direction']} {r['symbol']} | "
                f"H4:{ctx.get('h4_trend','?')} H1:{ctx.get('h1_trend','?')} "
                f"Score:{ctx.get('smc_score','?')}/6 | P&L:${r['profit_usd']:+.4f}"
            )

        win_pat  = _summarize_patterns(profits)
        loss_pat = _summarize_patterns(losses)

        block = (
            f"\n=== TRADE MEMORY (Last {len(recent)} trades) ===\n"
            f"Win Rate: {win_rate:.0f}% | Avg Win: ${avg_profit:+.4f} | Avg Loss: ${avg_loss:+.4f}\n"
            f"\nRecent:\n" + "\n".join(lines) + "\n"
        )
        if win_pat:
            block += f"\nProfitable Patterns:\n{win_pat}\n"
        if loss_pat:
            block += f"\nLosing Patterns (AVOID):\n{loss_pat}\n"
        block += "===\n"
        return block

    def get_stats(self) -> Dict[str, Any]:
        """Return summary stats for Telegram /status."""
        if not self._records:
            return {"total": 0, "wins": 0, "losses": 0, "win_rate": 0.0, "total_pnl": 0.0}
        wins   = [r for r in self._records if r["outcome"] == "PROFIT"]
        losses = [r for r in self._records if r["outcome"] == "LOSS"]
        return {
            "total":    len(self._records),
            "wins":     len(wins),
            "losses":   len(losses),
            "win_rate": len(wins) / len(self._records) * 100,
            "total_pnl": sum(r["profit_usd"] for r in self._records),
        }


def _summarize_patterns(records: List[Dict]) -> str:
    """Summarize common market conditions in a set of trade records."""
    if not records:
        return ""
    h4_counts  = Counter(r["context"].get("h4_trend", "?") for r in records)
    dir_counts = Counter(r.get("direction", "?") for r in records)
    lines = []
    for d, n in dir_counts.most_common():
        h4_common = h4_counts.most_common(1)[0][0] if h4_counts else "?"
        lines.append(f"  {d} — H4:{h4_common} ({n} trades)")
    return "\n".join(lines)
