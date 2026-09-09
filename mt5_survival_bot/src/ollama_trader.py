"""
src/ollama_trader.py

Local Ollama (Qwen) AI Trading Decision Engine.

Replaces DeepSeek as the sole AI decision maker. Uses a local Ollama
instance so there are no API costs or rate limits. Trade memory context
is injected into every prompt so Qwen learns from past profitable/losing
patterns without requiring model fine-tuning.
"""

import json
import logging
import re
import requests
from typing import Any, Dict, Optional, Tuple


OLLAMA_DEFAULT_URL   = "http://localhost:11434"
OLLAMA_DEFAULT_MODEL = "qwen3.5:4b"
OLLAMA_TIMEOUT       = 60.0   # 60s: accommodates cold start + GPU load time


class OllamaTrader:
    """
    Uses a local Qwen model via Ollama to analyse markets and return
    trade decisions: BUY, SELL, or WAIT.

    The prompt includes:
    - Current multi-timeframe market structure (H4 / H1 / M1 trend)
    - SMC confluence score
    - ATR-based volatility
    - Trade memory context (recent profitable/losing patterns)
    """

    def __init__(
        self,
        base_url: str = OLLAMA_DEFAULT_URL,
        model: str = OLLAMA_DEFAULT_MODEL,
        logger=None,
        trade_memory=None,
    ):
        self.base_url     = base_url.rstrip("/")
        self.model        = model
        self.logger       = logger or logging.getLogger("OllamaTrader")
        self.trade_memory = trade_memory   # TradeMemory instance (optional)

    # ------------------------------------------------------------------ #
    #  Public API                                                          #
    # ------------------------------------------------------------------ #

    def analyze_market_and_decide(
        self, market_data: Dict[str, Any]
    ) -> Tuple[str, float, float, float, str]:
        """
        Analyse market conditions and return a trade decision.

        Args:
            market_data: dict with keys:
                symbol, current_price, h4_trend, h1_trend, m15_trend,
                confluence_score, atr, bias, jst_up_prob (optional)

        Returns:
            (action, sl_price, tp_price, confidence, reason)
            action: "BUY" | "SELL" | "WAIT"
        """
        symbol        = market_data.get("symbol", "XAUUSD")
        current_price = market_data.get("current_price", 0.0)
        h4_trend      = market_data.get("h4_trend", "WAIT")
        h1_trend      = market_data.get("h1_trend", "WAIT")
        m1_trend      = market_data.get("m15_trend", "WAIT")
        score         = market_data.get("confluence_score", 0)
        atr           = market_data.get("atr", 1.0)
        bias          = market_data.get("bias", "OFF")
        jst_prob      = market_data.get("jst_up_prob", 0.5)

        # Inject trade memory context if available
        memory_ctx = ""
        if self.trade_memory is not None:
            try:
                memory_ctx = self.trade_memory.get_context_prompt(symbol)
            except Exception:
                pass

        # Adjust ATR multipliers based on asset type
        # Crypto has huge nominal ATR, so we tighten the multipliers
        is_crypto = "ETH" in symbol.upper() or "BTC" in symbol.upper()
        is_gold = "XAU" in symbol.upper()
        
        if is_crypto:
            sl_mult = 1.0
            tp_mult = 2.0
        elif is_gold:
            sl_mult = 0.8  # Tight SL for Gold scalping (~$1-2)
            tp_mult = 1.5  # Realistic TP for fast exit
        else:
            sl_mult = 1.8
            tp_mult = 3.5
            
        decimals = 2 if (is_crypto or is_gold) else 5

        # Pre-compute ATR-based SL/TP so model doesn't need to calculate
        sl_buy  = round(current_price - sl_mult * atr, decimals)
        tp_buy  = round(current_price + tp_mult * atr, decimals)
        sl_sell = round(current_price + sl_mult * atr, decimals)
        tp_sell = round(current_price - tp_mult * atr, decimals)

        system_prompt = (
            "You are TANYA, an aggressive M1 hyper-scalper. "
            "Analyze current price action and respond with ONLY a raw JSON object — no text, no markdown, no thinking tags. "
            'Format: {"action":"BUY"|"SELL"|"WAIT", "confidence":0.0-1.0, "sl":float, "tp":float, "reason":"text"} '
            "reason is a short 1-sentence explanation of why you decided this."
        )

        user_prompt = (
            f"SYMBOL: {symbol} | PRICE: {current_price:.5f} | BIAS: {bias}\n"
            f"SCALPING TREND (M1): {m1_trend}\n"
            f"SMC Score: {score}/6 | ATR: {atr:.5f} | ML_BUY_PROB: {jst_prob*100:.0f}%\n"
            f"{memory_ctx}"
            f"PRE-COMPUTED LEVELS (use these, do not recalculate):\n"
            f"  BUY  → sl:{sl_buy:.5f}  tp:{tp_buy:.5f}\n"
            f"  SELL → sl:{sl_sell:.5f}  tp:{tp_sell:.5f}\n"
            f"SCALPING RULES: Follow the M1 trend direction aggressively. "
            f"Do not care about H4/H1 macro trends. If JST probability aligns with M1 trend, go for it. "
            f"If uncertain, WAIT.\n"
            f"OUTPUT: {{\"action\":\"WAIT\",\"confidence\":0.95,\"sl\":0,\"tp\":0,\"reason\":\"No clear short-term momentum\"}} "
            f"or {{\"action\":\"BUY\",\"confidence\":0.85,\"sl\":{sl_buy:.5f},\"tp\":{tp_buy:.5f},\"reason\":\"Strong M1 momentum aligned with JST ML probability\"}}"
        )

        try:
            result = self._call_ollama(system_prompt, user_prompt)
            return self._parse_response(result, market_data)
        except Exception as e:
            self.logger.error(f"❌ [OLLAMA] Unexpected error: {e}")
            return "WAIT", 0.0, 0.0, 0.0, "Unexpected error in AI call"

    def ask_question(self, question: str) -> str:
        """Direct conversational query to Qwen (for Telegram /tanya command)."""
        system_prompt = (
            "You are a professional quantitative financial and trading assistant. "
            "Answer clearly and concisely. Respond in Indonesian."
        )
        try:
            return self._call_ollama(system_prompt, question)
        except Exception as e:
            return f"Error: {e}"

    def is_available(self) -> bool:
        """Check if Ollama is running and model is loaded."""
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=3.0)
            if resp.status_code != 200:
                return False
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            # Accept partial match (e.g. "qwen3.5:9b" matches "qwen3.5")
            model_base = self.model.split(":")[0]
            return any(model_base in m for m in models)
        except Exception:
            return False

    # ------------------------------------------------------------------ #
    #  Internal                                                            #
    # ------------------------------------------------------------------ #

    def _call_ollama(self, system: str, user: str) -> str:
        """Send a chat request to Ollama and return raw content string."""
        url  = f"{self.base_url}/api/chat"
        body = {
            "model": self.model,
            "stream": False,
            "options": {
                "temperature": 0.1,
                "num_predict": 150,     # Diperbesar agar JSON tidak terpotong di tengah jalan
                "num_ctx": 1024,       # Prompt is ~250 tokens, fits fine
                "num_gpu": 99,
                "top_p": 0.9,
            },
            "think": False,            # Disable qwen3/qwen3.5 thinking mode
            "messages": [
                {"role": "system", "content": system},
                {"role": "user",   "content": "/no_think\n" + user},
            ],
        }
        resp = requests.post(url, json=body, timeout=OLLAMA_TIMEOUT)
        if resp.status_code != 200:
            raise RuntimeError(
                f"Ollama HTTP {resp.status_code}: {resp.text[:200]}"
            )
        data    = resp.json()
        content = data.get("message", {}).get("content", "").strip()
        return content

    def _parse_response(
        self, content: str, market_data: Dict[str, Any]
    ) -> Tuple[str, float, float, float, str]:
        """Parse Ollama JSON response into (action, sl, tp, confidence, reason)."""
        current_price = market_data.get("current_price", 0.0)
        atr           = market_data.get("atr", 1.0)
        bias          = market_data.get("bias", "OFF")
        symbol        = market_data.get("symbol", "?")

        # Strip Qwen thinking tags if present
        content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()
        # Strip markdown fences
        content = content.replace("```json", "").replace("```", "").strip()

        # Extract first JSON object
        json_match = re.search(r"\{.*", content, re.DOTALL)
        if not json_match:
            # Fallback: try to infer from keywords
            self.logger.warning(
                f"⚠️ [OLLAMA] No JSON found in response. Raw: {repr(content[:200])}"
            )
            upper = content.upper()
            if "BUY" in upper and bias != "SELL":
                return "BUY", current_price - sl_mult*atr, current_price + tp_mult*atr, 0.60, "Fallback parser: BUY keyword found"
            if "SELL" in upper and bias != "BUY":
                return "SELL", current_price + sl_mult*atr, current_price - tp_mult*atr, 0.60, "Fallback parser: SELL keyword found"
            return "WAIT", 0.0, 0.0, 0.0, "Fallback parser: No JSON detected"

        json_str = json_match.group(0)
        # If the JSON is truncated (doesn't end with }), try to close it
        if "}" in json_str:
            # Extract up to the first closing brace
            json_str = json_str[:json_str.find("}")+1]
        else:
            json_str = json_str + "}" # Force close it
            
        try:
            parsed     = json.loads(json_str)
            action     = str(parsed.get("action", "WAIT")).upper()
            # Handle None / missing values gracefully
            confidence = float(parsed.get("confidence") or 0.0)
            sl_raw     = parsed.get("sl")
            tp_raw     = parsed.get("tp")
            # If model returns null SL/TP, compute from ATR
            is_crypto = "ETH" in symbol.upper() or "BTC" in symbol.upper()
            is_gold = "XAU" in symbol.upper()
            
            if is_crypto:
                sl_mult = 1.0
                tp_mult = 2.0
            elif is_gold:
                sl_mult = 0.8
                tp_mult = 1.5
            else:
                sl_mult = 1.8
                tp_mult = 3.5
                
            decimals = 2 if (is_crypto or is_gold) else 5

            if action == "BUY":
                sl = float(sl_raw) if sl_raw is not None else round(current_price - sl_mult * atr, decimals)
                tp = float(tp_raw) if tp_raw is not None else round(current_price + tp_mult * atr, decimals)
            elif action == "SELL":
                sl = float(sl_raw) if sl_raw is not None else round(current_price + sl_mult * atr, decimals)
                tp = float(tp_raw) if tp_raw is not None else round(current_price - tp_mult * atr, decimals)
            else:
                sl = float(sl_raw) if sl_raw is not None else 0.0
                tp = float(tp_raw) if tp_raw is not None else 0.0
            
            reason = str(parsed.get("reason", "No reason provided by Qwen"))
        except (json.JSONDecodeError, ValueError, TypeError) as e:
            self.logger.error(f"[OLLAMA] JSON parse error: {e}. Raw: {repr(content[:200])}")
            return "WAIT", 0.0, 0.0, 0.0, f"JSON parse error: {e}"

        # Enforce bias safety
        if bias == "SELL" and action == "BUY":
            action = "WAIT"
        elif bias == "BUY" and action == "SELL":
            action = "WAIT"

        # Sanity-check SL/TP direction
        if action == "BUY" and sl > 0 and sl >= current_price:
            sl = current_price - 2.0 * atr
        if action == "BUY" and tp > 0 and tp <= current_price:
            tp = current_price + 3.0 * atr
        if action == "SELL" and sl > 0 and sl <= current_price:
            sl = current_price + 2.0 * atr
        if action == "SELL" and tp > 0 and tp >= current_price:
            tp = current_price - 3.0 * atr

        self.logger.info(
            f"🤖 [OLLAMA] {symbol} Decision: {action} "
            f"(Conf: {confidence*100:.1f}%) | SL: {sl:.5f} | TP: {tp:.5f} | Reason: {reason}"
        )
        return action, sl, tp, confidence, reason
