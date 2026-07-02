"""
src/deepseek_trader.py

Integrates OpenRouter's Free DeepSeek model to act as a real-time AI Trading Decision Maker.
"""

import requests
import json
import logging
from typing import Dict, Any, Tuple

# Configuration
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
# Using OpenRouter's unified Free Router slug. This automatically load-balances and
# switches between all currently active free models (like Llama, Qwen, Gemma)
# to avoid 429 rate-limits.
DEFAULT_MODEL = "openrouter/free"

class DeepSeekTrader:
    """Uses DeepSeek AI on Cloud via OpenRouter to analyze markets and return entry decisions."""
    
    def __init__(self, api_key: str, logger=None):
        self.api_key = api_key
        self.logger = logger or logging.getLogger("DeepSeekTrader")
        
    def analyze_market_and_decide(self, market_data: Dict[str, Any]) -> Tuple[str, float, float, float]:
        """
        Sends structural market data to DeepSeek and returns (action, sl_price, tp_price, confidence).
        Returns:
            action: "BUY", "SELL", or "WAIT"
            sl_price: Float or 0.0
            tp_price: Float or 0.0
            confidence: Float (0.0 to 1.0)
        """
        if not self.api_key:
            self.logger.warning("⚠️ DeepSeek API Key is empty. Skipping AI Analysis.")
            return "WAIT", 0.0, 0.0, 0.0

        symbol = market_data.get("symbol", "XAUUSD")
        current_price = market_data.get("current_price", 0.0)
        h4_trend = market_data.get("h4_trend", "WAIT")
        h1_trend = market_data.get("h1_trend", "WAIT")
        m15_trend = market_data.get("m15_trend", "WAIT")
        score = market_data.get("confluence_score", 0)
        atr = market_data.get("atr", 1.0)
        bias = market_data.get("bias", "OFF")

        # Construct prompt
        prompt = (
            f"You are an expert quantitative trading agent for {symbol} (Gold).\n"
            f"Current Market Data for {symbol}:\n"
            f"- Current Price (Broker Quote): {current_price:.2f}\n"
            f"- Macro Trend (H4): {h4_trend}\n"
            f"- Intermediate Trend (H1): {h1_trend}\n"
            f"- Scalping Trend (M15): {m15_trend}\n"
            f"- Technical SMC Confluence Score: {score}/6\n"
            f"- Volatility ATR (M15): {atr:.2f}\n"
            f"- User Defined Target Bias Limit: {bias}\n\n"
            f"Your task is to analyze if we should enter a BUY, SELL, or WAIT.\n"
            f"Rules:\n"
            f"1. If bias is 'SELL', you MUST NOT buy. If bias is 'BUY', you MUST NOT sell.\n"
            f"2. Note on Price: The current price is quoted at {current_price:.2f} by the broker. "
            f"Your calculated Stop Loss (SL) and Take Profit (TP) MUST be mathematically and proportionally structured relative to the Broker Quote {current_price:.2f}. "
            f"For example, if you want a 2*ATR stop loss on a BUY, calculate it as: {current_price:.2f} - (2 * {atr:.2f}). Do NOT assume gold is at 2300 if the quote is {current_price:.2f}.\n"
            f"3. Return ONLY a valid JSON string (no explanation, no backticks, no markdown) containing keys:\n"
            f"   'action' (string: 'BUY', 'SELL', 'WAIT'),\n"
            f"   'confidence' (float: 0.0 to 1.0),\n"
            f"   'sl' (float: target SL price level),\n"
            f"   'tp' (float: target TP price level).\n"
            f"Example format you MUST use:\n"
            f'{{"action": "BUY", "confidence": 0.85, "sl": 4043.56, "tp": 4088.76}}'
        )

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/Zery-Gallanta/trading-bot",
            "X-Title": "SMC Sniper Bot"
        }

        data = {
            "model": DEFAULT_MODEL,
            "messages": [
                {
                    "role": "system", 
                    "content": (
                        "You are a professional quantitative financial trading engine. "
                        "You must respond ONLY with a raw JSON block. Do not write any preamble, introduction, explanation, "
                        "thinking process, or conversational text. Return exactly a single JSON object. No markdown tags."
                    )
                },
                {"role": "user", "content": prompt}
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.1,
            "max_tokens": 150
        }

        try:
            response = requests.post(OPENROUTER_URL, headers=headers, json=data, timeout=12.0)
            if response.status_code != 200:
                self.logger.error(f"❌ [DEEPSEEK] API Error: Status {response.status_code} - {response.text}")
                return "WAIT", 0.0, 0.0, 0.0

            resp_json = response.json()
            choices = resp_json.get('choices', [])
            if not choices:
                self.logger.error("❌ [DEEPSEEK] API returned empty choices list.")
                return "WAIT", 0.0, 0.0, 0.0
                
            message = choices[0].get('message', {})
            content = message.get('content')
            
            # If the free model put the response in the reasoning block instead of content
            if not content:
                reasoning = message.get('reasoning')
                if reasoning:
                    content = reasoning
                else:
                    # Look inside choices[0].message.reasoning_details
                    details = message.get('reasoning_details', [])
                    if details and isinstance(details, list):
                        content = details[0].get('text', '')
            
            if not content:
                self.logger.warning("⚠️ [DEEPSEEK] API response content and reasoning fields are empty.")
                return "WAIT", 0.0, 0.0, 0.0
                
            content = content.strip()
            
            # Clean up potential markdown formatting in response
            content = content.replace("```json", "").replace("```", "").strip()
            
            # Extract JSON block using regex to avoid conversational text failures
            import re
            json_match = re.search(r"\{.*\}", content, re.DOTALL)
            if json_match:
                content = json_match.group(0)
            else:
                # If no JSON block found, attempt to construct a dummy WAIT response
                self.logger.warning(f"⚠️ [DEEPSEEK] No curly braces found in raw response. Attempting recovery. Raw: {repr(content)}")
                if "BUY" in content.upper() and bias != "SELL":
                    return "BUY", current_price - 2.0 * atr, current_price + 3.0 * atr, 0.65
                elif "SELL" in content.upper() and bias != "BUY":
                    return "SELL", current_price + 2.0 * atr, current_price - 3.0 * atr, 0.65
                return "WAIT", 0.0, 0.0, 0.0
            
            parsed = json.loads(content)
            
            action = parsed.get("action", "WAIT").upper()
            confidence = float(parsed.get("confidence", 0.0))
            sl = float(parsed.get("sl", 0.0))
            tp = float(parsed.get("tp", 0.0))
            
            # Validate bias override safety
            if bias == "SELL" and action == "BUY":
                action = "WAIT"
            elif bias == "BUY" and action == "SELL":
                action = "WAIT"
                
            self.logger.info(f"🧠 [DEEPSEEK] Decision: {action} (Confidence: {confidence*100:.1f}%) | SL: {sl:.2f} | TP: {tp:.2f}")
            return action, sl, tp, confidence

        except Exception as e:
            self.logger.error(f"❌ [DEEPSEEK] Failed to parse analysis JSON. Raw text: {repr(content) if 'content' in locals() else 'None'}. Error: {e}")
            return "WAIT", 0.0, 0.0, 0.0

    def ask_question(self, question: str) -> str:
        """Sends a direct conversational query to the AI model and returns the text response."""
        if not self.api_key:
            return "API Key is missing. Please configure your key in mt5_credentials.json first."

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/Zery-Gallanta/trading-bot",
            "X-Title": "SMC Sniper Bot"
        }

        data = {
            "model": DEFAULT_MODEL,
            "messages": [
                {"role": "system", "content": "You are a professional quantitative financial and trading assistant. Explain clearly and concisely in Indonesian."},
                {"role": "user", "content": question}
            ],
            "temperature": 0.5,
            "max_tokens": 500
        }

        try:
            response = requests.post(OPENROUTER_URL, headers=headers, json=data, timeout=15.0)
            if response.status_code != 200:
                return f"Error: API returned status {response.status_code} - {response.text}"

            resp_json = response.json()
            choices = resp_json.get('choices', [])
            if not choices:
                return "Error: Empty choices list returned from API."

            message = choices[0].get('message', {})
            content = message.get('content')
            
            if not content:
                content = message.get('reasoning') or "No output returned by the model."

            return content.strip()
        except Exception as e:
            return f"Error: Failed to fetch answer from AI: {e}"
