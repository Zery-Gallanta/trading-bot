"""
core/ai_engine.py

Interfaces with a locally-running Ollama model to analyze market data
and produce structured BUY/SELL/WAIT trading decisions with entry, SL, TP,
lot size, confidence score, and reasoning.
"""

import json
import re
import time
from typing import Optional, Dict, Any

import requests

from utils.logger import logger


class AIEngine:
    """
    Sends formatted market context to an Ollama-hosted LLM and parses
    the structured JSON trading decision response.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize the AI engine.

        Args:
            config: Parsed configuration dictionary.
        """
        ai_cfg = config['ai']
        self.host = ai_cfg['host'].rstrip('/')
        self.model = ai_cfg['model']
        self.confidence_threshold = int(ai_cfg.get('confidence_threshold', 80))
        self.request_timeout = int(ai_cfg.get('request_timeout', 120))

        risk_cfg = config.get('risk', {})
        self.max_sl_atr = float(risk_cfg.get('max_sl_atr_multiplier', 1.5))
        self.min_rr = float(risk_cfg.get('min_rr_ratio', 2.0))
        self.risk_pct = float(risk_cfg.get('risk_per_trade_pct', 5.0))

        self.generate_url = f"{self.host}/api/generate"

    # -----------------------------------------------------------------------
    # Prompt Construction
    # -----------------------------------------------------------------------

    def _build_prompt(self, market_data: Dict, account_balance: float) -> str:
        """Construct the structured prompt sent to the AI model."""
        atr = market_data.get('atr')
        main_tf = market_data.get('timeframe_main', {})
        trend_tf = market_data.get('timeframe_trend', {})

        prompt = f"""Kamu adalah AI trading analyst profesional. Analisa data pasar ETHUSD berikut secara cermat dan berikan keputusan trading.

=== ACCOUNT INFO ===
Balance: ${account_balance:.2f} USD
Risk per trade: {self.risk_pct}% of balance = ${account_balance * self.risk_pct / 100:.2f}

=== MARKET DATA ===
Symbol: {market_data.get('symbol')}
Bid/Ask: {market_data.get('bid')} / {market_data.get('ask')}
ATR(14): {atr}

--- {main_tf.get('tf')} Indicators (Main TF) ---
Close:       {main_tf.get('close')}
EMA 9:       {main_tf.get('ema_9')}
EMA 21:      {main_tf.get('ema_21')}
EMA 50:      {main_tf.get('ema_50')}
RSI(14):     {main_tf.get('rsi')}
MACD:        {main_tf.get('macd')}
MACD Signal: {main_tf.get('macd_signal')}
MACD Hist:   {main_tf.get('macd_hist')}

--- {trend_tf.get('tf')} Indicators (Trend Filter) ---
Close:   {trend_tf.get('close')}
EMA 50:  {trend_tf.get('ema_50')}
RSI(14): {trend_tf.get('rsi')}

--- Last 5 Candles (M15) ---
{json.dumps(market_data.get('last_5_candles_m15', []), indent=2)}

=== RULES ===
1. SL maksimal = {self.max_sl_atr}x ATR dari entry
2. TP minimal = {self.min_rr}x jarak SL (Risk:Reward >= {self.min_rr}:1)
3. Lot size = (Balance * {self.risk_pct}%) / (SL distance * contract size)
4. Jika tidak ada sinyal jelas, pilih WAIT
5. Confidence harus mencerminkan kekuatan sinyal (0-100)

=== OUTPUT FORMAT ===
Balas HANYA dengan JSON valid ini, tanpa teks lain, tanpa markdown, tanpa komentar:
{{"action": "BUY", "entry": 0.0, "sl": 0.0, "tp": 0.0, "lot": 0.01, "confidence": 0, "reason": "..."}}

action: BUY, SELL, atau WAIT
entry: harga entry yang disarankan
sl: level stop loss
tp: level take profit
lot: ukuran lot (0.01 - 10.0)
confidence: keyakinan sinyal 0-100
reason: alasan singkat dalam 1 kalimat"""
        return prompt

    # -----------------------------------------------------------------------
    # Ollama API Request
    # -----------------------------------------------------------------------

    def _query_ollama(self, prompt: str) -> Optional[str]:
        """
        Send the prompt to Ollama and return the raw response text.

        Args:
            prompt: The complete prompt string.

        Returns:
            Raw model response string, or None on failure.
        """
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.15,   # Low temperature for precise, deterministic output
                "top_p": 0.9,
                "num_predict": 256,
            }
        }

        try:
            logger.info(f"Querying Ollama model '{self.model}'...")
            resp = requests.post(
                self.generate_url,
                json=payload,
                timeout=self.request_timeout
            )
            resp.raise_for_status()
            data = resp.json()
            raw = data.get('response', '').strip()
            logger.debug(f"Raw Ollama response: {raw}")
            return raw

        except requests.exceptions.ConnectionError:
            logger.error(
                f"Cannot connect to Ollama at {self.host}. "
                "Is Ollama running? Try: ollama serve"
            )
            return None
        except requests.exceptions.Timeout:
            logger.error(f"Ollama request timed out after {self.request_timeout}s.")
            return None
        except requests.exceptions.HTTPError as e:
            logger.error(f"Ollama HTTP error: {e} | Response: {resp.text[:300]}")
            return None
        except Exception as e:
            logger.exception(f"Unexpected error querying Ollama: {e}")
            return None

    # -----------------------------------------------------------------------
    # JSON Parsing (Robust)
    # -----------------------------------------------------------------------

    def _parse_json(self, text: str) -> Optional[Dict]:
        """
        Robustly extract and parse JSON from an LLM response.
        Handles: direct JSON, markdown code blocks, embedded JSON in prose.

        Args:
            text: Raw string from LLM.

        Returns:
            Parsed dict, or None if no valid JSON found.
        """
        if not text:
            return None

        # --- Attempt 1: Direct JSON parse ---
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        # --- Attempt 2: Extract from markdown code block ```json ... ``` ---
        md_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
        if md_match:
            try:
                return json.loads(md_match.group(1))
            except json.JSONDecodeError:
                pass

        # --- Attempt 3: Extract raw {...} from the full text ---
        brace_match = re.search(r"\{[^{}]*\}", text, re.DOTALL)
        if brace_match:
            candidate = brace_match.group(0)
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                # --- Attempt 4: Clean common LLM JSON errors ---
                cleaned = re.sub(r",\s*([\]}])", r"\1", candidate)  # trailing commas
                cleaned = re.sub(r"'", '"', cleaned)                 # single → double quotes
                try:
                    return json.loads(cleaned)
                except json.JSONDecodeError:
                    pass

        logger.error("All JSON parsing strategies failed.")
        logger.debug(f"Unparseable text was: {text[:500]}")
        return None

    # -----------------------------------------------------------------------
    # Decision Validation
    # -----------------------------------------------------------------------

    def _validate_decision(self, decision: Dict, market_data: Dict) -> bool:
        """
        Validate the AI decision for completeness and logical consistency.

        Args:
            decision: Parsed decision dictionary.
            market_data: Current market data for sanity checks.

        Returns:
            True if valid, False otherwise.
        """
        required_keys = {"action", "entry", "sl", "tp", "lot", "confidence", "reason"}
        missing = required_keys - set(decision.keys())
        if missing:
            logger.error(f"Decision is missing keys: {missing}")
            return False

        action = str(decision['action']).upper()
        if action not in ("BUY", "SELL", "WAIT"):
            logger.error(f"Invalid action: '{action}'. Must be BUY, SELL, or WAIT.")
            return False

        # Numeric type coercion and sanity checks
        try:
            decision['action']     = action
            decision['entry']      = float(decision['entry'])
            decision['sl']         = float(decision['sl'])
            decision['tp']         = float(decision['tp'])
            decision['lot']        = float(decision['lot'])
            decision['confidence'] = int(decision['confidence'])
        except (ValueError, TypeError) as e:
            logger.error(f"Non-numeric field in decision: {e}")
            return False

        if action == "WAIT":
            return True  # No further checks needed for WAIT

        # Price logic validation
        if action == "BUY":
            if decision['sl'] >= decision['entry']:
                logger.warning(f"BUY SL ({decision['sl']}) >= Entry ({decision['entry']}). Invalid.")
                return False
            if decision['tp'] <= decision['entry']:
                logger.warning(f"BUY TP ({decision['tp']}) <= Entry ({decision['entry']}). Invalid.")
                return False
        elif action == "SELL":
            if decision['sl'] <= decision['entry']:
                logger.warning(f"SELL SL ({decision['sl']}) <= Entry ({decision['entry']}). Invalid.")
                return False
            if decision['tp'] >= decision['entry']:
                logger.warning(f"SELL TP ({decision['tp']}) >= Entry ({decision['entry']}). Invalid.")
                return False

        # Risk:Reward check
        sl_dist = abs(decision['entry'] - decision['sl'])
        tp_dist = abs(decision['tp'] - decision['entry'])
        if sl_dist > 0:
            rr = tp_dist / sl_dist
            if rr < self.min_rr:
                logger.warning(f"R:R ratio {rr:.2f} is below minimum {self.min_rr}. Rejecting signal.")
                return False

        # Lot size sanity
        if decision['lot'] <= 0 or decision['lot'] > 100:
            logger.warning(f"Lot size {decision['lot']} is out of bounds (0, 100]. Invalid.")
            return False

        return True

    # -----------------------------------------------------------------------
    # Public Entry Point
    # -----------------------------------------------------------------------

    def get_decision(
        self,
        market_data: Dict,
        account_balance: float,
        dry_run: bool = False
    ) -> Optional[Dict]:
        """
        Generate a trading decision based on current market data.

        Args:
            market_data: Market summary from MarketDataManager.get_market_summary().
            account_balance: Current account equity in USD.
            dry_run: If True, return a mock WAIT decision without querying Ollama.

        Returns:
            Validated decision dict, or None if no actionable signal found.
        """
        if dry_run:
            logger.info("[DRY-RUN] Returning mock WAIT decision.")
            return {
                "action": "WAIT",
                "entry": market_data.get('ask', 0.0),
                "sl": 0.0,
                "tp": 0.0,
                "lot": 0.0,
                "confidence": 0,
                "reason": "[DRY-RUN] Mock response - no real AI query made."
            }

        prompt = self._build_prompt(market_data, account_balance)
        raw_response = self._query_ollama(prompt)
        if not raw_response:
            return None

        decision = self._parse_json(raw_response)
        if not decision:
            return None

        if not self._validate_decision(decision, market_data):
            logger.warning("Decision failed validation. Skipping.")
            return None

        # Confidence gate
        confidence = int(decision.get('confidence', 0))
        if confidence < self.confidence_threshold:
            logger.info(
                f"Signal confidence {confidence}% < threshold {self.confidence_threshold}%. "
                f"Action={decision['action']}. Skipping."
            )
            decision['action'] = 'WAIT'  # Downgrade to WAIT
            return decision

        logger.info(
            f"✅ AI Decision: {decision['action']} | "
            f"Entry={decision['entry']} | SL={decision['sl']} | TP={decision['tp']} | "
            f"Lot={decision['lot']} | Confidence={confidence}% | "
            f"Reason: {decision['reason']}"
        )
        return decision
