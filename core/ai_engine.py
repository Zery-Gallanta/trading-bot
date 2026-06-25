import json
import re
from ollama import Client
from utils.logger import logger

class AIEngine:
    def __init__(self, config):
        self.config = config
        self.host = config['ai']['host']
        self.model = config['ai']['model']
        self.confidence_threshold = config['ai']['confidence_threshold']
        self.client = Client(host=self.host)
        
    def generate_decision(self, market_data, account_balance):
        """Query Ollama LLM to analyze market data and return structured trading decision."""
        # Standardized prompt structure
        prompt = f"""
Analisa data market ETHUSD ini:
Account Balance: {account_balance} USD
Current Market Summary:
{json.dumps(market_data, indent=2)}

Putuskan BUY/SELL/WAIT. Tentukan Entry, SL (max 1.5x ATR), TP (min 1:2 RR), dan Lot Size (risk 5% balance).
Output HANYA JSON valid tanpa markdown:
{{"action": "BUY/SELL/WAIT", "entry": 0.0, "sl": 0.0, "tp": 0.0, "lot": 0.0, "confidence": 0-100, "reason": "..."}}
"""
        logger.info(f"Querying Ollama ({self.model}) for analysis...")
        try:
            response = self.client.generate(
                model=self.model,
                prompt=prompt,
                options={
                    "temperature": 0.2, # Keep output deterministic and precise
                }
            )
            raw_response = response.get('response', '').strip()
            logger.debug(f"Raw AI response: {raw_response}")
            
            decision = self.parse_json_response(raw_response)
            if not decision:
                logger.error("Failed to parse a valid decision from AI response.")
                return None
                
            # Basic validation of fields
            required_keys = ["action", "entry", "sl", "tp", "lot", "confidence", "reason"]
            if not all(key in decision for key in required_keys):
                logger.error(f"Decision JSON is missing required keys. Keys found: {list(decision.keys())}")
                return None
                
            # Log decision
            logger.info(
                f"AI Decision: {decision['action']} | Entry: {decision['entry']} | "
                f"SL: {decision['sl']} | TP: {decision['tp']} | "
                f"Confidence: {decision['confidence']}% | Reason: {decision['reason']}"
            )
            
            # Action validation
            action = decision['action'].upper()
            if action not in ["BUY", "SELL", "WAIT"]:
                logger.warning(f"Invalid action '{action}' returned. Defaulting to WAIT.")
                decision['action'] = "WAIT"
                
            return decision
            
        except Exception as e:
            logger.exception(f"Error querying Ollama or generating decision: {e}")
            return None

    def parse_json_response(self, text):
        """Extract and parse JSON from LLM response robustly, even if wrapped in markdown blocks."""
        # 1. Try direct parsing
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass
            
        # 2. Extract JSON blocks from markdown ```json ... ``` or ``` ... ```
        pattern = r"```(?:json)?\s*(\{.*?\})\s*```"
        match = re.search(pattern, text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except json.JSONDecodeError:
                pass
                
        # 3. Search for the first '{' and last '}' and try to parse it
        start_idx = text.find('{')
        end_idx = text.rfind('}')
        if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
            json_str = text[start_idx:end_idx+1]
            try:
                return json.loads(json_str)
            except json.JSONDecodeError:
                # Attempt to clean common JSON syntax mistakes by LLMs
                # E.g., trailing commas or invalid escape chars
                try:
                    # Remove trailing commas before closing braces/brackets
                    cleaned = re.sub(r',\s*([\]}])', r'\1', json_str)
                    return json.loads(cleaned)
                except json.JSONDecodeError:
                    pass
                    
        return None
