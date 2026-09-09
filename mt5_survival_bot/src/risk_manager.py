"""
src/risk_manager.py
Prop-Firm Quantitative Risk & Trade Lifecycle Manager.
Implements Multi-Stage Profit Locking (Breakeven + 50% Partial Close), Adaptive Lot Sizing, Daily Circuit Breakers, and News Protection.
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import logging
from typing import Dict, Any, Optional, Tuple, List
from datetime import datetime, date, timezone
from news_engine import NewsEngine

class RiskManager:
    """Institutional Risk & Trade Life-Cycle Manager"""

    def __init__(self, config: Dict[str, Any], logger: logging.Logger, news_engine: Optional[NewsEngine] = None):
        self.config = config.get("trading", {})
        self.logger = logger
        self.news_engine = news_engine
        
        self.lot_standard = float(self.config.get("lot_standard", 0.02))
        self.lot_cent = float(self.config.get("lot_cent", 0.08))
        self.max_open_positions = int(self.config.get("max_open_positions", 1))
        self.min_trade_interval = int(self.config.get("min_trade_interval_sec", 900))
        self.max_spread_points = float(self.config.get("max_spread_points", 35))
        
        self.be_trigger_r = float(self.config.get("breakeven_trigger_r", 1.0))
        self.be_offset_pips = float(self.config.get("breakeven_offset_pips", 1.0))
        self.partial_tp_ratio = float(self.config.get("partial_tp_ratio", 0.5))
        
        cb = self.config.get("circuit_breaker", {})
        self.max_daily_loss_usd = float(cb.get("max_daily_loss_usd", 10.0))
        self.max_consecutive_losses = int(cb.get("max_consecutive_losses", 3))

        fc = self.config.get("friday_cooldown", {})
        self.friday_cooldown_enabled = bool(fc.get("enabled", True))
        self.friday_pause_hour = int(fc.get("pause_hour_utc", 16)) # 16:00 UTC = 23:00 WIB
        self.friday_pause_min = int(fc.get("pause_minute_utc", 0))

        st = self.config.get("stacking", {})
        self.stacking_enabled = bool(st.get("enabled", True))
        self.stacking_max_layers = int(st.get("max_layers", 2))
        self.stacking_require_profit = bool(st.get("require_profit", True))
        self.stacking_min_spacing = float(st.get("min_spacing_pips", 15.0))

        self.last_trade_time = 0
        self.position_states: Dict[int, Dict[str, Any]] = {}
        self.circuit_breaker_active = False

    def get_lot_size(self, symbol: str, account_info: Any) -> float:
        is_cent = symbol.endswith("c") or (account_info and getattr(account_info, "currency", "") == "USC")
        lot = self.lot_cent if is_cent else self.lot_standard
        return max(lot, 0.01)

    def can_open_trade(self, symbol: str, tick: Dict[str, float], open_positions: Any, symbol_info: Any, candidate_action: Optional[str] = None) -> Tuple[bool, str]:
        if self.circuit_breaker_active:
            return False, "Daily Circuit Breaker active."

        # Check Weekend / Friday Evening Cooldown
        now_utc = datetime.now(timezone.utc)
        weekday = now_utc.weekday() # Monday=0, ..., Friday=4, Saturday=5, Sunday=6
        if weekday in (5, 6):
            return False, "⏸️ Weekend Market Closed. Trading resumes Monday."

        if self.friday_cooldown_enabled and weekday == 4:
            if (now_utc.hour > self.friday_pause_hour) or (now_utc.hour == self.friday_pause_hour and now_utc.minute >= self.friday_pause_min):
                return False, f"🚨 FRIDAY EVENING COOLDOWN: Auto-paused at {self.friday_pause_hour:02d}:{self.friday_pause_min:02d} UTC (23:00 WIB) to protect weekly profit from whipsaw traps."

        positions_list = open_positions if isinstance(open_positions, list) else []
        open_positions_count = len(positions_list) if isinstance(open_positions, list) else int(open_positions)

        if open_positions_count >= self.max_open_positions:
            return False, f"Max open positions reached ({open_positions_count}/{self.max_open_positions})."

        # Stacking Validation (Scaling into Winners)
        if open_positions_count > 0:
            if not self.stacking_enabled:
                return False, f"Stacking disabled. Waiting for position to close."
            
            if open_positions_count >= self.stacking_max_layers:
                return False, f"Max stacking layers reached ({open_positions_count}/{self.stacking_max_layers})."

            if positions_list and candidate_action:
                for p in positions_list:
                    pos_action = "BUY" if p.type == 0 else "SELL"
                    # Rule 1: Direction Synergy (Only stack in identical direction)
                    if pos_action != candidate_action:
                        return False, f"Stacking rejected: Open position is {pos_action}, cannot stack opposite {candidate_action}."
                    
                    # Rule 2: Anti-Martingale (Must be in Profit / Breakeven Protected)
                    if self.stacking_require_profit:
                        is_profit = p.profit > 0 or (pos_action == "BUY" and tick.get("bid", 0) > p.price_open) or (pos_action == "SELL" and tick.get("ask", 0) < p.price_open)
                        if not is_profit:
                            return False, f"Anti-Loss Guard: Position #{p.ticket} is floating loss (${p.profit:.2f}). Stacking into loss is forbidden."

                    # Rule 3: Spacing
                    current_price = tick.get("ask", 0) if candidate_action == "BUY" else tick.get("bid", 0)
                    dist = abs(current_price - p.price_open)
                    min_dist_pts = self.stacking_min_spacing * 0.1 # 15 pips = 1.5 pts
                    if dist < min_dist_pts:
                        return False, f"Stack spacing too close ({dist:.2f} pts < min {min_dist_pts:.2f} pts)."

        # Check Forex Factory News Freeze
        if self.news_engine:
            is_frozen, news_reason = self.news_engine.is_news_freeze_active()
            if is_frozen:
                return False, news_reason

        time_now = tick.get("time", datetime.now(timezone.utc).timestamp())
        if time_now - self.last_trade_time < self.min_trade_interval:
            elapsed = time_now - self.last_trade_time
            return False, f"Trade Spacing: {elapsed:.0f}s elapsed (Min: {self.min_trade_interval}s)."

        ask = tick.get("ask", 0)
        bid = tick.get("bid", 0)
        point = getattr(symbol_info, "point", 0.01) if symbol_info else 0.01
        spread_points = (ask - bid) / (point if point > 0 else 0.01)
        if spread_points > self.max_spread_points:
            return False, f"Spread too wide ({spread_points:.1f} pts > max {self.max_spread_points} pts)."

        return True, "OK"

    def register_trade(self, ticket: int, entry_price: float, sl_price: float, tp1_price: float, tp2_price: float, action: str):
        risk_dist = abs(entry_price - sl_price)
        self.position_states[ticket] = {
            "ticket": ticket,
            "action": action,
            "entry_price": entry_price,
            "initial_sl": sl_price,
            "risk_dist": risk_dist,
            "tp1": tp1_price,
            "tp2": tp2_price,
            "be_set": False,
            "partial_taken": False
        }
        self.last_trade_time = datetime.now(timezone.utc).timestamp()
        self.logger.info(f"🛡️ [RISK] Registered Position #{ticket} | Action: {action} | Risk: {risk_dist:.2f} pts")

    def evaluate_position_management(self, pos: Any, current_tick: Dict[str, float]) -> Dict[str, Any]:
        ticket = pos.ticket
        state = self.position_states.get(ticket)
        if not state:
            risk_dist = abs(pos.price_open - pos.sl) if pos.sl > 0 else 2.50
            state = {
                "ticket": ticket,
                "action": "BUY" if pos.type == 0 else "SELL",
                "entry_price": pos.price_open,
                "initial_sl": pos.sl,
                "risk_dist": risk_dist,
                "be_set": False,
                "partial_taken": False
            }
            self.position_states[ticket] = state

        action = state["action"]
        entry = state["entry_price"]
        risk_dist = state["risk_dist"]
        curr_price = current_tick["bid"] if action == "BUY" else current_tick["ask"]

        actions_needed = {
            "set_breakeven": False,
            "new_sl": pos.sl,
            "close_partial": False,
            "partial_volume": 0.0
        }

        current_r = (curr_price - entry) / (risk_dist + 1e-6) if action == "BUY" else (entry - curr_price) / (risk_dist + 1e-6)

        # ── STAGE 1: +1R Reached -> Lock Partial 50% Profit & Move SL to Breakeven ──
        if current_r >= self.be_trigger_r:
            if not state["be_set"]:
                new_sl = entry + self.be_offset_pips if action == "BUY" else entry - self.be_offset_pips
                actions_needed["set_breakeven"] = True
                actions_needed["new_sl"] = new_sl
                state["be_set"] = True
                self.logger.info(f"✨ [PROFIT LOCK] Position #{ticket} reached +{current_r:.2f}R! Moving SL to Breakeven ({new_sl:.2f}).")

            if not state["partial_taken"] and pos.volume > 0.01:
                part_vol = round(pos.volume * self.partial_tp_ratio, 2)
                if part_vol >= 0.01:
                    actions_needed["close_partial"] = True
                    actions_needed["partial_volume"] = part_vol
                    state["partial_taken"] = True
                    self.logger.info(f"💰 [PARTIAL TP] Cashing out {part_vol} lots (50%) on Position #{ticket} at +{current_r:.2f}R!")

        return actions_needed
