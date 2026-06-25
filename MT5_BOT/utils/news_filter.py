"""
utils/news_filter.py

SMC High-Impact macroeconomic news filter.
Prevents entry of new trades 30 minutes before and after high-impact USD releases (NFP, CPI, FOMC).
Utilises a local JSON calendar for reliable offline checks, which can be dynamically updated.
"""

import os
import json
from datetime import datetime, timedelta
from typing import Dict, Any, List, Tuple
from utils.logger import logger


class NewsFilter:
    """
    Tracks and filters USD macroeconomic news releases.
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        news_cfg = config.get("news", {})
        self.enabled = bool(news_cfg.get("enabled", True))
        self.avoid_before = int(news_cfg.get("avoid_before_min", 30))
        self.avoid_after  = int(news_cfg.get("avoid_after_min", 30))
        self.calendar_path = news_cfg.get("local_calendar_path", "news_calendar.json")
        self.news_events: List[Dict[str, Any]] = []
        self._load_calendar()

    def _load_calendar(self):
        """Loads or creates the local news calendar JSON file."""
        if not self.enabled:
            return

        if not os.path.exists(self.calendar_path):
            self._create_default_calendar()

        try:
            with open(self.calendar_path, "r", encoding="utf-8") as f:
                self.news_events = json.load(f)
            logger.info(f"Loaded {len(self.news_events)} macroeconomic news events from {self.calendar_path}.")
        except Exception as exc:
            logger.error(f"Failed to read news calendar: {exc}")
            self.news_events = []

    def _create_default_calendar(self):
        """Generates a default calendar of major USD news releases for 2026."""
        # Standard macroeconomic calendar schedule (approximate dates / times in UTC)
        events = [
            # 2026 Non-Farm Payrolls (NFP) - First Friday of each month at 13:30 UTC
            {"event": "USD Non-Farm Payrolls (NFP)", "time": "2026-01-02 13:30", "impact": "HIGH"},
            {"event": "USD Non-Farm Payrolls (NFP)", "time": "2026-02-06 13:30", "impact": "HIGH"},
            {"event": "USD Non-Farm Payrolls (NFP)", "time": "2026-03-06 13:30", "impact": "HIGH"},
            {"event": "USD Non-Farm Payrolls (NFP)", "time": "2026-04-03 13:30", "impact": "HIGH"},
            {"event": "USD Non-Farm Payrolls (NFP)", "time": "2026-05-08 13:30", "impact": "HIGH"},
            {"event": "USD Non-Farm Payrolls (NFP)", "time": "2026-06-05 13:30", "impact": "HIGH"},
            {"event": "USD Non-Farm Payrolls (NFP)", "time": "2026-07-03 13:30", "impact": "HIGH"},
            {"event": "USD Non-Farm Payrolls (NFP)", "time": "2026-08-07 13:30", "impact": "HIGH"},
            {"event": "USD Non-Farm Payrolls (NFP)", "time": "2026-09-04 13:30", "impact": "HIGH"},
            {"event": "USD Non-Farm Payrolls (NFP)", "time": "2026-10-02 13:30", "impact": "HIGH"},
            {"event": "USD Non-Farm Payrolls (NFP)", "time": "2026-11-06 13:30", "impact": "HIGH"},
            {"event": "USD Non-Farm Payrolls (NFP)", "time": "2026-12-04 13:30", "impact": "HIGH"},

            # 2026 US CPI (Inflation) - Monthly around 10th-15th at 13:30 UTC
            {"event": "USD CPI (Inflation Rate)", "time": "2026-01-13 13:30", "impact": "HIGH"},
            {"event": "USD CPI (Inflation Rate)", "time": "2026-02-11 13:30", "impact": "HIGH"},
            {"event": "USD CPI (Inflation Rate)", "time": "2026-03-12 13:30", "impact": "HIGH"},
            {"event": "USD CPI (Inflation Rate)", "time": "2026-04-14 13:30", "impact": "HIGH"},
            {"event": "USD CPI (Inflation Rate)", "time": "2026-05-13 13:30", "impact": "HIGH"},
            {"event": "USD CPI (Inflation Rate)", "time": "2026-06-10 13:30", "impact": "HIGH"},
            {"event": "USD CPI (Inflation Rate)", "time": "2026-07-15 13:30", "impact": "HIGH"},
            {"event": "USD CPI (Inflation Rate)", "time": "2026-08-12 13:30", "impact": "HIGH"},
            {"event": "USD CPI (Inflation Rate)", "time": "2026-09-11 13:30", "impact": "HIGH"},
            {"event": "USD CPI (Inflation Rate)", "time": "2026-10-14 13:30", "impact": "HIGH"},
            {"event": "USD CPI (Inflation Rate)", "time": "2026-11-12 13:30", "impact": "HIGH"},
            {"event": "USD CPI (Inflation Rate)", "time": "2026-12-10 13:30", "impact": "HIGH"},

            # 2026 FOMC Interest Rate Decisions - Every 6 weeks at 19:00 UTC
            {"event": "USD FOMC Rate Decision", "time": "2026-01-28 19:00", "impact": "HIGH"},
            {"event": "USD FOMC Rate Decision", "time": "2026-03-18 19:00", "impact": "HIGH"},
            {"event": "USD FOMC Rate Decision", "time": "2026-05-06 19:00", "impact": "HIGH"},
            {"event": "USD FOMC Rate Decision", "time": "2026-06-17 19:00", "impact": "HIGH"},
            {"event": "USD FOMC Rate Decision", "time": "2026-07-29 19:00", "impact": "HIGH"},
            {"event": "USD FOMC Rate Decision", "time": "2026-09-16 19:00", "impact": "HIGH"},
            {"event": "USD FOMC Rate Decision", "time": "2026-11-04 19:00", "impact": "HIGH"},
            {"event": "USD FOMC Rate Decision", "time": "2026-12-16 19:00", "impact": "HIGH"}
        ]
        try:
            with open(self.calendar_path, "w", encoding="utf-8") as f:
                json.dump(events, f, indent=4)
            logger.info(f"Created default news calendar at {self.calendar_path}.")
        except Exception as exc:
            logger.error(f"Failed to create default calendar: {exc}")

    def is_news_imminent(self) -> Tuple[bool, str]:
        """
        Evaluates if the current UTC time falls within the 30-minute block 
        before or after any high-impact macroeconomic event.
        Returns: (is_blocked, status_message)
        """
        if not self.enabled or not self.news_events:
            return False, "News filter disabled or calendar empty."

        now_utc = datetime.utcnow()
        for event in self.news_events:
            try:
                event_time = datetime.strptime(event["time"], "%Y-%m-%d %H:%M")
            except Exception:
                continue

            time_diff = event_time - now_utc
            
            # Avoid trade opening 'avoid_before' minutes before the news
            if timedelta(seconds=0) <= time_diff <= timedelta(minutes=self.avoid_before):
                msg = f"News Filter: Blocked entry. {event['event']} in {time_diff.seconds // 60} minutes."
                logger.warning(msg)
                return True, msg
                
            # Avoid trade opening 'avoid_after' minutes after the news
            if timedelta(minutes=-self.avoid_after) <= time_diff < timedelta(seconds=0):
                msg = f"News Filter: Blocked entry. {event['event']} released {-time_diff.seconds // 60} minutes ago."
                logger.warning(msg)
                return True, msg

        return False, "No imminent high-impact news."
