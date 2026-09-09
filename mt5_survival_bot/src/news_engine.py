"""
src/news_engine.py
Institutional Economic News Calendar & Volatility Guard.
Directly syncs with Forex Factory with persistent disk caching and anti-rate-limit backoff.
"""

import sys
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import urllib.request
import json
import logging
import time
from pathlib import Path
from datetime import datetime, timezone, timedelta
from typing import Dict, Any, List, Optional, Tuple

class NewsEngine:
    """Institutional Economic Calendar & Volatility Guard with Persistent Disk Cache and Anti-Rate-Limit Backoff."""

    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        self.config = config.get("trading", {}).get("news_filter", {})
        self.logger = logger
        self.enabled = bool(self.config.get("enabled", True))
        self.pre_news_block_min = float(self.config.get("pre_news_block_minutes", 20.0))
        self.post_news_block_min = float(self.config.get("post_news_block_minutes", 10.0))
        self.target_currencies = [c.upper() for c in self.config.get("target_currencies", ["USD"])]
        
        self.cache_file = Path(__file__).resolve().parent.parent / "config" / "news_cache.json"
        self.calendar_url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
        self.last_fetch_time = 0
        self.cached_events: List[Dict[str, Any]] = []
        self.cache_ttl_seconds = 3600  # Refresh only once every 1 hour
        self.error_backoff_seconds = 900 # Wait 15 minutes on any network/429 error

        # Load existing disk cache on startup
        self._load_disk_cache()

    def _load_disk_cache(self):
        """Loads previously saved economic calendar data from disk."""
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list) and len(data) > 0:
                        self.cached_events = data
                        self.last_fetch_time = time.time()
                        self.logger.info(f"📂 [NEWS] Loaded {len(data)} events from local disk cache.")
            except Exception as e:
                self.logger.warning(f"Could not read disk cache: {e}")

    def _save_disk_cache(self, data: List[Dict[str, Any]]):
        """Saves fresh calendar data to disk for persistent offline protection."""
        try:
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            self.logger.warning(f"Could not write disk cache: {e}")

    def fetch_calendar(self, force: bool = False) -> List[Dict[str, Any]]:
        """Fetches and caches Forex Factory economic calendar events with rate-limit protection."""
        now_ts = time.time()
        
        # If cache is valid, return memory cache immediately (ZERO network request)
        if not force and self.cached_events and (now_ts - self.last_fetch_time < self.cache_ttl_seconds):
            return self.cached_events

        try:
            req = urllib.request.Request(
                self.calendar_url,
                headers={
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:120.0) Gecko/20100101 Firefox/120.0",
                    "Accept": "application/json, text/plain, */*",
                    "Accept-Language": "en-US,en;q=0.5"
                }
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    self.cached_events = data
                    self.last_fetch_time = now_ts
                    self._save_disk_cache(data)
                    self.logger.info(f"📰 [NEWS] Synced {len(data)} fresh events from Forex Factory calendar.")
                    return data
        except Exception as e:
            # On 429 or network error, set backoff so we don't spam the server
            self.last_fetch_time = now_ts
            if not self.cached_events:
                self._load_disk_cache()
            self.logger.warning(f"⚠️ [NEWS] Calendar online sync paused (using disk cache): {e}")

        return self.cached_events

    def get_upcoming_high_impact_events(self, hours_ahead: float = 24.0) -> List[Dict[str, Any]]:
        """Returns upcoming High Impact events for target currencies in the next N hours."""
        events = self.fetch_calendar()
        now_utc = datetime.now(timezone.utc)
        upcoming = []

        for e in events:
            try:
                impact = str(e.get("impact", "")).strip().lower()
                country = str(e.get("country", "")).strip().upper()
                date_str = e.get("date", "")

                if impact == "high" and country in self.target_currencies and date_str:
                    event_dt = datetime.fromisoformat(date_str)
                    diff_hours = (event_dt - now_utc).total_seconds() / 3600.0

                    if 0 <= diff_hours <= hours_ahead:
                        upcoming.append({
                            "title": e.get("title"),
                            "country": country,
                            "time_iso": date_str,
                            "time_dt": event_dt,
                            "forecast": e.get("forecast", "-"),
                            "previous": e.get("previous", "-"),
                            "minutes_away": diff_hours * 60.0
                        })
            except Exception:
                continue

        return sorted(upcoming, key=lambda x: x["minutes_away"])

    def is_news_freeze_active(self) -> Tuple[bool, str]:
        """
        Checks if trading should be paused due to upcoming or recently released High-Impact news.
        Returns: (is_frozen: bool, reason_message: str)
        """
        if not self.enabled:
            return False, ""

        events = self.fetch_calendar()
        now_utc = datetime.now(timezone.utc)

        for e in events:
            try:
                impact = str(e.get("impact", "")).strip().lower()
                country = str(e.get("country", "")).strip().upper()
                date_str = e.get("date", "")

                if impact == "high" and country in self.target_currencies and date_str:
                    event_dt = datetime.fromisoformat(date_str)
                    diff_minutes = (event_dt - now_utc).total_seconds() / 60.0

                    # Freeze window: from pre_news_block_min before until post_news_block_min after
                    if -self.post_news_block_min <= diff_minutes <= self.pre_news_block_min:
                        title = e.get("title", "High-Impact Event")
                        if diff_minutes > 0:
                            reason = f"🚨 PRE-NEWS FREEZE: {country} {title} in {diff_minutes:.1f} mins. Pausing entries for capital safety."
                        else:
                            reason = f"⏳ POST-NEWS COOLDOWN: {country} {title} released {-diff_minutes:.1f} mins ago. Waiting for volatility to settle."
                        
                        return True, reason
            except Exception:
                continue

        return False, ""
