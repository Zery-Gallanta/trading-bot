"""
src/news_scanner.py

Scans real-time financial breaking news and economic calendars to feed breaking updates
to the trading bot. Helps avoid trading XAUUSD during high-impact news spikes.
"""

import requests
import xml.etree.ElementTree as ET
import logging
from datetime import datetime
import re

# News feed URL: Yahoo Finance RSS or Reuters for global macroeconomic updates
NEWS_FEED_URL = "https://finance.yahoo.com/news/rss"

class NewsScanner:
    """Real-time economic calendar and breaking news scanner for the trading bot."""
    
    def __init__(self, logger=None):
        self.logger = logger or logging.getLogger("NewsScanner")
        # List of critical keywords that spike market volatility
        # NOTE: Use specific phrases to avoid false positives
        #       e.g. "jerome powell" not bare "powell" (avoids Powell Industries etc.)
        self.high_impact_keywords = [
            "cpi", "fomc", "nfp", "non-farm payroll", "interest rate",
            "inflation", "jerome powell", "federal reserve", "suku bunga",
            "tarif", "war", "escalation", "rate hike", "rate cut"
        ]
        # Excluded phrases to avoid false positive triggers on non-geopolitical "wars" (e.g. Amazon cloud spend war)
        self.ignored_news_phrases = [
            "trade war", "price war", "bidding war", "streaming war", 
            "browser war", "chip war", "cloud war", "spend war",
            "patent war", "marketing war", "price wars", "bidding wars",
            "tariff war", "tech war", "cold war"
        ]

    def scan_breaking_news(self) -> list:
        """Fetches the latest breaking financial news and filters for gold market impact."""
        impact_news = []
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
            }
            response = requests.get(NEWS_FEED_URL, headers=headers, timeout=8.0)
            if response.status_code != 200:
                self.logger.warning(f"⚠️ [NEWS] Failed to fetch RSS feed. Status code: {response.status_code}")
                return []
                
            # Parse XML feed
            root = ET.fromstring(response.content)
            channel = root.find("channel")
            if channel is None:
                return []
                
            items = channel.findall("item")
            for item in items[:15]:  # Analyze top 15 latest news titles
                title = item.find("title")
                pub_date = item.find("pubDate")
                link = item.find("link")
                
                title_text = title.text if title is not None else ""
                date_text = pub_date.text if pub_date is not None else ""
                link_text = link.text if link is not None else ""
                
                # Check for high impact keywords
                matched_keywords = []
                for kw in self.high_impact_keywords:
                    if re.search(r'\b' + re.escape(kw) + r'\b', title_text.lower()):
                        # Avoid false positives for tech/commercial "wars"
                        is_ignored = False
                        for ignore_phr in self.ignored_news_phrases:
                            if ignore_phr in title_text.lower():
                                is_ignored = True
                                break
                        if not is_ignored:
                            matched_keywords.append(kw)
                        
                if matched_keywords:
                    impact_news.append({
                        "title": title_text,
                        "time": date_text,
                        "link": link_text,
                        "impact_keywords": matched_keywords
                    })
        except Exception as e:
            self.logger.error(f"❌ [NEWS] Error scanning breaking news: {e}")
            
        return impact_news

    def scan_economic_calendar(self) -> list:
        """Fetches the scheduled economic calendar and filters for upcoming high-impact events."""
        events = []
        try:
            url = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
            headers = {"User-Agent": "Mozilla/5.0"}
            response = requests.get(url, headers=headers, timeout=5.0)
            if response.status_code == 200:
                events = response.json()
        except Exception as e:
            self.logger.error(f"❌ [NEWS] Error scanning economic calendar: {e}")
        return events

    def is_volatility_imminent(self, currencies=["USD"]) -> tuple:
        """Returns True if there is recent breaking news or upcoming scheduled high-impact economic events."""
        # 1. Check Scheduled Economic Calendar
        from datetime import timezone
        now = datetime.now(timezone.utc)
        
        calendar_events = self.scan_economic_calendar()
        for event in calendar_events:
            try:
                impact = event.get("impact", "")
                country = event.get("country", "")
                
                # Check for High Impact events matching our currencies
                if impact.lower() == "high" and country.upper() in [c.upper() for c in currencies]:
                    event_date_str = event.get("date", "")
                    if event_date_str:
                        event_time = datetime.fromisoformat(event_date_str)
                        # Time difference in minutes
                        diff_minutes = (event_time - now).total_seconds() / 60.0
                        
                        # Block trading 60 minutes before and 30 minutes after the event
                        if -30 <= diff_minutes <= 60:
                            title = event.get("title", "")
                            self.logger.warning(
                                f"📰 [CALENDAR ALERT] Scheduled High-Impact Event Near: {title} ({country}) at {event_date_str} "
                                f"(In {diff_minutes:.1f} minutes). Trading blocked!"
                            )
                            return True, f"Scheduled High Impact Event: {title} ({country})"
            except Exception as ex:
                self.logger.error(f"❌ [NEWS] Error parsing calendar event: {ex}")

        # 2. Check Breaking News RSS
        news = self.scan_breaking_news()
        if news:
            latest_impact = news[0]
            title = latest_impact.get("title", "")
            keywords = ", ".join(latest_impact.get("impact_keywords", []))
            self.logger.info(f"📰 [NEWS DETECTED] High impact topic found: '{title}' (Keywords: {keywords})")
            return True, title

        return False, ""
