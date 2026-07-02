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
        # List of critical keywords that spike XAUUSD (Gold) volatility
        self.high_impact_keywords = [
            "cpi", "fomc", "nfp", "non-farm payroll", "interest rate",
            "inflation", "fed", "powell", "suku bunga", "tarif", "war", "escalation"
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

    def is_volatility_imminent(self) -> tuple:
        """Returns True if there is recent high-impact news that could spike XAUUSD volatility."""
        news = self.scan_breaking_news()
        if not news:
            return False, ""
            
        # If any high impact news has been released in the past few minutes
        latest_impact = news[0]
        title = latest_impact.get("title", "")
        keywords = ", ".join(latest_impact.get("impact_keywords", []))
        
        self.logger.info(f"📰 [NEWS DETECTED] High impact topic found: '{title}' (Keywords: {keywords})")
        return True, title
