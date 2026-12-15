"""Financial news RSS aggregator for daily brief generation."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from html import unescape

import feedparser
import requests

logger = logging.getLogger(__name__)

RSS_FEEDS = [
    ("CNBC", "https://search.cnbc.com/rs/search/combinedcms/view.xml?partnerId=wrss01&id=100003114"),
    ("MarketWatch", "https://feeds.content.dowjones.io/public/rss/mw_topstories"),
    (
        "GoogleNews",
        "https://news.google.com/rss/search?q=US+stock+market+S%26P+500+Nasdaq+Fed+when:1d&hl=en-US&gl=US&ceid=US:en",
    ),
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
}


@dataclass(frozen=True)
class NewsItem:
    source: str
    title: str
    summary: str
    published: str


def _clean_text(text: str) -> str:
    text = unescape(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def fetch_market_news(max_items: int = 25, timeout: int = 12) -> list[NewsItem]:
    """Fetch, clean, and deduplicate top US market news items across RSS feeds."""
    items: list[NewsItem] = []
    seen_titles: set[str] = set()

    for source_name, url in RSS_FEEDS:
        try:
            resp = requests.get(url, headers=HEADERS, timeout=timeout)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
        except Exception as exc:
            logger.warning("Failed to fetch RSS feed %s: %s", source_name, exc)
            continue

        for entry in parsed.entries[:20]:
            title = _clean_text(getattr(entry, "title", ""))
            if not title:
                continue
            norm = re.sub(r"[^a-z0-9]+", "", title.lower())[:60]
            if norm in seen_titles:
                continue
            seen_titles.add(norm)

            summary = _clean_text(getattr(entry, "summary", ""))[:220]
            published = _clean_text(getattr(entry, "published", ""))
            items.append(
                NewsItem(
                    source=source_name,
                    title=title,
                    summary=summary,
                    published=published,
                )
            )
            if len(items) >= max_items:
                return items

    return items
