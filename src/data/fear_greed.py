"""CNN Fear & Greed Index JSON API fetcher."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

CNN_FEAR_GREED_URL = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"

CNN_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://edition.cnn.com/",
    "Origin": "https://edition.cnn.com",
}

US_EASTERN = ZoneInfo("America/New_York")


def classify_fg_rating(score: float) -> tuple[str, str]:
    """Return (EN label, Traditional Chinese label) matching CNN Fear & Greed zones."""
    if score < 25:
        return "EXTREME FEAR", "極度恐懼"
    if score < 45:
        return "FEAR", "恐懼"
    if score <= 55:
        return "NEUTRAL", "中性"
    if score <= 75:
        return "GREED", "貪婪"
    return "EXTREME GREED", "極度貪婪"


@dataclass(frozen=True)
class FearGreedData:
    score: float
    score_int: int
    rating_en: str
    rating_zh: str
    raw_change: float
    previous_close: float
    previous_close_int: int
    previous_1_week: float
    previous_1_week_int: int
    previous_1_week_zh: str
    previous_1_month: float
    previous_1_month_int: int
    previous_1_month_zh: str
    previous_1_year: float
    previous_1_year_int: int
    previous_1_year_zh: str
    timestamp_et: str


def fetch_fear_greed(timeout: int = 15) -> FearGreedData:
    """Fetch CNN Fear & Greed current score and historical checkpoints."""
    resp = requests.get(CNN_FEAR_GREED_URL, headers=CNN_HEADERS, timeout=timeout)
    resp.raise_for_status()
    payload = resp.json()
    fg = payload.get("fear_and_greed")
    if not fg:
        raise ValueError(f"Unexpected CNN Fear & Greed response keys: {list(payload.keys())}")

    score = float(fg["score"])
    prev_close = float(fg["previous_close"])
    prev_1w = float(fg["previous_1_week"])
    prev_1m = float(fg["previous_1_month"])
    prev_1y = float(fg["previous_1_year"])

    rating_en, rating_zh = classify_fg_rating(score)
    _, week_zh = classify_fg_rating(prev_1w)
    _, month_zh = classify_fg_rating(prev_1m)
    _, year_zh = classify_fg_rating(prev_1y)

    ts_raw = str(fg.get("timestamp", ""))
    try:
        dt = datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
        ts_et = dt.astimezone(US_EASTERN).strftime("%Y-%m-%d %H:%M:%S ET")
    except ValueError:
        ts_et = datetime.now(US_EASTERN).strftime("%Y-%m-%d %H:%M:%S ET")

    return FearGreedData(
        score=score,
        score_int=round(score),
        rating_en=rating_en,
        rating_zh=rating_zh,
        raw_change=score - prev_close,
        previous_close=prev_close,
        previous_close_int=round(prev_close),
        previous_1_week=prev_1w,
        previous_1_week_int=round(prev_1w),
        previous_1_week_zh=week_zh,
        previous_1_month=prev_1m,
        previous_1_month_int=round(prev_1m),
        previous_1_month_zh=month_zh,
        previous_1_year=prev_1y,
        previous_1_year_int=round(prev_1y),
        previous_1_year_zh=year_zh,
        timestamp_et=ts_et,
    )
