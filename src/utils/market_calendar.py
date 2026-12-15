"""US market trading day check to avoid duplicate runs on US holidays."""

from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd

US_EASTERN = ZoneInfo("America/New_York")


def current_us_eastern_date() -> str:
    return datetime.now(US_EASTERN).strftime("%Y-%m-%d")


def should_run_for_latest_bar(
    latest_bar_date: str | pd.Timestamp,
    *,
    force: bool = False,
) -> tuple[bool, str]:
    """
    Compare SPY's latest daily bar date against today's US Eastern date.
    When cron runs at 22:00 UTC (17:00 EST / 18:00 EDT), if today was a US market
    holiday (e.g., Thanksgiving / Christmas), SPY's latest bar will be from an
    earlier date, so scheduled runs cleanly skip unless --force is set.
    """
    bar_str = (
        latest_bar_date.strftime("%Y-%m-%d")
        if isinstance(latest_bar_date, pd.Timestamp)
        else str(latest_bar_date)[:10]
    )
    et_now = datetime.now(US_EASTERN)
    et_today = et_now.strftime("%Y-%m-%d")

    if force:
        return True, f"forced run (latest bar {bar_str}, US ET {et_today})"

    # If cron runs in the US evening after market close, latest bar should match ET today
    if et_now.weekday() < 5 and et_now.hour >= 16:
        if bar_str == et_today:
            return True, f"market traded today ({bar_str})"
        return False, f"no US market session on {et_today} (latest SPY bar is {bar_str})"

    return True, f"running outside post-close window (latest bar {bar_str}, US ET {et_today})"
