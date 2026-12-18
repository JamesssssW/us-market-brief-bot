"""US NYSE trading calendar check (exact holiday calculation, immune to API CDN lag)."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

US_EASTERN = ZoneInfo("America/New_York")


def current_us_eastern_date() -> str:
    return datetime.now(US_EASTERN).strftime("%Y-%m-%d")


def _observed(d: date) -> date:
    """Apply NYSE observed holiday rule (Sat -> Fri, Sun -> Mon)."""
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> date:
    if month == 12:
        last = date(year, 12, 31)
    else:
        last = date(year, month + 1, 1) - timedelta(days=1)
    offset = (last.weekday() - weekday) % 7
    return last - timedelta(days=offset)


def _easter_sunday(year: int) -> date:
    """Anonymous Gregorian algorithm for Easter Sunday."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return date(year, month, day)


def nyse_holidays(year: int) -> set[date]:
    """Return all standard NYSE full-day market holidays for a given year."""
    good_friday = _easter_sunday(year) - timedelta(days=2)
    holidays = {
        _observed(date(year, 1, 1)),               # New Year's Day
        _nth_weekday(year, 1, 0, 3),               # MLK Day (3rd Mon Jan)
        _nth_weekday(year, 2, 0, 3),               # Presidents' Day (3rd Mon Feb)
        good_friday,                               # Good Friday
        _last_weekday(year, 5, 0),                 # Memorial Day (last Mon May)
        _observed(date(year, 6, 19)),              # Juneteenth
        _observed(date(year, 7, 4)),               # Independence Day
        _nth_weekday(year, 9, 0, 1),               # Labor Day (1st Mon Sep)
        _nth_weekday(year, 11, 3, 4),              # Thanksgiving (4th Thu Nov)
        _observed(date(year, 12, 25)),             # Christmas Day
    }
    # If Jan 1 of next year falls on Saturday, NYSE observes it on Dec 31 of this year
    next_ny = _observed(date(year + 1, 1, 1))
    if next_ny.year == year:
        holidays.add(next_ny)
    return holidays


def is_nyse_holiday(d: date) -> bool:
    return d in nyse_holidays(d.year)


def should_run_for_latest_bar(
    latest_bar_date: str | pd.Timestamp,
    *,
    force: bool = False,
) -> tuple[bool, str]:
    """
    Decide whether a scheduled post-close run should execute.
    Uses exact NYSE holiday rules instead of skipping on transient Yahoo CDN lag.
    """
    bar_str = (
        latest_bar_date.strftime("%Y-%m-%d")
        if isinstance(latest_bar_date, pd.Timestamp)
        else str(latest_bar_date)[:10]
    )
    et_now = datetime.now(US_EASTERN)
    et_today = et_now.date()
    et_today_str = et_today.strftime("%Y-%m-%d")

    if force:
        return True, f"forced run (latest bar {bar_str}, US ET {et_today_str})"

    if et_today.weekday() >= 5:
        return False, f"US weekend on {et_today_str} (latest bar {bar_str})"

    if is_nyse_holiday(et_today):
        return False, f"NYSE holiday on {et_today_str} (latest bar {bar_str})"

    if bar_str == et_today_str:
        return True, f"market traded today ({bar_str})"

    return True, (
        f"normal NYSE trading day {et_today_str}; proceeding with latest available bar {bar_str}"
    )
