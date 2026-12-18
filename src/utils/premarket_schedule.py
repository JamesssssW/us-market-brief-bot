"""DST-aware pre-market schedule guard and NYSE holiday calendar."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

ET_TZ = ZoneInfo("America/New_York")
HKT_TZ = ZoneInfo("Asia/Hong_Kong")


def _observed_holiday(d: date) -> date:
    if d.weekday() == 5:
        return d - timedelta(days=1)
    if d.weekday() == 6:
        return d + timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    first = date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + timedelta(days=offset + (n - 1) * 7)


def _last_weekday(year: int, month: int, weekday: int) -> date:
    next_month = date(year + 1, 1, 1) if month == 12 else date(year, month + 1, 1)
    last_day = next_month - timedelta(days=1)
    offset = (last_day.weekday() - weekday) % 7
    return last_day - timedelta(days=offset)


def _easter_sunday(year: int) -> date:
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


def get_nyse_holidays(year: int) -> set[date]:
    easter = _easter_sunday(year)
    holidays = {
        _observed_holiday(date(year, 1, 1)),
        _nth_weekday(year, 1, 0, 3),
        _nth_weekday(year, 2, 0, 3),
        easter - timedelta(days=2),
        _last_weekday(year, 5, 0),
        _observed_holiday(date(year, 6, 19)),
        _observed_holiday(date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1),
        _nth_weekday(year, 11, 3, 4),
        _observed_holiday(date(year, 12, 25)),
    }
    next_ny = _observed_holiday(date(year + 1, 1, 1))
    if next_ny.year == year:
        holidays.add(next_ny)
    return holidays


def is_us_market_holiday(d: date) -> bool:
    if d.weekday() >= 5:
        return True
    return d in get_nyse_holidays(d.year)


def should_run_premarket_now(now_utc: datetime | None = None, *, force: bool = False) -> tuple[bool, str]:
    """Allow execution within 08:40-09:29 America/New_York on NYSE trading days."""
    now = now_utc or datetime.now(ZoneInfo("UTC"))
    now_et = now.astimezone(ET_TZ)
    now_hkt = now.astimezone(HKT_TZ)

    if force:
        return True, f"Forced premarket run at {now_hkt.strftime('%Y-%m-%d %H:%M HKT')} ({now_et.strftime('%H:%M %Z')})"

    if is_us_market_holiday(now_et.date()):
        return False, f"Skipping premarket: {now_et.date()} is a weekend or NYSE holiday."

    minutes_since_midnight = now_et.hour * 60 + now_et.minute
    if 520 <= minutes_since_midnight <= 569:
        return True, f"Within pre-market window: {now_et.strftime('%Y-%m-%d %H:%M %Z')} / {now_hkt.strftime('%H:%M HKT')}"

    return (
        False,
        f"Skipping premarket: current ET time is {now_et.strftime('%H:%M %Z')} "
        "(outside 08:40-09:29 ET window; off-season DST cron slot).",
    )


def format_premarket_timestamps(now_utc: datetime | None = None) -> dict[str, str]:
    now = now_utc or datetime.now(ZoneInfo("UTC"))
    now_et = now.astimezone(ET_TZ)
    now_hkt = now.astimezone(HKT_TZ)
    return {
        "hkt_header": now_hkt.strftime("%Y-%m-%d %H:%M HKT"),
        "et_str": now_et.strftime("%Y-%m-%d %H:%M %Z"),
        "hkt_date": now_hkt.strftime("%Y-%m-%d"),
        "et_date": now_et.strftime("%Y-%m-%d"),
        "dst_label": "美東夏令" if bool(now_et.dst()) else "美東冬令",
    }
