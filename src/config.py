"""Configuration loader for us-stock-discord-bot."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _load_dotenv_if_present() -> None:
    """Lightweight .env loader without requiring python-dotenv."""
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ and value:
            os.environ[key] = value


_load_dotenv_if_present()


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    try:
        return int(val.strip())
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    try:
        return float(val.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class Config:
    webhook_daily_brief: str
    webhook_watchlist: str
    webhook_index: str
    webhook_daily_brief_2: str
    webhook_watchlist_2: str
    webhooks_daily_brief: tuple[str, ...]
    webhooks_watchlist: tuple[str, ...]
    webhooks_index: tuple[str, ...]
    gemini_api_key: str
    openai_api_key: str
    openai_base_url: str
    anthropic_api_key: str
    openrouter_api_key: str
    openrouter_model: str
    openrouter_fallback_model: str
    llm_provider: str
    llm_model: str
    index_tickers: tuple[str, ...]
    index_mode: str
    watchlist_max_stocks: int
    watchlist_include_breakouts: bool
    watchlist_min_rs: int
    mover_min_market_cap_usd: float
    mover_min_volume: int
    mover_threshold_pct: float
    mover_max_per_side: int
    premarket_include_sources: bool
    output_dir: Path


def _merge_webhooks(primary: str, extra: str, *, include_extra: bool) -> tuple[str, ...]:
    urls: list[str] = []
    for raw in ([primary] + ([extra] if include_extra else [])):
        for part in raw.split(","):
            u = part.strip()
            if u and u not in urls:
                urls.append(u)
    return tuple(urls)


def load_config() -> Config:
    fallback_webhook = (
        os.getenv("DISCORD_WEBHOOK_URL", "").strip()
        or os.getenv("DISCORD_WEBHOOK_URL_2", "").strip()
    )
    tickers_raw = (
        os.getenv("INDEX_TICKERS", "").strip()
        or os.getenv("USINDEX_TICKERS", "").strip()
        or os.getenv("USSPY_TICKERS", "").strip()
        or os.getenv("USSPY_TICKER", "").strip()
    )
    if tickers_raw:
        index_tickers = tuple(t.strip().upper() for t in tickers_raw.split(",") if t.strip())
    else:
        index_tickers = ("SPY", "QQQ", "DIA", "^HSI", "3033.HK")

    wh_daily = os.getenv("DISCORD_WEBHOOK_DAILY_BRIEF", "").strip() or fallback_webhook
    wh_watch = os.getenv("DISCORD_WEBHOOK_WATCHLIST", "").strip() or fallback_webhook
    wh_index = (
        os.getenv("DISCORD_WEBHOOK_INDEX", "").strip()
        or os.getenv("DISCORD_WEBHOOK_USINDEX", "").strip()
        or os.getenv("DISCORD_WEBHOOK_USSPY", "").strip()
        or fallback_webhook
    )
    wh_daily_2 = (
        os.getenv("DISCORD_WEBHOOK_DAILY_BRIEF_2", "").strip()
        or os.getenv("DISCORD_WEBHOOK_SYNC_ALL", "").strip()
        or os.getenv("DISCORD_WEBHOOK_EXTRA", "").strip()
    )
    wh_watch_2 = os.getenv("DISCORD_WEBHOOK_WATCHLIST_2", "").strip()
    sync_jobs_raw = (
        os.getenv("DISCORD_SYNC_ALL_JOBS", "").strip()
        or os.getenv("DISCORD_EXTRA_JOBS", "").strip()
        or "premarket,aftermarket,daily-brief,index,watchlist"
    ).lower()
    sync_jobs = {j.strip() for j in sync_jobs_raw.split(",") if j.strip()}

    webhooks_watchlist = (
        _merge_webhooks(wh_watch, wh_watch_2, include_extra=True)
        if wh_watch_2
        else _merge_webhooks(
            wh_watch, wh_daily_2, include_extra=("watchlist" in sync_jobs or "all" in sync_jobs)
        )
    )

    return Config(
        webhook_daily_brief=wh_daily,
        webhook_watchlist=wh_watch,
        webhook_index=wh_index,
        webhook_daily_brief_2=wh_daily_2,
        webhook_watchlist_2=wh_watch_2,
        webhooks_daily_brief=_merge_webhooks(
            wh_daily,
            wh_daily_2,
            include_extra=bool(sync_jobs & {"premarket", "aftermarket", "daily-brief", "all"}),
        ),
        webhooks_watchlist=webhooks_watchlist,
        webhooks_index=_merge_webhooks(
            wh_index,
            wh_daily_2,
            include_extra=bool(sync_jobs & {"index", "usindex", "usspy", "all"}),
        ),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "").strip(),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
        openrouter_api_key=os.getenv("OPENROUTER_API_KEY", "").strip(),
        openrouter_model=os.getenv("OPENROUTER_MODEL", "openai/gpt-4o-mini").strip() or "openai/gpt-4o-mini",
        openrouter_fallback_model=(
            os.getenv("OPENROUTER_FALLBACK_MODEL", "google/gemini-2.5-flash-lite").strip()
            or "google/gemini-2.5-flash-lite"
        ),
        llm_provider=os.getenv("LLM_PROVIDER", "").strip().lower(),
        llm_model=os.getenv("LLM_MODEL", "").strip(),
        index_tickers=index_tickers,
        index_mode=(
            os.getenv("INDEX_MODE", "").strip().lower()
            or os.getenv("USINDEX_MODE", "").strip().lower()
            or os.getenv("USSPY_MODE", "").strip().lower()
            or "daily"
        ),
        watchlist_max_stocks=_env_int("WATCHLIST_MAX_STOCKS", 12),
        watchlist_include_breakouts=_env_bool("WATCHLIST_INCLUDE_BREAKOUTS", True),
        watchlist_min_rs=_env_int("WATCHLIST_MIN_RS", 65),
        mover_min_market_cap_usd=_env_float("MIN_MARKET_CAP_USD", 5_000_000_000.0),
        mover_min_volume=_env_int("MIN_EXTENDED_VOLUME", _env_int("MIN_PREMARKET_VOLUME", 50_000)),
        mover_threshold_pct=_env_float("MOVER_THRESHOLD_PCT", 5.0),
        mover_max_per_side=_env_int("MAX_MOVERS_PER_SIDE", 8),
        premarket_include_sources=_env_bool("INCLUDE_SOURCE_LINKS", False),
        output_dir=Path(os.getenv("OUTPUT_DIR", "output")),
    )
