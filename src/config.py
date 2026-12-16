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


@dataclass(frozen=True)
class Config:
    webhook_daily_brief: str
    webhook_watchlist: str
    webhook_usindex: str
    gemini_api_key: str
    openai_api_key: str
    openai_base_url: str
    anthropic_api_key: str
    llm_provider: str
    llm_model: str
    usindex_tickers: tuple[str, ...]
    usindex_mode: str
    watchlist_max_stocks: int
    watchlist_include_breakouts: bool
    watchlist_min_rs: int
    output_dir: Path


def load_config() -> Config:
    fallback_webhook = (
        os.getenv("DISCORD_WEBHOOK_URL", "").strip()
        or os.getenv("DISCORD_WEBHOOK_URL_2", "").strip()
    )
    tickers_raw = (
        os.getenv("USINDEX_TICKERS", "").strip()
        or os.getenv("USSPY_TICKERS", "").strip()
        or os.getenv("USSPY_TICKER", "").strip()
    )
    if tickers_raw:
        usindex_tickers = tuple(t.strip().upper() for t in tickers_raw.split(",") if t.strip())
    else:
        usindex_tickers = ("SPY", "QQQ")

    return Config(
        webhook_daily_brief=(
            os.getenv("DISCORD_WEBHOOK_DAILY_BRIEF", "").strip() or fallback_webhook
        ),
        webhook_watchlist=(
            os.getenv("DISCORD_WEBHOOK_WATCHLIST", "").strip() or fallback_webhook
        ),
        webhook_usindex=(
            os.getenv("DISCORD_WEBHOOK_USINDEX", "").strip()
            or os.getenv("DISCORD_WEBHOOK_USSPY", "").strip()
            or fallback_webhook
        ),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        openai_api_key=os.getenv("OPENAI_API_KEY", "").strip(),
        openai_base_url=os.getenv("OPENAI_BASE_URL", "").strip(),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
        llm_provider=os.getenv("LLM_PROVIDER", "").strip().lower(),
        llm_model=os.getenv("LLM_MODEL", "").strip(),
        usindex_tickers=usindex_tickers,
        usindex_mode=(
            os.getenv("USINDEX_MODE", "").strip().lower()
            or os.getenv("USSPY_MODE", "").strip().lower()
            or "daily"
        ),
        watchlist_max_stocks=_env_int("WATCHLIST_MAX_STOCKS", 12),
        watchlist_include_breakouts=_env_bool("WATCHLIST_INCLUDE_BREAKOUTS", True),
        watchlist_min_rs=_env_int("WATCHLIST_MIN_RS", 65),
        output_dir=Path(os.getenv("OUTPUT_DIR", "output")),
    )
