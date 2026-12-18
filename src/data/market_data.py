"""Market OHLCV and macro snapshot fetchers powered by Yahoo Chart v8 API."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import timedelta
from typing import Any
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from curl_cffi import requests as curl_requests

logger = logging.getLogger(__name__)

OHLCV_COLS = ["Open", "High", "Low", "Close", "Volume"]

_SESSION = requests.Session()
_SESSION.headers.update(
    {
        "User-Agent": "Mozilla/5.0",
        "Cache-Control": "no-cache",
        "Pragma": "no-cache",
    }
)


def _map_period_to_range(period: str) -> str:
    p = (period or "1y").strip().lower()
    mapping = {
        "5d": "5d",
        "1mo": "1mo",
        "3mo": "3mo",
        "6mo": "6mo",
        "1y": "1y",
        "12mo": "1y",
        "15mo": "2y",
        "18mo": "2y",
        "24mo": "2y",
        "2y": "2y",
        "5y": "5y",
        "10y": "10y",
        "max": "max",
    }
    return mapping.get(p, "2y")


def _parse_yahoo_chart_json(payload: dict[str, Any]) -> pd.DataFrame:
    """Parse Yahoo Finance v8 /chart JSON payload into split/dividend-adjusted OHLCV."""
    chart = payload.get("chart") or {}
    if chart.get("error"):
        raise ValueError(f"Yahoo chart API error: {chart['error']}")

    results = chart.get("result") or []
    if not results:
        return pd.DataFrame(columns=OHLCV_COLS)

    res = results[0]
    timestamps = res.get("timestamp") or []
    indicators = res.get("indicators") or {}
    quote_list = indicators.get("quote") or []
    if not timestamps or not quote_list:
        return pd.DataFrame(columns=OHLCV_COLS)

    q = quote_list[0]
    opens = np.array([v if v is not None else np.nan for v in q.get("open", [])], dtype=float)
    highs = np.array([v if v is not None else np.nan for v in q.get("high", [])], dtype=float)
    lows = np.array([v if v is not None else np.nan for v in q.get("low", [])], dtype=float)
    closes = np.array([v if v is not None else np.nan for v in q.get("close", [])], dtype=float)
    vols = np.array([v if v is not None else 0.0 for v in q.get("volume", [])], dtype=float)

    adj_list = indicators.get("adjclose") or []
    if adj_list and adj_list[0].get("adjclose"):
        adj_raw = adj_list[0]["adjclose"]
        adj_arr = np.array([v if v is not None else np.nan for v in adj_raw], dtype=float)
        if len(adj_arr) == len(closes):
            valid_ratio = (~np.isnan(adj_arr)) & (~np.isnan(closes)) & (closes > 0)
            ratio = np.ones_like(closes)
            ratio[valid_ratio] = adj_arr[valid_ratio] / closes[valid_ratio]
            opens = opens * ratio
            highs = highs * ratio
            lows = lows * ratio
            closes = closes * ratio

    tz_name = (res.get("meta") or {}).get("exchangeTimezoneName") or "America/New_York"
    try:
        dates = (
            pd.to_datetime(timestamps, unit="s", utc=True)
            .tz_convert(tz_name)
            .tz_localize(None)
            .normalize()
        )
    except Exception:
        dates = (
            pd.to_datetime(timestamps, unit="s", utc=True)
            .tz_convert("America/New_York")
            .tz_localize(None)
            .normalize()
        )

    df = pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": vols,
        },
        index=dates,
    )
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    return df


def _fetch_yahoo_chart(
    ticker: str,
    *,
    period: str = "2y",
    interval: str = "1d",
    host_index: int = 0,
    timeout: int = 12,
) -> pd.DataFrame:
    """Fetch OHLCV directly from Yahoo Chart v8 API with retry and curl_cffi fallback."""
    yahoo_range = _map_period_to_range(period)
    encoded_sym = quote(ticker, safe="")
    params = {"range": yahoo_range, "interval": interval, "events": "div,splits"}

    for attempt in range(1, 4):
        host = "query1.finance.yahoo.com" if (host_index + attempt) % 2 == 1 else "query2.finance.yahoo.com"
        url = f"https://{host}/v8/finance/chart/{encoded_sym}"
        try:
            if attempt <= 2:
                resp = _SESSION.get(url, params=params, timeout=timeout)
                if resp.status_code == 429:
                    logger.debug("HTTP 429 for %s on %s, switching to curl_cffi impersonation.", ticker, host)
                    resp = curl_requests.get(url, params=params, impersonate="chrome", timeout=timeout)
            else:
                resp = curl_requests.get(url, params=params, impersonate="chrome", timeout=timeout)

            if resp.status_code == 429:
                time.sleep(1.0 * attempt)
                continue
            resp.raise_for_status()
            df = _parse_yahoo_chart_json(resp.json())
            if not df.empty:
                return df
        except Exception as exc:
            logger.debug("Yahoo Chart fetch failed for %s (attempt %d/3): %s", ticker, attempt, exc)
            time.sleep(0.5 * attempt)

    raise ValueError(f"No OHLCV data returned from Yahoo Chart API for '{ticker}'.")


_KNOWN_ETFS: frozenset[str] = frozenset(
    {
        "SPY", "QQQ", "DIA", "IWM", "TLT", "GLD", "SLV", "USO", "VOO", "VTI",
        "XLK", "XLC", "XLY", "XLF", "XLI", "XLE", "XLB", "XLV", "XLP", "XLU", "XLRE",
        "SMH", "IGV", "XBI", "KRE", "XRT", "XHB", "XME", "GDX", "ARKK", "CIBR", "ITA",
        "URA", "KWEB", "SOXX", "IBIT", "BOTZ", "AIQ", "SOXL", "TQQQ", "SQQQ",
    }
)


def _is_us_equity_or_etf(ticker: str) -> bool:
    t = ticker.strip().upper()
    if not t:
        return False
    if t.startswith("^") or "=" in t or t.endswith(".HK") or t.endswith("-USD") or ".NYB" in t:
        return False
    return True


def _fetch_stockanalysis_daily(
    ticker: str,
    *,
    period: str = "2y",
    timeout: int = 10,
) -> pd.DataFrame:
    """
    Keyless fallback daily OHLCV fetcher via StockAnalysis API for US stocks & ETFs.
    Used automatically whenever Yahoo Chart API fails or rate-limits.
    """
    if not _is_us_equity_or_etf(ticker):
        raise ValueError(f"StockAnalysis fallback does not support symbol '{ticker}'.")

    sym_clean = ticker.strip().upper()
    sa_sym = sym_clean.replace("-", ".").lower()
    p = (period or "2y").strip().lower()
    sa_range = "1Y" if p in {"5d", "1mo", "3mo", "6mo", "1y", "12mo"} else "5Y"
    endpoints = ("e", "s") if sym_clean in _KNOWN_ETFS else ("s", "e")

    last_err: Exception | None = None
    for kind in endpoints:
        url = f"https://api.stockanalysis.com/api/symbol/{kind}/{quote(sa_sym, safe='.')}/history"
        try:
            resp = _SESSION.get(
                url,
                params={"range": sa_range, "period": "Daily"},
                timeout=timeout,
            )
            if resp.status_code == 404:
                continue
            resp.raise_for_status()
            payload = resp.json()
            rows = payload.get("data") or []
            if not rows:
                continue

            dates = pd.to_datetime([r["t"] for r in rows])
            opens = np.array([float(r["o"]) for r in rows], dtype=float)
            highs = np.array([float(r["h"]) for r in rows], dtype=float)
            lows = np.array([float(r["l"]) for r in rows], dtype=float)
            closes = np.array([float(r["c"]) for r in rows], dtype=float)
            vols = np.array([float(r.get("v") or 0.0) for r in rows], dtype=float)
            adj = np.array([float(r.get("a") or r["c"]) for r in rows], dtype=float)

            valid = (closes > 0) & (adj > 0)
            ratio = np.ones_like(closes)
            ratio[valid] = adj[valid] / closes[valid]

            df = pd.DataFrame(
                {
                    "Open": opens * ratio,
                    "High": highs * ratio,
                    "Low": lows * ratio,
                    "Close": closes * ratio,
                    "Volume": vols,
                },
                index=dates,
            )
            df = df.sort_index()
            df = df[~df.index.duplicated(keep="last")]
            df = df.dropna(subset=["Open", "High", "Low", "Close"])
            if p in {"15mo", "18mo", "24mo", "2y"} and len(df) > 520:
                df = df.iloc[-520:]
            elif p == "1mo" and len(df) > 35:
                df = df.iloc[-35:]
            if not df.empty:
                logger.info("StockAnalysis fallback succeeded for %s (%d bars).", ticker, len(df))
                return df
        except Exception as exc:
            last_err = exc
            logger.debug("StockAnalysis (%s) fetch failed for %s: %s", kind, ticker, exc)

    raise ValueError(f"StockAnalysis fallback returned no OHLCV for '{ticker}': {last_err}")


def fetch_single_history(
    ticker: str,
    *,
    period: str = "18mo",
    interval: str = "1d",
) -> pd.DataFrame:
    """Fetch clean daily OHLCV history for a single symbol (Yahoo primary, StockAnalysis fallback)."""
    try:
        return _fetch_yahoo_chart(ticker, period=period, interval=interval)
    except Exception as yahoo_exc:
        if interval == "1d" and _is_us_equity_or_etf(ticker):
            logger.warning(
                "Yahoo failed for %s (%s); switching to StockAnalysis fallback.",
                ticker,
                yahoo_exc,
            )
            return _fetch_stockanalysis_daily(ticker, period=period)
        raise


def fetch_batch_history(
    tickers: list[str],
    *,
    period: str = "15mo",
    chunk_size: int = 90,
) -> dict[str, pd.DataFrame]:
    """
    Sequentially fetch daily OHLCV DataFrames using connection-pooled Yahoo Chart v8
    with alternating query1/query2 hosts and automatic StockAnalysis fallback on failure.
    """
    del chunk_size  # Kept for signature backwards compatibility
    clean_tickers = list(dict.fromkeys(t.strip().upper() for t in tickers if t.strip()))
    results: dict[str, pd.DataFrame] = {}

    for idx, sym in enumerate(clean_tickers):
        try:
            df_sym = _fetch_yahoo_chart(sym, period=period, interval="1d", host_index=idx)
            if len(df_sym) >= 2:
                results[sym] = df_sym
        except Exception as exc:
            if _is_us_equity_or_etf(sym):
                try:
                    df_fb = _fetch_stockanalysis_daily(sym, period=period)
                    if len(df_fb) >= 2:
                        results[sym] = df_fb
                        continue
                except Exception as fb_exc:
                    logger.debug("StockAnalysis fallback also failed for %s: %s", sym, fb_exc)
            logger.debug("Skipping %s in batch fetch: %s", sym, exc)

        if idx < len(clean_tickers) - 1:
            time.sleep(0.04)

    logger.info("Batch fetched %d / %d symbols successfully.", len(results), len(clean_tickers))
    return results


@dataclass(frozen=True)
class TickerSnapshot:
    ticker: str
    name: str
    date: str
    close: float
    prev_close: float
    change: float
    change_pct: float
    high: float
    low: float
    intraday_low_pct: float
    intraday_low_pts: float
    wtd_pct: float | None
    prev_week_close_date: str | None


MACRO_CROSS_ASSET_TICKERS: dict[str, str] = {
    "TLT": "20年+美債 ETF (TLT)",
    "^TNX": "10年期美債孳息",
    "DX-Y.NYB": "美元指數 (DXY)",
    "GC=F": "黃金期貨 (Gold)",
    "GLD": "黃金 ETF (GLD)",
    "SI=F": "白銀期貨 (Silver)",
    "CL=F": "WTI 原油 (Crude)",
    "BTC-USD": "比特幣 (BTC)",
    "ETH-USD": "以太幣 (ETH)",
}

GICS_SECTOR_TICKERS: dict[str, str] = {
    "XLK": "科技",
    "XLC": "通訊",
    "XLY": "非必需消費",
    "XLF": "金融",
    "XLI": "工業",
    "XLE": "能源",
    "XLB": "原材料",
    "XLV": "醫療",
    "XLP": "必需消費",
    "XLU": "公用事業",
    "XLRE": "房地產",
}

SUBSECTOR_ETF_TICKERS: dict[str, str] = {
    "IWM": "羅素2000",
    "SMH": "半導體",
    "IGV": "軟件",
    "XBI": "生技",
    "KRE": "區域銀行",
    "XRT": "零售",
    "XHB": "房建",
    "XME": "金屬礦業",
    "GDX": "金礦",
    "ARKK": "創新",
    "CIBR": "網安",
    "ITA": "軍工",
    "URA": "核能",
    "KWEB": "中概",
}

BRIEF_TICKERS: dict[str, str] = {
    "^DJI": "道指",
    "^GSPC": "標普",
    "^IXIC": "納指",
    "^RUT": "羅素 2000",
    "^VIX": "VIX",
    "SPY": "SPY",
    "DIA": "DIA",
    "QQQ": "QQQ",
    **MACRO_CROSS_ASSET_TICKERS,
    **{k: f"{v} ETF ({k})" for k, v in GICS_SECTOR_TICKERS.items()},
    **{k: f"{v} ETF ({k})" for k, v in SUBSECTOR_ETF_TICKERS.items()},
    "NVDA": "Nvidia (NVDA)",
    "AMD": "AMD (AMD)",
    "AVGO": "Broadcom (AVGO)",
    "MU": "美光 (MU)",
    "TSM": "台積電 (TSM)",
    "MSFT": "Microsoft (MSFT)",
    "AAPL": "Apple (AAPL)",
    "GOOGL": "Alphabet (GOOGL)",
    "AMZN": "Amazon (AMZN)",
    "META": "Meta (META)",
    "TSLA": "Tesla (TSLA)",
    "CRM": "Salesforce (CRM)",
    "ORCL": "Oracle (ORCL)",
    "PLTR": "Palantir (PLTR)",
}


def compute_snapshot(df: pd.DataFrame, ticker: str, name: str) -> TickerSnapshot | None:
    if len(df) < 2:
        return None
    latest = df.iloc[-1]
    prev = df.iloc[-2]
    latest_dt = pd.Timestamp(df.index[-1])

    close = float(latest["Close"])
    prev_close = float(prev["Close"])
    high = float(latest["High"])
    low = float(latest["Low"])
    chg = close - prev_close
    chg_pct = (chg / prev_close * 100.0) if prev_close else 0.0
    intraday_low_pts = low - prev_close
    intraday_low_pct = (intraday_low_pts / prev_close * 100.0) if prev_close else 0.0

    current_monday = latest_dt - timedelta(days=latest_dt.weekday())
    prior_week_bars = df[df.index < current_monday]
    wtd_pct: float | None = None
    prev_week_date: str | None = None
    if not prior_week_bars.empty:
        pw_close = float(prior_week_bars.iloc[-1]["Close"])
        prev_week_date = pd.Timestamp(prior_week_bars.index[-1]).strftime("%Y-%m-%d")
        if pw_close:
            wtd_pct = (close - pw_close) / pw_close * 100.0

    return TickerSnapshot(
        ticker=ticker,
        name=name,
        date=latest_dt.strftime("%Y-%m-%d"),
        close=close,
        prev_close=prev_close,
        change=chg,
        change_pct=chg_pct,
        high=high,
        low=low,
        intraday_low_pct=intraday_low_pct,
        intraday_low_pts=intraday_low_pts,
        wtd_pct=wtd_pct,
        prev_week_close_date=prev_week_date,
    )


def fetch_daily_brief_snapshots() -> dict[str, TickerSnapshot]:
    """Fetch OHLC snapshots for indices, VIX, 10Y yield, ETFs, and key stocks."""
    tickers = list(BRIEF_TICKERS.keys())
    hist = fetch_batch_history(tickers, period="1mo")
    snapshots: dict[str, TickerSnapshot] = {}
    for sym, label in BRIEF_TICKERS.items():
        df = hist.get(sym)
        if df is None or len(df) < 2:
            try:
                df = fetch_single_history(sym, period="1mo")
            except Exception:
                continue
        snap = compute_snapshot(df, sym, label)
        if snap is not None:
            snapshots[sym] = snap
    return snapshots
