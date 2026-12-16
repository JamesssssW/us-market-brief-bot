"""Dynamic S&P 500 + Nasdaq-100 + Hot AI Stocks universe builder."""

from __future__ import annotations

import csv
import io
import logging

import requests
from bs4 import BeautifulSoup

from src.data.fallback_universe import (
    ALL_SECTOR_ETFS,
    FALLBACK_NASDAQ100,
    FALLBACK_SP500_CORE,
    HOT_AI_STOCKS,
)

logger = logging.getLogger(__name__)

SP500_CSV_URL = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
)
SP500_WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
NDX_WIKI_URL = "https://en.wikipedia.org/wiki/Nasdaq-100"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
}


def normalize_ticker(symbol: str) -> str:
    """Normalize ticker symbol to Yahoo Finance convention (e.g. BRK.B -> BRK-B)."""
    sym = symbol.strip().upper().replace(".", "-")
    return sym


def _fetch_sp500() -> dict[str, str]:
    try:
        resp = requests.get(SP500_CSV_URL, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        reader = csv.DictReader(io.StringIO(resp.text))
        result: dict[str, str] = {}
        for row in reader:
            sym = normalize_ticker(row.get("Symbol", ""))
            name = (row.get("Security", "") or sym).strip()
            if sym:
                result[sym] = name
        if len(result) >= 400:
            logger.info("Loaded %d S&P 500 tickers from GitHub datasets CSV.", len(result))
            return result
    except Exception as exc:
        logger.warning("Failed to fetch S&P 500 CSV, trying Wikipedia: %s", exc)

    try:
        resp = requests.get(SP500_WIKI_URL, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        table = soup.find("table", {"id": "constituents"})
        if table:
            result = {}
            for tr in table.find_all("tr")[1:]:
                tds = [td.get_text(strip=True) for td in tr.find_all("td")]
                if len(tds) >= 2:
                    sym = normalize_ticker(tds[0])
                    name = tds[1] or sym
                    if sym:
                        result[sym] = name
            if len(result) >= 400:
                logger.info("Loaded %d S&P 500 tickers from Wikipedia.", len(result))
                return result
    except Exception as exc:
        logger.warning("Failed to fetch S&P 500 Wikipedia table: %s", exc)

    logger.info("Using static fallback S&P 500 core (%d tickers).", len(FALLBACK_SP500_CORE))
    return dict(FALLBACK_SP500_CORE)


def _fetch_nasdaq100() -> dict[str, str]:
    try:
        resp = requests.get(NDX_WIKI_URL, headers=HEADERS, timeout=15)
        resp.raise_for_status()
        soup = BeautifulSoup(resp.text, "lxml")
        for table in soup.find_all("table", {"class": "wikitable"}):
            headers = [th.get_text(strip=True).lower() for th in table.find_all("th")]
            if any("ticker" in h or "symbol" in h for h in headers) and any(
                "company" in h or "security" in h for h in headers
            ):
                sym_idx = next(
                    i for i, h in enumerate(headers) if "ticker" in h or "symbol" in h
                )
                name_idx = next(
                    i for i, h in enumerate(headers) if "company" in h or "security" in h
                )
                result: dict[str, str] = {}
                for tr in table.find_all("tr")[1:]:
                    tds = [td.get_text(strip=True) for td in tr.find_all("td")]
                    if len(tds) > max(sym_idx, name_idx):
                        sym = normalize_ticker(tds[sym_idx])
                        name = tds[name_idx] or sym
                        if sym and len(sym) <= 6:
                            result[sym] = name
                if len(result) >= 85:
                    logger.info("Loaded %d Nasdaq-100 tickers from Wikipedia.", len(result))
                    return result
    except Exception as exc:
        logger.warning("Failed to fetch Nasdaq-100 Wikipedia table: %s", exc)

    logger.info("Using static fallback Nasdaq-100 (%d tickers).", len(FALLBACK_NASDAQ100))
    return dict(FALLBACK_NASDAQ100)


def build_universe() -> dict[str, str]:
    """
    Combine S&P 500 + Nasdaq-100 + Hot AI Stocks + Major/Sub-Sector ETFs into
    a unified sorted {ticker: company_name} mapping.
    """
    merged: dict[str, str] = {}
    merged.update(_fetch_sp500())
    for sym, name in _fetch_nasdaq100().items():
        merged.setdefault(sym, name)
    for sym, name in HOT_AI_STOCKS.items():
        merged.setdefault(sym, name)
    for sym, name in ALL_SECTOR_ETFS.items():
        merged.setdefault(sym, name)

    return dict(sorted(merged.items(), key=lambda kv: kv[0]))
