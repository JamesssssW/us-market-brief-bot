"""TradingView Scanner fast universe pre-filter and full-universe RS ranker."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import requests

logger = logging.getLogger(__name__)

TV_SCAN_URL = "https://scanner.tradingview.com/america/scan"
PRIMARY_EXCHANGES = {"NASDAQ", "NYSE", "AMEX", "BATS", "ARCA"}

TV_COLUMNS = [
    "name",
    "description",
    "close",
    "high",
    "low",
    "volume",
    "average_volume_30d_calc",
    "EMA10",
    "EMA20",
    "EMA50",
    "EMA200",
    "Perf.3M",
    "Perf.6M",
    "Perf.Y",
]


def _tv_to_yahoo_symbol(tv_name: str) -> str:
    return tv_name.strip().upper().replace(".", "-")


def prefilter_universe_via_tv(
    universe: dict[str, str],
    *,
    min_rs: int = 65,
    timeout: int = 15,
) -> tuple[list[str], dict[str, int], dict[str, str]] | None:
    """
    Scan the entire S&P 500 + Nasdaq-100 + Hot AI universe in a single ~0.2s POST
    to TradingView Scanner, returning (candidate_tickers, full_universe_rs_ranks, names).
    Returns None on error so caller can fall back to full batch fetch.
    """
    tv_symbols = [sym.replace("-", ".") for sym in universe.keys()]
    payload: dict[str, Any] = {
        "filter": [
            {"left": "name", "operation": "in_range", "right": tv_symbols},
            {"left": "type", "operation": "in_range", "right": ["stock", "dr"]},
        ],
        "columns": TV_COLUMNS,
        "range": [0, max(700, len(tv_symbols) + 100)],
    }
    try:
        resp = requests.post(
            TV_SCAN_URL,
            json=payload,
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=timeout,
        )
        resp.raise_for_status()
        raw_rows = resp.json().get("data") or []
    except Exception as exc:
        logger.warning("TradingView scanner pre-filter failed, falling back to full Yahoo fetch: %s", exc)
        return None

    if len(raw_rows) < 50:
        logger.warning("TradingView scanner returned too few rows (%d); falling back.", len(raw_rows))
        return None

    # Deduplicate by symbol, preferring primary US exchanges
    dedup: dict[str, tuple[int, dict[str, Any]]] = {}
    for row in raw_rows:
        s_full = str(row.get("s", ""))
        exchange = s_full.split(":", 1)[0].upper() if ":" in s_full else ""
        vals = row.get("d") or []
        if len(vals) < len(TV_COLUMNS):
            continue
        rec = dict(zip(TV_COLUMNS, vals))
        yahoo_sym = _tv_to_yahoo_symbol(str(rec.get("name", "")))
        if yahoo_sym not in universe:
            continue

        prio = 2 if exchange in PRIMARY_EXCHANGES else 1
        existing = dedup.get(yahoo_sym)
        if existing is None or prio > existing[0]:
            dedup[yahoo_sym] = (prio, rec)

    if not dedup:
        return None

    # Compute IBD-style weighted RS percentile across the entire universe
    raw_rs_scores: dict[str, float] = {}
    updated_names = dict(universe)
    for sym, (_, rec) in dedup.items():
        desc = rec.get("description")
        if desc and (updated_names.get(sym, sym) == sym or len(str(desc)) > 2):
            updated_names[sym] = str(desc)

        p3 = rec.get("Perf.3M")
        p6 = rec.get("Perf.6M")
        p12 = rec.get("Perf.Y")
        vals_present = [(w, v) for w, v in [(0.45, p3), (0.30, p6), (0.25, p12)] if v is not None]
        if not vals_present:
            continue
        w_sum = sum(w for w, _ in vals_present)
        raw_rs_scores[sym] = sum(w * float(v) for w, v in vals_present) / w_sum

    if not raw_rs_scores:
        return None

    syms_rs = list(raw_rs_scores.keys())
    pct_ranks = pd.Series(np.array([raw_rs_scores[s] for s in syms_rs], dtype=float)).rank(pct=True) * 98.0 + 1.0
    rs_ranks = {s: int(round(r)) for s, r in zip(syms_rs, pct_ranks)}

    # Pre-filter liquid, EMA-stacked, high-RS candidates before downloading full 2y OHLCV
    candidates: list[str] = []
    for sym, (_, rec) in dedup.items():
        rs = rs_ranks.get(sym, 0)
        if rs < min_rs:
            continue
        close = rec.get("close")
        avg_vol = rec.get("average_volume_30d_calc")
        e10, e20, e50, e200 = rec.get("EMA10"), rec.get("EMA20"), rec.get("EMA50"), rec.get("EMA200")
        if any(v is None for v in (close, avg_vol, e10, e20, e50, e200)):
            continue
        close_f = float(close)
        avg_vol_f = float(avg_vol)
        if close_f < 15.0 or avg_vol_f < 250_000 or (close_f * avg_vol_f) < 12_000_000:
            continue
        if float(e10) > float(e20) > float(e50) > float(e200):
            candidates.append(sym)

    candidates.sort()
    logger.info(
        "TradingView pre-filter scanned %d stocks -> %d EMA-stacked & RS>=%d candidates.",
        len(dedup),
        len(candidates),
        min_rs,
    )
    return candidates, rs_ranks, updated_names
