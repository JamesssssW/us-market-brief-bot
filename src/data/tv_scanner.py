"""TradingView Scanner fast universe pre-filter and full-universe RS ranker."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import requests

from src.data.fallback_universe import ALL_SECTOR_ETFS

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


def _post_tv_scan(payload: dict[str, Any], timeout: int = 15) -> list[dict[str, Any]]:
    resp = requests.post(
        TV_SCAN_URL,
        json=payload,
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=timeout,
    )
    resp.raise_for_status()
    return resp.json().get("data") or []


def prefilter_universe_via_tv(
    universe: dict[str, str],
    *,
    min_rs: int = 65,
    include_russell2000: bool = True,
    include_etfs: bool = True,
    max_candidates: int = 140,
    timeout: int = 15,
) -> tuple[list[str], dict[str, int], dict[str, str]] | None:
    """
    Scan S&P 500 + Nasdaq-100 + Hot AI + Russell 2000 small/mid-caps + Major/Sub-Sector ETFs
    via up to 3 fast TradingView Scanner POST calls (~0.6s total).
    Returns (candidate_tickers, full_universe_rs_ranks, updated_names), or None on failure.
    """
    etf_set = set(ALL_SECTOR_ETFS.keys())
    base_stocks = [sym.replace("-", ".") for sym in universe.keys() if sym not in etf_set]

    scans: list[tuple[str, dict[str, Any], bool]] = [
        (
            "base_stocks",
            {
                "filter": [
                    {"left": "name", "operation": "in_range", "right": base_stocks},
                    {"left": "type", "operation": "in_range", "right": ["stock", "dr"]},
                ],
                "columns": TV_COLUMNS,
                "range": [0, max(700, len(base_stocks) + 100)],
            },
            False,
        )
    ]

    if include_russell2000:
        scans.append(
            (
                "russell2000_band",
                {
                    "filter": [
                        {"left": "type", "operation": "in_range", "right": ["stock"]},
                        {
                            "left": "exchange",
                            "operation": "in_range",
                            "right": ["NASDAQ", "NYSE", "AMEX"],
                        },
                        {
                            "left": "market_cap_basic",
                            "operation": "in_range",
                            "right": [250_000_000, 15_000_000_000],
                        },
                        {"left": "close", "operation": "egreater", "right": 15},
                        {
                            "left": "average_volume_30d_calc",
                            "operation": "egreater",
                            "right": 250_000,
                        },
                    ],
                    "columns": TV_COLUMNS,
                    "sort": {"sortBy": "market_cap_basic", "sortOrder": "desc"},
                    "range": [0, 2500],
                },
                False,
            )
        )

    if include_etfs and etf_set:
        etf_symbols = [sym.replace("-", ".") for sym in sorted(etf_set)]
        scans.append(
            (
                "sector_etfs",
                {
                    "filter": [
                        {"left": "name", "operation": "in_range", "right": etf_symbols},
                        {"left": "type", "operation": "in_range", "right": ["fund"]},
                    ],
                    "columns": TV_COLUMNS,
                    "range": [0, 100],
                },
                True,
            )
        )

    dedup: dict[str, tuple[int, dict[str, Any], bool]] = {}
    for scan_label, payload, scan_is_etf in scans:
        try:
            raw_rows = _post_tv_scan(payload, timeout=timeout)
        except Exception as exc:
            logger.warning("TradingView scan '%s' failed: %s", scan_label, exc)
            if scan_label == "base_stocks":
                return None
            continue

        for row in raw_rows:
            s_full = str(row.get("s", ""))
            exchange = s_full.split(":", 1)[0].upper() if ":" in s_full else ""
            vals = row.get("d") or []
            if len(vals) < len(TV_COLUMNS):
                continue
            rec = dict(zip(TV_COLUMNS, vals))
            yahoo_sym = _tv_to_yahoo_symbol(str(rec.get("name", "")))
            if not yahoo_sym:
                continue
            is_etf = scan_is_etf or (yahoo_sym in etf_set)
            prio = 2 if exchange in PRIMARY_EXCHANGES else 1
            existing = dedup.get(yahoo_sym)
            if existing is None or prio > existing[0]:
                dedup[yahoo_sym] = (prio, rec, is_etf)

    if len(dedup) < 50:
        logger.warning("TradingView merged scan returned too few symbols (%d); falling back.", len(dedup))
        return None

    # Compute IBD-style weighted RS percentile across the entire merged universe
    raw_rs_scores: dict[str, float] = {}
    updated_names = dict(universe)
    for sym, (_, rec, _) in dedup.items():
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

    etf_candidates: list[str] = []
    stock_candidates: list[tuple[float, str]] = []

    for sym, (_, rec, is_etf) in dedup.items():
        rs = rs_ranks.get(sym, 0)
        eff_min_rs = max(50, min_rs - 15) if is_etf else min_rs
        if rs < eff_min_rs:
            continue
        close = rec.get("close")
        avg_vol = rec.get("average_volume_30d_calc")
        e10, e20, e50, e200 = rec.get("EMA10"), rec.get("EMA20"), rec.get("EMA50"), rec.get("EMA200")
        if any(v is None for v in (close, avg_vol, e10, e20, e50, e200)):
            continue
        close_f = float(close)
        avg_vol_f = float(avg_vol)
        e10_f, e20_f, e50_f, e200_f = float(e10), float(e20), float(e50), float(e200)
        if close_f < 15.0 or avg_vol_f < 250_000 or (close_f * avg_vol_f) < 12_000_000:
            continue
        # Anti-chasing extension caps (not stretched far above EMA50 / EMA200 or parabolic 3M run)
        if close_f > e50_f * 1.13 or close_f > e200_f * 1.36:
            continue
        perf_3m = rec.get("Perf.3M")
        if perf_3m is not None and float(perf_3m) > 48.0:
            continue

        # Allow full stack (EMA10>20>50>200) or 50EMA pullback structure (EMA20>50>200)
        if e20_f > e50_f > e200_f:
            if is_etf:
                etf_candidates.append(sym)
            else:
                dist_ema20_pct = abs(close_f - e20_f) / max(e20_f, 1e-6) * 100.0
                dist_ema50_pct = max(0.0, (close_f - e50_f) / max(e50_f, 1e-6) * 100.0)
                vol = float(rec.get("volume") or avg_vol_f)
                vol_ratio = vol / max(avg_vol_f, 1.0)
                # Prefer tight pullbacks near EMA10/20/50 with low extension and lighter volume
                rank_score = (
                    rs * 0.45
                    - dist_ema20_pct * 5.0
                    - dist_ema50_pct * 3.0
                    + (1.0 - min(vol_ratio, 1.5)) * 14.0
                )
                stock_candidates.append((rank_score, sym))

    etf_candidates.sort()
    stock_candidates.sort(key=lambda item: item[0], reverse=True)
    stock_budget = max(0, max_candidates - len(etf_candidates))
    selected = sorted(set(etf_candidates + [sym for _, sym in stock_candidates[:stock_budget]]))

    logger.info(
        "TradingView pre-filter scanned %d symbols (incl. Russell 2000 & ETFs) -> %d non-extended candidates (%d ETFs + %d stocks, capped at %d).",
        len(dedup),
        len(etf_candidates) + len(stock_candidates),
        len(etf_candidates),
        min(len(stock_candidates), stock_budget),
        len(selected),
    )
    return selected, rs_ranks, updated_names
