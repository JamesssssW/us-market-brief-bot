"""Minervini/Qullamaggie-style momentum pullback and breakout screener."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.technicals import add_indicators
from src.data.fallback_universe import ALL_SECTOR_ETFS

ETF_TICKERS = set(ALL_SECTOR_ETFS.keys())


@dataclass(frozen=True)
class ScreenerCandidate:
    ticker: str
    company_name: str
    setup_type: str  # "pullback_10ema" | "pullback_high" | "breakout"
    default_note: str
    close: float
    change_pct: float
    rs_rank: int
    ema10: float
    ema20: float
    ema50: float
    ema200: float
    vol_ratio_ma20: float
    vol_ratio_prev: float
    high_date_md: str
    score: float
    df_with_indicators: pd.DataFrame


def compute_rs_ranks(universe_dfs: dict[str, pd.DataFrame]) -> dict[str, int]:
    """Compute IBD-style weighted relative strength percentile rank (1..99)."""
    raw_scores: dict[str, float] = {}
    for sym, df in universe_dfs.items():
        if len(df) < 130:
            continue
        c = df["Close"].to_numpy(dtype=float)
        cur = c[-1]
        if cur <= 0:
            continue

        def _ret(lookback: int) -> float:
            idx = max(0, len(c) - 1 - lookback)
            base = c[idx]
            return (cur / base - 1.0) if base > 0 else 0.0

        r3 = _ret(63)
        r6 = _ret(126)
        r9 = _ret(189) if len(c) > 190 else r6
        r12 = _ret(252) if len(c) > 253 else r9
        raw_scores[sym] = 0.40 * r3 + 0.20 * r6 + 0.20 * r9 + 0.20 * r12

    if not raw_scores:
        return {}

    symbols = list(raw_scores.keys())
    vals = np.array([raw_scores[s] for s in symbols], dtype=float)
    ranks = pd.Series(vals).rank(pct=True) * 98.0 + 1.0
    return {sym: int(round(r)) for sym, r in zip(symbols, ranks)}


def screen_watchlist(
    universe_dfs: dict[str, pd.DataFrame],
    company_names: dict[str, str],
    *,
    min_rs: int = 65,
    include_breakouts: bool = True,
    max_stocks: int = 12,
    precomputed_rs_ranks: dict[str, int] | None = None,
) -> list[ScreenerCandidate]:
    """
    Scan S&P 500 + Nasdaq-100 + Hot AI Stocks for high-RS EMA-stacked pullbacks
    (or breakouts) on lighter volume, then sort the final picks alphabetically.
    """
    rs_ranks = (
        precomputed_rs_ranks
        if precomputed_rs_ranks is not None
        else compute_rs_ranks(universe_dfs)
    )
    candidates: list[ScreenerCandidate] = []

    for sym, raw_df in universe_dfs.items():
        if len(raw_df) < 210:
            continue

        rs = rs_ranks.get(sym, 0)
        eff_min_rs = max(50, min_rs - 15) if sym in ETF_TICKERS else min_rs
        if rs < eff_min_rs:
            continue

        ind = add_indicators(raw_df)
        latest = ind.iloc[-1]
        prev = ind.iloc[-2]
        ema50_10d_ago = float(ind["EMA50"].iloc[-11])

        close = float(latest["Close"])
        high = float(latest["High"])
        low = float(latest["Low"])
        vol = float(latest["Volume"])
        prev_close = float(prev["Close"])
        prev_vol = float(prev["Volume"])
        vol_ma20 = float(latest["Vol_MA20"]) if not pd.isna(latest["Vol_MA20"]) else 0.0

        ema10 = float(latest["EMA10"])
        ema20 = float(latest["EMA20"])
        ema50 = float(latest["EMA50"])
        ema200 = float(latest["EMA200"])

        if close < 15.0 or vol_ma20 < 300_000 or (close * vol_ma20) < 15_000_000:
            continue

        # Anti-chasing extension caps: avoid stocks already stretched far above EMA50/EMA200
        ext_ema50_pct = (close - ema50) / max(ema50, 1e-6) * 100.0
        ext_ema200_pct = (close - ema200) / max(ema200, 1e-6) * 100.0
        if ext_ema50_pct > 12.0 or ext_ema200_pct > 35.0:
            continue

        # Limit recent parabolic runs (1-month <= 22%, 3-month <= 45%)
        close_1m_ago = float(ind["Close"].iloc[-22]) if len(ind) >= 22 else close
        close_3m_ago = float(ind["Close"].iloc[-64]) if len(ind) >= 64 else close
        ret_1m_pct = (close / close_1m_ago - 1.0) * 100.0 if close_1m_ago > 0 else 0.0
        ret_3m_pct = (close / close_3m_ago - 1.0) * 100.0 if close_3m_ago > 0 else 0.0
        if ret_1m_pct > 22.0 or ret_3m_pct > 45.0:
            continue

        # Base uptrend structure: EMA20 > EMA50 > EMA200 and rising EMA50
        if not (ema20 > ema50 > ema200 and ema50 > ema50_10d_ago):
            continue
        full_stack = ema10 > ema20 > ema50 > ema200

        chg_pct = ((close - prev_close) / prev_close * 100.0) if prev_close else 0.0
        vol_ratio_ma20 = (vol / vol_ma20) if vol_ma20 > 0 else 1.0
        vol_ratio_prev = (vol / prev_vol) if prev_vol > 0 else 1.0
        lighter_vol = (vol_ratio_ma20 <= 0.96) or (vol_ratio_prev <= 0.92)

        # Recent 10-day swing high details
        recent_10 = ind.iloc[-11:-1]
        recent_high_val = float(recent_10["High"].max())
        recent_high_dt = pd.Timestamp(recent_10["High"].idxmax())
        high_bars_ago = (len(ind) - 1) - ind.index.get_loc(recent_high_dt)
        high_date_md = f"{recent_high_dt.month}/{recent_high_dt.day}"
        pullback_from_high_pct = (
            (recent_high_val - close) / recent_high_val * 100.0 if recent_high_val > 0 else 0.0
        )

        setup_type: str | None = None
        note: str = ""
        score: float = 0.0
        low_ext_bonus = max(0.0, 12.0 - max(0.0, ext_ema50_pct)) * 1.8

        # Setup 1: Sitting on or pulling back into the 10EMA on lighter volume (full stack, non-extended)
        dist_ema10_pct = (close - ema10) / ema10 * 100.0
        dist_ema20_pct = (close - ema20) / ema20 * 100.0
        dist_ema50_pct = (close - ema50) / ema50 * 100.0

        if (
            full_stack
            and low <= ema10 * 1.015
            and -1.6 <= dist_ema10_pct <= 2.2
            and lighter_vol
            and chg_pct >= -4.5
        ):
            setup_type = "pullback_10ema"
            if abs(dist_ema10_pct) <= 0.65:
                note = "Pullback sitting on the 10EMA on lighter volume."
            else:
                note = "Pullback into the 10EMA on lighter volume."
            score = rs * 0.9 + low_ext_bonus + (1.0 - min(vol_ratio_ma20, 1.2)) * 25.0 + (2.5 - abs(dist_ema10_pct)) * 6.0

        # Setup 2: Pullback into the 20EMA on lighter volume
        elif (
            low <= ema20 * 1.015
            and -1.8 <= dist_ema20_pct <= 2.2
            and lighter_vol
            and chg_pct >= -4.5
        ):
            setup_type = "pullback_20ema"
            note = "Pullback into the 20EMA on lighter volume; uptrend intact."
            score = rs * 0.9 + low_ext_bonus + (1.0 - min(vol_ratio_ma20, 1.2)) * 26.0 + (2.5 - abs(dist_ema20_pct)) * 6.0 + 4.0

        # Setup 3: Pullback testing the rising 50EMA on lighter volume
        elif (
            low <= ema50 * 1.018
            and -1.5 <= dist_ema50_pct <= 2.5
            and lighter_vol
            and chg_pct >= -4.5
        ):
            setup_type = "pullback_50ema"
            note = "Pullback testing the rising 50EMA on lighter volume."
            score = rs * 0.85 + low_ext_bonus + (1.0 - min(vol_ratio_ma20, 1.2)) * 26.0 + (2.5 - abs(dist_ema50_pct)) * 6.0 + 5.0

        # Setup 4: Controlled pullback from a recent 10-day high on lighter volume
        elif (
            full_stack
            and 1 <= high_bars_ago <= 6
            and 1.5 <= pullback_from_high_pct <= 7.5
            and close >= ema20 * 0.99
            and vol_ratio_ma20 <= 0.95
            and vol_ratio_prev <= 0.98
            and chg_pct >= -5.0
        ):
            setup_type = "pullback_high"
            note = (
                f"Pullback from the {high_date_md} high on lighter volume; "
                "10/20/50 EMA still stacked."
            )
            score = rs * 0.85 + low_ext_bonus + (1.0 - min(vol_ratio_ma20, 1.2)) * 22.0 + 4.0

        # Setup 5: Non-extended high-volume 20-day breakout
        elif include_breakouts and full_stack:
            prior_20_high = float(ind["High"].iloc[-21:-1].max())
            day_range = max(high - low, 1e-6)
            close_pos = (close - low) / day_range
            if (
                close >= prior_20_high * 0.997
                and vol_ratio_ma20 >= 1.30
                and close_pos >= 0.60
                and chg_pct >= 0.8
            ):
                setup_type = "breakout"
                note = (
                    f"Breakout above 20-day high on {vol_ratio_ma20:.1f}x average volume; "
                    "not extended above 50EMA."
                )
                score = rs * 0.85 + low_ext_bonus + min(vol_ratio_ma20, 3.0) * 10.0

        if setup_type is None:
            continue

        candidates.append(
            ScreenerCandidate(
                ticker=sym,
                company_name=company_names.get(sym, sym),
                setup_type=setup_type,
                default_note=note,
                close=round(close, 2),
                change_pct=round(chg_pct, 2),
                rs_rank=rs,
                ema10=round(ema10, 3),
                ema20=round(ema20, 3),
                ema50=round(ema50, 3),
                ema200=round(ema200, 3),
                vol_ratio_ma20=round(vol_ratio_ma20, 2),
                vol_ratio_prev=round(vol_ratio_prev, 2),
                high_date_md=high_date_md,
                score=round(score, 2),
                df_with_indicators=ind,
            )
        )

    # Keep top N highest-quality picks, then sort strictly A->Z like the screenshot
    candidates.sort(key=lambda c: c.score, reverse=True)
    selected = candidates[:max_stocks]
    selected.sort(key=lambda c: c.ticker)
    return selected
