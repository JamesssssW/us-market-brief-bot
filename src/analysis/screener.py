"""Early-stage momentum screener focusing on MA convergence and first pullback setups."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.analysis.technicals import add_indicators
from src.data.fallback_universe import ALL_SECTOR_ETFS

ETF_TICKERS = set(ALL_SECTOR_ETFS.keys())


@dataclass(frozen=True)
class ScreenerCandidate:
    ticker: str
    company_name: str
    setup_type: str  # "ma_convergence" | "first_pullback"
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
    sector: str = ""
    alignment_age: int = 0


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


def _compute_alignment_ages(
    e10: np.ndarray,
    e20: np.ndarray,
    e50: np.ndarray,
    e200: np.ndarray,
) -> tuple[int, int]:
    """
    Return (strict_age, soft_age):
      - strict_age: consecutive trailing bars with EMA10 > EMA20 > EMA50 > EMA200.
      - soft_age: same, except on the last 2 bars allow EMA10 >= EMA20 * 0.995
        during a 20EMA first pullback.
    """
    n = len(e10)
    strict_mask = (e10 > e20) & (e20 > e50) & (e50 > e200)
    strict_age = 0
    idx = n - 1
    while idx >= 0 and bool(strict_mask[idx]):
        strict_age += 1
        idx -= 1

    soft_age = 0
    idx = n - 1
    while idx >= 0:
        if idx >= n - 2:
            ok = (e20[idx] > e50[idx] > e200[idx]) and (e10[idx] >= e20[idx] * 0.995)
        else:
            ok = bool(strict_mask[idx])
        if not ok:
            break
        soft_age += 1
        idx -= 1

    return strict_age, soft_age


def _count_prior_pullbacks(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    e10: np.ndarray,
    alignment_age: int,
) -> int:
    """
    Count completed pullback-and-bounce cycles inside the aligned window prior to
    the most recent 2 bars (which belong to the current pullback attempt).
    """
    n = len(close)
    start_idx = max(0, n - alignment_age)
    end_idx = n - 2  # exclusive: exclude last 2 bars
    if end_idx <= start_idx:
        return 0

    saw_initial_extension = False
    in_pullback = False
    prior_pullbacks = 0

    for i in range(start_idx, end_idx):
        ei = e10[i]
        if ei <= 0 or np.isnan(ei):
            continue
        if not saw_initial_extension:
            if close[i] >= ei * 1.02:
                saw_initial_extension = True
            continue

        if not in_pullback:
            is_down_bar = i > 0 and close[i] < close[i - 1]
            if close[i] <= ei * 1.008 or (is_down_bar and low[i] <= ei * 1.005):
                in_pullback = True
        else:
            if close[i] >= ei * 1.02 and low[i] > ei * 1.002:
                prior_pullbacks += 1
                in_pullback = False

    return prior_pullbacks


def screen_watchlist(
    universe_dfs: dict[str, pd.DataFrame],
    company_names: dict[str, str],
    *,
    min_rs: int = 65,
    include_breakouts: bool = False,  # retained for backwards compatibility; ignored
    max_stocks: int = 12,
    precomputed_rs_ranks: dict[str, int] | None = None,
    sector_map: dict[str, str] | None = None,
) -> list[ScreenerCandidate]:
    """
    Scan equities and sector ETFs for two early-stage, high-win-rate setups:
      1) ma_convergence: fresh full bullish EMA stack (1–12 bars) after 10/20/50 convergence <= 3.8%.
      2) first_pullback: early bullish stack (4–40 bars) with rising EMA50, no prior completed
         pullback-bounce cycle, pulling back today to 10EMA or 20EMA on lighter volume.
    Keeps the top max_stocks by score, then sorts the final list strictly A->Z.
    """
    del include_breakouts  # legacy breakout pattern intentionally disabled
    rs_ranks = (
        precomputed_rs_ranks
        if precomputed_rs_ranks is not None
        else compute_rs_ranks(universe_dfs)
    )
    stock_min_rs = max(40, min_rs - 20)
    etf_min_rs = max(35, stock_min_rs - 5)
    candidates: list[ScreenerCandidate] = []

    for sym, raw_df in universe_dfs.items():
        if len(raw_df) < 210:
            continue

        is_etf = sym in ETF_TICKERS
        rs = rs_ranks.get(sym, 0)
        eff_min_rs = etf_min_rs if is_etf else stock_min_rs
        if rs < eff_min_rs:
            continue

        ind = add_indicators(raw_df)
        latest = ind.iloc[-1]
        prev = ind.iloc[-2]
        ema50_10d_ago = float(ind["EMA50"].iloc[-11])

        close = float(latest["Close"])
        low = float(latest["Low"])
        vol = float(latest["Volume"])
        prev_close = float(prev["Close"])
        prev_vol = float(prev["Volume"])
        vol_ma20 = float(latest["Vol_MA20"]) if not pd.isna(latest["Vol_MA20"]) else 0.0

        ema10 = float(latest["EMA10"])
        ema20 = float(latest["EMA20"])
        ema50 = float(latest["EMA50"])
        ema200 = float(latest["EMA200"])

        # Global hard liquidity filters
        if close < 15.0 or vol_ma20 < 300_000 or (close * vol_ma20) < 15_000_000:
            continue

        # Global hard anti-chasing extension and multi-month run caps
        ext_ema50_pct = (close - ema50) / max(ema50, 1e-6) * 100.0
        ext_ema200_pct = (close - ema200) / max(ema200, 1e-6) * 100.0
        if ext_ema50_pct > 10.0 or ext_ema200_pct > 25.0:
            continue

        close_1m_ago = float(ind["Close"].iloc[-22]) if len(ind) >= 22 else close
        close_3m_ago = float(ind["Close"].iloc[-64]) if len(ind) >= 64 else close
        close_6m_ago = float(ind["Close"].iloc[-127]) if len(ind) >= 127 else close
        ret_1m_pct = (close / close_1m_ago - 1.0) * 100.0 if close_1m_ago > 0 else 0.0
        ret_3m_pct = (close / close_3m_ago - 1.0) * 100.0 if close_3m_ago > 0 else 0.0
        ret_6m_pct = (close / close_6m_ago - 1.0) * 100.0 if close_6m_ago > 0 else 0.0
        if ret_1m_pct > 18.0 or ret_3m_pct > 32.0 or ret_6m_pct > 50.0:
            continue

        e10_arr = ind["EMA10"].to_numpy(dtype=float)
        e20_arr = ind["EMA20"].to_numpy(dtype=float)
        e50_arr = ind["EMA50"].to_numpy(dtype=float)
        e200_arr = ind["EMA200"].to_numpy(dtype=float)
        close_arr = ind["Close"].to_numpy(dtype=float)
        high_arr = ind["High"].to_numpy(dtype=float)
        low_arr = ind["Low"].to_numpy(dtype=float)

        strict_age, soft_age = _compute_alignment_ages(e10_arr, e20_arr, e50_arr, e200_arr)
        chg_pct = ((close - prev_close) / prev_close * 100.0) if prev_close else 0.0
        vol_ratio_ma20 = (vol / vol_ma20) if vol_ma20 > 0 else 1.0
        vol_ratio_prev = (vol / prev_vol) if prev_vol > 0 else 1.0
        lighter_vol = (vol_ratio_ma20 <= 0.96) or (vol_ratio_prev <= 0.92)

        # Recent 10-day swing high metadata
        recent_10 = ind.iloc[-11:-1]
        recent_high_dt = pd.Timestamp(recent_10["High"].idxmax())
        high_date_md = f"{recent_high_dt.month}/{recent_high_dt.day}"

        setup_type: str | None = None
        note = ""
        score = 0.0
        alignment_age = 0

        # Setup (a): ma_convergence — fresh full bullish stack (1–12 bars) after tight convergence
        spread_25 = (
            np.maximum.reduce([e10_arr[-25:], e20_arr[-25:], e50_arr[-25:]])
            - np.minimum.reduce([e10_arr[-25:], e20_arr[-25:], e50_arr[-25:]])
        ) / np.maximum(e50_arr[-25:], 1e-6)
        min_spread_25_pct = float(np.nanmin(spread_25)) * 100.0

        if (
            1 <= strict_age <= 12
            and min_spread_25_pct <= 3.8
            and ext_ema50_pct <= 8.5
            and ext_ema200_pct <= 22.0
            and ret_1m_pct <= 16.0
            and ret_3m_pct <= 30.0
            and ret_6m_pct <= 45.0
            and close >= ema10 * 0.99
            and chg_pct >= -2.5
        ):
            setup_type = "ma_convergence"
            alignment_age = strict_age
            note = (
                f"Fresh MA convergence into full bullish stack (day {strict_age}); "
                f"min 10/20/50 spread {min_spread_25_pct:.1f}%."
            )
            low_ext_bonus = max(0.0, 10.0 - max(0.0, ext_ema50_pct)) * 2.5
            conv_bonus = max(0.0, 3.8 - min_spread_25_pct) * 12.0
            early_age_bonus = max(0.0, 13 - strict_age) * 2.0
            vol_bonus = (1.0 - min(vol_ratio_ma20, 1.2)) * 18.0
            score = 30.0 + low_ext_bonus + conv_bonus + early_age_bonus + vol_bonus + min(rs, 85) * 0.25

        # Setup (b): first_pullback — early bullish stack (4–40 bars), rising EMA50, no prior cycle
        elif (
            4 <= soft_age <= 40
            and ema50 > ema50_10d_ago
            and lighter_vol
            and chg_pct >= -4.5
        ):
            prior_pullbacks = _count_prior_pullbacks(close_arr, high_arr, low_arr, e10_arr, soft_age)
            if prior_pullbacks == 0:
                dist_ema10_pct = (close - ema10) / max(ema10, 1e-6) * 100.0
                dist_ema20_pct = (close - ema20) / max(ema20, 1e-6) * 100.0
                touch_10 = (
                    ema10 > ema20
                    and low <= ema10 * 1.015
                    and -1.6 <= dist_ema10_pct <= 2.2
                )
                touch_20 = (
                    low <= ema20 * 1.015
                    and -1.8 <= dist_ema20_pct <= 2.2
                )
                if touch_10 or touch_20:
                    setup_type = "first_pullback"
                    alignment_age = soft_age
                    touched_ema = "10EMA" if touch_10 else "20EMA"
                    touch_dist_pct = dist_ema10_pct if touch_10 else dist_ema20_pct
                    note = (
                        f"First pullback into the {touched_ema} on lighter volume "
                        f"(day {soft_age} of stack)."
                    )
                    low_ext_bonus = max(0.0, 10.0 - max(0.0, ext_ema50_pct)) * 2.0
                    early_age_bonus = max(0.0, 41 - soft_age) * 0.6
                    vol_bonus = (1.0 - min(vol_ratio_ma20, 1.2)) * 22.0
                    touch_bonus = (2.5 - abs(touch_dist_pct)) * 5.0
                    score = (
                        20.0
                        + low_ext_bonus
                        + early_age_bonus
                        + vol_bonus
                        + touch_bonus
                        + min(rs, 85) * 0.25
                    )

        if setup_type is None:
            continue

        sector_label = (
            sector_map.get(sym, "")
            if sector_map is not None
            else ""
        )
        if not sector_label and is_etf:
            sector_label = "板塊 ETF"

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
                sector=sector_label,
                alignment_age=alignment_age,
            )
        )

    # Keep top N highest-scoring early picks, then sort strictly A->Z
    candidates.sort(key=lambda c: c.score, reverse=True)
    selected = candidates[:max_stocks]
    selected.sort(key=lambda c: c.ticker)
    return selected
