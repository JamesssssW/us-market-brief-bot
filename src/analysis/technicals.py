"""Deterministic technical indicators, MACD classifier, pivot trendlines, and S/R zones."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timedelta
from typing import Any

import numpy as np
import pandas as pd


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute EMA10/20/50/200, MACD(12,26,9), and 20-day Volume MA."""
    out = df.copy()
    close = out["Close"].astype(float)
    vol = out["Volume"].astype(float)

    for span in (10, 20, 50, 200):
        out[f"EMA{span}"] = close.ewm(span=span, adjust=False).mean()

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]
    out["Vol_MA20"] = vol.rolling(20, min_periods=5).mean()
    return out


def classify_macd_state(df: pd.DataFrame) -> dict[str, Any]:
    """Return exact, unambiguous MACD state flags and Traditional Chinese summary."""
    latest = df.iloc[-1]
    prev = df.iloc[-2] if len(df) >= 2 else latest

    macd = float(latest["MACD"])
    sig = float(latest["MACD_Signal"])
    hist = float(latest["MACD_Hist"])
    prev_macd = float(prev["MACD"])
    prev_sig = float(prev["MACD_Signal"])
    prev_hist = float(prev["MACD_Hist"])

    zero_pos = "零軸上方" if macd >= 0 else "零軸下方"
    crossed_down = prev_macd >= prev_sig and macd < sig
    crossed_up = prev_macd <= prev_sig and macd > sig
    above_signal = macd > sig

    if crossed_down:
        macd_phrase = f"MACD 處於{zero_pos}，並剛向下跌穿訊號線（形成死叉）"
    elif crossed_up:
        macd_phrase = f"MACD 處於{zero_pos}，並剛向上突破訊號線（形成金叉）"
    elif above_signal:
        if hist >= 0 and prev_hist >= 0:
            if hist < prev_hist:
                macd_phrase = (
                    f"MACD 處於{zero_pos}，但仍高於訊號線；"
                    f"MACD 動能柱仍在零軸上方，但正在收窄（由 {prev_hist:.2f} 降至 {hist:.2f}），"
                    f"顯示反彈動能減弱，並非已出現死叉"
                )
            else:
                macd_phrase = (
                    f"MACD 處於{zero_pos}並高於訊號線；"
                    f"MACD 動能柱由 {prev_hist:.2f} 擴闊至 {hist:.2f}，顯示上行動能增強"
                )
        else:
            macd_phrase = (
                f"MACD 處於{zero_pos}且高於訊號線（動能柱 {hist:.2f}，前值 {prev_hist:.2f}）"
            )
    else:
        if hist < 0 and prev_hist < 0:
            if hist > prev_hist:
                macd_phrase = (
                    f"MACD 處於{zero_pos}且低於訊號線；"
                    f"負向動能柱由 {prev_hist:.2f} 收窄至 {hist:.2f}，顯示沽壓有所緩和，但尚未出現金叉"
                )
            else:
                macd_phrase = (
                    f"MACD 處於{zero_pos}並低於訊號線；"
                    f"負向動能柱由 {prev_hist:.2f} 擴大至 {hist:.2f}，顯示短線下行壓力仍在"
                )
        else:
            macd_phrase = (
                f"MACD 處於{zero_pos}並低於訊號線（動能柱 {hist:.2f}，前值 {prev_hist:.2f}）"
            )

    return {
        "macd": round(macd, 4),
        "signal": round(sig, 4),
        "hist": round(hist, 4),
        "prev_hist": round(prev_hist, 4),
        "is_above_zero": macd >= 0,
        "is_above_signal": above_signal,
        "crossed_down": crossed_down,
        "crossed_up": crossed_up,
        "hist_narrowing_above_zero": above_signal and hist >= 0 and prev_hist >= 0 and hist < prev_hist,
        "summary_zh": macd_phrase,
    }


def find_pivots(
    values: np.ndarray,
    *,
    window: int = 4,
    exclude_tail: int = 3,
    mode: str = "high",
) -> list[int]:
    """Find confirmed centered local swing highs or lows."""
    n = len(values)
    end = max(0, n - exclude_tail)
    pivots: list[int] = []
    for i in range(window, end):
        left = values[i - window : i]
        right = values[i + 1 : min(n, i + window + 1)]
        if len(right) == 0:
            continue
        cur = values[i]
        if mode == "high":
            if cur >= np.max(left) and cur > np.max(right):
                pivots.append(i)
        else:
            if cur <= np.min(left) and cur < np.min(right):
                pivots.append(i)
    return pivots


def _find_best_trendline(vis: pd.DataFrame) -> dict[str, Any] | None:
    """
    Search the last ~75 visible bars for two confirmed swing highs forming a clean
    descending resistance trendline; if none exists, check ascending swing lows.
    """
    n = len(vis)
    start_scan = max(0, n - 80)
    highs = vis["High"].to_numpy(dtype=float)
    lows = vis["Low"].to_numpy(dtype=float)
    closes = vis["Close"].to_numpy(dtype=float)

    high_pivots = [i for i in find_pivots(highs, window=4, exclude_tail=3, mode="high") if i >= start_scan]
    # Try descending upper trendline from most recent confirmed pairs backward
    candidates_desc: list[tuple[int, int]] = []
    for idx_b in range(len(high_pivots) - 1, 0, -1):
        i2 = high_pivots[idx_b]
        for idx_a in range(idx_b - 1, -1, -1):
            i1 = high_pivots[idx_a]
            if i2 - i1 < 6:
                continue
            y1, y2 = highs[i1], highs[i2]
            if y2 >= y1:
                continue
            slope = (y2 - y1) / (i2 - i1)
            # Ensure intermediate bars don't materially pierce above the line
            xs = np.arange(i1 + 1, i2)
            line_vals = y1 + slope * (xs - i1)
            if len(xs) > 0 and np.any(highs[xs] > line_vals * 1.0035):
                continue
            # Also ensure projected line isn't absurdly below current price (already deeply broken)
            proj_end = y1 + slope * ((n - 1) - i1)
            if proj_end < closes[-1] * 0.96:
                continue
            candidates_desc.append((i1, i2))
            break
        if candidates_desc:
            break

    if candidates_desc:
        i1, i2 = candidates_desc[0]
        y1, y2 = float(highs[i1]), float(highs[i2])
        slope = (y2 - y1) / (i2 - i1)
        x_end = n - 1 + 2
        y_end = y1 + slope * (x_end - i1)
        y_now = y1 + slope * ((n - 1) - i1)
        return {
            "kind": "descending_high",
            "x1": i1,
            "y1": round(y1, 2),
            "x2": x_end,
            "y2": round(y_end, 2),
            "pivot2_x": i2,
            "pivot2_y": round(y2, 2),
            "projected_current": round(y_now, 2),
            "date1": pd.Timestamp(vis.index[i1]).strftime("%Y-%m-%d"),
            "date2": pd.Timestamp(vis.index[i2]).strftime("%Y-%m-%d"),
            "footer_zh": "白色斜虛線為兩個已確認波段高位連成的趨勢參考；水平點線為候選支持／阻力。",
        }

    # Fallback: ascending support trendline connecting confirmed swing lows
    low_pivots = [i for i in find_pivots(lows, window=4, exclude_tail=3, mode="low") if i >= start_scan]
    for idx_b in range(len(low_pivots) - 1, 0, -1):
        i2 = low_pivots[idx_b]
        for idx_a in range(idx_b - 1, -1, -1):
            i1 = low_pivots[idx_a]
            if i2 - i1 < 6:
                continue
            y1, y2 = lows[i1], lows[i2]
            if y2 <= y1:
                continue
            slope = (y2 - y1) / (i2 - i1)
            xs = np.arange(i1 + 1, i2)
            line_vals = y1 + slope * (xs - i1)
            if len(xs) > 0 and np.any(lows[xs] < line_vals * 0.9965):
                continue
            proj_end = y1 + slope * ((n - 1) - i1)
            if proj_end > closes[-1] * 1.04:
                continue
            x_end = n - 1 + 2
            y_end = y1 + slope * (x_end - i1)
            y_now = y1 + slope * ((n - 1) - i1)
            return {
                "kind": "ascending_low",
                "x1": i1,
                "y1": round(y1, 2),
                "x2": x_end,
                "y2": round(y_end, 2),
                "pivot2_x": i2,
                "pivot2_y": round(y2, 2),
                "projected_current": round(y_now, 2),
                "date1": pd.Timestamp(vis.index[i1]).strftime("%Y-%m-%d"),
                "date2": pd.Timestamp(vis.index[i2]).strftime("%Y-%m-%d"),
                "footer_zh": "白色斜虛線為兩個已確認波段低位連成的上升趨勢參考；水平點線為候選支持／阻力。",
            }

    return None


@dataclass
class LevelZone:
    low: float
    high: float
    mid: float
    sources: list[str]

    def format_price(self) -> str:
        if abs(self.high - self.low) < 0.02:
            return f"{self.mid:.2f}"
        return f"{self.low:.2f}-{self.high:.2f}"


def _cluster_levels(
    candidates: list[tuple[float, str]],
    *,
    tol_pct: float = 0.0016,
) -> list[LevelZone]:
    if not candidates:
        return []
    ordered = sorted(candidates, key=lambda x: x[0])
    zones: list[list[tuple[float, str]]] = [[ordered[0]]]
    for price, tag in ordered[1:]:
        cur_mid = float(np.mean([p for p, _ in zones[-1]]))
        if abs(price - cur_mid) / max(cur_mid, 1e-6) <= tol_pct:
            zones[-1].append((price, tag))
        else:
            zones.append([(price, tag)])

    result: list[LevelZone] = []
    for group in zones:
        prices = [p for p, _ in group]
        tags = list(dict.fromkeys(t for _, t in group))
        result.append(
            LevelZone(
                low=round(min(prices), 2),
                high=round(max(prices), 2),
                mid=round(float(np.mean(prices)), 2),
                sources=tags,
            )
        )
    return result


def build_usindex_analysis(
    df: pd.DataFrame,
    *,
    ticker: str = "SPY",
    display_bars: int = 125,
) -> dict[str, Any]:
    """Compute complete technical metrics, chart overlays, and S/R zones for #usindex."""
    ind = add_indicators(df)
    vis = ind.iloc[-display_bars:].copy()

    latest = vis.iloc[-1]
    prev = vis.iloc[-2] if len(vis) >= 2 else latest
    latest_dt = pd.Timestamp(vis.index[-1])

    close = float(latest["Close"])
    high = float(latest["High"])
    low = float(latest["Low"])
    prev_close = float(prev["Close"])
    chg = close - prev_close
    chg_pct = (chg / prev_close * 100.0) if prev_close else 0.0

    ema10 = float(latest["EMA10"])
    ema20 = float(latest["EMA20"])
    ema50 = float(latest["EMA50"])
    ema200 = float(latest["EMA200"])

    # Prior week high/low
    current_monday = latest_dt - timedelta(days=latest_dt.weekday())
    prior_week = ind[ind.index < current_monday].tail(5)
    prev_week_high = float(prior_week["High"].max()) if not prior_week.empty else high
    prev_week_low = float(prior_week["Low"].min()) if not prior_week.empty else low

    # Candidate S/R levels from recent bar, prior week, and swing pivots
    candidates: list[tuple[float, str]] = [
        (high, "當日高位"),
        (low, "當日低位"),
        (prev_week_high, "上週高位"),
        (prev_week_low, "上週低位"),
    ]
    vis_highs = vis["High"].to_numpy(dtype=float)
    vis_lows = vis["Low"].to_numpy(dtype=float)
    scan_start = max(0, len(vis) - 65)
    for idx in find_pivots(vis_highs, window=4, exclude_tail=2, mode="high"):
        if idx >= scan_start:
            candidates.append((float(vis_highs[idx]), "波段高位"))
    for idx in find_pivots(vis_lows, window=4, exclude_tail=2, mode="low"):
        if idx >= scan_start:
            candidates.append((float(vis_lows[idx]), "波段低位"))

    zones = _cluster_levels(candidates, tol_pct=0.0018)

    # Resistance zones above close (or containing today's high if close closed notably lower)
    res_zones = [
        z for z in zones if z.mid > close * 1.0005 and z.mid <= close * 1.06
    ]
    res_zones.sort(key=lambda z: z.mid)

    # Support zones below close
    sup_zones = [
        z for z in zones if z.mid < close * 0.9995 and z.mid >= close * 0.94
    ]
    sup_zones.sort(key=lambda z: z.mid, reverse=True)

    # Ensure today's low/high appear if no closer zone was selected
    if not res_zones and high > close:
        res_zones = [LevelZone(round(high, 2), round(high, 2), round(high, 2), ["當日高位"])]
    if not sup_zones and low < close:
        sup_zones = [LevelZone(round(low, 2), round(low, 2), round(low, 2), ["當日低位"])]

    # EMA comparison relative to close
    below_emas = [name for name, val in [("EMA10", ema10), ("EMA20", ema20), ("EMA50", ema50), ("EMA200", ema200)] if close < val]
    above_emas = [name for name, val in [("EMA10", ema10), ("EMA20", ema20), ("EMA50", ema50), ("EMA200", ema200)] if close >= val]

    macd_state = classify_macd_state(ind)
    trendline = _find_best_trendline(vis)

    # Build chart horizontal level overlays (nearest R, nearest S, and nearby key EMAs)
    chart_levels: list[dict[str, Any]] = []
    if res_zones:
        r1 = res_zones[0]
        chart_levels.append(
            {
                "price": r1.mid,
                "label": f"R {r1.format_price()}",
                "color": "#f59e0b",
                "style": ":",
            }
        )
    if sup_zones:
        s1 = sup_zones[0]
        chart_levels.append(
            {
                "price": s1.mid,
                "label": f"S {s1.format_price()}",
                "color": "#38bdf8",
                "style": ":",
            }
        )

    # Add closest EMA above and/or key EMA10/EMA200 if close enough to price
    ema_candidates = [("EMA10", ema10, "#fbbf24"), ("EMA20", ema20, "#c084fc"), ("EMA200", ema200, "#4ade80")]
    for ema_name, ema_val, ema_color in ema_candidates:
        if abs(ema_val - close) / max(close, 1e-6) <= 0.035:
            # Avoid duplicating exact same price as R1/S1
            if not any(abs(lvl["price"] - ema_val) / max(close, 1e-6) < 0.0012 for lvl in chart_levels):
                chart_levels.append(
                    {
                        "price": round(ema_val, 2),
                        "label": f"{ema_name} {ema_val:.2f}",
                        "color": ema_color,
                        "style": ":",
                    }
                )
            if len(chart_levels) >= 4:
                break

    overlays = {
        "trendline": trendline,
        "levels": chart_levels,
    }

    return {
        "ticker": ticker,
        "date": latest_dt.strftime("%Y-%m-%d"),
        "close": round(close, 2),
        "prev_close": round(prev_close, 2),
        "change": round(chg, 2),
        "change_pct": round(chg_pct, 2),
        "high": round(high, 2),
        "low": round(low, 2),
        "prev_week_high": round(prev_week_high, 2),
        "prev_week_low": round(prev_week_low, 2),
        "ema10": round(ema10, 2),
        "ema20": round(ema20, 2),
        "ema50": round(ema50, 2),
        "ema200": round(ema200, 2),
        "below_emas": below_emas,
        "above_emas": above_emas,
        "macd_state": macd_state,
        "resistance_zones": [
            {"text": z.format_price(), "mid": z.mid, "sources": z.sources}
            for z in res_zones[:3]
        ],
        "support_zones": [
            {"text": z.format_price(), "mid": z.mid, "sources": z.sources}
            for z in sup_zones[:3]
        ],
        "trendline": trendline,
        "overlays": overlays,
        "df_with_indicators": ind,
    }


def build_stock_sr_overlays(
    df: pd.DataFrame,
    *,
    display_bars: int = 125,
) -> dict[str, Any]:
    """
    Compute prior-high resistance (前頂阻力 R) and prior-high-turned-support / swing-low
    support (支持 S) overlays for individual #watchlist-stock charts.
    """
    vis = df.iloc[-display_bars:].copy()
    if len(vis) < 25:
        return {"overlays": None, "resistance": None, "support": None}

    close = float(vis["Close"].iloc[-1])
    highs = vis["High"].to_numpy(dtype=float)
    lows = vis["Low"].to_numpy(dtype=float)
    n = len(vis)
    scan_start = max(0, n - 90)

    high_pivots = [i for i in find_pivots(highs, window=4, exclude_tail=2, mode="high") if i >= scan_start]
    low_pivots = [i for i in find_pivots(lows, window=4, exclude_tail=2, mode="low") if i >= scan_start]

    res_candidates: list[tuple[float, str]] = [
        (float(highs[i]), "前頂") for i in high_pivots if highs[i] > close * 1.003
    ]
    # Also include 20-day and 60-day prior highs if above close
    for lb in (20, 60):
        if n > lb + 1:
            ph = float(np.max(highs[-(lb + 1) : -1]))
            if ph > close * 1.003:
                res_candidates.append((ph, "前頂"))

    sup_candidates: list[tuple[float, str]] = []
    # Classic resistance-turned-support (前頂轉支持) + confirmed swing lows below close
    for i in high_pivots:
        if close * 0.86 <= highs[i] <= close * 0.996:
            sup_candidates.append((float(highs[i]), "前頂支持"))
    for i in low_pivots:
        if close * 0.86 <= lows[i] <= close * 0.996:
            sup_candidates.append((float(lows[i]), "波段支持"))

    res_zones = [
        z for z in _cluster_levels(res_candidates, tol_pct=0.004)
        if close * 1.003 < z.mid <= close * 1.15
    ]
    res_zones.sort(key=lambda z: z.mid)

    sup_zones = [
        z for z in _cluster_levels(sup_candidates, tol_pct=0.004)
        if close * 0.86 <= z.mid < close * 0.996
    ]
    sup_zones.sort(key=lambda z: z.mid, reverse=True)

    chart_levels: list[dict[str, Any]] = []
    r_text: str | None = None
    s_text: str | None = None

    if res_zones:
        r1 = res_zones[0]
        r_text = r1.format_price()
        chart_levels.append(
            {
                "price": r1.mid,
                "label": f"R {r_text}",
                "color": "#f59e0b",
                "style": ":",
            }
        )
    if sup_zones:
        s1 = sup_zones[0]
        s_text = s1.format_price()
        chart_levels.append(
            {
                "price": s1.mid,
                "label": f"S {s_text}",
                "color": "#38bdf8",
                "style": ":",
            }
        )

    trendline = _find_best_trendline(vis)
    overlays: dict[str, Any] = {}
    if chart_levels:
        overlays["levels"] = chart_levels
    if trendline:
        overlays["trendline"] = trendline

    return {
        "overlays": overlays or None,
        "resistance": r_text,
        "support": s_text,
        "trendline": trendline,
    }

