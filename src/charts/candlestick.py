"""Dark-mode TradingView-style candlestick + 4 EMA + Volume + overlay chart renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.offsetbox import AnchoredOffsetbox, HPacker, TextArea, VPacker
from matplotlib.patches import Rectangle
from matplotlib.ticker import ScalarFormatter

from src.charts.fonts import configure_matplotlib_fonts

BG_COLOR = "#0b0f17"
GRID_COLOR = "#1a2232"
BORDER_COLOR = "#222c3c"
UP_COLOR = "#26a69a"
DOWN_COLOR = "#ef5350"
TEXT_WHITE = "#f1f5f9"
TEXT_MUTED = "#94a3b8"
TEXT_AXIS = "#64748b"

EMA_STYLES = [
    ("EMA10", "#f59e0b"),
    ("EMA20", "#c084fc"),
    ("EMA50", "#3b82f6"),
    ("EMA200", "#22c55e"),
]


def _resolve_non_overlapping_ys(
    targets: list[float],
    y_min: float,
    y_max: float,
    min_gap: float,
) -> list[float]:
    """Adjust label Y positions iteratively so boxed annotations never overlap."""
    if not targets:
        return []
    indexed = sorted(enumerate(targets), key=lambda pair: pair[1])
    placed = [val for _, val in indexed]

    for _ in range(12):
        for i in range(1, len(placed)):
            if placed[i] - placed[i - 1] < min_gap:
                mid = (placed[i] + placed[i - 1]) / 2.0
                placed[i - 1] = mid - min_gap / 2.0
                placed[i] = mid + min_gap / 2.0
        # Clamp within visible region
        for i in range(len(placed)):
            placed[i] = max(y_min + min_gap * 0.6, min(y_max - min_gap * 0.6, placed[i]))

    out = [0.0] * len(targets)
    for (orig_idx, _), adj_y in zip(indexed, placed):
        out[orig_idx] = adj_y
    return out


def render_candlestick_chart(
    df: pd.DataFrame,
    *,
    ticker: str,
    company_name: str,
    out_path: Path | str,
    display_bars: int = 125,
    overlays: dict[str, Any] | None = None,
    figsize: tuple[float, float] = (11.5, 6.2),
    dpi: int = 150,
) -> Path:
    """
    Render a TradingView-inspired dark candlestick chart with 4 EMAs, Volume panel,
    2-line multi-color header, and optional trendline / support-resistance overlays.
    """
    configure_matplotlib_fonts()

    vis = df.iloc[-display_bars:].copy()
    if vis.empty:
        raise ValueError(f"Empty DataFrame provided for {ticker} chart.")

    n = len(vis)
    xs = np.arange(n, dtype=float)
    opens = vis["Open"].to_numpy(dtype=float)
    highs = vis["High"].to_numpy(dtype=float)
    lows = vis["Low"].to_numpy(dtype=float)
    closes = vis["Close"].to_numpy(dtype=float)
    vols = vis["Volume"].to_numpy(dtype=float)

    latest = vis.iloc[-1]
    prev_close = float(vis["Close"].iloc[-2]) if n >= 2 else float(latest["Open"])
    close_val = float(latest["Close"])
    high_val = float(latest["High"])
    low_val = float(latest["Low"])
    chg = close_val - prev_close
    chg_pct = (chg / prev_close * 100.0) if prev_close else 0.0
    chg_color = UP_COLOR if chg >= 0 else DOWN_COLOR

    ema_vals = {
        col: float(latest[col]) if col in vis.columns and not pd.isna(latest[col]) else close_val
        for col, _ in EMA_STYLES
    }

    fig, (ax_price, ax_vol) = plt.subplots(
        2,
        1,
        figsize=figsize,
        dpi=dpi,
        sharex=True,
        gridspec_kw={"height_ratios": [3.5, 1.0], "hspace": 0.05},
    )
    fig.patch.set_facecolor(BG_COLOR)
    for ax in (ax_price, ax_vol):
        ax.set_facecolor(BG_COLOR)
        ax.grid(True, color=GRID_COLOR, linewidth=0.6, alpha=0.85)
        ax.set_axisbelow(True)
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")
        ax.tick_params(axis="y", colors=TEXT_AXIS, labelsize=8.5, length=3)
        ax.tick_params(axis="x", colors=TEXT_AXIS, labelsize=8.5, length=3)
        for spine_name in ("top", "left"):
            ax.spines[spine_name].set_visible(False)
        for spine_name in ("right", "bottom"):
            ax.spines[spine_name].set_color(BORDER_COLOR)
            ax.spines[spine_name].set_linewidth(0.8)

    # Candlesticks
    bar_w = 0.62
    for i in range(n):
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        color = UP_COLOR if c >= o else DOWN_COLOR
        ax_price.vlines(i, l, h, color=color, linewidth=1.0, zorder=2)
        body_bottom = min(o, c)
        body_height = max(abs(c - o), (np.nanmax(highs) - np.nanmin(lows)) * 0.002)
        rect = Rectangle(
            (i - bar_w / 2.0, body_bottom),
            bar_w,
            body_height,
            facecolor=color,
            edgecolor=color,
            linewidth=0.6,
            zorder=3,
        )
        ax_price.add_patch(rect)

    # EMAs
    for col, ema_color in EMA_STYLES:
        if col in vis.columns:
            ax_price.plot(
                xs,
                vis[col].to_numpy(dtype=float),
                color=ema_color,
                linewidth=1.15,
                alpha=0.9,
                zorder=4,
            )

    # Y-axis limits with generous headroom for the 2-line header & right padding
    visible_min = float(np.nanmin(lows))
    visible_max = float(np.nanmax(highs))
    for col, _ in EMA_STYLES:
        if col in vis.columns:
            s = vis[col].dropna()
            if not s.empty:
                visible_min = min(visible_min, float(s.min()))
                visible_max = max(visible_max, float(s.max()))

    price_span = max(visible_max - visible_min, close_val * 0.04, 1.0)
    y_min = visible_min - price_span * 0.07
    y_max = visible_max + price_span * 0.24
    ax_price.set_ylim(y_min, y_max)
    ax_price.set_xlim(-1.5, n + 3.0)
    ax_price.set_ylabel("Price", color=TEXT_AXIS, fontsize=8.5, labelpad=8)

    # Optional overlays (#usindex trendline & S/R level zones)
    if overlays:
        trendline = overlays.get("trendline")
        if trendline:
            x1, y1 = trendline["x1"], trendline["y1"]
            x2, y2 = trendline["x2"], trendline["y2"]
            px2, py2 = trendline.get("pivot2_x"), trendline.get("pivot2_y")
            ax_price.plot(
                [x1, x2],
                [y1, y2],
                color="#e2e8f0",
                linestyle="--",
                linewidth=1.35,
                alpha=0.92,
                zorder=5,
            )
            ax_price.scatter(
                [x1, px2 if px2 is not None else x2],
                [y1, py2 if py2 is not None else y2],
                color="#f8fafc",
                s=18,
                zorder=6,
            )

        levels = overlays.get("levels") or []
        if levels:
            x_start = max(0, n - 45)
            x_end = n + 1.5
            label_x = max(2, n - 44)
            target_ys = [float(lvl["price"]) for lvl in levels]
            min_gap = (y_max - y_min) * 0.055
            adj_ys = _resolve_non_overlapping_ys(target_ys, y_min, y_max, min_gap)

            for lvl, label_y in zip(levels, adj_ys):
                p = float(lvl["price"])
                color = lvl.get("color", "#f59e0b")
                style = lvl.get("style", ":")
                label = lvl.get("label", f"{p:.2f}")
                ax_price.plot(
                    [x_start, x_end],
                    [p, p],
                    color=color,
                    linestyle=style,
                    linewidth=1.15,
                    alpha=0.88,
                    zorder=4,
                )
                ax_price.text(
                    label_x,
                    label_y,
                    label,
                    color=color,
                    fontsize=7.8,
                    fontweight="bold",
                    va="center",
                    ha="left",
                    bbox={
                        "boxstyle": "round,pad=0.2",
                        "facecolor": "#111827",
                        "edgecolor": color,
                        "linewidth": 0.7,
                        "alpha": 0.9,
                    },
                    zorder=7,
                )

    # Volume panel
    vol_colors = [UP_COLOR if closes[i] >= opens[i] else DOWN_COLOR for i in range(n)]
    ax_vol.bar(xs, vols, width=bar_w, color=vol_colors, alpha=0.72, zorder=2)
    ax_vol.set_ylim(0, max(float(np.nanmax(vols)) * 1.18, 1.0))
    ax_vol.set_ylabel("Vol", color=TEXT_AXIS, fontsize=8.5, labelpad=8)

    sf = ScalarFormatter(useMathText=False)
    sf.set_scientific(True)
    sf.set_powerlimits((6, 6))
    ax_vol.yaxis.set_major_formatter(sf)
    ax_vol.yaxis.get_offset_text().set_color(TEXT_AXIS)
    ax_vol.yaxis.get_offset_text().set_fontsize(8.0)

    # Monthly X ticks (YYYY-MM)
    tick_positions: list[int] = []
    tick_labels: list[str] = []
    seen_ym: set[str] = set()
    for i, ts in enumerate(vis.index):
        ym = pd.Timestamp(ts).strftime("%Y-%m")
        if ym not in seen_ym:
            seen_ym.add(ym)
            if i > 3:  # avoid crowding left border
                tick_positions.append(i)
                tick_labels.append(ym)
    ax_vol.set_xticks(tick_positions)
    ax_vol.set_xticklabels(tick_labels, color=TEXT_AXIS, fontsize=8.5)
    plt.setp(ax_price.get_xticklabels(), visible=False)
    ax_price.tick_params(axis="x", length=0)

    # 2-line multi-color header via offsetbox (prevents overlap across mixed CJK/ASCII fonts)
    row1 = HPacker(
        pad=0,
        sep=6,
        align="baseline",
        children=[
            TextArea(ticker, textprops={"color": TEXT_WHITE, "fontsize": 10.5, "fontweight": "bold"}),
            TextArea(company_name, textprops={"color": TEXT_MUTED, "fontsize": 9.3}),
            TextArea(
                f"{close_val:.2f}",
                textprops={"color": chg_color, "fontsize": 9.8, "fontweight": "bold"},
            ),
            TextArea(
                f"{chg:+.2f} {chg_pct:+.2f}%",
                textprops={"color": chg_color, "fontsize": 9.0},
            ),
            TextArea(f"最高 {high_val:.2f}", textprops={"color": UP_COLOR, "fontsize": 9.0}),
            TextArea(f"最低 {low_val:.2f}", textprops={"color": DOWN_COLOR, "fontsize": 9.0}),
        ],
    )
    row2 = HPacker(
        pad=0,
        sep=10,
        align="baseline",
        children=[
            TextArea(
                f"{col}: {ema_vals[col]:.3f}",
                textprops={"color": ema_color, "fontsize": 8.2},
            )
            for col, ema_color in EMA_STYLES
        ],
    )
    header_box = AnchoredOffsetbox(
        loc="upper left",
        child=VPacker(pad=0, sep=2.5, align="left", children=[row1, row2]),
        pad=0.35,
        borderpad=0.35,
        frameon=False,
    )
    ax_price.add_artist(header_box)

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_file,
        dpi=dpi,
        facecolor=BG_COLOR,
        bbox_inches="tight",
        pad_inches=0.14,
    )
    plt.close(fig)
    return out_file
