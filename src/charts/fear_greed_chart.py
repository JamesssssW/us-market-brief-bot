"""Dark-mode CNN Fear & Greed semi-circle gauge + 4 historical stat cards."""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Wedge

from src.charts.fonts import configure_matplotlib_fonts
from src.data.fear_greed import FearGreedData

CARD_BG = "#11161d"
SUBCARD_BG = "#18202b"
SUBCARD_BORDER = "#273244"
TEXT_WHITE = "#f1f5f9"
TEXT_MUTED = "#7d8999"

SEGMENTS = [
    (0, 25, "#dc4c64", "EXTREME FEAR"),
    (25, 45, "#e59247", "FEAR"),
    (45, 55, "#8b99a8", "NEUTRAL"),
    (55, 75, "#5cb898", "GREED"),
    (75, 100, "#34b374", "EXTREME GREED"),
]


def _color_for_score(score: float) -> str:
    for lo, hi, color, _ in SEGMENTS:
        if score <= hi or hi == 100:
            if score >= lo:
                return color
    return "#8b99a8"


def render_fear_greed_chart(
    fg: FearGreedData,
    *,
    out_path: Path | str,
    dpi: int = 160,
) -> Path:
    """Render a dark-mode Fear & Greed gauge matching the #daily-brief screenshot."""
    configure_matplotlib_fonts()

    fig = plt.figure(figsize=(8.0, 6.2), dpi=dpi, facecolor=CARD_BG)
    ax = fig.add_axes([0.04, 0.04, 0.92, 0.92], facecolor=CARD_BG)
    ax.set_xlim(-1.45, 1.45)
    ax.set_ylim(-0.98, 1.25)
    ax.set_aspect("equal")
    ax.axis("off")

    # Top title + timestamp
    ax.text(-1.35, 1.13, "FEAR & GREED", color=TEXT_WHITE, fontsize=15.5, fontweight="bold", ha="left", va="center")
    ax.text(-1.35, 1.01, "Market sentiment", color=TEXT_MUTED, fontsize=9.5, ha="left", va="center")
    ax.text(1.35, 1.13, fg.timestamp_et, color=TEXT_MUTED, fontsize=8.5, ha="right", va="center")

    cx, cy = 0.0, 0.04
    outer_r = 0.95
    ring_w = 0.22
    gap_deg = 1.4

    for lo, hi, color, label in SEGMENTS:
        # Score 0 is at 180 deg, score 100 is at 0 deg
        ang_end = 180.0 - lo * 1.8 - (gap_deg / 2.0 if lo > 0 else 0.0)
        ang_start = 180.0 - hi * 1.8 + (gap_deg / 2.0 if hi < 100 else 0.0)
        wedge = Wedge(
            (cx, cy),
            outer_r,
            ang_start,
            ang_end,
            width=ring_w,
            facecolor=color,
            edgecolor="none",
            alpha=0.92,
            zorder=2,
        )
        ax.add_patch(wedge)

        mid_deg = (ang_start + ang_end) / 2.0
        mid_rad = math.radians(mid_deg)
        lbl_r = outer_r + 0.13
        lx = cx + lbl_r * math.cos(mid_rad)
        ly = cy + lbl_r * math.sin(mid_rad)
        rot = mid_deg - 90.0
        ax.text(
            lx,
            ly,
            label,
            color="#6f7c8c",
            fontsize=7.3,
            fontweight="bold",
            ha="center",
            va="center",
            rotation=rot,
            rotation_mode="anchor",
        )

    # Inner tick labels (0, 25, 50, 75, 100)
    tick_r = outer_r - ring_w - 0.10
    for val in (0, 25, 50, 75, 100):
        rad = math.radians(180.0 - val * 1.8)
        tx = cx + tick_r * math.cos(rad)
        ty = cy + tick_r * math.sin(rad)
        ax.text(tx, ty, str(val), color="#8b99a8", fontsize=8.5, ha="center", va="center")

    # Pointer needle
    clamped = max(0.0, min(100.0, fg.score))
    needle_rad = math.radians(180.0 - clamped * 1.8)
    tip_r = outer_r - 0.04
    base_half = 0.024
    perp_rad = needle_rad + math.pi / 2.0

    tip_x = cx + tip_r * math.cos(needle_rad)
    tip_y = cy + tip_r * math.sin(needle_rad)
    b1_x = cx + base_half * math.cos(perp_rad)
    b1_y = cy + base_half * math.sin(perp_rad)
    b2_x = cx - base_half * math.cos(perp_rad)
    b2_y = cy - base_half * math.sin(perp_rad)

    needle = Polygon(
        [(b1_x, b1_y), (tip_x, tip_y), (b2_x, b2_y)],
        closed=True,
        facecolor="#f8fafc",
        edgecolor="#f8fafc",
        zorder=5,
    )
    ax.add_patch(needle)
    ax.add_patch(Circle((cx, cy), 0.048, facecolor=CARD_BG, edgecolor="#f8fafc", linewidth=2.5, zorder=6))

    # Central numeric readout
    rating_color = _color_for_score(fg.score)
    ax.text(cx, cy - 0.21, f"{fg.score_int}", color=TEXT_WHITE, fontsize=36, fontweight="bold", ha="center", va="center")
    ax.text(cx, cy - 0.37, fg.rating_en, color=rating_color, fontsize=12.5, fontweight="bold", ha="center", va="center")
    ax.text(
        cx,
        cy - 0.47,
        f"Change vs previous close: {fg.raw_change:+.1f} pts",
        color=TEXT_MUTED,
        fontsize=9.2,
        ha="center",
        va="center",
    )

    # Bottom 4 historical stat cards
    cards = [
        ("Previous close", str(fg.previous_close_int)),
        ("1 week ago", str(fg.previous_1_week_int)),
        ("1 month ago", str(fg.previous_1_month_int)),
        ("1 year ago", str(fg.previous_1_year_int)),
    ]
    card_w = 0.60
    card_h = 0.30
    gap = 0.07
    total_w = 4 * card_w + 3 * gap
    start_x = -total_w / 2.0
    card_y = -0.88

    for idx, (label, val_str) in enumerate(cards):
        x0 = start_x + idx * (card_w + gap)
        box = FancyBboxPatch(
            (x0, card_y),
            card_w,
            card_h,
            boxstyle="round,pad=0.015,rounding_size=0.04",
            facecolor=SUBCARD_BG,
            edgecolor=SUBCARD_BORDER,
            linewidth=1.0,
            zorder=2,
        )
        ax.add_patch(box)
        ax.text(
            x0 + card_w / 2.0,
            card_y + card_h * 0.67,
            label,
            color=TEXT_MUTED,
            fontsize=8.2,
            ha="center",
            va="center",
            zorder=3,
        )
        ax.text(
            x0 + card_w / 2.0,
            card_y + card_h * 0.30,
            val_str,
            color=TEXT_WHITE,
            fontsize=15.0,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=3,
        )

    out_file = Path(out_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_file,
        dpi=dpi,
        facecolor=CARD_BG,
        bbox_inches="tight",
        pad_inches=0.12,
    )
    plt.close(fig)
    return out_file
