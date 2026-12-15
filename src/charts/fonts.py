"""CJK font discovery and Matplotlib dark-mode defaults."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

logger = logging.getLogger(__name__)

_FONT_CONFIGURED = False

PREFERRED_CJK_FAMILIES = [
    "Noto Sans CJK TC",
    "Noto Sans CJK HK",
    "Noto Sans CJK SC",
    "Noto Sans CJK JP",
    "WenQuanYi Zen Hei",
    "Microsoft JhengHei",
    "PingFang TC",
    "Heiti TC",
    "DejaVu Sans",
]

COMMON_CJK_FONT_FILES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
]


def configure_matplotlib_fonts() -> str:
    """Register available CJK fonts and configure Matplotlib rcParams cleanly."""
    global _FONT_CONFIGURED
    if _FONT_CONFIGURED:
        return plt.rcParams["font.sans-serif"][0]

    for font_path in COMMON_CJK_FONT_FILES:
        p = Path(font_path)
        if p.exists():
            try:
                font_manager.fontManager.addfont(str(p))
            except Exception:
                pass

    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen_list = [name for name in PREFERRED_CJK_FAMILIES if name in available]
    if "DejaVu Sans" not in chosen_list:
        chosen_list.append("DejaVu Sans")

    plt.rcParams["font.family"] = "sans-serif"
    plt.rcParams["font.sans-serif"] = chosen_list
    plt.rcParams["axes.unicode_minus"] = False

    _FONT_CONFIGURED = True
    logger.debug("Configured matplotlib sans-serif fonts: %s", chosen_list)
    return chosen_list[0]
