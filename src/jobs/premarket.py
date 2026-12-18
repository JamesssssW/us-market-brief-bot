"""Job: US Pre-Market Briefing (#daily-brief) with 2 separate Discord Embed cards:
1) Market Focus & Index Futures (ES/NQ + past 12h key catalysts & tonight's econ data)
2) Pre-Market Movers (> ±5%, market cap >= $5B)
"""

from __future__ import annotations

import json
import logging
from typing import Any

import yfinance as yf

from src.config import Config
from src.data.extended_movers import build_movers_embed, fetch_extended_movers
from src.data.jin10 import fetch_jin10_brief_context
from src.data.news import fetch_market_news
from src.discord_client import DiscordClient
from src.llm_client import LLMClient
from src.utils.premarket_schedule import format_premarket_timestamps, should_run_premarket_now

logger = logging.getLogger(__name__)

PREMARKET_MACRO_SYMBOLS: dict[str, str] = {
    "ES=F": "S&P 500 期貨 (ES)",
    "NQ=F": "Nasdaq 100 期貨 (NQ)",
    "YM=F": "道指期貨 (YM)",
    "^TNX": "美國10年期債息 (%)",
    "BTC-USD": "比特幣 (BTC)",
    "CL=F": "WTI 原油",
    "GC=F": "現貨黃金",
}

FOCUS_SYSTEM_PROMPT = """你係一位資深香港美股交易員兼財經編輯，專門喺美股開市前 30 分鐘為 Discord 讀者撰寫精簡、高含金量嘅【美股盤前市場焦點】卡片內容。

你必須嚴格遵守以下語言風格、格式結構同準確性規則：

## 1. 語言與風格
- 使用地道、專業而精簡嘅**香港繁體中文／廣東話財經口語混合風格**（例如：「只係略高過預期」、「收市競價要留意」、「沽壓重現」、「跑輸」、「勝預期」、「低過預期」、「逆市有買盤」、「壓力未散」）。
- 絕不講廢話、不寫免責聲明、不加開場白或結語。
- **不要**在此卡片列出「【盤前急升】」或「【盤前急跌】」名單（盤前異動股會另外獨立成第二張卡片發送）。

## 2. 嚴格輸出格式

**開市前約30分鐘**
• ES {漲跌幅，保留1位小數}% | NQ {漲跌幅，保留1位小數}%（用一句極精簡嘅廣東話點出盤前主導情緒、升跌原因同 ES/NQ 強弱分化）

**過去12小時**
• [事件事實、關鍵數據與公司代號] | [對今晚大市、板塊或估值嘅實際交易影響]
• ...（精選 5 至 8 條最具市場影響力嘅焦點：包括大型股財報/指引、央行決議/債息、加密/商品大波動、重大市場結構事件如三巫日、以及今晚即將公布嘅重要美國經濟數據與預期值。每條必須用「 | 」分隔「事實」同「市場影響」！）

## 3. 新聞來源超連結規則（必須遵守）
- 「過去12小時」入面**每一條摘要結尾都必須加上可點擊嘅 Markdown 新聞來源超連結**，格式為 `（[來源名稱](完整URL)）`（例如 `（[CNBC](https://...)）`、`（[Yahoo Finance](https://...)）`、`（[金十快訊](https://...)）`）。
- URL **必須 100% 原封不動取自輸入 JSON 嘅 `url` 欄位**，嚴禁自行捏造或修改網址；若該條資料確實無 `url` 欄位，請標註 `（來源：金十數據）`。

## 4. 絕對防幻覺規則
- 所有期指漲跌幅、債息、比特幣價格、財報數字與經濟數據預期值**必須嚴格來自輸入 JSON**，嚴禁自行編造！
- 所有百分比統一顯示到小數點後 1 位（例如 +0.6%、-0.7%）。
- 總字數控制在 1,100 中文字以內，確保單屏快讀。
"""


def _fetch_premarket_macro() -> dict[str, Any]:
    quotes: dict[str, Any] = {}
    for sym, label in PREMARKET_MACRO_SYMBOLS.items():
        try:
            ticker = yf.Ticker(sym)
            price = None
            prev_close = None
            hist = ticker.history(period="5d", interval="1d")
            if hist is not None and len(hist) >= 2:
                price = float(hist["Close"].iloc[-1])
                prev_close = float(hist["Close"].iloc[-2])
            elif hist is not None and len(hist) == 1:
                price = float(hist["Close"].iloc[-1])
            if price is None:
                info = ticker.info or {}
                price = info.get("regularMarketPrice") or info.get("currentPrice")
                prev_close = info.get("regularMarketPreviousClose") or info.get("previousClose")
            if price is None:
                continue
            price_f = float(price)
            prev_f = float(prev_close) if prev_close else None
            chg_pct = ((price_f - prev_f) / prev_f * 100.0) if prev_f and prev_f != 0 else None
            quotes[sym] = {
                "symbol": sym,
                "label": label,
                "price": round(price_f, 2),
                "prev_close": round(prev_f, 2) if prev_f is not None else None,
                "change_pct": round(chg_pct, 2) if chg_pct is not None else None,
            }
        except Exception as exc:
            logger.warning("Failed to fetch premarket macro quote %s: %s", sym, exc)
    return quotes


def _build_deterministic_focus(
    macro: dict[str, Any],
    news_items: list[Any],
    jin10_ctx: dict[str, Any],
) -> str:
    es = macro.get("ES=F") or {}
    nq = macro.get("NQ=F") or {}
    es_pct = f"{es['change_pct']:+.1f}%" if es.get("change_pct") is not None else "N/A"
    nq_pct = f"{nq['change_pct']:+.1f}%" if nq.get("change_pct") is not None else "N/A"

    lines = [
        "**開市前約30分鐘**",
        f"• ES {es_pct} | NQ {nq_pct}（美股盤前期指最新走勢）",
        "",
        "**過去12小時**",
    ]
    for fl in (jin10_ctx.get("flash") or [])[:4]:
        txt = str(fl.get("content") or "").strip()[:100]
        u = str(fl.get("url") or "").strip()
        src = f"（[金十快訊]({u})）" if u else "（來源：金十數據）"
        if txt:
            lines.append(f"• {txt}{src}")
    for item in news_items[:4]:
        title = getattr(item, "title", "") or ""
        u = getattr(item, "url", "") or getattr(item, "link", "")
        sname = getattr(item, "source", "") or "新聞"
        src = f"（[{sname}]({u})）" if u else f"（來源：{sname}）"
        if title:
            lines.append(f"• {title[:100]}{src}")
    return "\n".join(lines)


def run_premarket(
    config: Config,
    *,
    dry_run: bool = False,
    force: bool = False,
    include_sources: bool = True,
) -> dict[str, Any]:
    """Execute US Pre-Market briefing job and send 2 separate Embed cards to Discord."""
    ok, reason = should_run_premarket_now(force=force)
    logger.info(reason)
    if not ok:
        return {"skipped": True, "reason": reason}

    timestamps = format_premarket_timestamps()
    macro = _fetch_premarket_macro()
    movers = fetch_extended_movers(
        session="premarket",
        min_market_cap_usd=config.mover_min_market_cap_usd,
        min_volume=config.mover_min_volume,
        threshold_pct=config.mover_threshold_pct,
        max_per_side=config.mover_max_per_side,
    )
    news_items = fetch_market_news(max_items=28)
    jin10_ctx = fetch_jin10_brief_context()

    llm = LLMClient(config)
    sys_prompt = FOCUS_SYSTEM_PROMPT

    focus_context = {
        "timestamps": timestamps,
        "macro_futures": macro,
        "top_premarket_movers_for_context": {
            "gainers": [
                {"symbol": m["symbol"], "change_pct": m["change_pct"], "news": m.get("news", [])[:2]}
                for m in movers.get("gainers", [])[:4]
            ],
            "losers": [
                {"symbol": m["symbol"], "change_pct": m["change_pct"], "news": m.get("news", [])[:2]}
                for m in movers.get("losers", [])[:4]
            ],
        },
        "jin10_flash": jin10_ctx.get("flash") or [],
        "economic_calendar": jin10_ctx.get("calendar") or [],
        "us_rss_news": [
            {
                "source": n.source,
                "title": n.title,
                "summary": (getattr(n, "summary", "") or "")[:180],
                "url": getattr(n, "url", "") or getattr(n, "link", ""),
            }
            for n in news_items[:24]
        ],
    }

    focus_desc = llm.generate(
        system_prompt=sys_prompt,
        user_prompt="以下係美股盤前即時結構化資料（JSON），請撰寫【美股盤前市場焦點】卡片：\n\n"
        + json.dumps(focus_context, ensure_ascii=False),
        temperature=0.25,
        max_tokens=1600,
    )
    if not focus_desc:
        focus_desc = _build_deterministic_focus(macro, news_items, jin10_ctx)

    embed_focus = {
        "title": f"美股盤前速報 ｜ {timestamps['hkt_header']}（美東開市前30分鐘）",
        "description": focus_desc[:4000],
        "color": 0x3B82F6,
    }
    embed_movers = build_movers_embed(
        session="premarket",
        movers_data=movers,
        llm=llm,
    )

    client = DiscordClient(
        config.webhooks_daily_brief,
        dry_run=dry_run,
        output_dir=config.output_dir,
        job_name="premarket",
        username="美股盤前速報",
    )
    result = client.send(
        content=f"**美股盤前速報（Pre-Market） ｜ {timestamps['hkt_date']}**",
        embeds=[embed_focus, embed_movers],
    )
    return {
        "skipped": False,
        "timestamp_hkt": timestamps["hkt_header"],
        "macro_count": len(macro),
        "gainers_count": len(movers.get("gainers", [])),
        "losers_count": len(movers.get("losers", [])),
        "embeds_count": 2,
        "discord_result": result,
    }
