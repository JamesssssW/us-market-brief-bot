"""Shared TradingView extended-hours (pre-market & post-market) movers scanner and Embed formatter."""

from __future__ import annotations

import json
import logging
import urllib.parse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Literal

import feedparser
import requests
import yfinance as yf

from src.llm_client import LLMClient, format_generation_footer

logger = logging.getLogger(__name__)

SessionType = Literal["premarket", "postmarket"]

TRADINGVIEW_SCAN_URL = "https://scanner.tradingview.com/america/scan"
TV_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Content-Type": "application/json",
    "Origin": "https://www.tradingview.com",
    "Referer": "https://www.tradingview.com/",
}

SECTOR_ZH_MAP: dict[str, str] = {
    "Electronic Technology": "半導體/硬件",
    "Technology Services": "科技軟件",
    "Finance": "金融",
    "Health Technology": "生技醫藥",
    "Health Services": "醫療服務",
    "Consumer Services": "消費服務",
    "Consumer Non-Durables": "必需消費",
    "Consumer Durables": "耐用品",
    "Retail Trade": "零售",
    "Energy Minerals": "能源",
    "Producer Manufacturing": "工業製造",
    "Industrial Services": "工業服務",
    "Transportation": "交通運輸",
    "Utilities": "公用事業",
    "Communications": "通訊",
    "Non-Energy Minerals": "礦業材料",
    "Process Industries": "化工材料",
    "Commercial Services": "商業服務",
    "Distribution Services": "分銷物流",
}


def _sector_to_zh(sector: str, industry: str) -> str:
    ind_low = (industry or "").lower()
    if "semiconductor" in ind_low:
        return "半導體"
    if "restaurant" in ind_low:
        return "餐飲"
    if "crypto" in ind_low or "blockchain" in ind_low:
        return "加密貨幣"
    if "internet" in ind_low or "software" in ind_low:
        return "軟件/科網"
    if "biotech" in ind_low or "pharma" in ind_low:
        return "生技醫藥"
    if "oil" in ind_low or "gas" in ind_low:
        return "能源"
    if "bank" in ind_low:
        return "銀行"
    return SECTOR_ZH_MAP.get(sector, sector or "美股")


def _query_tradingview_extended(
    *,
    session: SessionType,
    direction: Literal["gainers", "losers"],
    threshold_pct: float,
    min_market_cap: float,
    min_volume: int,
    limit: int,
) -> list[dict[str, Any]]:
    prefix = "premarket" if session == "premarket" else "postmarket"
    chg_col = f"{prefix}_change"
    close_col = f"{prefix}_close"
    vol_col = f"{prefix}_volume"

    is_gainer = direction == "gainers"
    change_filter = {
        "left": chg_col,
        "operation": "egreater" if is_gainer else "eless",
        "right": abs(threshold_pct) if is_gainer else -abs(threshold_pct),
    }

    payload = {
        "filter": [
            {"left": "type", "operation": "in_range", "right": ["stock", "dr"]},
            {"left": "exchange", "operation": "in_range", "right": ["NASDAQ", "NYSE", "AMEX"]},
            {"left": "market_cap_basic", "operation": "egreater", "right": min_market_cap},
            {"left": vol_col, "operation": "egreater", "right": min_volume},
            change_filter,
        ],
        "options": {"lang": "en"},
        "markets": ["america"],
        "symbols": {"query": {"types": []}, "tickers": []},
        "columns": [
            "name",
            "description",
            chg_col,
            close_col,
            "close",
            vol_col,
            "market_cap_basic",
            "sector",
            "industry",
        ],
        "sort": {
            "sortBy": chg_col,
            "sortOrder": "desc" if is_gainer else "asc",
        },
        "range": [0, limit],
    }

    resp = requests.post(TRADINGVIEW_SCAN_URL, headers=TV_HEADERS, json=payload, timeout=20)
    resp.raise_for_status()
    data = resp.json()

    movers: list[dict[str, Any]] = []
    for row in data.get("data", []):
        vals = row.get("d", [])
        if len(vals) < 9:
            continue
        symbol, desc, ext_chg, ext_price, reg_close, ext_vol, mcap, sector, industry = vals[:9]
        if ext_chg is None:
            continue
        movers.append(
            {
                "symbol": str(symbol),
                "name": str(desc or symbol),
                "change_pct": round(float(ext_chg), 2),
                "extended_price": round(float(ext_price), 2) if ext_price is not None else None,
                "regular_close": round(float(reg_close), 2) if reg_close is not None else None,
                "volume": int(ext_vol) if ext_vol is not None else 0,
                "market_cap_usd_b": round(float(mcap) / 1e9, 2) if mcap is not None else None,
                "sector": str(sector or ""),
                "industry": str(industry or ""),
                "sector_zh": _sector_to_zh(str(sector or ""), str(industry or "")),
            }
        )
    return movers


def _fetch_ticker_news(symbol: str, max_items: int = 4) -> list[dict[str, str]]:
    """Fetch recent catalyst headlines for a single ticker via yfinance + Google News RSS fallback."""
    headlines: list[dict[str, str]] = []
    seen: set[str] = set()
    cutoff = datetime.now(timezone.utc) - timedelta(hours=36)

    try:
        raw_news = yf.Ticker(symbol).news or []
        for item in raw_news:
            content = item.get("content") if isinstance(item.get("content"), dict) else item
            title = (content.get("title") or "").strip()
            if not title or title.lower() in seen:
                continue
            pub_str = content.get("pubDate") or content.get("providerPublishTime")
            if isinstance(pub_str, (int, float)):
                pub_dt = datetime.fromtimestamp(pub_str, tz=timezone.utc)
                if pub_dt < cutoff:
                    continue
            summary = (content.get("summary") or "").strip()
            seen.add(title.lower())
            headlines.append({"title": title, "summary": summary[:220]})
            if len(headlines) >= max_items:
                break
    except Exception as exc:
        logger.debug("yfinance news failed for %s: %s", symbol, exc)

    if len(headlines) < 2:
        try:
            query = urllib.parse.quote(f"{symbol} stock when:1d")
            rss_url = f"https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
            feed = feedparser.parse(rss_url)
            for entry in feed.entries[:max_items]:
                title = (entry.get("title") or "").strip()
                if not title or title.lower() in seen:
                    continue
                seen.add(title.lower())
                headlines.append({"title": title, "summary": ""})
                if len(headlines) >= max_items:
                    break
        except Exception as exc:
            logger.debug("Google News RSS failed for %s: %s", symbol, exc)

    return headlines


def fetch_extended_movers(
    *,
    session: SessionType = "premarket",
    min_market_cap_usd: float = 5_000_000_000.0,
    min_volume: int = 50_000,
    threshold_pct: float = 5.0,
    max_per_side: int = 8,
) -> dict[str, Any]:
    """Scan US pre-market or post-market gainers/losers and enrich with catalyst news."""
    gainers: list[dict[str, Any]] = []
    losers: list[dict[str, Any]] = []
    source = f"TradingView Scanner ({session})"

    try:
        gainers = _query_tradingview_extended(
            session=session,
            direction="gainers",
            threshold_pct=threshold_pct,
            min_market_cap=min_market_cap_usd,
            min_volume=min_volume,
            limit=max_per_side,
        )
        losers = _query_tradingview_extended(
            session=session,
            direction="losers",
            threshold_pct=threshold_pct,
            min_market_cap=min_market_cap_usd,
            min_volume=min_volume,
            limit=max_per_side,
        )
    except Exception as exc:
        logger.warning("TradingView %s scanner failed: %s", session, exc)
        source = f"TradingView Scanner ({session} error: {exc})"

    all_movers = gainers + losers
    if all_movers:
        with ThreadPoolExecutor(max_workers=6) as pool:
            future_map = {pool.submit(_fetch_ticker_news, m["symbol"]): m for m in all_movers}
            for fut in as_completed(future_map):
                mover = future_map[fut]
                try:
                    mover["news"] = fut.result()
                except Exception:
                    mover["news"] = []

    return {
        "session": session,
        "source": source,
        "filters": {
            "min_market_cap_usd": min_market_cap_usd,
            "min_volume": min_volume,
            "threshold_pct": threshold_pct,
        },
        "gainers": gainers,
        "losers": losers,
    }


def _format_mcap_yi(min_market_cap_usd: float) -> str:
    """Convert USD to 億 (1e8) for Traditional Chinese display (5e9 -> '50')."""
    yi = min_market_cap_usd / 1e8
    return f"{yi:g}"


def _enrich_movers_with_llm(
    session: SessionType,
    movers: list[dict[str, Any]],
    llm: LLMClient | None,
) -> dict[str, dict[str, str]]:
    """Ask LLM for concise Cantonese sector + catalyst reason per ticker as strict JSON."""
    if not llm or not llm.is_available or not movers:
        return {}

    label_zh = "盤前" if session == "premarket" else "盤後"
    sys_prompt = f"""你係資深香港美股交易員。請根據輸入嘅{label_zh}異動股名單同新聞標題，為每隻股票回傳簡潔中文板塊名（2-5字，如：半導體、科技硬體、加密貨幣、餐飲、零售、生技、金融、軟件）同一句精簡香港廣東話異動原因（20-45字，突出關鍵數字或催化劑）。

只可輸出純 JSON 物件（不要任何 Markdown 代碼塊或額外文字），格式如下：
{{"MU": {{"sector": "半導體", "reason": "下季收入指引只係略高過預期，市場擔心中國需求同出口限制"}}}}

防幻覺規則：
- 若某隻股票嘅 `news` 入面冇明確單一公司消息，reason 請誠實寫「暫未見明確單一公司公告，疑受板塊聯動或獲利沽盤帶動」。"""

    compact_input = [
        {
            "symbol": m["symbol"],
            "name": m["name"],
            "change_pct": m["change_pct"],
            "sector_hint": m.get("sector_zh") or m.get("sector"),
            "industry": m.get("industry"),
            "news": m.get("news", [])[:3],
        }
        for m in movers
    ]
    raw = llm.generate(
        system_prompt=sys_prompt,
        user_prompt=json.dumps(compact_input, ensure_ascii=False),
        temperature=0.2,
        max_tokens=1000,
    )
    if not raw:
        return {}

    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        if cleaned.lower().startswith("json"):
            cleaned = cleaned[4:].strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return {
                str(k).upper(): v
                for k, v in parsed.items()
                if isinstance(v, dict)
            }
    except json.JSONDecodeError as exc:
        logger.warning("Failed to parse LLM movers JSON (%s); using deterministic reasons.", exc)
    return {}


def build_movers_embed(
    *,
    session: SessionType,
    movers_data: dict[str, Any],
    llm: LLMClient | None = None,
) -> dict[str, Any]:
    """Build a dedicated Discord Embed card for pre-market or post-market movers."""
    label_zh = "盤前" if session == "premarket" else "盤後"
    tag_en = "pre-market" if session == "premarket" else "after-hours"
    filters = movers_data.get("filters") or {}
    threshold = float(filters.get("threshold_pct", 5.0))
    t_str = f"{threshold:g}"
    mcap_yi = _format_mcap_yi(float(filters.get("min_market_cap_usd", 5_000_000_000.0)))

    gainers = movers_data.get("gainers") or []
    losers = movers_data.get("losers") or []
    ai_map = _enrich_movers_with_llm(session, gainers + losers, llm)

    def _render_row(m: dict[str, Any], default_reason: str) -> str:
        sym = str(m["symbol"]).upper()
        futu_sym = sym.replace("-", ".")
        futu_link = f"[**{sym}**](https://www.futunn.com/hk/stock/{futu_sym}-US)"
        ai_info = ai_map.get(sym) or {}
        sector = str(ai_info.get("sector") or m.get("sector_zh") or "美股").strip()
        news = m.get("news") or []
        fallback_reason = news[0]["title"][:95] if news else default_reason
        reason = str(ai_info.get("reason") or fallback_reason).strip()
        return f"• {futu_link}（{sector}）{tag_en} {float(m['change_pct']):+.1f}% | {reason}"

    lines: list[str] = [f"**【{label_zh}急升】> +{t_str}%**"]
    if gainers:
        for m in gainers:
            lines.append(_render_row(m, "暫未見明確單一公司公告，疑受板塊或資金輪動帶動"))
    else:
        lines.append(f"• 暫無市值 {mcap_yi} 億美元以上個股{label_zh}急升逾 {t_str}%")

    lines.append("")
    lines.append(f"**【{label_zh}急跌】< -{t_str}%**")
    if losers:
        for m in losers:
            lines.append(_render_row(m, "暫未見明確單一公司公告，疑受板塊聯動或獲利沽盤帶動"))
    else:
        lines.append(f"• 暫無市值 {mcap_yi} 億美元以上個股{label_zh}急跌逾 {t_str}%")

    color = 0xF59E0B if session == "premarket" else 0x8B5CF6
    if not (gainers or losers):
        footer_text = "⚙️ 生成來源：基礎模板（無符合條件異動股）"
    else:
        footer_text = format_generation_footer(llm, used_llm=bool(ai_map))
    return {
        "title": f"{label_zh}異動股（市值 ≥ ${mcap_yi}億 ｜ ±{t_str}%）",
        "description": "\n".join(lines)[:4000],
        "color": color,
        "footer": {"text": footer_text},
    }
