"""Job: Aftermarket Report (#daily-brief) — HK Cantonese market summary, post-market movers, and Fear & Greed / VIX."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from src.charts.fear_greed_chart import render_fear_greed_chart
from src.config import Config
from src.data.extended_movers import build_movers_embed, fetch_extended_movers
from src.data.fear_greed import FearGreedData, fetch_fear_greed
from src.data.jin10 import (
    YAHOO_TO_JIN10_QUOTE,
    fetch_jin10_brief_context,
    fetch_jin10_macro_fallback,
)
from src.data.market_data import (
    GICS_SECTOR_TICKERS,
    MACRO_CROSS_ASSET_TICKERS,
    SUBSECTOR_ETF_TICKERS,
    TickerSnapshot,
    fetch_daily_brief_snapshots,
    fetch_single_history,
)
from src.data.news import NewsItem, fetch_market_news
from src.discord_client import DiscordClient
from src.llm_client import LLMClient, format_generation_footer
from src.utils.market_calendar import fetch_fresh_reference_bar

logger = logging.getLogger(__name__)

WEEKDAY_ZH = {
    0: "星期一",
    1: "星期二",
    2: "星期三",
    3: "星期四",
    4: "星期五",
    5: "星期六",
    6: "星期日",
}


def _fmt_move_zh(snap: TickerSnapshot, *, decimals: int = 2) -> str:
    verb = "升" if snap.change >= 0 else "跌"
    return f"{verb} {abs(snap.change):.{decimals}f} 點或 {abs(snap.change_pct):.2f}% 收 {snap.close:,.{decimals}f}"


def _fmt_pct_zh(val: float | None) -> str:
    if val is None:
        return "N/A"
    verb = "升" if val >= 0 else "跌"
    return f"{verb} {abs(val):.2f}%"


def _build_deterministic_brief(
    snapshots: dict[str, TickerSnapshot],
    news_items: list[NewsItem],
    weekday_label: str,
    jin10_context: dict[str, Any] | None = None,
) -> str:
    """High-accuracy Hong Kong Cantonese 4-paragraph summary when no LLM key is set."""
    dji = snapshots.get("^DJI")
    spx = snapshots.get("^GSPC")
    ixic = snapshots.get("^IXIC")
    rut = snapshots.get("^RUT")
    spy = snapshots.get("SPY")
    dia = snapshots.get("DIA")
    qqq = snapshots.get("QQQ")
    tnx = snapshots.get("^TNX")
    smh = snapshots.get("SMH")
    igv = snapshots.get("IGV")

    # Paragraph 1: Indices & ETFs
    p1_parts: list[str] = []
    if dji and spx and ixic:
        avg_abs = (abs(dji.change_pct) + abs(spx.change_pct) + abs(ixic.change_pct)) / 3.0
        tone = "窄幅個別發展" if avg_abs < 0.35 else ("造好" if spx.change_pct > 0 else "受壓回落")
        p1_parts.append(
            f"{weekday_label}美股三大指數{tone}。"
            f"道指{_fmt_move_zh(dji)}；標普{_fmt_move_zh(spx)}；納指{_fmt_move_zh(ixic)}。"
        )
        if spx.intraday_low_pct <= -0.6 and spx.change_pct > spx.intraday_low_pct + 0.4:
            p1_parts.append(
                f"標普盤中最多曾跌約 {abs(spx.intraday_low_pct):.2f}%，納指盤中低見 {ixic.low:,.2f}，尾段明顯收復失地。"
            )
    if spy and dia and qqq and spy.wtd_pct is not None:
        ref_date = spy.prev_week_close_date or "上週收市"
        p1_parts.append(
            f"由上週最後交易日（{ref_date}）收盤計，SPY {_fmt_pct_zh(spy.wtd_pct)}，"
            f"DIA {_fmt_pct_zh(dia.wtd_pct)}，QQQ {_fmt_pct_zh(qqq.wtd_pct)}。"
        )
    if rut:
        rut_verb = "升" if rut.change_pct >= 0 else "跌"
        p1_parts.append(f"羅素 2000 {rut_verb} {abs(rut.change_pct):.2f}% 收 {rut.close:,.2f}。")

    # Paragraph 2: Macro / Yields / Cross-Assets / Top News
    p2_parts: list[str] = []
    tlt = snapshots.get("TLT")
    gold = snapshots.get("GC=F") or snapshots.get("GLD")
    btc = snapshots.get("BTC-USD")
    if tnx:
        bps = tnx.change * 100.0
        bps_dir = "高" if bps >= 0 else "低"
        tlt_txt = (
            f"，20 年+美債 ETF（TLT）{'升' if tlt.change_pct >= 0 else '跌'} {abs(tlt.change_pct):.2f}% 收 {tlt.close:.2f}"
            if tlt
            else ""
        )
        p2_parts.append(
            f"債市方面，10 年期美債孳息收 {tnx.close:.3f}%，較前收{bps_dir}約 {abs(bps):.1f} 個基點{tlt_txt}。"
        )
    cross_notes: list[str] = []
    if gold:
        cross_notes.append(f"黃金{'升' if gold.change_pct >= 0 else '跌'} {abs(gold.change_pct):.2f}% 報 {gold.close:,.1f}")
    if btc:
        cross_notes.append(f"比特幣{'升' if btc.change_pct >= 0 else '跌'} {abs(btc.change_pct):.2f}% 報 {btc.close:,.0f}")
    if cross_notes:
        p2_parts.append("跨資產方面，" + "，".join(cross_notes) + "。")

    jin10_flash = (jin10_context or {}).get("flash") or []
    if jin10_flash:
        snippets = [
            str(item.get("content") or "").strip()[:90].rstrip("。；，")
            for item in jin10_flash[:2]
            if str(item.get("content") or "").strip()
        ]
        if snippets:
            p2_parts.append(f"市場焦點消息包括：{'；'.join(snippets)}。")
    elif news_items:
        top_titles = "；".join(item.title for item in news_items[:3])
        p2_parts.append(f"市場焦點消息包括：{top_titles}。")

    # Paragraph 3: Semiconductors & AI Leaders
    semi_syms = ["NVDA", "AMD", "AVGO", "MU", "TSM"]
    semi_snaps = [snapshots[s] for s in semi_syms if s in snapshots]
    semi_snaps.sort(key=lambda s: abs(s.change_pct), reverse=True)
    p3_parts: list[str] = []
    if smh:
        smh_verb = "升" if smh.change_pct >= 0 else "跌"
        p3_parts.append(f"半導體 ETF（SMH）{smh_verb} {abs(smh.change_pct):.2f}% 收 {smh.close:.2f}。")
    if semi_snaps:
        details = "，".join(
            f"{s.name} {'升' if s.change_pct >= 0 else '跌'} {abs(s.change_pct):.2f}% 收 {s.close:.2f}"
            for s in semi_snaps[:4]
        )
        p3_parts.append(f"晶片及 AI 硬件焦點股方面，{details}。")

    # Paragraph 4: Software & Mega-cap Movers
    other_syms = ["MSFT", "AAPL", "GOOGL", "AMZN", "META", "TSLA", "CRM", "ORCL", "PLTR"]
    other_snaps = [snapshots[s] for s in other_syms if s in snapshots]
    other_snaps.sort(key=lambda s: abs(s.change_pct), reverse=True)
    p4_parts: list[str] = []
    if igv:
        igv_verb = "升" if igv.change_pct >= 0 else "跌"
        p4_parts.append(f"軟件 ETF（IGV）{igv_verb} {abs(igv.change_pct):.2f}% 收 {igv.close:.2f}。")
    if other_snaps:
        details = "，".join(
            f"{s.name} {'升' if s.change_pct >= 0 else '跌'} {abs(s.change_pct):.2f}% 收 {s.close:.2f}"
            for s in other_snaps[:4]
        )
        p4_parts.append(f"重磅科技及軟件股個別走勢：{details}。")

    paragraphs = [" ".join(p) for p in (p1_parts, p2_parts, p3_parts, p4_parts) if p]
    return "\n\n".join(paragraphs)


def _build_llm_brief(
    llm: LLMClient,
    snapshots: dict[str, TickerSnapshot],
    news_items: list[NewsItem],
    weekday_label: str,
    trade_date: str,
    jin10_context: dict[str, Any] | None = None,
) -> str | None:
    if not llm.is_available:
        return None

    market_json = {
        sym: {
            "name": s.name,
            "close": round(s.close, 3),
            "change": round(s.change, 3),
            "change_pct": round(s.change_pct, 2),
            "high": round(s.high, 2),
            "low": round(s.low, 2),
            "intraday_low_pct": round(s.intraday_low_pct, 2),
            "wtd_pct": round(s.wtd_pct, 2) if s.wtd_pct is not None else None,
            "prev_week_close_date": s.prev_week_close_date,
        }
        for sym, s in snapshots.items()
    }
    news_payload = [
        {
            "source": n.source,
            "title": n.title,
            "summary": n.summary,
            "url": getattr(n, "url", "") or getattr(n, "link", ""),
        }
        for n in news_items[:18]
    ]

    system_prompt = (
        "你係機構買方首席美股交易員，負責撰寫 Discord 每日美股盤後速報（對標 Morning Note 標準：精煉、有觀點、先講結論、區分訊號與雜音）。\n"
        "必須遵守以下規則與結構：\n"
        "1. 使用自然俐落嘅香港繁體中文／廣東話財經風格（如「係」「嘅」「同」「收復失地」「基點」「沽壓未散」），絕不寫廢話或免責聲明。\n"
        "2. 嚴格按以下區塊輸出（段與段之間空一行）：\n"
        "   **🔥 收市頭條觀點（Top Call）**\n"
        "   2 句講清今日最主導定價嘅核心事件或風格切換＋明確研判（偏多／偏空／觀望）。\n\n"
        "   **🌍 大市收盤與跨資產脈搏**\n"
        "   交代三大指數收市、盤中高低、SPY/DIA/QQQ 由上週收盤計升跌、羅素 2000，以及當日最重要宏觀／聯儲局／經濟數據／美債 10 年息（^TNX，數值已係百分比）、TLT、黃金（GC=F）、比特幣（BTC-USD）走勢。\n\n"
        "   **📌 板塊與焦點股（Our Take）**\n"
        "   對比領漲／異動板塊（如晶片／AI／能源）與回落／分化板塊（如軟件／大型科技／電動車），並為關鍵焦點寫出 **我哋點睇（So What）**。\n\n"
        "   **💡 下一交易日觀察（Trade Ideas）**\n"
        "   1–2 個簡明觀察點子（關注／偏多／偏空＋催化劑＋**證偽／風險條件**），如全日無重大新催化則誠實寫明「無重大基本面變化，維持原有觀察」。\n"
        "3. 所有股價、點數、百分比必須 100% 來自提供嘅 MARKET_DATA JSON，絕對唔可以自行編造任何數字或未提供嘅新聞事件。\n"
        "4. 凡引用 MARKET_NEWS 或 JIN10_FLASH_NEWS 嘅新聞焦點，必須喺該句或段尾加上可點擊嘅 Markdown 新聞來源超連結，格式為 `（[來源名稱](完整URL)）`（URL 必須原封不動取自 JSON 嘅 `url` 欄位，嚴禁捏造；若無 `url` 則寫 `（來源：金十數據）`）。\n"
        "5. 總字數控制在 1,400 中文字以內（確保符合 Discord Embed 上限）。"
    )
    user_parts = [
        f"交易日期：{trade_date}（{weekday_label}）",
        f"MARKET_DATA:\n{json.dumps(market_json, ensure_ascii=False)}",
        f"MARKET_NEWS:\n{json.dumps(news_payload, ensure_ascii=False)}",
    ]
    if jin10_context:
        if jin10_context.get("calendar"):
            user_parts.append(
                f"JIN10_ECONOMIC_CALENDAR:\n{json.dumps(jin10_context['calendar'], ensure_ascii=False)}"
            )
        if jin10_context.get("flash"):
            user_parts.append(
                f"JIN10_FLASH_NEWS:\n{json.dumps(jin10_context['flash'], ensure_ascii=False)}"
            )
    user_prompt = "\n\n".join(user_parts)
    return llm.generate(system_prompt=system_prompt, user_prompt=user_prompt, temperature=0.25, max_tokens=1500)


def _dot(pct: float) -> str:
    return "🟢" if pct >= 0 else "🔴"


def _chunk_items(items: list[str], per_line: int = 3) -> list[str]:
    return [
        " ｜ ".join(items[i : i + per_line])
        for i in range(0, len(items), per_line)
    ]


def _format_cross_asset_and_sectors_embed(
    snapshots: dict[str, TickerSnapshot],
    calendar_events: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build compact Embed summarizing TLT, Gold, Oil, BTC, DXY, Major/Sub-Sector ETFs, and optional Jin10 calendar."""
    lines: list[str] = ["**跨資產指標**"]

    # Row 1: Bonds & FX
    bond_fx_items: list[str] = []
    if "TLT" in snapshots:
        s = snapshots["TLT"]
        bond_fx_items.append(f"{_dot(s.change_pct)} TLT {s.close:.2f} ({s.change_pct:+.2f}%)")
    if "^TNX" in snapshots:
        s = snapshots["^TNX"]
        bps = s.change * 100.0
        bond_fx_items.append(f"10Y債息 {s.close:.3f}% ({bps:+.1f}bps)")
    if "DX-Y.NYB" in snapshots:
        s = snapshots["DX-Y.NYB"]
        bond_fx_items.append(f"{_dot(s.change_pct)} DXY {s.close:.2f} ({s.change_pct:+.2f}%)")
    if bond_fx_items:
        lines.append(" ｜ ".join(bond_fx_items))

    # Row 2: Metals & Oil
    comm_items: list[str] = []
    if "GC=F" in snapshots:
        s = snapshots["GC=F"]
        gld = snapshots.get("GLD")
        gld_str = f" / GLD {gld.close:.2f}" if gld else ""
        comm_items.append(f"{_dot(s.change_pct)} 黃金 {s.close:,.1f} ({s.change_pct:+.2f}%){gld_str}")
    elif "GLD" in snapshots:
        s = snapshots["GLD"]
        comm_items.append(f"{_dot(s.change_pct)} GLD {s.close:.2f} ({s.change_pct:+.2f}%)")
    if "SI=F" in snapshots:
        s = snapshots["SI=F"]
        comm_items.append(f"{_dot(s.change_pct)} 白銀 {s.close:.2f} ({s.change_pct:+.2f}%)")
    if "CL=F" in snapshots:
        s = snapshots["CL=F"]
        comm_items.append(f"{_dot(s.change_pct)} 原油 {s.close:.2f} ({s.change_pct:+.2f}%)")
    if comm_items:
        lines.append(" ｜ ".join(comm_items))

    # Row 3: Crypto
    crypto_items: list[str] = []
    if "BTC-USD" in snapshots:
        s = snapshots["BTC-USD"]
        crypto_items.append(f"{_dot(s.change_pct)} BTC {s.close:,.0f} ({s.change_pct:+.2f}%)")
    if "ETH-USD" in snapshots:
        s = snapshots["ETH-USD"]
        crypto_items.append(f"{_dot(s.change_pct)} ETH {s.close:,.1f} ({s.change_pct:+.2f}%)")
    if crypto_items:
        lines.append(" ｜ ".join(crypto_items))

    # Major 11 GICS Sector ETFs (sorted strongest -> weakest)
    gics_rows = [
        (sym, label, snapshots[sym])
        for sym, label in GICS_SECTOR_TICKERS.items()
        if sym in snapshots
    ]
    gics_rows.sort(key=lambda item: item[2].change_pct, reverse=True)
    if gics_rows:
        lines.extend(["", "**11 大標普板塊 ETF（強→弱）**"])
        formatted = [f"{_dot(s.change_pct)} {label} {sym} {s.change_pct:+.2f}%" for sym, label, s in gics_rows]
        lines.extend(_chunk_items(formatted, per_line=3))

    # Sub-sector & Cap ETFs (sorted strongest -> weakest)
    sub_rows = [
        (sym, label, snapshots[sym])
        for sym, label in SUBSECTOR_ETF_TICKERS.items()
        if sym in snapshots
    ]
    sub_rows.sort(key=lambda item: item[2].change_pct, reverse=True)
    if sub_rows:
        lines.extend(["", "**細分主題／大小盤 ETF（強→弱）**"])
        formatted = [f"{_dot(s.change_pct)} {label} {sym} {s.change_pct:+.2f}%" for sym, label, s in sub_rows]
        lines.extend(_chunk_items(formatted, per_line=3))

    if calendar_events:
        lines.extend(["", "**近期重要經濟數據（金十日曆）**"])
        for ev in calendar_events[:5]:
            tm = str(ev.get("pub_time") or "")[5:16]  # MM-DD HH:MM
            title = str(ev.get("title") or "")
            parts: list[str] = []
            if ev.get("actual") not in (None, ""):
                parts.append(f"公佈 {ev['actual']}")
            if ev.get("consensus") not in (None, ""):
                parts.append(f"預期 {ev['consensus']}")
            if ev.get("previous") not in (None, ""):
                parts.append(f"前值 {ev['previous']}")
            meta = f"（{'｜'.join(parts)}）" if parts else ""
            lines.append(f"・`{tm}` {title}{meta}")

    desc = "\n".join(lines)[:4000]
    return {
        "title": "跨資產指標・大小板塊 ETF",
        "description": desc,
        "color": 0x22C55E,
    }


def _format_fg_vix_description(
    fg: FearGreedData,
    vix: TickerSnapshot | None,
    spx: TickerSnapshot | None,
) -> str:
    fg_trend = "情緒轉趨保守。" if fg.raw_change < -0.5 else ("情緒略為回暖。" if fg.raw_change > 0.5 else "情緒變動不大。")
    spx_note = ""
    if spx:
        if abs(spx.change_pct) < 0.25:
            spx_note = "指數收市接近持平，"
        elif spx.change_pct > 0:
            spx_note = "雖然大市造好，" if fg.score < 45 else "伴隨大市上升，"
        else:
            spx_note = "大市受壓下，"

    lines = [
        "**市場情緒｜Fear & Greed**",
        (
            f"・最新：{fg.score_int}（{fg.rating_zh}）；"
            f"前收市：{fg.previous_close_int}（CNN 圖示）；"
            f"日變動：{fg.raw_change:+.1f} 點（按原始讀數計算）。"
        ),
        (
            f"・一週前：{fg.previous_1_week_int}（{fg.previous_1_week_zh}）；"
            f"一個月前：{fg.previous_1_month_int}（{fg.previous_1_month_zh}）；"
            f"一年前：{fg.previous_1_year_int}（{fg.previous_1_year_zh}）。"
        ),
        f"・目前處於{fg.rating_zh}區間。{spx_note}{fg_trend}",
        "",
        "**波動率｜VIX**",
    ]
    if vix:
        vix_dir = "上升" if vix.change >= 0 else "下跌"
        rng = max(vix.high - vix.low, 1e-6)
        pos_ratio = (vix.close - vix.low) / rng
        if pos_ratio <= 0.35:
            pos_txt = "收市靠近盤中低位"
            vix_comment = "反映尾段市場避險需求回落。"
        elif pos_ratio >= 0.65:
            pos_txt = "收市靠近盤中高位"
            vix_comment = "反映尾段市場避險情緒升溫。"
        else:
            pos_txt = "收市處於盤中區間中段"
            vix_comment = "顯示短期波動預期保持平穩。"

        lines.extend(
            [
                f"・收市：{vix.close:.2f}，{vix_dir} {abs(vix.change):.2f}（{vix.change_pct:+.2f}%）。",
                f"・盤中低位 {vix.low:.2f}、高位 {vix.high:.2f}；{pos_txt}。",
                f"・{vix_comment}",
            ]
        )
    else:
        lines.append("・暫時未能取得 VIX 最新報價。")

    return "\n".join(lines)


def run_aftermarket(
    config: Config,
    *,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Execute Aftermarket Report (#daily-brief) job with post-market movers and send to Discord."""
    spy_df, should_run, reason = fetch_fresh_reference_bar(
        lambda: fetch_single_history("SPY", period="1mo"),
        force=force,
    )
    if not should_run:
        logger.info("Skipping aftermarket: %s", reason)
        return {"skipped": True, "reason": reason}
    latest_bar = spy_df.index[-1]

    trade_date = latest_bar.strftime("%Y-%m-%d")
    weekday_label = WEEKDAY_ZH[datetime.strptime(trade_date, "%Y-%m-%d").weekday()]

    snapshots = fetch_daily_brief_snapshots()
    missing_macro = [sym for sym in YAHOO_TO_JIN10_QUOTE if sym not in snapshots]
    if missing_macro:
        snapshots.update(fetch_jin10_macro_fallback(missing_macro))

    fg = fetch_fear_greed()
    news_items = fetch_market_news(max_items=22)
    jin10_ctx = fetch_jin10_brief_context()
    postmarket_movers = fetch_extended_movers(
        session="postmarket",
        min_market_cap_usd=config.mover_min_market_cap_usd,
        min_volume=config.mover_min_volume,
        threshold_pct=config.mover_threshold_pct,
        max_per_side=config.mover_max_per_side,
    )

    job_out = Path(config.output_dir) / "aftermarket"
    job_out.mkdir(parents=True, exist_ok=True)
    fg_chart_path = render_fear_greed_chart(fg, out_path=job_out / "fear_greed.png")

    llm = LLMClient(config)
    brief_text = _build_llm_brief(
        llm,
        snapshots,
        news_items,
        weekday_label,
        trade_date,
        jin10_context=jin10_ctx,
    )
    brief_used_llm = bool(brief_text)
    if not brief_text:
        brief_text = _build_deterministic_brief(
            snapshots,
            news_items,
            weekday_label,
            jin10_context=jin10_ctx,
        )

    fg_vix_desc = _format_fg_vix_description(
        fg,
        snapshots.get("^VIX"),
        snapshots.get("^GSPC"),
    )

    embed_brief = {
        "title": f"{weekday_label}盤後短報",
        "description": brief_text[:4000],
        "color": 0x22C55E,
        "footer": {"text": format_generation_footer(llm, used_llm=brief_used_llm)},
    }
    embed_cross_sectors = _format_cross_asset_and_sectors_embed(
        snapshots,
        calendar_events=jin10_ctx.get("calendar"),
    )
    embed_afterhours_movers = build_movers_embed(
        session="postmarket",
        movers_data=postmarket_movers,
        llm=llm,
    )
    embed_fg = {
        "title": "Fear & Greed／VIX",
        "description": fg_vix_desc[:4000],
        "color": 0x22C55E,
        "image": {"url": f"attachment://{fg_chart_path.name}"},
    }

    client = DiscordClient(
        config.webhooks_daily_brief,
        dry_run=dry_run,
        output_dir=config.output_dir,
        job_name="aftermarket",
        username="美股盤後速報",
    )
    result = client.send(
        content=f"**美股盤後速報（Aftermarket） ｜ {trade_date}**",
        embeds=[embed_brief, embed_cross_sectors, embed_afterhours_movers, embed_fg],
        attachments=[fg_chart_path],
    )
    return {
        "skipped": False,
        "trade_date": trade_date,
        "fear_greed_score": fg.score_int,
        "snapshots_count": len(snapshots),
        "postmarket_gainers_count": len(postmarket_movers.get("gainers", [])),
        "postmarket_losers_count": len(postmarket_movers.get("losers", [])),
        "chart": str(fg_chart_path),
        "discord_result": result,
    }


# Backwards-compatible alias
run_daily_brief = run_aftermarket
