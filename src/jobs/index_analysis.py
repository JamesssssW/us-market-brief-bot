"""Job 3: #index (US & HK major index daily technical analysis + annotated charts)."""

from __future__ import annotations

import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from src.analysis.technicals import build_usindex_analysis
from src.charts.candlestick import render_candlestick_chart
from src.config import Config
from src.data.market_data import fetch_single_history
from src.discord_client import DiscordClient
from src.llm_client import LLMClient, format_generation_footer
from src.utils.market_calendar import fetch_fresh_reference_bar

logger = logging.getLogger(__name__)

INDEX_NAMES = {
    "SPY": "SPDR S&P 500 ETF Trust",
    "QQQ": "Invesco QQQ Trust (Nasdaq-100)",
    "DIA": "SPDR Dow Jones Industrial Average ETF",
    "IWM": "iShares Russell 2000 ETF",
    "^HSI": "Hang Seng Index (恆生指數)",
    "3033.HK": "CSOP Hang Seng TECH ETF (恒生科技)",
    "2800.HK": "Tracker Fund of Hong Kong (盈富基金)",
}

DISPLAY_TITLES = {
    "SPY": "SPY",
    "QQQ": "QQQ (NQ100)",
    "DIA": "DIA (DJI)",
    "^HSI": "HSI (香港恆指)",
    "3033.HK": "3033.HK (香港科指 ETF)",
}


def _is_hk_ticker(ticker: str) -> bool:
    t = ticker.upper()
    return t.endswith(".HK") or t == "^HSI"


def _safe_chart_name(ticker: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", ticker.lower()).strip("_") or "index"
    return f"{slug}_chart.png"


def _build_deterministic_report(analysis: dict[str, Any]) -> str:
    close = analysis["close"]
    ema10 = analysis["ema10"]
    ema20 = analysis["ema20"]
    ema50 = analysis["ema50"]
    ema200 = analysis["ema200"]
    below_emas = analysis["below_emas"]
    above_emas = analysis["above_emas"]
    macd_summary = analysis["macd_state"]["summary_zh"]
    res_zones = analysis["resistance_zones"]
    sup_zones = analysis["support_zones"]
    high = analysis["high"]
    low = analysis["low"]
    pwh = analysis["prev_week_high"]
    pwl = analysis["prev_week_low"]

    if below_emas and above_emas:
        ema_desc = f"收市高於 {'、'.join(above_emas)}，但仍受制於 {'、'.join(below_emas)}。"
    elif below_emas:
        ema_desc = f"收市仍低於 {'、'.join(below_emas)}，短線結構偏弱。"
    else:
        ema_desc = "收市企穩於全組主要 EMA（10/20/50/200）上方，多頭結構維持完整。"
    trend_line = f"• **趨勢判讀**：{ema_desc}{macd_summary}。"

    if res_zones:
        r1 = res_zones[0]
        r1_tags = "／".join(r1["sources"][:2])
        up_parts = [f"先看能否收復 **{r1['text']}**（{r1_tags}）"]
        emas_above = sorted(
            [(name, val) for name, val in [("EMA10", ema10), ("EMA20", ema20), ("EMA50", ema50), ("EMA200", ema200)] if val > r1["mid"]],
            key=lambda x: x[1],
        )
        if emas_above:
            n1, v1 = emas_above[0]
            up_parts.append(f"回踩守穩後再觀察 **{v1:.2f}**（{n1}）")
        if len(res_zones) >= 2:
            r2 = res_zones[1]
            up_parts.append(f"進一步阻力位於 **{r2['text']}**")
        elif pwh > r1["mid"]:
            up_parts.append(f"上方前週高位為 **{pwh:.2f}**")
        up_line = (
            f"• **向上觀察**：{'，'.join(up_parts)}。"
            f"若突破後未能企穩並跌回 **{r1['text']}** 下方，反彈情境便轉弱。"
        )
    else:
        up_line = (
            f"• **向上觀察**：現價處於近月高位附近，先留意能否企穩 **{high:.2f}**（當日高位）上方，"
            f"若放量突破可順勢延伸，跌回 **{ema10:.2f}**（EMA10）下方則轉為整固。"
        )

    if sup_zones:
        s1 = sup_zones[0]
        s1_tags = "／".join(s1["sources"][:2])
        reclaim_lvl = res_zones[0]["text"] if res_zones else f"{high:.2f}"
        next_s = f"，再往下留意 **{sup_zones[1]['text']}**" if len(sup_zones) >= 2 else ""
        down_line = (
            f"• **向下觀察**：**{s1['text']}**（{s1_tags}）為首要候選支持{next_s}。"
            f"若收市跌穿且反彈受阻，短線弱勢延續風險增加；若重新站回 **{reclaim_lvl}** 並守穩，則削弱跌破延續的判斷。"
        )
    else:
        down_line = (
            f"• **向下觀察**：留意 **{low:.2f}**（當日低位）及上週低位 **{pwl:.2f}** 支持。"
            f"若收市失守 **{ema20:.2f}**（EMA20），短線需防回測更低區間。"
        )

    return "\n".join([trend_line, up_line, down_line])


def _build_llm_report(llm: LLMClient, analysis: dict[str, Any]) -> str | None:
    if not llm.is_available:
        return None

    facts = {
        "ticker": analysis["ticker"],
        "date": analysis["date"],
        "close": analysis["close"],
        "change": analysis["change"],
        "change_pct": analysis["change_pct"],
        "high": analysis["high"],
        "low": analysis["low"],
        "prev_week_high": analysis["prev_week_high"],
        "prev_week_low": analysis["prev_week_low"],
        "ema10": analysis["ema10"],
        "ema20": analysis["ema20"],
        "ema50": analysis["ema50"],
        "ema200": analysis["ema200"],
        "below_emas": analysis["below_emas"],
        "above_emas": analysis["above_emas"],
        "macd_exact_description": analysis["macd_state"]["summary_zh"],
        "resistance_zones": analysis["resistance_zones"],
        "support_zones": analysis["support_zones"],
    }

    system_prompt = (
        "你係專業美股及港股技術分析師，負責撰寫 Discord 每日／每週指數交易觀察。\n"
        "嚴格規則：\n"
        "1. 使用繁體中文，只輸出以下 3 點（每點一段）：\n"
        "   • **趨勢判讀**：結合收市相對於 EMA 的位置，以及原封不動準確表達 macd_exact_description 的狀態（例如動能柱收窄不等於死叉，絕對唔可以將收窄寫成已經死叉）。\n"
        "   • **向上觀察**：只可使用 JSON 內嘅 resistance_zones、EMA、當日／上週高位數值，講清楚突破及失效條件。\n"
        "   • **向下觀察**：只可使用 JSON 內嘅 support_zones、EMA、當日／上週低位數值，講清楚失守及否定條件。\n"
        "2. 禁止編造任何 JSON 以外嘅價格、新聞或基本面原因。\n"
        "3. 用 `**粗體**` 標註關鍵價位，整體簡潔專業，唔好加其他標題或免責聲明。"
    )
    user_prompt = f"TECHNICAL_FACTS:\n{json.dumps(facts, ensure_ascii=False)}"
    return llm.generate(system_prompt=system_prompt, user_prompt=user_prompt, temperature=0.15, max_tokens=1000)


def run_index(
    config: Config,
    *,
    dry_run: bool = False,
    force: bool = False,
    mode: str | None = None,
) -> dict[str, Any]:
    """Run technical analysis on US indices (SPY, QQQ, DIA) and post to #index (^HSI & 3033.HK moved to hk-market-brief-bot)."""
    tickers = config.index_tickers or ("SPY", "QQQ", "DIA")
    report_mode = (mode or config.index_mode).lower()
    mode_label = "每週交易觀察" if report_mode == "weekly" else "每日交易觀察"

    job_out = Path(config.output_dir) / "index"
    job_out.mkdir(parents=True, exist_ok=True)
    llm = LLMClient(config)
    client = DiscordClient(
        config.webhooks_index,
        dry_run=dry_run,
        output_dir=config.output_dir,
        job_name="index",
        username="Alert",
    )

    # Step 1: Fetch OHLCV & render charts sequentially (matplotlib is not thread-safe)
    analyzed: list[tuple[str, dict[str, Any], Path, str]] = []
    for idx, ticker in enumerate(tickers):
        if idx == 0:
            df, should_run, reason = fetch_fresh_reference_bar(
                lambda t=ticker: fetch_single_history(t, period="24mo"),
                force=force,
            )
            if not should_run:
                logger.info("Skipping index: %s", reason)
                return {"skipped": True, "reason": reason}
        else:
            df = fetch_single_history(ticker, period="24mo")

        analysis = build_usindex_analysis(df, ticker=ticker, display_bars=125)
        chart_name = _safe_chart_name(ticker)
        chart_path = render_candlestick_chart(
            analysis["df_with_indicators"],
            ticker=ticker,
            company_name=INDEX_NAMES.get(ticker, ticker),
            out_path=job_out / chart_name,
            display_bars=125,
            overlays=analysis["overlays"],
        )
        analyzed.append((ticker, analysis, chart_path, chart_name))

    # Step 2: Generate LLM reports concurrently (fast even for 5 indices)
    def _gen_text(item: tuple[str, dict[str, Any], Path, str]) -> tuple[str, str]:
        _, analysis, _, _ = item
        txt = _build_llm_report(llm, analysis)
        model_footer = format_generation_footer(llm, used_llm=bool(txt))
        return (txt or _build_deterministic_report(analysis), model_footer)

    with ThreadPoolExecutor(max_workers=min(3, max(1, len(analyzed)))) as pool:
        results = list(pool.map(_gen_text, analyzed))

    # Step 3: Send all messages back-to-back in configured order
    reports: list[dict[str, Any]] = []
    for idx, ((ticker, analysis, chart_path, chart_name), (report_text, model_footer)) in enumerate(
        zip(analyzed, results)
    ):
        trendline = analysis.get("trendline")
        base_footer = (
            trendline["footer_zh"]
            if trendline
            else "水平點線為程式自動識別之候選支持／阻力與關鍵 EMA 參考。"
        )
        footer_text = f"{base_footer} ｜ {model_footer}"
        display_title = DISPLAY_TITLES.get(ticker, ticker)
        close_market_label = "港股收市" if _is_hk_ticker(ticker) else "美股收市"
        header = (
            f"**{display_title}｜{mode_label}**\n"
            f"{analysis['date']} {close_market_label}\n"
            f"收市 **{analysis['close']:,.2f} ({analysis['change_pct']:+.2f}%)** "
            f"｜高位 **{analysis['high']:,.2f}** ｜低位 **{analysis['low']:,.2f}**"
        )
        embed = {
            "title": "🔍 交易觀察",
            "description": report_text[:4000],
            "color": 0x475569,
            "image": {"url": f"attachment://{chart_name}"},
            "footer": {"text": footer_text},
        }
        result = client.send(
            content=header,
            embeds=[embed],
            attachments=[chart_path],
        )
        reports.append(
            {
                "ticker": ticker,
                "trade_date": analysis["date"],
                "close": analysis["close"],
                "chart": str(chart_path),
                "discord_result": result,
            }
        )
        if not dry_run and idx < len(analyzed) - 1:
            time.sleep(1.0)

    return {
        "skipped": False,
        "mode": report_mode,
        "tickers": list(tickers),
        "reports": reports,
    }
