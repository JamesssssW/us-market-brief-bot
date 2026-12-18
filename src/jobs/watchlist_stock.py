"""Job 2: #watchlist-stock (S&P 500 + Nasdaq-100 + Hot AI Stocks screener)."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from src.analysis.screener import ScreenerCandidate, screen_watchlist
from src.analysis.technicals import build_stock_sr_overlays
from src.charts.candlestick import render_candlestick_chart
from src.config import Config
from src.data.market_data import fetch_batch_history, fetch_single_history
from src.data.tv_scanner import prefilter_universe_via_tv
from src.data.universe import build_universe
from src.discord_client import DiscordClient
from src.llm_client import LLMClient
from src.utils.market_calendar import fetch_fresh_reference_bar

logger = logging.getLogger(__name__)


def _refine_notes_with_llm(
    llm: LLMClient,
    candidates: list[ScreenerCandidate],
) -> dict[str, str]:
    """Optionally polish 1-line English technical alerts in a single batched LLM call."""
    if not llm.is_available or not candidates:
        return {}

    payload = [
        {
            "ticker": c.ticker,
            "setup_type": c.setup_type,
            "close": c.close,
            "change_pct": c.change_pct,
            "ema10": c.ema10,
            "ema20": c.ema20,
            "ema50": c.ema50,
            "ema200": c.ema200,
            "vol_ratio_ma20": c.vol_ratio_ma20,
            "vol_ratio_prev": c.vol_ratio_prev,
            "recent_high_date": c.high_date_md,
            "base_note": c.default_note,
        }
        for c in candidates
    ]
    system_prompt = (
        "You are a concise US momentum equity trader writing 1-line technical scan alerts.\n"
        "For each ticker in the JSON array, write ONE crisp sentence (<= 15 words, no ticker prefix) "
        "matching the exact style of:\n"
        "- 'sitting on the 10EMA on lighter volume.'\n"
        "- 'Pullback into the 10EMA on lighter volume.'\n"
        "- 'Pullback from the 12/7 high on lighter volume; 10/20/50 EMA still stacked.'\n"
        "- 'Breakout above 20-day high on 1.8x average volume; 10/20/50 EMA stacked.'\n"
        "Return ONLY valid JSON mapping ticker -> 1-sentence note. Do not invent dates or prices."
    )
    raw = llm.generate(
        system_prompt=system_prompt,
        user_prompt=json.dumps(payload, ensure_ascii=False),
        temperature=0.15,
        max_tokens=800,
    )
    if not raw:
        return {}

    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return {str(k).upper(): str(v).strip() for k, v in parsed.items() if str(v).strip()}
    except ValueError:
        logger.warning("Could not parse LLM watchlist notes JSON; using deterministic notes.")
    return {}


SETUP_LABELS_ZH = {
    "pullback_10ema": "10EMA回踩",
    "pullback_20ema": "20EMA回踩",
    "pullback_50ema": "50EMA回踩",
    "pullback_high": "高位縮量回調",
    "breakout": "放量突破",
}


def _build_criteria_summary_embed(
    *,
    trade_date: str,
    universe_size: int,
    min_rs: int,
    candidates: list[ScreenerCandidate],
) -> dict[str, Any]:
    picks_line = "、".join(
        f"`{c.ticker}` ({SETUP_LABELS_ZH.get(c.setup_type, c.setup_type)})"
        for c in candidates
    )
    desc = "\n".join(
        [
            f"**掃描範圍**：S&P 500 + Nasdaq-100 + 羅素 2000 + 熱門 AI 股 + 大小板塊 ETF（共 {universe_size:,} 隻）",
            "",
            "**選股條件（防追高版）**",
            "・**流動性**：股價 ≥ $15、20 日均量 ≥ 30 萬股、日均成交額 ≥ $1,500 萬",
            f"・**趨勢與強弱**：多頭排列（`EMA20 > EMA50 > EMA200` 且 `EMA50` 向上）、IBD RS ≥ {min_rs}（ETF ≥ {max(50, min_rs - 15)}）",
            "・**防追高上限**：收市 ≤ `EMA50` +12%、≤ `EMA200` +35%；近 1 個月升幅 ≤ 22%、近 3 個月 ≤ 45%",
            "・**入場形態**：縮量回踩 `10EMA / 20EMA / 50EMA`、近 10 日高位縮量回調（1.5%–7.5%），或未過熱之放量突破 20 日高位（≥1.3x 均量）",
            "",
            f"**今日入選（{len(candidates)} 隻，A→Z）**：{picks_line}",
        ]
    )
    return {
        "title": f"📋 Watchlist 選股條件與名單 ｜ {trade_date}",
        "description": desc[:4000],
        "color": 0x22C55E,
    }


def run_watchlist(
    config: Config,
    *,
    dry_run: bool = False,
    force: bool = False,
    max_stocks: int | None = None,
) -> dict[str, Any]:
    """Scan S&P 500 + Nasdaq-100 + Hot AI + Russell 2000 + ETFs and post charts alphabetically."""
    spy_df, should_run, reason = fetch_fresh_reference_bar(
        lambda: fetch_single_history("SPY", period="1mo"),
        force=force,
    )
    if not should_run:
        logger.info("Skipping watchlist: %s", reason)
        return {"skipped": True, "reason": reason}
    latest_bar = spy_df.index[-1]

    trade_date = latest_bar.strftime("%Y-%m-%d")
    universe = build_universe()
    logger.info(
        "Scanning universe (%d base SP500/NDX/Hot-AI/ETF + TradingView Russell 2000)...",
        len(universe),
    )

    prefilter = prefilter_universe_via_tv(universe, min_rs=config.watchlist_min_rs)
    precomputed_rs: dict[str, int] | None = None
    scanned_universe_size = len(universe)
    if prefilter is not None:
        fetch_tickers, precomputed_rs, universe = prefilter
        scanned_universe_size = max(len(universe), len(precomputed_rs))
    else:
        fetch_tickers = list(universe.keys())

    hist_map = fetch_batch_history(fetch_tickers, period="2y")
    cap = max_stocks if max_stocks is not None else config.watchlist_max_stocks
    candidates = screen_watchlist(
        hist_map,
        universe,
        min_rs=config.watchlist_min_rs,
        include_breakouts=config.watchlist_include_breakouts,
        max_stocks=cap,
        precomputed_rs_ranks=precomputed_rs,
    )

    if not candidates:
        logger.info("No stocks matched watchlist criteria on %s.", trade_date)
        return {
            "skipped": False,
            "trade_date": trade_date,
            "universe_size": scanned_universe_size,
            "matched": 0,
            "tickers": [],
        }

    llm = LLMClient(config)
    refined_notes = _refine_notes_with_llm(llm, candidates)

    job_out = Path(config.output_dir) / "watchlist"
    job_out.mkdir(parents=True, exist_ok=True)
    client = DiscordClient(
        config.webhooks_watchlist,
        dry_run=dry_run,
        output_dir=config.output_dir,
        job_name="watchlist",
        username="Alert",
    )

    # Send screening criteria & matched list summary card first
    summary_embed = _build_criteria_summary_embed(
        trade_date=trade_date,
        universe_size=scanned_universe_size,
        min_rs=config.watchlist_min_rs,
        candidates=candidates,
    )
    client.send(embeds=[summary_embed])
    if not dry_run:
        time.sleep(0.8)

    sent_tickers: list[str] = []
    for idx, cand in enumerate(candidates):
        note = refined_notes.get(cand.ticker, cand.default_note)
        # Strip accidental duplicate ticker prefix if LLM included it
        if note.upper().startswith(f"{cand.ticker} -"):
            note = note[len(cand.ticker) + 3 :].strip()
        elif note.upper().startswith(f"{cand.ticker} "):
            note = note[len(cand.ticker) + 1 :].strip()

        sr_info = build_stock_sr_overlays(cand.df_with_indicators, display_bars=125)
        chart_path = render_candlestick_chart(
            cand.df_with_indicators,
            ticker=cand.ticker,
            company_name=cand.company_name,
            out_path=job_out / f"{cand.ticker}.png",
            display_bars=125,
            overlays=sr_info["overlays"],
        )
        sr_tags: list[str] = []
        if sr_info["resistance"]:
            sr_tags.append(f"R `{sr_info['resistance']}`")
        if sr_info["support"]:
            sr_tags.append(f"S `{sr_info['support']}`")
        sr_suffix = f" ｜ {' / '.join(sr_tags)}" if sr_tags else ""
        message_text = f"{cand.ticker} - {note}{sr_suffix}"
        client.send(content=message_text, attachments=[chart_path])
        sent_tickers.append(cand.ticker)

        if not dry_run and idx < len(candidates) - 1:
            time.sleep(1.0)

    return {
        "skipped": False,
        "trade_date": trade_date,
        "universe_size": scanned_universe_size,
        "downloaded": len(hist_map),
        "matched": len(sent_tickers),
        "tickers": sent_tickers,
    }
