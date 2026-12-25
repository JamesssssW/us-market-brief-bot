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
from src.llm_client import LLMClient, format_generation_footer
from src.utils.market_calendar import fetch_fresh_reference_bar

logger = logging.getLogger(__name__)


def _futu_us_url(ticker: str) -> str:
    """Build Futu HK US-stock quote URL (converting '-' to '.', e.g., BRK-B -> BRK.B)."""
    futu_sym = ticker.strip().upper().replace("-", ".")
    return f"https://www.futunn.com/hk/stock/{futu_sym}-US"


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
            "sector": c.sector,
            "setup_type": c.setup_type,
            "alignment_age": c.alignment_age,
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
        "For each ticker in the JSON array, write ONE crisp sentence (<= 16 words, no ticker prefix) "
        "matching the exact style of:\n"
        "- 'Fresh MA convergence into full bullish stack (day 5); tight 10/20/50 EMA coil.'\n"
        "- 'Early 10/20/50/200 EMA alignment (day 3) emerging from a 2.6% convergence band.'\n"
        "- 'First pullback into the 10EMA on lighter volume (day 14 of stack).'\n"
        "- 'First pullback into the rising 20EMA on lighter volume; uptrend intact.'\n"
        "Return ONLY valid JSON mapping ticker -> 1-sentence note. Do not invent dates, days, or prices."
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
    "ma_convergence": "均線匯合剛多頭",
    "first_pullback": "多頭後首次回調",
}


def _build_criteria_summary_embed(
    *,
    trade_date: str,
    universe_size: int,
    min_rs: int,
    candidates: list[ScreenerCandidate],
) -> dict[str, Any]:
    stock_min_rs = max(40, min_rs - 20)
    etf_min_rs = max(35, stock_min_rs - 5)
    picks_lines = [
        f"・[{c.ticker}]({_futu_us_url(c.ticker)})（{c.sector or '未分類'}）— "
        f"{SETUP_LABELS_ZH.get(c.setup_type, c.setup_type)}（多頭第 {c.alignment_age} 日）"
        for c in candidates
    ]
    desc = "\n".join(
        [
            f"**掃描範圍**：S&P 500 + Nasdaq-100 + 羅素 2000 + 熱門 AI 股 + 大小板塊 ETF（共 {universe_size:,} 隻）",
            "",
            "**選股條件（起漲段防追高版）**",
            "・**流動性**：股價 ≥ $15、20 日均量 ≥ 30 萬股、日均成交額 ≥ $1,500 萬",
            f"・**強弱門檻**：IBD RS ≥ {stock_min_rs}（ETF ≥ {etf_min_rs}），預篩優先揀均線最收斂、乖離最低之早期股",
            "・**全域防追高**：收市 ≤ `EMA50` +10%、≤ `EMA200` +25%；1M ≤ 18%、3M ≤ 32%、6M ≤ 50%",
            "・**均線匯合剛多頭**：完整多頭排列維持 1–12 日，近 25 日 10/20/50EMA 收斂 ≤ 3.8%（`EMA50` ≤ +8.5%、`EMA200` ≤ +22%、1M ≤ 16%、3M ≤ 30%、6M ≤ 45%、收市 ≥ `10EMA`×0.99、單日跌幅 ≤ 2.5%）",
            "・**多頭後首次回調**：多頭第 4–40 日（`EMA50` 向上，允許近 2 日回踩 20EMA 時 `10EMA` 微跌至 `20EMA`×0.995），之前無完整回調反彈循環，今日縮量回踩 `10EMA / 20EMA`（單日跌幅 ≤ 4.5%）",
            "",
            f"**今日入選（{len(candidates)} 隻，A→Z）**",
            *picks_lines,
        ]
    )
    return {
        "title": f"📋 Watchlist 選股條件與名單 ｜ {trade_date}",
        "description": desc[:4000],
        "color": 0x22C55E,
    }


def _format_candidate_message(
    cand: ScreenerCandidate,
    note: str,
    sr_info: dict[str, Any],
) -> str:
    sr_tags: list[str] = []
    if sr_info.get("resistance"):
        sr_tags.append(f"R `{sr_info['resistance']}`")
    if sr_info.get("support"):
        sr_tags.append(f"S `{sr_info['support']}`")
    sr_suffix = f" ｜ {' / '.join(sr_tags)}" if sr_tags else ""
    setup_zh = SETUP_LABELS_ZH.get(cand.setup_type, cand.setup_type)
    url = _futu_us_url(cand.ticker)
    meta = f"{cand.company_name}｜{cand.sector}" if cand.sector else cand.company_name
    return f"**[{cand.ticker}](<{url}>)**（{meta}）— `{setup_zh}`：{note}{sr_suffix}"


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
    sector_map: dict[str, str] | None = None
    scanned_universe_size = len(universe)
    if prefilter is not None:
        fetch_tickers, precomputed_rs, universe, sector_map = prefilter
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
        sector_map=sector_map,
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
    summary_embed["footer"] = {"text": format_generation_footer(llm, used_llm=bool(refined_notes))}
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
        chart_company_name = f"{cand.company_name}（{cand.sector}）" if cand.sector else cand.company_name
        chart_path = render_candlestick_chart(
            cand.df_with_indicators,
            ticker=cand.ticker,
            company_name=chart_company_name,
            out_path=job_out / f"{cand.ticker}.png",
            display_bars=125,
            overlays=sr_info["overlays"],
        )
        message_text = _format_candidate_message(cand, note, sr_info)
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
