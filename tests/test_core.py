"""Unit tests for technical analysis, screener, charts, and dry-run Discord client."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.analysis.screener import screen_watchlist
from src.analysis.technicals import add_indicators, build_usindex_analysis, classify_macd_state
from src.charts.candlestick import render_candlestick_chart
from src.charts.fear_greed_chart import render_fear_greed_chart
from src.data.fear_greed import FearGreedData
from src.discord_client import DiscordClient


def _make_synthetic_ohlcv(
    closes: np.ndarray,
    *,
    volumes: np.ndarray | None = None,
    start: str = "2025-06-01",
) -> pd.DataFrame:
    dates = pd.bdate_range(start=start, periods=len(closes))
    opens = np.concatenate([[closes[0] * 0.998], closes[:-1]])
    highs = np.maximum(opens, closes) * 1.008
    lows = np.minimum(opens, closes) * 0.992
    if volumes is None:
        volumes = np.full(len(closes), 2_000_000.0)
    return pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": volumes,
        },
        index=dates,
    )


def test_macd_narrowing_not_death_cross() -> None:
    # Construct a dataframe where MACD < 0, MACD > Signal, and Histogram narrows positively
    df = _make_synthetic_ohlcv(np.linspace(100, 120, 40))
    ind = add_indicators(df)
    ind.iloc[-2, ind.columns.get_loc("MACD")] = -1.20
    ind.iloc[-2, ind.columns.get_loc("MACD_Signal")] = -3.30
    ind.iloc[-2, ind.columns.get_loc("MACD_Hist")] = 2.10
    ind.iloc[-1, ind.columns.get_loc("MACD")] = -1.50
    ind.iloc[-1, ind.columns.get_loc("MACD_Signal")] = -2.86
    ind.iloc[-1, ind.columns.get_loc("MACD_Hist")] = 1.36

    state = classify_macd_state(ind)
    assert state["is_above_zero"] is False
    assert state["is_above_signal"] is True
    assert state["crossed_down"] is False
    assert state["hist_narrowing_above_zero"] is True
    assert "並非已出現死叉" in state["summary_zh"]


def test_usindex_analysis_trendline_and_chart(tmp_path: Path) -> None:
    # Create 280 business days with an uptrend followed by a lower-high pullback
    n = 280
    base = np.linspace(550.0, 705.0, n)
    base[-65:] = 700.0
    # Inject two descending swing highs inside the displayed window (last 125 bars)
    p1 = n - 55
    p2 = n - 20
    base[p1 - 3 : p1 + 4] += np.array([6, 14, 22, 32, 20, 11, 5])
    base[p2 - 3 : p2 + 4] += np.array([4, 9, 14, 20, 12, 6, 3])
    df = _make_synthetic_ohlcv(base)

    analysis = build_usindex_analysis(df, ticker="SPY", display_bars=125)
    assert analysis["ticker"] == "SPY"
    assert analysis["trendline"] is not None
    assert analysis["trendline"]["kind"] == "descending_high"
    assert len(analysis["resistance_zones"]) >= 1
    assert len(analysis["support_zones"]) >= 1

    chart_path = render_candlestick_chart(
        analysis["df_with_indicators"],
        ticker="SPY",
        company_name="SPDR S&P 500 ETF Trust",
        out_path=tmp_path / "spy_chart.png",
        display_bars=125,
        overlays=analysis["overlays"],
    )
    assert chart_path.exists()
    assert chart_path.stat().st_size > 10_000


def test_screener_pullback_and_alphabetical_order() -> None:
    # Strong steady uptrend followed by a mild 1-day pullback touching EMA10 on lighter volume
    n = 260
    up = np.linspace(100.0, 180.0, n)
    up[-1] = up[-2] * 0.992  # gentle pullback into EMA10
    vols = np.full(n, 2_500_000.0)
    vols[-1] = 1_200_000.0  # lighter volume

    df_strong = _make_synthetic_ohlcv(up, volumes=vols)
    # Weak downtrend stock that should be filtered out
    df_weak = _make_synthetic_ohlcv(np.linspace(180.0, 95.0, n), volumes=vols)

    universe_dfs = {
        "ZZZ": df_strong.copy(),
        "AAA": df_strong.copy(),
        "WEAK": df_weak,
        "MMM": df_strong.copy(),
    }
    names = {k: f"{k} Corp." for k in universe_dfs}

    picks = screen_watchlist(universe_dfs, names, min_rs=1, max_stocks=10)
    tickers = [p.ticker for p in picks]
    assert "WEAK" not in tickers
    assert tickers == sorted(tickers)
    assert len(tickers) >= 1


def test_fear_greed_chart_and_discord_dry_run(tmp_path: Path) -> None:
    fg = FearGreedData(
        score=29.1,
        score_int=29,
        rating_en="FEAR",
        rating_zh="恐懼",
        raw_change=-1.9,
        previous_close=31.0,
        previous_close_int=30,
        previous_1_week=43.0,
        previous_1_week_int=43,
        previous_1_week_zh="恐懼",
        previous_1_month=31.0,
        previous_1_month_int=31,
        previous_1_month_zh="恐懼",
        previous_1_year=40.0,
        previous_1_year_int=40,
        previous_1_year_zh="恐懼",
        timestamp_et="2026-12-09 17:10:18 ET",
    )
    out = render_fear_greed_chart(fg, out_path=tmp_path / "fg.png")
    assert out.exists()
    assert out.stat().st_size > 10_000

    client = DiscordClient("", dry_run=True, output_dir=tmp_path, job_name="daily_brief")
    res = client.send(
        content="Test brief",
        embeds=[{"title": "Test", "image": {"url": "attachment://fg.png"}}],
        attachments=[out],
    )
    assert (tmp_path / "daily_brief" / "payload_01.json").exists()
    assert (tmp_path / "daily_brief" / "fg.png").exists()
    assert res["payload"]["content"] == "Test brief"


def test_parse_yahoo_chart_json_split_adj_and_precomputed_rs() -> None:
    from src.data.market_data import _parse_yahoo_chart_json

    payload = {
        "chart": {
            "result": [
                {
                    "timestamp": [1765549800, 1765809000],  # 2025-12-12 14:30 UTC, 2025-12-15 14:30 UTC
                    "indicators": {
                        "quote": [
                            {
                                "open": [200.0, 100.0],
                                "high": [204.0, 102.0],
                                "low": [198.0, 99.0],
                                "close": [202.0, 101.0],
                                "volume": [1000, 2000],
                            }
                        ],
                        "adjclose": [{"adjclose": [101.0, 101.0]}],
                    },
                }
            ]
        }
    }
    df = _parse_yahoo_chart_json(payload)
    assert len(df) == 2
    assert df.index[0].strftime("%Y-%m-%d") == "2025-12-12"
    assert abs(df.iloc[0]["Close"] - 101.0) < 1e-6
    assert abs(df.iloc[0]["Open"] - 100.0) < 1e-6

    n = 260
    up = np.linspace(100.0, 180.0, n)
    up[-1] = up[-2] * 0.992
    vols = np.full(n, 2_500_000.0)
    vols[-1] = 1_200_000.0
    df_strong = _make_synthetic_ohlcv(up, volumes=vols)

    picks = screen_watchlist(
        {"NVDA": df_strong},
        {"NVDA": "NVIDIA"},
        min_rs=80,
        precomputed_rs_ranks={"NVDA": 92},
    )
    assert len(picks) == 1
    assert picks[0].rs_rank == 92


def test_cross_asset_and_sectors_embed() -> None:
    from src.data.market_data import TickerSnapshot
    from src.jobs.daily_brief import _format_cross_asset_and_sectors_embed

    def _snap(sym: str, name: str, close: float, pct: float, chg: float = 1.0) -> TickerSnapshot:
        return TickerSnapshot(
            ticker=sym,
            name=name,
            date="2026-12-15",
            close=close,
            prev_close=close - chg,
            change=chg,
            change_pct=pct,
            high=close + 1,
            low=close - 1,
            intraday_low_pct=-0.5,
            intraday_low_pts=-0.5,
            wtd_pct=pct,
            prev_week_close_date="2026-12-11",
        )

    snaps = {
        "TLT": _snap("TLT", "20年+美債 ETF (TLT)", 81.50, 0.45),
        "^TNX": _snap("^TNX", "10年期美債孳息", 4.831, -0.58, chg=-0.028),
        "DX-Y.NYB": _snap("DX-Y.NYB", "美元指數 (DXY)", 106.57, 0.12),
        "GC=F": _snap("GC=F", "黃金期貨 (Gold)", 3643.3, 1.15),
        "GLD": _snap("GLD", "黃金 ETF (GLD)", 332.10, 1.10),
        "BTC-USD": _snap("BTC-USD", "比特幣 (BTC)", 42965.0, -2.35),
        "XLK": _snap("XLK", "科技 ETF (XLK)", 154.67, 1.20),
        "XLE": _snap("XLE", "能源 ETF (XLE)", 57.01, -0.80),
        "IWM": _snap("IWM", "羅素2000 ETF (IWM)", 257.32, 0.95),
        "SMH": _snap("SMH", "半導體 ETF (SMH)", 417.95, 1.85),
    }

    embed = _format_cross_asset_and_sectors_embed(snaps)
    desc = embed["description"]
    assert embed["title"] == "跨資產指標・大小板塊 ETF"
    assert len(desc) < 4000
    assert "TLT 81.50 (+0.45%)" in desc
    assert "黃金 3,643.3 (+1.15%) / GLD 332.10" in desc
    assert "BTC 42,965 (-2.35%)" in desc
    assert desc.index("XLK") < desc.index("XLE")
    assert desc.index("SMH") < desc.index("IWM")


def test_multi_webhook_dedup(tmp_path: Path) -> None:
    client = DiscordClient(
        ["https://discord.com/api/webhooks/1/a", "https://discord.com/api/webhooks/2/b", "https://discord.com/api/webhooks/1/a"],
        dry_run=True,
        output_dir=tmp_path,
        job_name="mirror_test",
    )
    assert len(client.webhook_urls) == 2
    res = client.send(content="Mirror test")
    assert res["webhook_targets"] == 2


def test_anti_chasing_filter_rejects_parabolic_stock() -> None:
    n = 260
    # Steady moderate uptrend (passes anti-chasing filter)
    steady = np.linspace(100.0, 128.0, n)
    steady[-1] = steady[-2] * 0.992
    # Parabolic rocket (+80% in last 30 days -> must be rejected!)
    rocket = np.linspace(100.0, 120.0, n)
    rocket[-30:] = np.linspace(120.0, 220.0, 30)
    rocket[-1] = rocket[-2] * 0.995
    vols = np.full(n, 2_500_000.0)
    vols[-1] = 1_200_000.0

    picks = screen_watchlist(
        {
            "STEADY": _make_synthetic_ohlcv(steady, volumes=vols),
            "ROCKET": _make_synthetic_ohlcv(rocket, volumes=vols),
        },
        {"STEADY": "Steady Co", "ROCKET": "Rocket Co"},
        min_rs=60,
        precomputed_rs_ranks={"STEADY": 80, "ROCKET": 99},
    )
    tickers = [p.ticker for p in picks]
    assert "STEADY" in tickers
    assert "ROCKET" not in tickers


def test_nyse_holiday_calendar() -> None:
    from datetime import date
    from src.utils.market_calendar import is_nyse_holiday

    assert is_nyse_holiday(date(2026, 12, 25)) is True   # Christmas
    assert is_nyse_holiday(date(2026, 11, 26)) is True   # Thanksgiving
    assert is_nyse_holiday(date(2026, 4, 3)) is True     # Good Friday 2026
    assert is_nyse_holiday(date(2026, 12, 17)) is False  # Regular Thursday


def test_fetch_fresh_reference_bar_retries_and_holiday_skip() -> None:
    from datetime import datetime
    from src.utils.market_calendar import US_EASTERN, fetch_fresh_reference_bar

    stale_df = _make_synthetic_ohlcv(np.linspace(100, 110, 5), start="2026-12-10")  # ends 2026-12-16
    fresh_df = _make_synthetic_ohlcv(np.linspace(100, 111, 6), start="2026-12-10")  # ends 2026-12-17

    calls = {"n": 0}
    sleeps: list[float] = []

    def fetcher() -> pd.DataFrame:
        calls["n"] += 1
        return stale_df if calls["n"] < 3 else fresh_df

    now_after_close = datetime(2026, 12, 17, 17, 10, tzinfo=US_EASTERN)
    df, should_run, reason = fetch_fresh_reference_bar(
        fetcher,
        force=False,
        max_retries=3,
        wait_seconds=120.0,
        now_et=now_after_close,
        sleep_fn=sleeps.append,
    )
    assert should_run is True
    assert "2026-12-17" in reason
    assert calls["n"] == 3
    assert sleeps == [120.0, 120.0]
    assert df.index[-1].strftime("%Y-%m-%d") == "2026-12-17"

    # On NYSE holiday, skip immediately without sleeping
    holiday_sleeps: list[float] = []
    holiday_now = datetime(2026, 12, 25, 17, 10, tzinfo=US_EASTERN)
    _, holiday_run, _ = fetch_fresh_reference_bar(
        lambda: stale_df,
        force=False,
        now_et=holiday_now,
        sleep_fn=holiday_sleeps.append,
    )
    assert holiday_run is False
    assert holiday_sleeps == []


def test_fallback_routing_and_jin10_calendar_embed() -> None:
    from src.data.market_data import _is_us_equity_or_etf
    from src.jobs.daily_brief import _format_cross_asset_and_sectors_embed

    assert _is_us_equity_or_etf("SPY") is True
    assert _is_us_equity_or_etf("BRK-B") is True
    assert _is_us_equity_or_etf("^HSI") is False
    assert _is_us_equity_or_etf("3033.HK") is False
    assert _is_us_equity_or_etf("GC=F") is False
    assert _is_us_equity_or_etf("BTC-USD") is False

    embed = _format_cross_asset_and_sectors_embed(
        {},
        calendar_events=[
            {
                "pub_time": "2026-12-18 21:30",
                "star": 4,
                "title": "美国11月核心PCE物价指数年率",
                "actual": "2.8%",
                "consensus": "2.9%",
                "previous": "2.8%",
            }
        ],
    )
    assert "近期重要經濟數據（金十日曆）" in embed["description"]
    assert "核心PCE" in embed["description"]
    assert "公佈 2.8%" in embed["description"]


def test_extended_movers_embeds_and_premarket_schedule() -> None:
    from datetime import datetime, timezone
    from src.data.extended_movers import build_movers_embed
    from src.utils.premarket_schedule import should_run_premarket_now

    sample_movers = {
        "session": "premarket",
        "filters": {"min_market_cap_usd": 5_000_000_000.0, "threshold_pct": 5.0},
        "gainers": [
            {
                "symbol": "DRI",
                "name": "Darden Restaurants",
                "change_pct": 6.0,
                "sector_zh": "餐飲",
                "news": [{"title": "Darden beats revenue estimates and raises full-year guidance"}],
            }
        ],
        "losers": [
            {
                "symbol": "MU",
                "name": "Micron Technology",
                "change_pct": -6.6,
                "sector_zh": "半導體",
                "news": [{"title": "Micron guidance disappoints on China demand concerns"}],
            }
        ],
    }

    pre_embed = build_movers_embed(session="premarket", movers_data=sample_movers, llm=None)
    assert "盤前異動股" in pre_embed["title"]
    assert "【盤前急升】> +5%" in pre_embed["description"]
    assert "[**DRI**](https://www.futunn.com/hk/stock/DRI-US)" in pre_embed["description"]
    assert "pre-market +6.0%" in pre_embed["description"]
    assert "【盤前急跌】< -5%" in pre_embed["description"]
    assert "[**MU**](https://www.futunn.com/hk/stock/MU-US)" in pre_embed["description"]

    post_embed = build_movers_embed(session="postmarket", movers_data=sample_movers, llm=None)
    assert "盤後異動股" in post_embed["title"]
    assert "【盤後急升】> +5%" in post_embed["description"]
    assert "after-hours +6.0%" in post_embed["description"]
    assert "【盤後急跌】< -5%" in post_embed["description"]

    # EST winter: 2026-12-18 14:00 UTC = 09:00 EST -> should run
    ok_winter, _ = should_run_premarket_now(datetime(2026, 12, 18, 14, 0, tzinfo=timezone.utc))
    assert ok_winter is True
    # EST winter: 2026-12-18 13:00 UTC = 08:00 EST -> skip (off-season slot)
    ok_off, _ = should_run_premarket_now(datetime(2026, 12, 18, 13, 0, tzinfo=timezone.utc))
    assert ok_off is False
    # EDT summer: 2026-07-15 13:00 UTC = 09:00 EDT -> should run
    ok_summer, _ = should_run_premarket_now(datetime(2026, 7, 15, 13, 0, tzinfo=timezone.utc))
    assert ok_summer is True
    # NYSE Christmas holiday: 2026-12-25 14:00 UTC -> skip
    ok_holiday, _ = should_run_premarket_now(datetime(2026, 12, 25, 14, 0, tzinfo=timezone.utc))
    assert ok_holiday is False







