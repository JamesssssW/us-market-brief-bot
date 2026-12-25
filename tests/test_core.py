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


def _make_ma_convergence_df(n: int = 260) -> pd.DataFrame:
    """Flat-to-tight base where EMA10/20/50 converge <= 3.8%, then enter full stack ~4 bars ago."""
    closes = np.full(n, 100.0)
    # Slight prior base drift so EMA200 sits gently below EMA50 without over-extending
    closes[:200] = np.linspace(92.0, 100.0, 200)
    # Tight 45-bar coil causing EMA10/20/50 convergence < 1.5%
    closes[200:248] = 100.0 + np.sin(np.linspace(0, 6 * np.pi, 48)) * 0.6
    # Gentle lift into fresh full bullish stack (EMA10 > EMA20 > EMA50 > EMA200) over last 12 bars
    closes[248:] = np.linspace(100.3, 104.8, n - 248)
    vols = np.full(n, 2_000_000.0)
    vols[-1] = 1_500_000.0
    return _make_synthetic_ohlcv(closes, volumes=vols)


def _make_first_pullback_df(n: int = 260) -> pd.DataFrame:
    """Early bullish stack (10–25 bars) rising cleanly, then pulling back to 10EMA on lighter volume."""
    closes = np.full(n, 100.0)
    closes[:215] = np.linspace(90.0, 100.0, 215)
    # Gentle coil so stack resets before breakout
    closes[215:238] = 99.6 + np.sin(np.linspace(0, 3 * np.pi, 23)) * 0.4
    # Smooth first leg up (no completed prior pullback-bounce cycle)
    closes[238:259] = np.linspace(100.5, 111.0, 21)
    # Today: gentle lighter-volume pullback touching 10EMA
    closes[259] = 108.4
    vols = np.full(n, 2_500_000.0)
    vols[-1] = 1_200_000.0
    return _make_synthetic_ohlcv(closes, volumes=vols)


def test_screener_convergence_and_alphabetical_order() -> None:
    df_conv = _make_ma_convergence_df()
    df_pb = _make_first_pullback_df()
    # Late-stage 260-day linear uptrend (stack age >> 40) must be rejected
    vols = np.full(260, 2_500_000.0)
    vols[-1] = 1_200_000.0
    df_late = _make_synthetic_ohlcv(np.linspace(100.0, 180.0, 260), volumes=vols)
    # Weak downtrend stock that should be filtered out
    df_weak = _make_synthetic_ohlcv(np.linspace(180.0, 95.0, 260), volumes=vols)

    universe_dfs = {
        "ZZZ": df_conv.copy(),
        "AAA": df_pb.copy(),
        "LATE": df_late,
        "WEAK": df_weak,
        "MMM": df_conv.copy(),
    }
    names = {k: f"{k} Corp." for k in universe_dfs}
    sectors = {
        "ZZZ": "科技軟件",
        "AAA": "電子／半導體",
        "MMM": "金融",
    }

    picks = screen_watchlist(
        universe_dfs,
        names,
        min_rs=60,
        max_stocks=10,
        precomputed_rs_ranks={"ZZZ": 70, "AAA": 75, "LATE": 95, "WEAK": 10, "MMM": 68},
        sector_map=sectors,
    )
    tickers = [p.ticker for p in picks]
    assert "WEAK" not in tickers
    assert "LATE" not in tickers
    assert tickers == sorted(tickers)
    assert set(tickers) == {"AAA", "MMM", "ZZZ"}

    by_ticker = {p.ticker: p for p in picks}
    assert by_ticker["MMM"].setup_type == "ma_convergence"
    assert 1 <= by_ticker["MMM"].alignment_age <= 12
    assert by_ticker["MMM"].sector == "金融"
    assert by_ticker["AAA"].setup_type == "first_pullback"
    assert by_ticker["AAA"].sector == "電子／半導體"


def test_screener_first_pullback_rejects_prior_cycle() -> None:
    from src.analysis.screener import _compute_alignment_ages, _count_prior_pullbacks

    n = 260
    closes = np.full(n, 100.0)
    closes[:200] = np.linspace(90.0, 100.0, 200)
    # Brief dip below EMA50 to reset alignment age before the 38-bar rally
    closes[200:224] = np.linspace(99.0, 96.5, 24)
    # First leg up
    closes[224:235] = np.linspace(100.0, 107.0, 11)
    # Completed prior pullback -> bounce cycle
    closes[235:239] = np.linspace(106.0, 102.5, 4)
    closes[239:251] = np.linspace(104.0, 111.0, 12)
    # Second pullback today
    closes[251:259] = np.linspace(111.0, 112.5, 8)
    closes[259] = 109.5
    vols = np.full(n, 2_500_000.0)
    vols[-1] = 1_200_000.0
    df_repeat = _make_synthetic_ohlcv(closes, volumes=vols)
    ind = add_indicators(df_repeat)
    _sa, soft_age = _compute_alignment_ages(
        ind["EMA10"].to_numpy(float),
        ind["EMA20"].to_numpy(float),
        ind["EMA50"].to_numpy(float),
        ind["EMA200"].to_numpy(float),
    )
    assert 4 <= soft_age <= 40
    assert (
        _count_prior_pullbacks(
            ind["Close"].to_numpy(float),
            ind["High"].to_numpy(float),
            ind["Low"].to_numpy(float),
            ind["EMA10"].to_numpy(float),
            soft_age,
        )
        >= 1
    )

    picks = screen_watchlist(
        {"REPEAT": df_repeat},
        {"REPEAT": "Repeat Corp."},
        min_rs=60,
        precomputed_rs_ranks={"REPEAT": 72},
    )
    assert picks == []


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

    df_conv = _make_ma_convergence_df()
    picks = screen_watchlist(
        {"NVDA": df_conv},
        {"NVDA": "NVIDIA"},
        min_rs=80,
        precomputed_rs_ranks={"NVDA": 92},
        sector_map={"NVDA": "電子／半導體"},
    )
    assert len(picks) == 1
    assert picks[0].rs_rank == 92
    assert picks[0].sector == "電子／半導體"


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
    steady_df = _make_ma_convergence_df(n)
    # Parabolic rocket (+80% in last 30 days -> must be rejected!)
    rocket = np.linspace(100.0, 120.0, n)
    rocket[-30:] = np.linspace(120.0, 220.0, 30)
    rocket[-1] = rocket[-2] * 0.995
    vols = np.full(n, 2_500_000.0)
    vols[-1] = 1_200_000.0

    picks = screen_watchlist(
        {
            "STEADY": steady_df,
            "ROCKET": _make_synthetic_ohlcv(rocket, volumes=vols),
        },
        {"STEADY": "Steady Co", "ROCKET": "Rocket Co"},
        min_rs=65,
        precomputed_rs_ranks={"STEADY": 48, "ROCKET": 99},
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


def test_tv_scanner_sector_map_and_early_ranking(monkeypatch) -> None:
    from src.data import tv_scanner

    assert "sector" in tv_scanner.TV_COLUMNS
    assert "industry" in tv_scanner.TV_COLUMNS
    assert "Perf.1M" in tv_scanner.TV_COLUMNS
    assert tv_scanner.translate_sector_zh("Technology Services") == "科技軟件"
    assert tv_scanner.translate_sector_zh("Electronic Technology") == "電子／半導體"
    assert tv_scanner.translate_sector_zh("Health Technology") == "醫療科技"
    assert tv_scanner.translate_sector_zh("Retail Trade") == "零售消費"
    assert tv_scanner.translate_sector_zh("Non-Energy Minerals") == "金屬原材料"
    assert tv_scanner.translate_sector_zh("Electronic Technology", is_etf=True) == "板塊 ETF"

    def _row(
        name: str,
        sector: str,
        close: float,
        e10: float,
        e20: float,
        e50: float,
        e200: float,
        p1m: float,
        p3m: float,
        p6m: float,
        py: float,
        avg_vol: float = 1_000_000.0,
    ) -> dict:
        rec = {
            "name": name,
            "description": f"{name} Inc",
            "sector": sector,
            "industry": "Software",
            "close": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "volume": avg_vol * 0.85,
            "average_volume_30d_calc": avg_vol,
            "EMA10": e10,
            "EMA20": e20,
            "EMA50": e50,
            "EMA200": e200,
            "Perf.1M": p1m,
            "Perf.3M": p3m,
            "Perf.6M": p6m,
            "Perf.Y": py,
        }
        return {"s": f"NASDAQ:{name}", "d": [rec[col] for col in tv_scanner.TV_COLUMNS]}

    # Build 55 filler rows so dedup >= 50, plus specific test tickers
    base_rows = [
        _row(f"F{i:02d}", "Finance", 50.0, 48.0, 47.0, 49.0, 52.0, -5.0, -10.0, -15.0, -20.0)
        for i in range(52)
    ]
    base_rows.extend(
        [
            # Tightly converged, low-extension early stock (moderate RS) -> should rank #1
            _row("EARLY", "Technology Services", 102.0, 101.2, 100.8, 100.0, 96.0, 4.0, 8.0, 12.0, 16.0),
            # High-RS more stretched stock (still within caps) -> should rank after EARLY
            _row("STRETCH", "Electronic Technology", 110.5, 108.0, 104.0, 100.0, 90.0, 18.0, 30.0, 45.0, 60.0),
            # Rejected: Perf.1M > 20%
            _row("HOT1M", "Technology Services", 105.0, 103.0, 101.0, 100.0, 95.0, 21.0, 22.0, 25.0, 30.0),
            # Rejected: close > EMA50 * 1.11
            _row("HOT50", "Health Technology", 112.0, 109.0, 105.0, 100.0, 92.0, 10.0, 15.0, 20.0, 25.0),
            # Rejected: EMA10 < EMA20 * 0.995
            _row("WEAK10", "Retail Trade", 101.0, 99.0, 100.0, 98.0, 94.0, 5.0, 10.0, 15.0, 20.0),
        ]
    )

    monkeypatch.setattr(tv_scanner, "_post_tv_scan", lambda payload, timeout=15: base_rows)
    res = tv_scanner.prefilter_universe_via_tv(
        {"EARLY": "Early Co", "STRETCH": "Stretch Co"},
        min_rs=65,
        include_russell2000=False,
        include_etfs=False,
        max_candidates=1,
    )
    assert res is not None
    selected, _rs, _names, sector_map = res
    assert selected == ["EARLY"]
    assert sector_map["EARLY"] == "科技軟件"
    assert sector_map["STRETCH"] == "電子／半導體"
    assert sector_map["HOT50"] == "醫療科技"
    assert sector_map["WEAK10"] == "零售消費"


def test_watchlist_futu_links_and_discord_formatting() -> None:
    from src.jobs.watchlist_stock import (
        _build_criteria_summary_embed,
        _format_candidate_message,
        _futu_us_url,
        _refine_notes_with_llm,
    )

    assert _futu_us_url("BRK-B") == "https://www.futunn.com/hk/stock/BRK.B-US"
    assert _futu_us_url("aapl") == "https://www.futunn.com/hk/stock/AAPL-US"

    picks = screen_watchlist(
        {"BRK-B": _make_ma_convergence_df()},
        {"BRK-B": "Berkshire Hathaway"},
        min_rs=65,
        precomputed_rs_ranks={"BRK-B": 70},
        sector_map={"BRK-B": "金融"},
    )
    assert len(picks) == 1
    cand = picks[0]

    embed = _build_criteria_summary_embed(
        trade_date="2026-12-21",
        universe_size=2500,
        min_rs=65,
        candidates=[cand],
    )
    assert "[BRK-B](https://www.futunn.com/hk/stock/BRK.B-US)（金融）— 均線匯合剛多頭" in embed["description"]
    assert f"多頭第 {cand.alignment_age} 日" in embed["description"]
    assert "均線匯合剛多頭" in embed["description"]
    assert "多頭後首次回調" in embed["description"]

    msg = _format_candidate_message(
        cand,
        "Fresh MA convergence into full bullish stack.",
        {"resistance": "108.50", "support": "101.20"},
    )
    assert msg == (
        "**[BRK-B](<https://www.futunn.com/hk/stock/BRK.B-US>)**"
        "（Berkshire Hathaway｜金融）— `均線匯合剛多頭`："
        "Fresh MA convergence into full bullish stack. ｜ R `108.50` / S `101.20`"
    )

    captured: dict[str, str] = {}

    class _FakeLLM:
        is_available = True

        def generate(self, *, system_prompt: str, user_prompt: str, **_kwargs):
            captured["system"] = system_prompt
            captured["user"] = user_prompt
            return '{"BRK-B": "Early 10/20/50/200 EMA alignment emerging from tight coil."}'

    refined = _refine_notes_with_llm(_FakeLLM(), [cand])
    assert "BRK-B" in refined
    assert "Fresh MA convergence" in captured["system"]
    assert "First pullback" in captured["system"]
    assert '"alignment_age"' in captured["user"]


def test_local_llm_priority_and_fallback_to_openrouter(monkeypatch) -> None:
    import requests as req_mod
    from types import SimpleNamespace
    from src.llm_client import LLMClient

    cfg = SimpleNamespace(
        llm_provider="openrouter",
        llm_model="",
        gemini_api_key="",
        openai_api_key="",
        openai_base_url="",
        openrouter_api_key="or-key",
        openrouter_model="openai/gpt-4o-mini",
        openrouter_fallback_model="google/gemini-2.5-flash-lite",
        anthropic_api_key="",
    )

    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "https://llm.example.com")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "qwen3.6")
    monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "cf-id")
    monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "cf-secret")
    monkeypatch.delenv("LOCAL_LLM_API_KEY", raising=False)

    calls: list[dict] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise req_mod.HTTPError(f"{self.status_code}")

        def json(self) -> dict:
            return self._payload

    def _ok_local(url: str, headers: dict, json: dict, timeout):
        calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        return _FakeResp(200, {"model": "qwen3.6", "choices": [{"message": {"content": "US_LOCAL_OK"}}]})

    monkeypatch.setattr(req_mod, "post", _ok_local)
    assert LLMClient(cfg).generate(system_prompt="sys", user_prompt="usr") == "US_LOCAL_OK"
    assert len(calls) == 1
    assert calls[0]["url"] == "https://llm.example.com/v1/chat/completions"
    assert calls[0]["headers"]["CF-Access-Client-Id"] == "cf-id"
    assert calls[0]["headers"]["CF-Access-Client-Secret"] == "cf-secret"
    assert calls[0]["timeout"] == (4.0, 300.0)

    urls: list[str] = []

    def _down_local(url: str, headers: dict, json: dict, timeout, stream=False):
        urls.append(url)
        if "llm.example.com" in url:
            raise req_mod.ConnectTimeout("PC powered off")
        if not json["model"].endswith(":free"):
            return _FakeResp(402, {})
        return _FakeResp(200, {"model": json["model"], "choices": [{"message": {"content": "US_FALLBACK_FREE"}}]})

    monkeypatch.setattr(req_mod, "post", _down_local)
    assert LLMClient(cfg).generate(system_prompt="sys", user_prompt="usr") == "US_FALLBACK_FREE"
    assert urls[0] == "https://llm.example.com/v1/chat/completions"
    assert "openrouter.ai" in urls[-1]


def test_llm_client_circuit_breakers_and_openrouter_skip(monkeypatch) -> None:
    import requests as req_mod
    from types import SimpleNamespace
    from src.llm_client import LLMClient

    cfg = SimpleNamespace(
        llm_provider="openai",
        llm_model="nvidia/nemotron-3.5-super-vl:free",
        gemini_api_key="",
        openai_api_key="oa-key",
        openai_base_url="https://openrouter.ai/api/v1",
        openrouter_api_key="or-key",
        openrouter_model="openai/gpt-4o-mini",
        openrouter_fallback_model="google/gemini-2.5-flash-lite",
        anthropic_api_key="",
    )

    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "https://llm.example.com")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "qwen4:35b-a3b")
    monkeypatch.delenv("OPENROUTER_FREE_MODELS", raising=False)

    calls: list[tuple[str, str]] = []

    class _FakeResp:
        def __init__(self, status_code: int, payload: dict, text: str = ""):
            self.status_code = status_code
            self.ok = status_code < 400
            self.text = text
            self._payload = payload

        def raise_for_status(self) -> None:
            if self.status_code >= 400:
                raise req_mod.HTTPError(f"{self.status_code}")

        def json(self) -> dict:
            return self._payload

    def _fake_post(url: str, headers: dict | None = None, json: dict | None = None, timeout=None, stream=False):
        model = (json or {}).get("model", "")
        calls.append((url, model))
        if "llm.example.com" in url:
            raise req_mod.ConnectTimeout("PC powered off")
        if model == "nvidia/nemotron-3.5-super-vl:free" and headers and headers.get("Authorization") == "Bearer oa-key":
            # Simulate reasoning model hitting max_tokens with empty content
            return _FakeResp(
                200,
                {
                    "model": model,
                    "choices": [{"finish_reason": "length", "message": {"content": "", "reasoning": "thinking..."}}],
                },
            )
        if model in ("openai/gpt-4o-mini", "google/gemini-2.5-flash-lite"):
            return _FakeResp(402, {}, "Payment Required")
        if model == "nvidia/nemotron-3.5-lightning:free":
            return _FakeResp(
                200,
                {"model": model, "choices": [{"finish_reason": "stop", "message": {"content": "FREE_OK"}}]},
            )
        return _FakeResp(429, {}, "rate limited")

    monkeypatch.setattr(req_mod, "post", _fake_post)
    client = LLMClient(cfg, timeout=15, call_budget_seconds=60, total_budget_seconds=120)

    # First call: tries Local (timeout -> tripped), Primary (length-empty -> tripped),
    # OpenRouter paid 402 (skipped for future calls), super-vl 429, then succeeds on lightning:free.
    assert client.generate(system_prompt="sys", user_prompt="usr") == "FREE_OK"
    assert calls[0][0] == "https://llm.example.com/v1/chat/completions"
    assert calls[-1][1] == "nvidia/nemotron-3.5-lightning:free"

    # Second call: skips Local, skips Primary, skips 402 paid models -> only tries super-vl then lightning:free!
    calls.clear()
    assert client.generate(system_prompt="sys", user_prompt="usr2") == "FREE_OK"
    assert [m for _, m in calls] == [
        "nvidia/nemotron-3.5-super-vl:free",
        "nvidia/nemotron-3.5-lightning:free",
    ]


def test_openrouter_reasoning_payload_and_sse_wall_timeout() -> None:
    import time
    from src.llm_client import _build_openrouter_body, _read_chat_response

    nem = _build_openrouter_body("nvidia/nemotron-3.5-super-vl:free", "sys", "usr", 0.2, 1600)
    assert nem["reasoning"] == {"effort": "none"}
    assert nem["max_tokens"] == 2000
    assert nem["stream"] is True

    flint = _build_openrouter_body("recursive/flint-v1.1:free", "sys", "usr", 0.2, 1600)
    assert flint["reasoning"] == {"effort": "low"}
    assert flint["max_tokens"] == 3500

    class _FakeSSEResp:
        headers = {"Content-Type": "text/event-stream; charset=utf-8"}

        def __init__(self, lines: list[bytes]):
            self._lines = lines

        def iter_lines(self, decode_unicode: bool = False):
            for ln in self._lines:
                yield ln

    ok_resp = _FakeSSEResp(
        [
            b": OPENROUTER PROCESSING",
            b'data: {"model":"nvidia/nemotron-3.5-super-vl:free","choices":[{"delta":{"content":"\xe6\xb8\xac\xe8\xa9\xa6"}}]}',
            b'data: {"choices":[{"delta":{"content":"OK"},"finish_reason":"stop"}]}',
            b"data: [DONE]",
        ]
    )
    txt, fin, reas, model, timed_out = _read_chat_response(
        ok_resp,
        attempt_deadline=time.monotonic() + 10.0,
        fallback_model="fallback",
    )
    assert txt == "測試OK"
    assert fin == "stop"
    assert reas is False
    assert model == "nvidia/nemotron-3.5-super-vl:free"
    assert timed_out is False

    # Wall-clock deadline exceeded mid-stream -> returns timed_out=True and empty text
    expired_resp = _FakeSSEResp([b": OPENROUTER PROCESSING", b": OPENROUTER PROCESSING"])
    txt2, _fin2, _reas2, _m2, timed_out2 = _read_chat_response(
        expired_resp,
        attempt_deadline=time.monotonic() - 1.0,
        fallback_model="fallback",
    )
    assert timed_out2 is True
    assert txt2 == ""


def test_llm_client_total_budget_exhaustion(monkeypatch) -> None:
    import requests as req_mod
    from types import SimpleNamespace
    from src.llm_client import LLMClient

    cfg = SimpleNamespace(
        llm_provider="openai",
        llm_model="slow-model",
        gemini_api_key="",
        openai_api_key="oa-key",
        openai_base_url="https://api.example.com/v1",
        openrouter_api_key="",
        openrouter_model="openai/gpt-4o-mini",
        openrouter_fallback_model="google/gemini-2.5-flash-lite",
        anthropic_api_key="",
    )
    monkeypatch.delenv("LOCAL_LLM_BASE_URL", raising=False)

    post_count = 0

    def _never_called(*_args, **_kwargs):
        nonlocal post_count
        post_count += 1
        raise AssertionError("Should not call HTTP when total budget is exhausted")

    monkeypatch.setattr(req_mod, "post", _never_called)
    client = LLMClient(cfg, total_budget_seconds=0.5)
    assert client.generate(system_prompt="sys", user_prompt="usr") is None
    assert client.last_model_label is None
    assert post_count == 0


def test_model_footer_tracking_and_fallback() -> None:
    from src.data.extended_movers import build_movers_embed
    from src.llm_client import format_generation_footer

    class _FakeLLM:
        is_available = True
        last_model_label = "OpenRouter (nvidia/nemotron-3.5-super-vl:free)"

        def generate(self, **_kwargs):
            return '{"DRI": {"sector": "餐飲", "reason": "業績勝預期並上調全年指引"}}'

    sample_movers = {
        "session": "premarket",
        "filters": {"min_market_cap_usd": 5_000_000_000.0, "threshold_pct": 5.0},
        "gainers": [
            {
                "symbol": "DRI",
                "name": "Darden Restaurants",
                "change_pct": 6.0,
                "sector_zh": "餐飲",
                "news": [{"title": "Darden beats revenue estimates"}],
            }
        ],
        "losers": [],
    }

    embed_ai = build_movers_embed(session="premarket", movers_data=sample_movers, llm=_FakeLLM())
    assert embed_ai["footer"]["text"] == "🤖 生成模型：OpenRouter (nvidia/nemotron-3.5-super-vl:free)"

    embed_fallback = build_movers_embed(session="premarket", movers_data=sample_movers, llm=None)
    assert embed_fallback["footer"]["text"] == "⚙️ 生成來源：基礎模板（LLM 暫不可用）"

    assert format_generation_footer(_FakeLLM(), used_llm=False) == "⚙️ 生成來源：基礎模板（LLM 暫不可用）"
    assert format_generation_footer(_FakeLLM(), used_llm=True) == "🤖 生成模型：OpenRouter (nvidia/nemotron-3.5-super-vl:free)"

