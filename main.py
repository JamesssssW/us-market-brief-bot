#!/usr/bin/env python3
"""CLI entrypoint for US & HK Market Discord Alert Bot (premarket / aftermarket / watchlist / index)."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from src.config import load_config
from src.jobs.aftermarket import run_aftermarket
from src.jobs.index_analysis import run_index
from src.jobs.premarket import run_premarket
from src.jobs.watchlist_stock import run_watchlist


def _setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="US & HK Market Discord Alert Bot (premarket / aftermarket / watchlist / index)"
    )
    parser.add_argument(
        "job",
        choices=["premarket", "aftermarket", "daily-brief", "watchlist", "index", "usindex", "usspy", "all"],
        help="Which job to execute.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Generate charts and Discord JSON payloads under output/ without posting to Discord.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Bypass US market trading-day / time-window guard (useful on weekends, holidays, or testing).",
    )
    parser.add_argument(
        "--include-sources",
        action="store_true",
        help="Include clickable news source links in premarket briefing.",
    )
    parser.add_argument(
        "--mode",
        choices=["weekly", "daily"],
        default=None,
        help="Label mode for index job (default from INDEX_MODE env var, 'daily').",
    )
    parser.add_argument(
        "--max-stocks",
        type=int,
        default=None,
        help="Maximum number of tickers to post for watchlist job (default from WATCHLIST_MAX_STOCKS).",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    _setup_logging(args.verbose)
    config = load_config()

    results: dict[str, object] = {}

    if args.job in ("premarket", "all"):
        results["premarket"] = run_premarket(
            config,
            dry_run=args.dry_run,
            force=args.force,
            include_sources=args.include_sources,
        )

    if args.job in ("aftermarket", "daily-brief", "all"):
        results["aftermarket"] = run_aftermarket(
            config,
            dry_run=args.dry_run,
            force=args.force,
        )

    if args.job in ("watchlist", "all"):
        results["watchlist"] = run_watchlist(
            config,
            dry_run=args.dry_run,
            force=args.force,
            max_stocks=args.max_stocks,
        )

    if args.job in ("index", "usindex", "usspy", "all"):
        results["index"] = run_index(
            config,
            dry_run=args.dry_run,
            force=args.force,
            mode=args.mode,
        )

    print(json.dumps(results, ensure_ascii=False, indent=2, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
