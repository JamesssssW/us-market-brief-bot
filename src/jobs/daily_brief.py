"""Backwards-compatible shim re-exporting src.jobs.aftermarket."""

from src.jobs.aftermarket import (  # noqa: F401
    _format_cross_asset_and_sectors_embed,
    run_aftermarket,
    run_daily_brief,
)
