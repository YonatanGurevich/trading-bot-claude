"""
test_bar_cache.py — Unit tests for BarCache.

Focuses on has_complete_coverage(), which lets the backtester decide whether
to skip the IBKR connection entirely.  All tests run in a tmp_path-scoped
cache directory and never touch IBKR.
"""

from __future__ import annotations

from datetime import date, datetime
from pathlib import Path

import pandas as pd
import pytest

from src.core.bar_cache import BarCache, _PARQUET_COLUMNS


def _write_empty_parquet(path: Path) -> None:
    """Write a schema-correct, zero-row Parquet file at *path*."""
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(columns=_PARQUET_COLUMNS).astype(
        {"open": float, "high": float, "low": float, "close": float, "volume": int}
    )
    df.to_parquet(path, index=False)


def test_has_complete_coverage_true_when_all_periods_present(tmp_path: Path) -> None:
    cache = BarCache(cache_dir=tmp_path, connector=None)

    # Range 2022-01-01 → 2023-12-31 maps to yearly periods {2022, 2023}.
    for year in (2022, 2023):
        _write_empty_parquet(tmp_path / "AAPL" / "15m" / f"{year}.parquet")

    assert cache.has_complete_coverage(
        "AAPL", "15 mins", "20220101", "20231231"
    ) is True


def test_has_complete_coverage_false_when_a_period_is_missing(tmp_path: Path) -> None:
    cache = BarCache(cache_dir=tmp_path, connector=None)

    # 2022 present but 2023 missing.
    _write_empty_parquet(tmp_path / "AAPL" / "15m" / "2022.parquet")

    assert cache.has_complete_coverage(
        "AAPL", "15 mins", "20220101", "20231231"
    ) is False


def test_has_complete_coverage_false_for_current_incomplete_period(tmp_path: Path) -> None:
    """The current calendar year is never 'complete' — coverage must be False
    even if a parquet file happens to exist for it."""
    cache = BarCache(cache_dir=tmp_path, connector=None)

    today_year = date.today().year
    _write_empty_parquet(tmp_path / "AAPL" / "15m" / f"{today_year}.parquet")

    end = f"{today_year}1231"
    assert cache.has_complete_coverage(
        "AAPL", "15 mins", f"{today_year}0101", end
    ) is False
