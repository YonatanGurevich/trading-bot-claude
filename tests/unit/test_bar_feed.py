"""
test_bar_feed.py — Unit tests for HistoricalBarFeed.

All tests use a MagicMock connector whose fetch_historical_bars returns a
controlled list of bars.  No real IBKR connection is required.

RTH filter tests verify that only bars whose open-time (in ET) falls within
09:30 – 16:00 survive the load() post-processing step.

Duration-string tests verify that _fetch_chunk() builds the correct IBKR
duration string ("N D" for ≤ 365-day spans, "N Y" for longer spans).

Careful: HistoricalBarFeed._IBKR_MAX_DAYS["15 mins"] == 58, so requests
that span more days than that are chunked.  To avoid chunking interference
in the duration tests we use "1 day" (limit = 3650).
"""

from __future__ import annotations

from datetime import datetime
from unittest.mock import MagicMock

import pytest
from zoneinfo import ZoneInfo

from src.data.historical_bar_feed import HistoricalBarFeed
from src.core.models import Bar

_UTC = ZoneInfo("UTC")
_ET  = ZoneInfo("America/New_York")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_connector(bars: list[Bar]) -> MagicMock:
    """Return a mock connector whose fetch_historical_bars returns *bars*."""
    connector = MagicMock()
    connector.fetch_historical_bars.return_value = bars
    return connector


def _bar_at_utc(year: int, month: int, day: int, hour: int, minute: int) -> Bar:
    """Create a Bar with a naive UTC timestamp."""
    return Bar(
        timestamp = datetime(year, month, day, hour, minute),
        open      = 100.0,
        high      = 101.0,
        low       = 99.0,
        close     = 100.5,
        volume    = 1_000_000,
    )


def _bar_at_et(year: int, month: int, day: int, hour: int, minute: int) -> Bar:
    """
    Create a Bar whose open-time is specified in Eastern Time.
    Internally stored as naive UTC (matching IBKR formatDate=1 output).
    """
    et_dt  = datetime(year, month, day, hour, minute, tzinfo=_ET)
    utc_dt = et_dt.astimezone(_UTC).replace(tzinfo=None)
    return Bar(
        timestamp = utc_dt,
        open      = 100.0,
        high      = 101.0,
        low       = 99.0,
        close     = 100.5,
        volume    = 1_000_000,
    )


def _make_feed(
    connector: MagicMock,
    start_date: str,
    end_date:   str,
    bar_size:   str = "15 mins",
) -> HistoricalBarFeed:
    return HistoricalBarFeed(
        connector  = connector,
        symbol     = "AAPL",
        start_date = start_date,
        end_date   = end_date,
        bar_size   = bar_size,
    )


# ─────────────────────────────────────────────────────────────────────────────
# RTH filter tests  (bar_size="15 mins" so RTH filtering is active)
# ─────────────────────────────────────────────────────────────────────────────

def test_rth_filter_drops_pre_market():
    """
    A bar at 08:00 ET (13:00 UTC in January) is before the 09:30 RTH open
    and must be dropped by the RTH filter.
    """
    bar = _bar_at_et(2025, 1, 15, 8, 0)      # 08:00 ET = 13:00 UTC
    connector = _make_connector([bar])
    feed = _make_feed(connector, "20250115", "20250115", "15 mins")
    feed.load()
    assert len(feed._bars) == 0


def test_rth_filter_drops_post_market():
    """
    A bar at 16:15 ET (21:15 UTC in January) is after the 16:00 RTH close
    boundary and must be dropped.
    """
    bar = _bar_at_et(2025, 1, 15, 16, 15)    # 16:15 ET = 21:15 UTC
    connector = _make_connector([bar])
    feed = _make_feed(connector, "20250115", "20250115", "15 mins")
    feed.load()
    assert len(feed._bars) == 0


def test_rth_filter_keeps_09_30():
    """
    A bar at exactly 09:30 ET is on the RTH open boundary and must be kept.
    """
    bar = _bar_at_et(2025, 1, 15, 9, 30)     # 09:30 ET = 14:30 UTC
    connector = _make_connector([bar])
    feed = _make_feed(connector, "20250115", "20250115", "15 mins")
    feed.load()
    assert len(feed._bars) == 1


def test_rth_filter_keeps_16_00():
    """
    A bar at exactly 16:00 ET is on the RTH close boundary and must be kept.
    """
    bar = _bar_at_et(2025, 1, 15, 16, 0)     # 16:00 ET = 21:00 UTC
    connector = _make_connector([bar])
    feed = _make_feed(connector, "20250115", "20250115", "15 mins")
    feed.load()
    assert len(feed._bars) == 1


# ─────────────────────────────────────────────────────────────────────────────
# Duration-string tests  (bar_size="1 day" avoids chunking interference)
# ─────────────────────────────────────────────────────────────────────────────

def test_duration_string_days_below_365():
    """
    A span of ~31 days (Jan 2025) should produce a duration string containing
    "D" (e.g. "41 D") — not years.
    """
    connector = _make_connector([])   # No bars needed; we only inspect call args
    feed = _make_feed(connector, "20250101", "20250201", "1 day")
    feed.load()

    call_kwargs = connector.fetch_historical_bars.call_args
    assert call_kwargs is not None
    duration = call_kwargs.kwargs.get("duration") or call_kwargs.args[2] if call_kwargs.args else None

    # Pull duration from keyword args (the connector is called with kwargs)
    kwargs = connector.fetch_historical_bars.call_args[1]
    duration = kwargs["duration"]

    assert "D" in duration
    assert "Y" not in duration


def test_duration_string_years_above_365():
    """
    A span exceeding 365 days (Jan 2024 → Feb 2025 ≈ 397 days) should produce
    a duration string using years: "2 Y" (ceil(407 / 365) = 2).
    """
    connector = _make_connector([])
    feed = _make_feed(connector, "20240101", "20250201", "1 day")
    feed.load()

    kwargs = connector.fetch_historical_bars.call_args[1]
    duration = kwargs["duration"]

    assert duration == "2 Y"
