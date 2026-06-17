"""
test_warmup_manager.py — Unit tests for WarmupManager helpers.

Focused on the two helpers introduced to make live startup time irrelevant
to engine-state consistency:

  • _filter_today_bars()   — frozen-cutoff filter for today's 15m bars.
  • _retry_until_complete() — IBKR publication-lag retry loop.

These helpers together close the sequential-warmup race that caused the
2026-04-21 SHOP divergence: the first few tickers processed before IBKR
had published the just-closed 15m bar would see ``m15_today=[]``, while
tickers processed later would see it, producing different engine state.

The tests use a minimal fake IBKRConnector that returns canned bar lists
for successive ``fetch_historical_bars`` calls and tracks how many times
it was called.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import List
from unittest.mock import MagicMock

import pytest

from src.core.models import Bar
from src.execution.warmup_manager import WarmupManager


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _bar(ts_utc_str: str, close: float = 100.0) -> Bar:
    """Construct a 15m Bar whose open (``timestamp``) is a naive UTC datetime."""
    ts = datetime.strptime(ts_utc_str, "%Y-%m-%d %H:%M")
    return Bar(
        timestamp = ts,
        open      = close,
        high      = close,
        low       = close,
        close     = close,
        volume    = 1_000,
    )


def _make_manager(connector) -> WarmupManager:
    """Build a WarmupManager with mocked collaborators (only connector matters)."""
    return WarmupManager(
        cache            = MagicMock(),
        bar_orchestrator = MagicMock(),
        state_writer     = MagicMock(),
        connector        = connector,
        symbols          = ["TEST"],
        strategies       = ["bullish_confluence"],
    )


# Session constants matching the filter contract:
#   today_midnight   = 2026-04-21 00:00 ET → 04:00 UTC (naive)
#   target_close_utc = 10:00 ET close of the 09:45–10:00 bar → 14:00 UTC
TODAY_MIDNIGHT   = datetime(2026, 4, 21, 4, 0, 0)
TARGET_CLOSE_UTC = datetime(2026, 4, 21, 14, 0, 0)   # 10:00 ET close

# Today's session bars — open times in UTC (naive):
BAR_0930 = _bar("2026-04-21 13:30", 100.0)  # closes 13:45 UTC / 09:45 ET
BAR_0945 = _bar("2026-04-21 13:45", 101.0)  # closes 14:00 UTC / 10:00 ET
PRIOR_DAY = _bar("2026-04-20 19:45", 99.0)  # yesterday


# ─────────────────────────────────────────────────────────────────────────────
# _filter_today_bars
# ─────────────────────────────────────────────────────────────────────────────

class TestFilterTodayBars:
    """Behaviour of the frozen-cutoff ``_filter_today_bars`` helper."""

    def test_includes_today_bars_closed_by_cutoff(self):
        wm = _make_manager(MagicMock())
        result = wm._filter_today_bars(
            [PRIOR_DAY, BAR_0930, BAR_0945],
            TODAY_MIDNIGHT,
            TARGET_CLOSE_UTC,
        )
        assert result == [BAR_0930, BAR_0945]

    def test_excludes_prior_day_bars(self):
        wm = _make_manager(MagicMock())
        result = wm._filter_today_bars(
            [PRIOR_DAY],
            TODAY_MIDNIGHT,
            TARGET_CLOSE_UTC,
        )
        assert result == []

    def test_excludes_bars_whose_close_exceeds_cutoff(self):
        """A 10:00 open (14:00 UTC) closes at 14:15 UTC > 14:00 cutoff — drop."""
        bar_1000 = _bar("2026-04-21 14:00", 102.0)
        wm = _make_manager(MagicMock())
        result = wm._filter_today_bars(
            [BAR_0930, BAR_0945, bar_1000],
            TODAY_MIDNIGHT,
            TARGET_CLOSE_UTC,
        )
        assert result == [BAR_0930, BAR_0945]

    def test_pre_market_cutoff_returns_empty(self):
        """target_close_utc=None means no bar has closed today yet."""
        wm = _make_manager(MagicMock())
        result = wm._filter_today_bars(
            [BAR_0930, BAR_0945],
            TODAY_MIDNIGHT,
            None,
        )
        assert result == []

    def test_boundary_equality_is_inclusive(self):
        """A bar closing exactly at cutoff must be included."""
        wm = _make_manager(MagicMock())
        result = wm._filter_today_bars(
            [BAR_0945],  # closes at 14:00 UTC = cutoff
            TODAY_MIDNIGHT,
            TARGET_CLOSE_UTC,
        )
        assert result == [BAR_0945]


# ─────────────────────────────────────────────────────────────────────────────
# _retry_until_complete
# ─────────────────────────────────────────────────────────────────────────────

class TestRetryUntilComplete:
    """Behaviour of the IBKR publication-lag retry loop."""

    def test_already_complete_returns_immediately(self):
        """If existing_today already reaches the cutoff, no retry is issued."""
        connector = MagicMock()
        wm = _make_manager(connector)

        out = wm._retry_until_complete(
            ticker           = "TEST",
            existing_today   = [BAR_0930, BAR_0945],
            today_midnight   = TODAY_MIDNIGHT,
            target_close_utc = TARGET_CLOSE_UTC,
        )
        assert out == [BAR_0930, BAR_0945]
        connector.fetch_historical_bars.assert_not_called()

    def test_retry_fetches_missing_bar(self):
        """Cache gave us up to 09:45 open; IBKR retry completes the set."""
        connector = MagicMock()
        connector.fetch_historical_bars.return_value = [PRIOR_DAY, BAR_0930, BAR_0945]
        wm = _make_manager(connector)

        out = wm._retry_until_complete(
            ticker           = "TEST",
            existing_today   = [BAR_0930],
            today_midnight   = TODAY_MIDNIGHT,
            target_close_utc = TARGET_CLOSE_UTC,
            sleep_s          = 0,
        )
        assert out == [BAR_0930, BAR_0945]
        assert connector.fetch_historical_bars.call_count == 1

    def test_second_attempt_recovers_after_first_fetch_raises(self):
        """First fetch raises; second succeeds — final result is complete."""
        connector = MagicMock()
        connector.fetch_historical_bars.side_effect = [
            ConnectionError("IBKR timeout"),
            [PRIOR_DAY, BAR_0930, BAR_0945],
        ]
        wm = _make_manager(connector)

        out = wm._retry_until_complete(
            ticker           = "TEST",
            existing_today   = [BAR_0930],
            today_midnight   = TODAY_MIDNIGHT,
            target_close_utc = TARGET_CLOSE_UTC,
            sleep_s          = 0,
        )
        assert out == [BAR_0930, BAR_0945]
        assert connector.fetch_historical_bars.call_count == 2

    def test_all_retries_fail_returns_best_effort_and_logs_warning(self, caplog):
        """All retries still see the bar missing → return best we have, log warning."""
        connector = MagicMock()
        connector.fetch_historical_bars.return_value = [PRIOR_DAY, BAR_0930]
        wm = _make_manager(connector)

        with caplog.at_level("WARNING"):
            out = wm._retry_until_complete(
                ticker           = "TEST",
                existing_today   = [BAR_0930],
                today_midnight   = TODAY_MIDNIGHT,
                target_close_utc = TARGET_CLOSE_UTC,
                max_retries      = 2,
                sleep_s          = 0,
            )

        assert out == [BAR_0930]                           # unchanged
        assert connector.fetch_historical_bars.call_count == 2
        assert any(
            "remain incomplete after 2 IBKR retries" in rec.message
            for rec in caplog.records
        )

    def test_fetch_exception_is_non_fatal(self):
        """Exceptions in fetch don't raise — they're logged and the loop continues."""
        connector = MagicMock()
        connector.fetch_historical_bars.side_effect = RuntimeError("boom")
        wm = _make_manager(connector)

        out = wm._retry_until_complete(
            ticker           = "TEST",
            existing_today   = [BAR_0930],
            today_midnight   = TODAY_MIDNIGHT,
            target_close_utc = TARGET_CLOSE_UTC,
            max_retries      = 2,
            sleep_s          = 0,
        )
        assert out == [BAR_0930]

    def test_retry_never_shrinks_existing_set(self):
        """If IBKR returns fewer bars than we already have, keep the better set."""
        connector = MagicMock()
        connector.fetch_historical_bars.return_value = []   # IBKR returned nothing
        wm = _make_manager(connector)

        out = wm._retry_until_complete(
            ticker           = "TEST",
            existing_today   = [BAR_0930],
            today_midnight   = TODAY_MIDNIGHT,
            target_close_utc = TARGET_CLOSE_UTC,
            max_retries      = 1,
            sleep_s          = 0,
        )
        assert out == [BAR_0930]


# ─────────────────────────────────────────────────────────────────────────────
# prior_15m_close_et — end-to-end sanity (imported by WarmupManager)
# ─────────────────────────────────────────────────────────────────────────────

class TestPrior15mCloseET:
    """The cutoff helper driving _filter_today_bars — a quick sanity sweep."""

    def test_pre_market_returns_none(self):
        from zoneinfo import ZoneInfo
        from src.data.bar_builder import prior_15m_close_et

        et = ZoneInfo("America/New_York")
        now = datetime(2026, 4, 21, 8, 15, tzinfo=et)   # Tuesday 08:15 ET
        assert prior_15m_close_et(now) is None

    def test_weekend_returns_none(self):
        from zoneinfo import ZoneInfo
        from src.data.bar_builder import prior_15m_close_et

        et = ZoneInfo("America/New_York")
        now = datetime(2026, 4, 25, 12, 0, tzinfo=et)   # Saturday
        assert prior_15m_close_et(now) is None

    def test_mid_session_floors_to_15m(self):
        from zoneinfo import ZoneInfo
        from src.data.bar_builder import prior_15m_close_et

        et = ZoneInfo("America/New_York")
        now = datetime(2026, 4, 21, 10, 22, tzinfo=et)  # Tuesday 10:22 ET
        out = prior_15m_close_et(now)
        assert out is not None
        assert out.hour == 10 and out.minute == 15

    def test_after_close_returns_16_00(self):
        from zoneinfo import ZoneInfo
        from src.data.bar_builder import prior_15m_close_et

        et = ZoneInfo("America/New_York")
        now = datetime(2026, 4, 21, 17, 0, tzinfo=et)
        out = prior_15m_close_et(now)
        assert out is not None
        assert out.hour == 16 and out.minute == 0
