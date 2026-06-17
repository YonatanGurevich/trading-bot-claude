"""
Tests for src/bar_builder.py — TickBarBuilder, H1Accumulator, and helpers.

Covers:
  - next_15m_boundary()    boundary computation in various scenarios
  - is_1h_boundary()       1H boundary detection relative to market open
  - TickBarBuilder.update  OHLC accumulation, volume (primary + fallback),
                           bid/ask mid-price fallback, invalid tick filtering
  - TickBarBuilder.finalize swap-and-process, last_price carry-forward,
                             synthetic flat bar, None on no price
  - H1Accumulator          OHLCV merge from 15m bars, empty → None,
                            partial hours allowed
"""

from __future__ import annotations

from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from src.data.bar_builder import (
    H1Accumulator,
    TickBarBuilder,
    is_1h_boundary,
    next_15m_boundary,
)
from src.core.models import Bar

_ET  = ZoneInfo("America/New_York")
_UTC = ZoneInfo("UTC")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _et(hour: int, minute: int, second: int = 0) -> datetime:
    """Return a tz-aware ET datetime for today (date doesn't matter for tests)."""
    return datetime(2026, 3, 24, hour, minute, second, tzinfo=_ET)


def _utc_naive(hour: int, minute: int) -> datetime:
    """Return a naive UTC datetime used as Bar.timestamp in tests."""
    return datetime(2026, 3, 24, hour, minute, 0)


def _bar(ts_hour: int, ts_minute: int,
         open_: float = 100.0, high: float = 105.0,
         low: float = 95.0, close: float = 102.0,
         volume: int = 1000) -> Bar:
    """Build a Bar with a naive UTC timestamp."""
    return Bar(
        timestamp = _utc_naive(ts_hour, ts_minute),
        open      = open_,
        high      = high,
        low       = low,
        close     = close,
        volume    = volume,
    )


# ─────────────────────────────────────────────────────────────────────────────
# next_15m_boundary
# ─────────────────────────────────────────────────────────────────────────────

class TestNext15mBoundary:
    def test_mid_period_rounds_up(self):
        # 10:23 ET → next boundary is 10:30
        result = next_15m_boundary(_et(10, 23))
        assert result == _et(10, 30)

    def test_near_boundary_one_minute_away(self):
        # 10:14 ET → next boundary is 10:15
        result = next_15m_boundary(_et(10, 14))
        assert result == _et(10, 15)

    def test_exactly_on_boundary_returns_next(self):
        # 10:30:00 ET exactly → returns 10:45 (not 10:30 itself)
        result = next_15m_boundary(_et(10, 30, 0))
        assert result == _et(10, 45)

    def test_seconds_past_boundary_skips_forward(self):
        # 10:30:05 → truncated to 10:30, remainder=0 → +15 = 10:45
        result = next_15m_boundary(_et(10, 30, 5))
        assert result == _et(10, 45)

    def test_top_of_hour(self):
        # 11:00 → 11:15
        result = next_15m_boundary(_et(11, 0))
        assert result == _et(11, 15)

    def test_45_minute_mark(self):
        # 10:45 → 11:00
        result = next_15m_boundary(_et(10, 45))
        assert result == _et(11, 0)

    def test_pre_market_open(self):
        # 09:28 → 09:30
        result = next_15m_boundary(_et(9, 28))
        assert result == _et(9, 30)


# ─────────────────────────────────────────────────────────────────────────────
# is_1h_boundary
# ─────────────────────────────────────────────────────────────────────────────

class TestIs1hBoundary:
    def test_first_1h_boundary(self):
        # TWS alignment: first bar is 30m (09:30–10:00) → 10:00 closes it.
        assert is_1h_boundary(_et(10, 0)) is True

    def test_second_1h_boundary(self):
        assert is_1h_boundary(_et(11, 0)) is True

    def test_third_1h_boundary(self):
        assert is_1h_boundary(_et(12, 0)) is True

    def test_session_close_1h_boundary(self):
        # 15:00 closes the 14:00–15:00 1H bar; 16:00 would close the final
        # 15:00–16:00 bar (though the scheduler exits before 16:00).
        assert is_1h_boundary(_et(15, 0)) is True
        assert is_1h_boundary(_et(16, 0)) is True

    def test_market_open_itself_is_not_a_boundary(self):
        # 09:30 ET: market just opened — no 1H bar has closed yet.
        assert is_1h_boundary(_et(9, 30)) is False

    def test_pre_open_top_of_hour_not_1h_boundary(self):
        # 09:00 ET is top-of-hour but precedes RTH → not a bar close.
        assert is_1h_boundary(_et(9, 0)) is False

    def test_10_30_not_1h_boundary(self):
        # Old session alignment used 10:30 — TWS alignment does not.
        assert is_1h_boundary(_et(10, 30)) is False

    def test_10_15_not_1h_boundary(self):
        assert is_1h_boundary(_et(10, 15)) is False

    def test_10_45_not_1h_boundary(self):
        assert is_1h_boundary(_et(10, 45)) is False


# ─────────────────────────────────────────────────────────────────────────────
# TickBarBuilder.update — OHLC accumulation
# ─────────────────────────────────────────────────────────────────────────────

class TestTickBarBuilderUpdate:
    def test_first_last_tick_sets_open(self):
        b = TickBarBuilder("TEST")
        b.update("last", 100.0, 0)
        bar = b.finalize(_utc_naive(14, 30))
        assert bar is not None
        assert bar.open == 100.0

    def test_ohlc_from_multiple_last_ticks(self):
        b = TickBarBuilder("TEST")
        for price in [100.0, 105.0, 98.0, 103.0]:
            b.update("last", price, 0)
        bar = b.finalize(_utc_naive(14, 30))
        assert bar is not None
        assert bar.open  == 100.0
        assert bar.high  == 105.0
        assert bar.low   == 98.0
        assert bar.close == 103.0

    def test_invalid_price_ignored(self):
        b = TickBarBuilder("TEST")
        b.update("last", -1.0, 0)
        b.update("last",  0.0, 0)
        b.update("last", 50.0, 0)
        bar = b.finalize(_utc_naive(14, 30))
        assert bar is not None
        assert bar.open == 50.0    # only the valid price contributed

    def test_bid_ask_stored_but_do_not_affect_ohlc(self):
        b = TickBarBuilder("TEST")
        b.update("bid", 99.5, 0)
        b.update("ask", 100.5, 0)
        b.update("last", 100.0, 0)
        bar = b.finalize(_utc_naive(14, 30))
        assert bar is not None
        # high/low are determined by LAST, not bid/ask
        assert bar.high == 100.0
        assert bar.low  == 100.0


# ─────────────────────────────────────────────────────────────────────────────
# TickBarBuilder — volume
# ─────────────────────────────────────────────────────────────────────────────

class TestTickBarBuilderVolume:
    def test_cumulative_volume_primary(self):
        b = TickBarBuilder("TEST")
        b.update("last", 100.0, 0)
        # Simulate type-8 cumulative volume: bar starts at 0, ends at 5000
        b.update("volume_cum", 0.0, 5000)
        bar = b.finalize(_utc_naive(14, 30))
        assert bar is not None
        assert bar.volume == 5000   # 5000 - 0 (bar_start was 0)

    def test_cumulative_volume_delta_across_bars(self):
        b = TickBarBuilder("TEST")
        b.update("last", 100.0, 0)
        b.update("volume_cum", 0.0, 3000)   # cumulative total = 3000
        bar1 = b.finalize(_utc_naive(14, 30))
        assert bar1 is not None
        assert bar1.volume == 3000

        # Second bar: cumulative grows from 3000 to 4500
        b.update("last", 101.0, 0)
        b.update("volume_cum", 0.0, 4500)
        bar2 = b.finalize(_utc_naive(14, 45))
        assert bar2 is not None
        assert bar2.volume == 1500   # 4500 - 3000

    def test_fallback_volume_when_no_cum_vol(self):
        b = TickBarBuilder("TEST")
        b.update("last", 100.0, 0)
        b.update("last_size", 0.0, 200)
        b.update("last_size", 0.0, 150)
        bar = b.finalize(_utc_naive(14, 30))
        assert bar is not None
        assert bar.volume == 350   # fallback: sum of last_size

    def test_fallback_not_used_when_cum_vol_present(self):
        b = TickBarBuilder("TEST")
        b.update("last", 100.0, 0)
        b.update("last_size", 0.0, 999)      # would pollute fallback
        b.update("volume_cum", 0.0, 1000)    # primary takes over
        bar = b.finalize(_utc_naive(14, 30))
        assert bar is not None
        assert bar.volume == 1000   # primary: 1000 - 0


# ─────────────────────────────────────────────────────────────────────────────
# TickBarBuilder.finalize — special cases
# ─────────────────────────────────────────────────────────────────────────────

class TestTickBarBuilderFinalize:
    def test_correct_timestamp(self):
        b = TickBarBuilder("TEST")
        b.update("last", 100.0, 0)
        ts = _utc_naive(14, 30)
        bar = b.finalize(ts)
        assert bar is not None
        assert bar.timestamp == ts

    def test_state_resets_after_finalize(self):
        b = TickBarBuilder("TEST")
        b.update("last", 100.0, 0)
        b.finalize(_utc_naive(14, 30))   # first bar
        # Start second bar fresh
        b.update("last", 200.0, 0)
        bar2 = b.finalize(_utc_naive(14, 45))
        assert bar2 is not None
        assert bar2.open == 200.0   # open is NOT 100 from the previous bar

    def test_last_price_carries_forward(self):
        b = TickBarBuilder("TEST")
        b.update("last", 150.0, 0)
        b.finalize(_utc_naive(14, 30))
        # No ticks in next bar period
        bar2 = b.finalize(_utc_naive(14, 45))
        # Should return synthetic flat bar using carried-forward last_price
        assert bar2 is not None
        assert bar2.close == 150.0
        assert bar2.volume == 0

    def test_flat_bar_when_no_ticks_but_price_known(self):
        b = TickBarBuilder("TEST")
        b.update("last", 75.5, 0)
        b.finalize(_utc_naive(14, 30))   # establishes last_price
        # Second bar has no ticks
        bar = b.finalize(_utc_naive(14, 45))
        assert bar is not None
        assert bar.open  == 75.5
        assert bar.high  == 75.5
        assert bar.low   == 75.5
        assert bar.close == 75.5
        assert bar.volume == 0

    def test_mid_price_fallback_when_no_last(self):
        b = TickBarBuilder("TEST")
        b.update("bid", 99.0, 0)
        b.update("ask", 101.0, 0)
        # No "last" tick — should use mid = 100.0
        bar = b.finalize(_utc_naive(14, 30))
        assert bar is not None
        assert bar.close == 100.0
        assert bar.volume == 0

    def test_none_when_no_price_ever(self):
        b = TickBarBuilder("TEST")
        # No ticks at all
        bar = b.finalize(_utc_naive(14, 30))
        assert bar is None

    def test_last_price_property_returns_last(self):
        b = TickBarBuilder("TEST")
        assert b.last_price == 0.0
        b.update("last", 42.0, 0)
        assert b.last_price == 42.0

    def test_last_price_property_falls_back_to_mid(self):
        b = TickBarBuilder("TEST")
        b.update("bid", 10.0, 0)
        b.update("ask", 12.0, 0)
        assert b.last_price == 11.0   # (10 + 12) / 2


# ─────────────────────────────────────────────────────────────────────────────
# TickBarBuilder.seed()
# ─────────────────────────────────────────────────────────────────────────────

class TestTickBarBuilderSeed:
    """Tests for partial-bar seeding (warmup → first boundary data continuity)."""

    def _partial(self, volume: int = 500) -> Bar:
        return Bar(
            timestamp = _utc_naive(14, 0),
            open      = 100.0,
            high      = 105.0,
            low       = 99.0,
            close     = 103.0,
            volume    = volume,
        )

    def test_is_seeded_false_before_seed(self):
        b = TickBarBuilder("TEST")
        assert not b.is_seeded

    def test_is_seeded_true_after_seed(self):
        b = TickBarBuilder("TEST")
        b.seed(self._partial())
        assert b.is_seeded

    def test_seed_pre_populates_ohlc(self):
        b = TickBarBuilder("TEST")
        b.seed(self._partial())
        bar = b.finalize(_utc_naive(14, 0))
        assert bar is not None
        assert bar.open  == 100.0
        assert bar.high  == 105.0
        assert bar.low   == 99.0
        assert bar.close == 103.0

    def test_seed_sets_last_price(self):
        b = TickBarBuilder("TEST")
        b.seed(self._partial())
        assert b.last_price == 103.0   # seed close

    def test_seed_live_ticks_extend_ohlc(self):
        """Ticks after seed extend the OHLC correctly."""
        b = TickBarBuilder("TEST")
        b.seed(self._partial())        # high=105, low=99
        b.update("last", 110.0, 0)    # new high
        b.update("last", 95.0, 0)     # new low
        bar = b.finalize(_utc_naive(14, 0))
        assert bar is not None
        assert bar.high  == 110.0
        assert bar.low   == 95.0
        assert bar.close == 95.0      # last tick

    def test_volume_calibrated_from_cum_tick(self):
        """volume_cum calibration: final bar volume = seed_vol + live_vol."""
        b = TickBarBuilder("TEST")
        b.seed(self._partial(volume=500))  # 500 shares traded pre-subscription
        # First cumulative volume tick arrives: total daily vol so far = 10_000
        b.update("volume_cum", 0.0, 10_000)
        # _volume_bar_start should be 10_000 - 500 = 9_500
        assert not b._awaiting_volume_calib
        assert b._volume_bar_start == 9_500
        # Now 200 more shares trade (cumulative = 10_200)
        b.update("volume_cum", 0.0, 10_200)
        bar = b.finalize(_utc_naive(14, 0))
        assert bar is not None
        # bar_volume = 10_200 - 9_500 = 700 (= 500 seeded + 200 live)
        assert bar.volume == 700

    def test_volume_fallback_includes_seed_when_no_cum_vol(self):
        """If volume_cum never arrives, fallback volume starts with seed vol."""
        b = TickBarBuilder("TEST")
        b.seed(self._partial(volume=300))
        b.update("last_size", 0.0, 50)  # 50 more shares via last_size
        bar = b.finalize(_utc_naive(14, 0))
        assert bar is not None
        assert bar.volume == 300 + 50   # seed + live last_size

    def test_is_seeded_resets_after_finalize(self):
        """is_seeded is False after finalize() — seeding is per-bar."""
        b = TickBarBuilder("TEST")
        b.seed(self._partial())
        assert b.is_seeded
        b.finalize(_utc_naive(14, 0))
        assert not b.is_seeded

    def test_awaiting_calib_resets_after_finalize(self):
        """_awaiting_volume_calib resets after finalize even without a cum tick."""
        b = TickBarBuilder("TEST")
        b.seed(self._partial())
        assert b._awaiting_volume_calib
        b.finalize(_utc_naive(14, 0))
        assert not b._awaiting_volume_calib


# ─────────────────────────────────────────────────────────────────────────────
# H1Accumulator
# ─────────────────────────────────────────────────────────────────────────────

class TestH1Accumulator:
    def test_empty_returns_none(self):
        acc = H1Accumulator("TEST")
        assert acc.finalize() is None

    def test_four_bars_produces_correct_1h_bar(self):
        acc = H1Accumulator("TEST")
        acc.add(_bar(14, 30, open_=100, high=110, low=99,  close=105, volume=1000))
        acc.add(_bar(14, 45, open_=105, high=115, low=103, close=112, volume=1500))
        acc.add(_bar(15,  0, open_=112, high=120, low=110, close=118, volume=2000))
        acc.add(_bar(15, 15, open_=118, high=125, low=116, close=122, volume=1800))
        bar_1h = acc.finalize()

        assert bar_1h is not None
        assert bar_1h.timestamp == _utc_naive(14, 30)  # first bar's timestamp
        assert bar_1h.open      == 100     # first bar's open
        assert bar_1h.high      == 125     # max across all bars
        assert bar_1h.low       == 99      # min across all bars
        assert bar_1h.close     == 122     # last bar's close
        assert bar_1h.volume    == 6300    # sum of all volumes

    def test_partial_hour_is_allowed(self):
        # Bot started mid-hour — only two 15m bars available
        acc = H1Accumulator("TEST")
        acc.add(_bar(15,  0, open_=110, high=115, low=108, close=112, volume=500))
        acc.add(_bar(15, 15, open_=112, high=118, low=110, close=116, volume=600))
        bar_1h = acc.finalize()

        assert bar_1h is not None
        assert bar_1h.open  == 110
        assert bar_1h.high  == 118
        assert bar_1h.low   == 108
        assert bar_1h.close == 116
        assert bar_1h.volume == 1100

    def test_state_resets_after_finalize(self):
        acc = H1Accumulator("TEST")
        acc.add(_bar(14, 30))
        acc.finalize()
        # Accumulator should now be empty
        assert acc.finalize() is None

    def test_single_bar_is_valid_1h(self):
        acc = H1Accumulator("TEST")
        acc.add(_bar(14, 30, open_=50.0, high=55.0, low=49.0, close=53.0, volume=300))
        bar_1h = acc.finalize()
        assert bar_1h is not None
        assert bar_1h.open  == 50.0
        assert bar_1h.close == 53.0
        assert bar_1h.volume == 300
