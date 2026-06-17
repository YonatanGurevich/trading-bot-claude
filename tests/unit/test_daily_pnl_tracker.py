"""
test_daily_pnl_tracker.py — Unit tests for the DailyPnLTracker class.

No mocking of external systems; only the ET timezone date boundary is
patched where needed to simulate day rollovers.
"""

from __future__ import annotations

from datetime import date, datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest

from src.execution.daily_pnl_tracker import DailyPnLTracker

_ET = ZoneInfo("America/New_York")


# ─────────────────────────────────────────────────────────────────────────────
# Baseline capture
# ─────────────────────────────────────────────────────────────────────────────

def test_baseline_capture_on_first_update():
    """First update() call sets the baseline; P&L is 0."""
    tracker = DailyPnLTracker(daily_loss_limit_pct=3.0)
    result = tracker.update(100_000.0)

    assert result is False                    # no halt on first call
    assert tracker.day_start_net_liq == 100_000.0
    assert tracker.daily_pnl_pct == 0.0
    assert tracker.daily_pnl_usd == 0.0
    assert tracker.is_halted() is False


# ─────────────────────────────────────────────────────────────────────────────
# P&L calculations
# ─────────────────────────────────────────────────────────────────────────────

def test_positive_pnl_calculation():
    """Net liquidation increase produces positive P&L."""
    tracker = DailyPnLTracker()
    tracker.update(100_000.0)
    tracker.update(102_000.0)

    assert tracker.daily_pnl_usd == pytest.approx(2_000.0)
    assert tracker.daily_pnl_pct == pytest.approx(2.0)
    assert tracker.is_halted() is False


def test_negative_pnl_calculation():
    """Net liquidation decrease produces negative P&L."""
    tracker = DailyPnLTracker()
    tracker.update(100_000.0)
    tracker.update(98_500.0)

    assert tracker.daily_pnl_usd == pytest.approx(-1_500.0)
    assert tracker.daily_pnl_pct == pytest.approx(-1.5)
    assert tracker.is_halted() is False


# ─────────────────────────────────────────────────────────────────────────────
# Halt trigger
# ─────────────────────────────────────────────────────────────────────────────

def test_halt_triggers_at_exactly_limit():
    """Halt triggers when P&L reaches exactly -3%."""
    tracker = DailyPnLTracker(daily_loss_limit_pct=3.0)
    tracker.update(100_000.0)
    result = tracker.update(97_000.0)  # exactly -3%

    assert result is True
    assert tracker.is_halted() is True
    assert tracker.daily_pnl_pct == pytest.approx(-3.0)
    assert tracker.halt_triggered_at is not None


def test_halt_triggers_beyond_limit():
    """Halt triggers when P&L exceeds the limit."""
    tracker = DailyPnLTracker(daily_loss_limit_pct=3.0)
    tracker.update(100_000.0)
    result = tracker.update(95_000.0)  # -5%

    assert result is True
    assert tracker.is_halted() is True


def test_halt_does_not_trigger_below_limit():
    """P&L at -2.9% does NOT trigger halt (within tolerance)."""
    tracker = DailyPnLTracker(daily_loss_limit_pct=3.0)
    tracker.update(100_000.0)
    result = tracker.update(97_100.0)  # -2.9%

    assert result is False
    assert tracker.is_halted() is False


# ─────────────────────────────────────────────────────────────────────────────
# Halt latching
# ─────────────────────────────────────────────────────────────────────────────

def test_halt_is_latched():
    """Once halted, recovery of net_liq does NOT un-halt."""
    tracker = DailyPnLTracker(daily_loss_limit_pct=3.0)
    tracker.update(100_000.0)
    tracker.update(96_000.0)  # -4% → halt

    assert tracker.is_halted() is True

    # Net liq recovers above baseline
    tracker.update(105_000.0)
    assert tracker.is_halted() is True  # still halted


def test_update_returns_true_only_once():
    """update() returns True exactly once when halt first triggers."""
    tracker = DailyPnLTracker(daily_loss_limit_pct=3.0)
    tracker.update(100_000.0)

    first  = tracker.update(96_000.0)   # triggers halt
    second = tracker.update(95_000.0)   # already halted
    third  = tracker.update(94_000.0)   # still halted

    assert first is True
    assert second is False
    assert third is False


# ─────────────────────────────────────────────────────────────────────────────
# Day rollover
# ─────────────────────────────────────────────────────────────────────────────

def test_day_rollover_resets_halt():
    """A new trading day resets the baseline and clears the halt flag."""
    tracker = DailyPnLTracker(daily_loss_limit_pct=3.0)

    day1 = datetime(2026, 4, 10, 14, 0, tzinfo=_ET)
    day2 = datetime(2026, 4, 11, 10, 0, tzinfo=_ET)

    with patch("src.execution.daily_pnl_tracker.datetime") as mock_dt:
        mock_dt.now.return_value = day1
        mock_dt.side_effect = lambda *a, **kw: datetime(*a, **kw)
        tracker.update(100_000.0)
        tracker.update(96_000.0)  # -4% → halt
        assert tracker.is_halted() is True

        # Simulate next day
        mock_dt.now.return_value = day2
        tracker.update(96_000.0)  # first reading of new day → new baseline

        assert tracker.is_halted() is False
        assert tracker.day_start_net_liq == 96_000.0
        assert tracker.daily_pnl_pct == 0.0


def test_day_rollover_allows_new_halt():
    """After day rollover, a new halt can trigger on the new day."""
    tracker = DailyPnLTracker(daily_loss_limit_pct=3.0)

    day1 = datetime(2026, 4, 10, 14, 0, tzinfo=_ET)
    day2 = datetime(2026, 4, 11, 10, 0, tzinfo=_ET)

    with patch("src.execution.daily_pnl_tracker.datetime") as mock_dt:
        mock_dt.now.return_value = day1
        mock_dt.side_effect = lambda *a, **kw: datetime(*a, **kw)

        tracker.update(100_000.0)
        tracker.update(96_000.0)  # halt on day 1
        assert tracker.is_halted() is True

        # Day 2
        mock_dt.now.return_value = day2
        tracker.update(96_000.0)  # baseline
        assert tracker.is_halted() is False

        result = tracker.update(93_120.0)  # -3% of 96k → halt again
        assert result is True
        assert tracker.is_halted() is True


# ─────────────────────────────────────────────────────────────────────────────
# Edge cases
# ─────────────────────────────────────────────────────────────────────────────

def test_zero_net_liq_ignored():
    """update(0.0) is silently ignored — no crash, no baseline set."""
    tracker = DailyPnLTracker()
    result = tracker.update(0.0)

    assert result is False
    assert tracker.day_start_net_liq is None
    assert tracker.daily_pnl_pct == 0.0
    assert tracker.daily_pnl_usd == 0.0
    assert tracker.is_halted() is False


def test_negative_net_liq_ignored():
    """Negative net_liq values are silently ignored."""
    tracker = DailyPnLTracker()
    result = tracker.update(-5_000.0)

    assert result is False
    assert tracker.day_start_net_liq is None


def test_custom_limit():
    """Non-default limit (5%) works correctly."""
    tracker = DailyPnLTracker(daily_loss_limit_pct=5.0)
    tracker.update(100_000.0)

    # -3% should NOT trigger with a 5% limit
    result_3pct = tracker.update(97_000.0)
    assert result_3pct is False
    assert tracker.is_halted() is False

    # -5% should trigger
    result_5pct = tracker.update(95_000.0)
    assert result_5pct is True
    assert tracker.is_halted() is True


def test_no_baseline_returns_safe_defaults():
    """Before any update(), all properties return safe defaults."""
    tracker = DailyPnLTracker()
    assert tracker.is_halted() is False
    assert tracker.daily_pnl_pct == 0.0
    assert tracker.daily_pnl_usd == 0.0
    assert tracker.day_start_net_liq is None
    assert tracker.halt_triggered_at is None
