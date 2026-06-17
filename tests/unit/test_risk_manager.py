"""
test_risk_manager.py — Unit tests for the RiskManager class.

Tests cover:
  • Fixed-USD mode construction and update immunity
  • Pct-of-NetLiq mode construction, seeding, and dynamic updates
  • Guards against zero / missing NetLiquidation
  • Daily P&L tracker delegation (is_halted, daily_pnl_tracker property)
  • One-shot Discord notification on daily loss limit breach
  • Short-borrow filter: shares check, fee check, both-pass path
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from src.execution.risk_manager import RiskManager
from src.execution.ibkr_connector import ShortAvailability


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_risk_manager(**kwargs) -> tuple[RiskManager, MagicMock, MagicMock]:
    """
    Return (risk_manager, mock_connector, mock_discord).

    Keyword arguments are forwarded to RiskManager.__init__ so individual
    tests can override the defaults (risk_pct=0.005, account_size=100_000).
    """
    connector = MagicMock()
    discord   = MagicMock()
    rm = RiskManager(connector=connector, discord=discord, **kwargs)
    return rm, connector, discord


def _short_avail(
    shares_available: float = 10_000.0,
    borrow_fee_pct:   float = 1.0,
    factor:           float = 2.5,
    available:        bool  = True,
    reason:           str   = "",
) -> ShortAvailability:
    """Build a ShortAvailability dataclass with sensible defaults."""
    return ShortAvailability(
        available        = available,
        factor           = factor,
        shares_available = shares_available,
        borrow_fee_pct   = borrow_fee_pct,
        reason           = reason,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Construction — fixed-USD mode
# ─────────────────────────────────────────────────────────────────────────────

def test_fixed_mode_initial_risk_dollars():
    """risk_usd sets a constant _risk_dollars; mode is 'fixed'."""
    rm, _, _ = _make_risk_manager(risk_usd=500.0)

    assert rm.get_current_risk_dollars() == pytest.approx(500.0)
    assert rm.risk_mode == "fixed"
    assert rm.risk_pct is None


def test_fixed_mode_update_does_not_change_risk_dollars():
    """In fixed mode, update() with any NetLiquidation must not alter _risk_dollars."""
    rm, _, _ = _make_risk_manager(risk_usd=500.0)
    rm.update({"NetLiquidation": 200_000.0})

    assert rm.get_current_risk_dollars() == pytest.approx(500.0)


# ─────────────────────────────────────────────────────────────────────────────
# Construction — pct-of-NetLiq mode
# ─────────────────────────────────────────────────────────────────────────────

def test_pct_mode_seeds_from_account_size():
    """Without a prior update, risk_dollars = account_size × risk_pct."""
    rm, _, _ = _make_risk_manager(risk_pct=0.005, account_size=100_000.0)

    assert rm.get_current_risk_dollars() == pytest.approx(500.0)
    assert rm.risk_mode == "pct"
    assert rm.risk_pct == pytest.approx(0.005)


def test_pct_mode_update_recalculates_risk_dollars():
    """update() with a valid NetLiquidation rewrites _risk_dollars in pct mode."""
    rm, _, _ = _make_risk_manager(risk_pct=0.005, account_size=100_000.0)
    rm.update({"NetLiquidation": 120_000.0})

    assert rm.get_current_risk_dollars() == pytest.approx(600.0)


def test_pct_mode_second_update_with_different_netliq():
    """Consecutive updates produce the latest value each time."""
    rm, _, _ = _make_risk_manager(risk_pct=0.01, account_size=50_000.0)
    rm.update({"NetLiquidation": 80_000.0})
    assert rm.get_current_risk_dollars() == pytest.approx(800.0)

    rm.update({"NetLiquidation": 90_000.0})
    assert rm.get_current_risk_dollars() == pytest.approx(900.0)


# ─────────────────────────────────────────────────────────────────────────────
# Guards — invalid / missing account summary data
# ─────────────────────────────────────────────────────────────────────────────

def test_update_with_zero_netliq_leaves_risk_dollars_unchanged():
    """Zero NetLiquidation must not overwrite a valid prior value."""
    rm, _, _ = _make_risk_manager(risk_pct=0.005, account_size=100_000.0)
    rm.update({"NetLiquidation": 0.0})

    assert rm.get_current_risk_dollars() == pytest.approx(500.0)


def test_update_with_negative_netliq_leaves_risk_dollars_unchanged():
    """Negative NetLiquidation (data error) must not overwrite a valid prior value."""
    rm, _, _ = _make_risk_manager(risk_pct=0.005, account_size=100_000.0)
    rm.update({"NetLiquidation": -1_000.0})

    assert rm.get_current_risk_dollars() == pytest.approx(500.0)


def test_update_with_missing_key_leaves_risk_dollars_unchanged():
    """An empty / unrelated dict must not touch _risk_dollars or raise."""
    rm, _, _ = _make_risk_manager(risk_pct=0.005, account_size=100_000.0)
    rm.update({})

    assert rm.get_current_risk_dollars() == pytest.approx(500.0)


# ─────────────────────────────────────────────────────────────────────────────
# Daily P&L kill-switch delegation
# ─────────────────────────────────────────────────────────────────────────────

def test_is_halted_returns_false_initially():
    """No data yet → not halted."""
    rm, _, _ = _make_risk_manager()
    assert rm.is_halted() is False


def test_daily_pnl_tracker_property_returns_owned_instance():
    """daily_pnl_tracker property returns the same DailyPnLTracker every call."""
    rm, _, _ = _make_risk_manager()
    tracker = rm.daily_pnl_tracker
    assert tracker is rm.daily_pnl_tracker   # identity, not equality


def test_daily_pnl_usd_and_pct_proxy_correctly():
    """daily_pnl_usd / daily_pnl_pct proxy through to DailyPnLTracker."""
    rm, _, _ = _make_risk_manager()
    # Before any update, both should be 0.0 (no baseline yet).
    assert rm.daily_pnl_usd == pytest.approx(0.0)
    assert rm.daily_pnl_pct == pytest.approx(0.0)

    rm.update({"NetLiquidation": 100_000.0})   # sets baseline
    rm.update({"NetLiquidation": 102_000.0})   # +$2k / +2 %
    assert rm.daily_pnl_usd == pytest.approx(2_000.0)
    assert rm.daily_pnl_pct == pytest.approx(2.0)


# ─────────────────────────────────────────────────────────────────────────────
# Daily loss limit: halt + one-shot Discord notification
# ─────────────────────────────────────────────────────────────────────────────

def test_daily_loss_limit_halt_and_discord_notification():
    """
    When NetLiquidation drops below the daily loss threshold the first time,
    is_halted() must become True and Discord must be notified exactly once.
    """
    rm, _, discord = _make_risk_manager(
        risk_usd             = 500.0,
        daily_loss_limit_pct = 3.0,
    )

    # Establish baseline at $100,000.
    rm.update({"NetLiquidation": 100_000.0})
    assert rm.is_halted() is False

    # Drop 3.1 % below baseline → breaches the 3 % limit.
    rm.update({"NetLiquidation": 96_900.0})
    assert rm.is_halted() is True
    discord.notify_daily_loss_limit.assert_called_once()


def test_daily_loss_limit_discord_notification_fires_only_once():
    """
    A second update below the threshold must NOT fire the Discord notification
    again — DailyPnLTracker returns True only on the first breach.
    """
    rm, _, discord = _make_risk_manager(
        risk_usd             = 500.0,
        daily_loss_limit_pct = 3.0,
    )

    rm.update({"NetLiquidation": 100_000.0})   # baseline
    rm.update({"NetLiquidation": 96_900.0})    # first breach → discord fires
    rm.update({"NetLiquidation": 96_000.0})    # still halted → no second fire

    discord.notify_daily_loss_limit.assert_called_once()


# ─────────────────────────────────────────────────────────────────────────────
# Short-borrow filter
# ─────────────────────────────────────────────────────────────────────────────

def test_check_short_borrow_fails_when_insufficient_shares():
    """
    shares_available < shares × 1.5 buffer → returns False.

    200 shares requested × 1.5 = 300 required; only 100 available → skip.
    """
    rm, connector, _ = _make_risk_manager()
    connector.query_short_availability.return_value = _short_avail(
        shares_available = 100.0,
        borrow_fee_pct   = 1.0,
    )

    assert rm.check_short_borrow("TSLA", 200) is False
    connector.query_short_availability.assert_called_once_with(
        symbol="TSLA", timeout=5.0
    )


def test_check_short_borrow_fails_when_fee_too_high():
    """
    borrow_fee_pct > 8.0 % → returns False, even if shares are plentiful.
    """
    rm, connector, _ = _make_risk_manager()
    connector.query_short_availability.return_value = _short_avail(
        shares_available = 10_000.0,
        borrow_fee_pct   = 10.0,   # exceeds 8 % cap
    )

    assert rm.check_short_borrow("NVDA", 100) is False


def test_check_short_borrow_passes_when_both_conditions_met():
    """
    shares_available ≥ required AND fee ≤ 8 % → returns True.

    200 shares × 1.5 = 300 required; 500 available → OK.  Fee = 3 % → OK.
    """
    rm, connector, _ = _make_risk_manager()
    connector.query_short_availability.return_value = _short_avail(
        shares_available = 500.0,
        borrow_fee_pct   = 3.0,
        factor           = 2.5,
    )

    assert rm.check_short_borrow("AAPL", 200) is True


def test_check_short_borrow_exact_buffer_boundary():
    """
    shares_available == shares × 1.5 exactly → passes (≥, not >).
    """
    rm, connector, _ = _make_risk_manager()
    connector.query_short_availability.return_value = _short_avail(
        shares_available = 300.0,   # exactly 200 × 1.5
        borrow_fee_pct   = 5.0,
    )

    assert rm.check_short_borrow("MSFT", 200) is True


def test_check_short_borrow_exact_fee_boundary():
    """
    borrow_fee_pct == 8.0 exactly → passes (≤, not <).
    """
    rm, connector, _ = _make_risk_manager()
    connector.query_short_availability.return_value = _short_avail(
        shares_available = 1_000.0,
        borrow_fee_pct   = 8.0,   # exactly at the cap
    )

    assert rm.check_short_borrow("AMZN", 100) is True


# ─────────────────────────────────────────────────────────────────────────────
# Display properties
# ─────────────────────────────────────────────────────────────────────────────

def test_daily_loss_limit_pct_property():
    """daily_loss_limit_pct property echoes the constructor argument."""
    rm, _, _ = _make_risk_manager(daily_loss_limit_pct=5.0)
    assert rm.daily_loss_limit_pct == pytest.approx(5.0)
