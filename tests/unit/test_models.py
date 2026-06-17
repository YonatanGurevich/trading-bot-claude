"""
test_models.py — Unit tests for pure data-class logic in models.py.

No mocking, no I/O, no external dependencies.  Every test exercises
properties computed directly from dataclass field values.
"""

from __future__ import annotations

from datetime import datetime

import pytest

from src.core.models import BacktestResult, SetupPattern, Trade, TradeAction


# ─────────────────────────────────────────────────────────────────────────────
# BacktestResult.profit_factor
# ─────────────────────────────────────────────────────────────────────────────

def _result(gross_profit: float, gross_loss: float) -> BacktestResult:
    """Helper: create a minimal BacktestResult with the given gross values."""
    wins   = 1 if gross_profit > 0 else 0
    losses = 1 if gross_loss   < 0 else 0
    return BacktestResult(
        start_date      = "2025-01-01",
        end_date        = "2025-01-31",
        tickers_scanned = 1,
        tickers_traded  = 1,
        total_trades    = wins + losses,
        winning_trades  = wins,
        losing_trades   = losses,
        total_pnl       = gross_profit + gross_loss,
        gross_profit    = gross_profit,
        gross_loss      = gross_loss,
    )


def test_profit_factor_normal():
    """gross_profit=300, gross_loss=-100 → profit_factor=3.0."""
    result = _result(gross_profit=300.0, gross_loss=-100.0)
    assert result.profit_factor == pytest.approx(3.0)


def test_profit_factor_no_losses():
    """When gross_loss is zero and there is profit, PF should be infinity."""
    result = _result(gross_profit=200.0, gross_loss=0.0)
    assert result.profit_factor == float("inf")


def test_profit_factor_no_wins():
    """When gross_profit is zero, PF should be 0.0."""
    result = _result(gross_profit=0.0, gross_loss=-200.0)
    assert result.profit_factor == pytest.approx(0.0)


# ─────────────────────────────────────────────────────────────────────────────
# BacktestResult.win_rate
# ─────────────────────────────────────────────────────────────────────────────

def test_win_rate():
    """3 winning trades out of 10 total → win_rate == 30.0."""
    result = BacktestResult(
        start_date      = "2025-01-01",
        end_date        = "2025-01-31",
        tickers_scanned = 5,
        tickers_traded  = 3,
        total_trades    = 10,
        winning_trades  = 3,
        losing_trades   = 7,
        total_pnl       = -50.0,
        gross_profit    = 150.0,
        gross_loss      = -200.0,
    )
    assert result.win_rate == pytest.approx(30.0)


# ─────────────────────────────────────────────────────────────────────────────
# Trade — risk / reward properties
# ─────────────────────────────────────────────────────────────────────────────

def _open_trade(
    entry_price: float = 100.0,
    stop_loss:   float = 98.0,
    take_profit: float = 104.0,
) -> Trade:
    """Helper: create a minimal open Trade."""
    return Trade(
        ticker      = "TEST",
        entry_time  = datetime(2025, 1, 15, 14, 30),
        entry_price = entry_price,
        stop_loss   = stop_loss,
        take_profit = take_profit,
        pattern     = SetupPattern.EXTREME_CONFLUENCE.value,
        shares      = 50,
    )


def test_trade_risk_reward_properties():
    """
    Trade.risk  = entry_price − stop_loss  (per-share downside)
    Trade.reward = take_profit − entry_price (per-share upside)
    Trade.is_open returns True when no exit_time is set.
    """
    trade = _open_trade(entry_price=100.0, stop_loss=98.0, take_profit=104.0)
    assert trade.risk   == pytest.approx(2.0)
    assert trade.reward == pytest.approx(4.0)
    assert trade.is_open is True


def test_trade_is_open_false_after_exit():
    """A Trade with exit_time set must report is_open == False."""
    trade = _open_trade()
    # Simulate the backtester closing the trade
    trade.exit_time  = datetime(2025, 1, 15, 15, 0)
    trade.exit_price = 104.0
    trade.action     = TradeAction.TP_HIT
    trade.pnl        = (104.0 - 100.0) * 50
    trade.pnl_pct    = (4.0 / 100.0) * 100

    assert trade.is_open is False
