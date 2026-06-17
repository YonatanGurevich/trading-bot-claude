"""
conftest.py — Shared pytest fixtures and factory functions.

Available factories (imported automatically by pytest from any test file
in the tests/ tree):

    bar(ts, open_, high, low, close, volume)  →  Bar
    et_bar(year, month, day, hour, minute, open_, close, high, low, volume)  →  Bar
    closed_trade(...)  →  Trade  (fully exited, pnl filled in)

All IBKR timestamps are naive UTC datetimes — this matches the formatDate=1
behaviour in the real connector.  ET times are derived by treating the naive
UTC value as UTC and converting.
"""

from __future__ import annotations

import math


# ─────────────────────────────────────────────────────────────────────────────
# Custom CLI options (must live in the root conftest so they are registered
# before pytest parses arguments)
# ─────────────────────────────────────────────────────────────────────────────

def pytest_addoption(parser):
    """
    --save  Keep generated output files (trades TSV, analytics TSV) after a
            slow regression run instead of deleting them.  Useful for
            inspecting which trades changed when the regression fails.
    """
    parser.addoption(
        "--save",
        action="store_true",
        default=False,
        help=(
            "Keep generated trades TSV files in data/simulation-results/ "
            "after a slow regression run instead of deleting them."
        ),
    )
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest

from src.core.models import Bar, SetupPattern, Trade, TradeAction

_UTC = ZoneInfo("UTC")
_ET  = ZoneInfo("America/New_York")


# ─────────────────────────────────────────────────────────────────────────────
# Bar factories
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def bar():
    """
    Factory fixture: returns a thin Bar constructor.

    Usage inside a test:
        def test_something(bar):
            b = bar(datetime(2025, 1, 15, 14, 30), 100.0, 101.0, 99.0, 100.5)
    """
    def _make(
        ts:     datetime,
        open_:  float,
        high:   float,
        low:    float,
        close:  float,
        volume: int = 1_000_000,
    ) -> Bar:
        return Bar(
            timestamp = ts,
            open      = open_,
            high      = high,
            low       = low,
            close     = close,
            volume    = volume,
        )
    return _make


@pytest.fixture
def et_bar():
    """
    Factory fixture: creates an intraday Bar at a given Eastern Time, stored
    internally as a naive UTC datetime (matching IBKR's formatDate=1 output).

    Args:
        year, month, day, hour, minute  — ET wall-clock time
        open_, close                    — required OHLC values
        high                            — defaults to max(open_, close) + 0.05
        low                             — defaults to min(open_, close) - 0.05
        volume                          — defaults to 1_000_000

    Usage inside a test:
        def test_something(et_bar):
            b = et_bar(2025, 1, 15, 9, 30, open_=100.0, close=101.0)
    """
    def _make(
        year:   int,
        month:  int,
        day:    int,
        hour:   int,
        minute: int,
        open_:  float,
        close:  float,
        high:   float | None = None,
        low:    float | None = None,
        volume: int = 1_000_000,
    ) -> Bar:
        # Build the ET-aware datetime, then convert to naive UTC
        et_dt  = datetime(year, month, day, hour, minute, tzinfo=_ET)
        utc_dt = et_dt.astimezone(_UTC).replace(tzinfo=None)

        if high is None:
            high = max(open_, close) + 0.05
        if low is None:
            low = min(open_, close) - 0.05

        return Bar(
            timestamp = utc_dt,
            open      = open_,
            high      = high,
            low       = low,
            close     = close,
            volume    = volume,
        )
    return _make


# ─────────────────────────────────────────────────────────────────────────────
# Trade factory
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def closed_trade():
    """
    Factory fixture: returns a fully-closed Trade with pnl and pnl_pct filled in.

    Usage inside a test:
        def test_something(closed_trade):
            t = closed_trade(
                ticker="AAPL",
                entry_price=150.0, exit_price=155.0,
                stop_loss=148.0, take_profit=156.0,
                shares=50, action=TradeAction.TP_HIT,
                entry_dt=datetime(2025, 1, 15, 14, 30),
                exit_dt=datetime(2025, 1, 15, 15, 0),
            )
    """
    def _make(
        ticker:       str,
        entry_price:  float,
        exit_price:   float,
        stop_loss:    float,
        take_profit:  float,
        shares:       int,
        action:       TradeAction,
        entry_dt:     datetime,
        exit_dt:      datetime,
    ) -> Trade:
        per_share = exit_price - entry_price
        pnl       = per_share * shares
        pnl_pct   = (per_share / entry_price) * 100

        return Trade(
            ticker      = ticker,
            entry_time  = entry_dt,
            entry_price = entry_price,
            stop_loss   = stop_loss,
            take_profit = take_profit,
            pattern     = SetupPattern.EXTREME_CONFLUENCE.value,
            shares      = shares,
            exit_time   = exit_dt,
            exit_price  = exit_price,
            action      = action,
            pnl         = pnl,
            pnl_pct     = pnl_pct,
        )
    return _make
