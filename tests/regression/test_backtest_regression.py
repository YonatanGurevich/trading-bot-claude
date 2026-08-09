"""
test_backtest_regression.py — Regression suite for the AAPL January 2025 backtest.

All tests in this module share a single session-scoped fixture that:
  1. Checks whether the JSON fixture files exist (skip everything if not).
  2. Loads bars from JSON and converts ISO timestamps back to naive datetimes.
  3. Loads expected_results.json.
  4. Runs Backtester.simulate_multi_ticker with the STEP4 configuration.
  5. Returns (trades, expected) for each test to consume.

Prerequisite:
    Run tests/regression/fixtures/generate_fixtures.py once (with TWS running)
    to produce the JSON fixture files that this suite reads.

Baseline history
----------------
2026-08-09 — daily-bar look-ahead removed from the backtest harness.  Daily
    (and SPY-daily) bars are stamped at UTC midnight, which converts to 19:00
    ET on the PREVIOUS calendar day, so the old ``daily_et <= bar_et`` flush
    gate handed engines session D's daily bar — close included — before
    session D's first intraday bar.  The daily-bias and SPY market-gate layers
    were therefore reading today's outcome while deciding today's trades.
    Flushing is now gated on the session date (only sessions ≤ D-1 visible).
    Effect on this fixture: **2 trades / net -$83.08 → 1 trade / net -$98.92**.
    The trade that disappeared was a winner the daily gate only admitted
    because it already knew how the session closed.  The baseline moved
    because the old numbers were wrong, not because the fix was tuned.

STEP4 configuration:
    engine_kwargs   = {min_daily_score=4, min_1h_score=4, min_15m_score=4, min_spy_score=3}
    portfolio_value = $100,000
    risk_per_trade  = $100
    min_risk/share  = $0.20
    max_concurrent  = 4
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from zoneinfo import ZoneInfo

from src.backtest.backtester import Backtester
from src.core.models import Bar, Trade, TradeAction

_FIXTURES_DIR = Path(__file__).parent / "fixtures"
_UTC = ZoneInfo("UTC")
_ET  = ZoneInfo("America/New_York")

# STEP4 engine parameters
_ENGINE_KWARGS = {
    "min_daily_score": 4,
    "min_1h_score":    4,
    "min_15m_score":   4,
    "min_spy_score":   3,
}
_PORTFOLIO_VALUE    = 100_000.0
_RISK_PER_TRADE     = 100.0
_MIN_RISK_PER_SHARE = 0.20
_MAX_CONCURRENT     = 4


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _load_bars(path: Path) -> list[Bar]:
    """
    Load a list of Bar objects from a JSON fixture file.

    Timestamps are stored as ISO-8601 strings and converted back to naive
    datetime objects (matching IBKR's formatDate=1 output — naive UTC for
    intraday bars, naive midnight UTC for daily bars).
    """
    with open(path) as f:
        records = json.load(f)
    return [
        Bar(
            timestamp = datetime.fromisoformat(r["timestamp"]),
            open      = r["open"],
            high      = r["high"],
            low       = r["low"],
            close     = r["close"],
            volume    = r["volume"],
        )
        for r in records
    ]


def _to_et(ts: datetime) -> datetime:
    """Convert a naive UTC timestamp to a naive Eastern Time datetime."""
    return ts.replace(tzinfo=_UTC).astimezone(_ET).replace(tzinfo=None)


# ─────────────────────────────────────────────────────────────────────────────
# Session fixture
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def regression_data() -> tuple[list[Trade], dict[str, Any]]:
    """
    Session-scoped fixture that loads fixture JSON files, runs the backtest,
    and returns (trades, expected_results).

    Skips the entire module if the fixture files are not present.
    """
    required_files = [
        _FIXTURES_DIR / "aapl_daily.json",
        _FIXTURES_DIR / "aapl_1h.json",
        _FIXTURES_DIR / "aapl_15m.json",
        _FIXTURES_DIR / "spy_daily.json",
        _FIXTURES_DIR / "expected_results.json",
    ]
    for fpath in required_files:
        if not fpath.exists():
            pytest.skip(
                f"Fixture file missing: {fpath.name} — "
                "run tests/regression/fixtures/generate_fixtures.py first"
            )

    # Load bars
    aapl_daily = _load_bars(_FIXTURES_DIR / "aapl_daily.json")
    aapl_1h    = _load_bars(_FIXTURES_DIR / "aapl_1h.json")
    aapl_15m   = _load_bars(_FIXTURES_DIR / "aapl_15m.json")
    spy_daily  = _load_bars(_FIXTURES_DIR / "spy_daily.json")

    # Load expected results
    with open(_FIXTURES_DIR / "expected_results.json") as f:
        expected = json.load(f)

    # Run backtest
    ticker_bars = {
        "AAPL": {
            "daily": aapl_daily,
            "1h":    aapl_1h,
            "15m":   aapl_15m,
        }
    }

    trades = Backtester.simulate_multi_ticker(
        ticker_bars        = ticker_bars,
        spy_bars           = spy_daily,
        engine_kwargs      = _ENGINE_KWARGS,
        portfolio_value    = _PORTFOLIO_VALUE,
        risk_per_trade     = _RISK_PER_TRADE,
        max_concurrent     = _MAX_CONCURRENT,
        min_risk_per_share = _MIN_RISK_PER_SHARE,
    )

    return trades, expected


# ─────────────────────────────────────────────────────────────────────────────
# Regression test class
# ─────────────────────────────────────────────────────────────────────────────

class TestAAPLJan2025Regression:
    """
    Deterministic regression checks for the AAPL January 2025 backtest.

    All tests consume the shared session fixture so the backtest runs only once.
    EXPIRED trades are excluded from all counting/metrics (consistent with
    how generate_fixtures.py computed the expected values).
    """

    def _closed_trades(self, trades: list[Trade]) -> list[Trade]:
        """Return only non-EXPIRED trades."""
        return [t for t in trades if t.action != TradeAction.EXPIRED]

    def test_trade_count(self, regression_data):
        """Total number of non-EXPIRED trades must match the fixture."""
        trades, expected = regression_data
        closed = self._closed_trades(trades)
        assert len(closed) == expected["total_trades"]

    def test_net_pnl(self, regression_data):
        """Net P&L must match the fixture value within ±$0.01."""
        trades, expected = regression_data
        closed  = self._closed_trades(trades)
        net_pnl = sum(t.pnl for t in closed if t.pnl is not None)
        assert abs(net_pnl - expected["net_pnl"]) <= 0.01

    def test_no_overnight_holds(self, regression_data):
        """
        Every closed trade must open and close on the same calendar day in ET.
        Day-trading rules prohibit overnight holds.
        """
        trades, _ = regression_data
        for trade in self._closed_trades(trades):
            entry_et = _to_et(trade.entry_time)
            exit_et  = _to_et(trade.exit_time)
            assert entry_et.date() == exit_et.date(), (
                f"{trade.ticker}: entry {entry_et.date()} ≠ exit {exit_et.date()}"
            )

    def test_no_late_entries(self, regression_data):
        """
        No trade may have been entered at or after 15:30 ET (the no-entry cutoff).
        """
        from datetime import time as dtime
        _CUTOFF = dtime(15, 30)

        trades, _ = regression_data
        for trade in self._closed_trades(trades):
            entry_et_time = _to_et(trade.entry_time).time()
            assert entry_et_time < _CUTOFF, (
                f"{trade.ticker}: entry at {entry_et_time} >= 15:30 ET"
            )

    def test_max_concurrent_never_exceeded(self, regression_data):
        """
        At every moment a position is opened, the count of simultaneously open
        positions must not exceed max_concurrent (4).

        Implementation: build half-open intervals [entry_time, exit_time) for
        every trade.  At each entry point, count how many intervals include
        that moment.
        """
        trades, _ = regression_data
        closed = self._closed_trades(trades)

        if not closed:
            pytest.skip("No closed trades in fixture — cannot validate concurrency")

        for pivot in closed:
            # Count trades whose open interval [entry, exit) includes pivot.entry_time
            count = sum(
                1
                for t in closed
                if t.entry_time <= pivot.entry_time < t.exit_time
            )
            assert count <= _MAX_CONCURRENT, (
                f"At {pivot.entry_time}: {count} concurrent positions "
                f"> max_concurrent={_MAX_CONCURRENT}"
            )

    def test_min_risk_per_share_enforced(self, regression_data):
        """
        Every trade's risk per share (entry_price − stop_loss) must be at least
        $0.20 — the min_risk_per_share guard.
        """
        trades, _ = regression_data
        for trade in self._closed_trades(trades):
            rps = trade.entry_price - trade.stop_loss
            assert rps >= _MIN_RISK_PER_SHARE - 1e-9, (
                f"{trade.ticker}: rps=${rps:.4f} < ${_MIN_RISK_PER_SHARE}"
            )
