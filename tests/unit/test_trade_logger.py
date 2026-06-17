"""
test_trade_logger.py — Unit tests for TradeLogger's TSV output.

Uses pytest's tmp_path fixture so every test gets its own isolated directory.
No global logger state is polluted because each test constructs its own
TradeLogger instance pointing at that isolated directory.

TSV column layout (from _TSV_HEADER):
  TIMESTAMP  TICKER  ACTION  PRICE  SL  TP  SHARES  PNL  NOTES
"""

from __future__ import annotations

from datetime import datetime

import pytest

from src.core.models import SetupPattern, Trade, TradeAction
from src.core.trade_logger import TradeLogger, _TSV_HEADER
from src.core.trading_decisions_logger import fmt_bar_ts


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _setup_logger(tmp_path) -> TradeLogger:
    """Create and set up a fresh TradeLogger using a temp directory."""
    tl = TradeLogger(log_dir=str(tmp_path))
    tl.setup()
    return tl


def _read_tsv_lines(tl: TradeLogger) -> list[str]:
    """Close the logger and return all non-empty lines from the TSV file."""
    tl.close()
    return [line for line in tl._trade_path.read_text(encoding="utf-8").splitlines() if line]


def _make_trade(
    ticker:       str      = "AAPL",
    entry_price:  float    = 150.0,
    stop_loss:    float    = 148.0,
    take_profit:  float    = 156.0,
    shares:       int      = 50,
    entry_time:   datetime = datetime(2025, 1, 15, 14, 30),   # 14:30 UTC = 09:30 ET
    exit_time:    datetime | None = None,
    exit_price:   float | None    = None,
    action:       TradeAction | None = None,
    pnl:          float | None    = None,
    pnl_pct:      float | None    = None,
) -> Trade:
    return Trade(
        ticker      = ticker,
        entry_time  = entry_time,
        entry_price = entry_price,
        stop_loss   = stop_loss,
        take_profit = take_profit,
        pattern     = SetupPattern.EXTREME_CONFLUENCE.value,
        shares      = shares,
        exit_time   = exit_time,
        exit_price  = exit_price,
        action      = action,
        pnl         = pnl,
        pnl_pct     = pnl_pct,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Tests
# ─────────────────────────────────────────────────────────────────────────────

def test_tsv_header_written(tmp_path):
    """
    After setup(), the first line of the TSV file must be exactly _TSV_HEADER.
    """
    tl = _setup_logger(tmp_path)
    lines = _read_tsv_lines(tl)

    assert lines[0] == _TSV_HEADER


def test_entry_row_converts_utc_to_et(tmp_path):
    """
    log_entry() must convert the naive UTC entry_time to Eastern Time before
    writing to the TSV.

    14:30 UTC on 2025-01-15  (January = EST = UTC-5)
    → 09:30 ET on 2025-01-15.
    """
    tl    = _setup_logger(tmp_path)
    trade = _make_trade(
        entry_time = datetime(2025, 1, 15, 14, 30),   # 14:30 UTC = 09:30 ET
    )
    tl.log_entry(trade)
    lines = _read_tsv_lines(tl)

    # lines[0] = header, lines[1] = ENTRY row
    assert len(lines) >= 2
    entry_row = lines[1]
    timestamp_col = entry_row.split("\t")[0]
    assert timestamp_col == "2025-01-15 09:30:00"


def test_exit_row_pnl_formatted(tmp_path):
    """
    log_exit() for a TP_HIT trade must write a PNL column formatted as
    "+N.NN (m.mm%)" — specifically, the sign must be present for positive P&L.
    """
    tl = _setup_logger(tmp_path)

    # 50 shares × $6 per share = +$300.00
    trade = _make_trade(
        entry_price = 150.0,
        exit_price  = 156.0,
        shares      = 50,
        exit_time   = datetime(2025, 1, 15, 15, 0),
        action      = TradeAction.TP_HIT,
        pnl         = 300.0,
        pnl_pct     = 4.0,
    )
    tl.log_exit(trade)
    lines = _read_tsv_lines(tl)

    # lines[0] = header, lines[1] = EXIT row
    assert len(lines) >= 2
    exit_row = lines[1]
    cols     = exit_row.split("\t")

    # Column index 7 (0-based) = PNL
    pnl_col = cols[7]
    assert "+300.00" in pnl_col


# ─────────────────────────────────────────────────────────────────────────────
# fmt_bar_ts tests
# ─────────────────────────────────────────────────────────────────────────────

def test_fmt_bar_ts_no_offset():
    """
    Without bar_minutes the timestamp is formatted as-is (bar open time).
    Naive UTC 14:50 → 10:50 ET (EDT, UTC-4 in April).
    """
    ts = datetime(2026, 4, 9, 14, 50)   # naive UTC — bar opens at 14:50
    result = fmt_bar_ts(ts)
    assert result == "2026-04-09T10:50"


def test_fmt_bar_ts_5m_bar_shifts_to_close():
    """
    bar_minutes=5 shifts the timestamp by 5 minutes so the log entry reflects
    the bar *close* time, not the bar open.
    Naive UTC 14:50 + 5m = 14:55 UTC → 10:55 ET (EDT, UTC-4 in April).
    """
    ts = datetime(2026, 4, 9, 14, 50)   # naive UTC bar open
    result = fmt_bar_ts(ts, bar_minutes=5)
    assert result == "2026-04-09T10:55"


def test_fmt_bar_ts_15m_bar_shifts_to_close():
    """
    bar_minutes=15 shifts by 15 minutes for 15-minute bars.
    Naive UTC 14:30 + 15m = 14:45 UTC → 10:45 ET (EDT, UTC-4 in April).
    """
    ts = datetime(2026, 4, 9, 14, 30)   # naive UTC bar open
    result = fmt_bar_ts(ts, bar_minutes=15)
    assert result == "2026-04-09T10:45"


def test_fmt_bar_ts_midnight_boundary():
    """
    Shifting across an hour boundary works correctly (59→00 wrap).
    Naive UTC 13:55 + 5m = 14:00 UTC → 10:00 ET (EDT).
    """
    ts = datetime(2026, 4, 9, 13, 55)
    result = fmt_bar_ts(ts, bar_minutes=5)
    assert result == "2026-04-09T10:00"


def test_daily_pnl_excludes_expired(tmp_path):
    """
    log_daily_pnl() must skip EXPIRED trades and write exactly one DAY_PNL
    row for the day that has a real closed trade.
    """
    tl = _setup_logger(tmp_path)

    # Real closed trade (TP_HIT)
    closed = _make_trade(
        ticker      = "AAPL",
        entry_price = 150.0,
        exit_price  = 156.0,
        shares      = 50,
        entry_time  = datetime(2025, 1, 15, 14, 30),
        exit_time   = datetime(2025, 1, 15, 15, 0),
        action      = TradeAction.TP_HIT,
        pnl         = 300.0,
        pnl_pct     = 4.0,
    )

    # EXPIRED trade — must be excluded from daily P&L
    expired = _make_trade(
        ticker      = "MSFT",
        entry_price = 300.0,
        exit_price  = 300.0,
        shares      = 10,
        entry_time  = datetime(2025, 1, 15, 14, 30),
        exit_time   = datetime(2025, 1, 15, 14, 30),
        action      = TradeAction.EXPIRED,
        pnl         = 0.0,
        pnl_pct     = 0.0,
    )

    tl.log_daily_pnl([closed, expired])
    lines = _read_tsv_lines(tl)

    # Count DAY_PNL rows (ACTION column == "DAY_PNL")
    day_pnl_rows = [line for line in lines if "\tDAY_PNL\t" in line]
    assert len(day_pnl_rows) == 1
