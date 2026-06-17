"""
trading_decisions_logger.py — Dedicated logger for strategy evaluation decisions.

Provides a separate Python logger (``"trading_decisions"``) with its own
FileHandler that writes per-bar indicator values and layer pass/fail results
for every strategy evaluation.  Activated via the ``--log-trading-decisions``
CLI flag in both ``run_live.py`` and ``run_backtest.py``.

When the flag is **not** set, the logger has no handlers and all calls are
effectively free no-ops (Python's logging fast-path skips formatting when
no handler is attached).

Log format
----------
Pipe-delimited key=value sections — one line per layer, one summary per bar::

    2025-01-15T10:30 | ticker=AAPL engine=StrategyEngine layer=daily | score=5/5 need=5 PASS | close=148.50 SMA200=142.30 ... | aboveSMA200=T ...
    2025-01-15T10:30 | ticker=AAPL engine=StrategyEngine | SIGNAL entry=148.52 SL=147.10 TP=152.78 RR=1:3.00 risk_mult=1.0

Timestamps are converted from naive UTC to US/Eastern so that they
match the trades TSV and are directly comparable across all logs.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

_UTC = ZoneInfo("UTC")
_ET  = ZoneInfo("America/New_York")


# ── Module-level logger ─────────────────────────────────────────────────────
# Strategy engines import this logger and call  _td.debug(...)  in their
# _check_* methods.  When --log-trading-decisions is not set, no handler
# is attached and the calls are effectively no-ops.
_td = logging.getLogger("trading_decisions")
_td.propagate = False          # Never bubble up to the root logger
_td.setLevel(logging.DEBUG)    # Always active once a handler is attached


def configure(log_path: Path) -> None:
    """
    Attach a FileHandler to the trading-decisions logger.

    Call this once at startup (from ``run_live.py`` or ``run_backtest.py``)
    when ``--log-trading-decisions`` is set.

    Args:
        log_path: Absolute path to the output log file.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(log_path, encoding="utf-8")
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(logging.Formatter("%(message)s"))
    _td.addHandler(handler)


def is_enabled() -> bool:
    """Return True when the trading-decisions logger has at least one handler."""
    return bool(_td.handlers)


# ── Tiny helpers used by strategy engines ────────────────────────────────────

def _b(val: bool) -> str:
    """Convert a boolean to a compact ``T`` / ``F`` string for log output."""
    return "T" if val else "F"


def fmt_bar_ts(ts: datetime, bar_minutes: int = 0) -> str:
    """Convert a naive-UTC bar timestamp to an ET ISO string for the decisions log.

    Args:
        ts:           Naive-UTC bar timestamp (typically the bar *open* time as
                      returned by IBKR / BarCache).
        bar_minutes:  Bar duration in minutes.  When non-zero the timestamp is
                      shifted forward by this amount so that the logged timestamp
                      reflects the bar *close* time rather than the bar open.
                      Pass 5 for 5-minute bars, 15 for 15-minute bars, etc.
                      Defaults to 0 (no shift) for backward compatibility.
    """
    ts_close = ts + timedelta(minutes=bar_minutes)
    return ts_close.replace(tzinfo=_UTC).astimezone(_ET).strftime("%Y-%m-%dT%H:%M")


def log_bar(ticker: str, timeframe: str, bar) -> None:
    """Log a single OHLCV bar to the trading-decisions log for comparison.

    Writes one line per bar so live warmup bars and backtest bars can be
    diff'd side-by-side to find data discrepancies.

    Args:
        ticker:    Ticker symbol (e.g. "AAPL").
        timeframe: Human label — "daily", "1h", "15m", "5m", "spy_daily".
        bar:       A Bar object (timestamp, open, high, low, close, volume).
    """
    # Daily bars have midnight-UTC timestamps — show date only.
    # Intraday bars show full ET timestamp.
    ts = bar.timestamp
    if ts.hour == 0 and ts.minute == 0 and timeframe in ("daily", "spy_daily"):
        ts_str = ts.strftime("%Y-%m-%d")
    else:
        ts_str = ts.replace(tzinfo=_UTC).astimezone(_ET).strftime("%Y-%m-%dT%H:%M")

    _td.debug(
        f"BAR_{timeframe.upper()} | ticker={ticker} | {ts_str} | "
        f"O={bar.open:.2f} H={bar.high:.2f} L={bar.low:.2f} "
        f"C={bar.close:.2f} V={bar.volume:,}"
    )
