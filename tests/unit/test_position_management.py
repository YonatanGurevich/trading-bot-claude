"""
test_position_management.py — Unit tests for Backtester position-management logic.

Tests are split into two groups:

  1. Pure tests of _check_exit_static — no mocking needed; these exercise the
     SL/TP resolution rules directly using _Position and Bar objects.

  2. Integration-style tests of simulate_multi_ticker — these require a patched
     StrategyEngine so we can inject specific signals at known bar timestamps
     without running the full indicator stack.

Timezone note
─────────────
IBKR bar timestamps are naive UTC.  The backtester converts to ET for all
time-of-day comparisons.

  14:30 UTC → 09:30 ET  (January, EST = UTC-5)
  20:15 UTC → 15:15 ET
  20:30 UTC → 15:30 ET  (no-entry cutoff)
  20:45 UTC → 15:45 ET  (EOD force-close)
"""

from __future__ import annotations

import math
from datetime import datetime, timedelta
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest

from src.backtest.backtester import Backtester, _Position
from src.core.models import Bar, EntrySignal, SetupPattern, Trade, TradeAction

_ET_PATTERN = SetupPattern.EXTREME_CONFLUENCE


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_bar(
    utc_hour:   int,
    utc_minute: int,
    open_:      float,
    high:       float,
    low:        float,
    close:      float,
    date:       tuple[int, int, int] = (2025, 1, 15),
) -> Bar:
    """Create a Bar with a naive UTC timestamp at the given hour:minute."""
    ts = datetime(date[0], date[1], date[2], utc_hour, utc_minute)
    return Bar(timestamp=ts, open=open_, high=high, low=low, close=close, volume=1_000_000)


def _make_trade(
    ticker:       str   = "TEST",
    entry_price:  float = 100.0,
    stop_loss:    float = 98.0,
    take_profit:  float = 106.0,
    shares:       int   = 50,
    utc_hour:     int   = 14,
    utc_minute:   int   = 30,
) -> Trade:
    """Create a minimal open Trade."""
    return Trade(
        ticker      = ticker,
        entry_time  = datetime(2025, 1, 15, utc_hour, utc_minute),
        entry_price = entry_price,
        stop_loss   = stop_loss,
        take_profit = take_profit,
        pattern     = _ET_PATTERN.value,
        shares      = shares,
    )


def _make_position(
    ticker:       str   = "TEST",
    entry_price:  float = 100.0,
    stop_loss:    float = 98.0,
    take_profit:  float = 106.0,
    shares:       int   = 50,
) -> _Position:
    """Create a _Position wrapping a freshly-opened Trade."""
    trade = _make_trade(
        ticker      = ticker,
        entry_price = entry_price,
        stop_loss   = stop_loss,
        take_profit = take_profit,
        shares      = shares,
    )
    return _Position(trade=trade, stop_loss=stop_loss, take_profit=take_profit)


def _make_signal(
    ticker:      str   = "TEST",
    entry_price: float = 100.0,
    stop_loss:   float = 98.0,
    bar:         Optional[Bar] = None,
) -> EntrySignal:
    """Create a minimal EntrySignal with a 1:3 R:R take-profit."""
    rps        = entry_price - stop_loss
    take_profit = entry_price + 3.0 * rps
    if bar is None:
        bar = _make_bar(14, 30, entry_price - 0.5, entry_price + 0.1, entry_price - 0.6, entry_price)
    return EntrySignal(
        ticker      = ticker,
        bar         = bar,
        entry_price = entry_price,
        stop_loss   = stop_loss,
        take_profit = take_profit,
        pattern     = _ET_PATTERN,
    )


def _mock_engine_cls(signal_map: dict):
    """
    Return a MagicMock StrategyEngine class whose instances fire signals
    according to signal_map: {bar.timestamp → EntrySignal | None}.

    Each mock instance has update_daily, update_1h, update_spy_daily, and
    reset as plain MagicMocks (they consume calls but do nothing).

    The returned class is suitable for patching src.backtester.StrategyEngine.
    """
    instances = []

    def _factory(*args, **kwargs):
        ticker = kwargs.get("ticker", "TEST")
        instance = MagicMock()
        instance.update_daily       = MagicMock()
        instance.update_1h          = MagicMock()
        instance.update_spy_daily   = MagicMock()
        instance.reset              = MagicMock()
        instance.is_emergency_exit  = MagicMock(return_value=False)

        def _process_15m(bar: Bar) -> Optional[EntrySignal]:
            return signal_map.get(bar.timestamp)

        instance.process_15m = _process_15m
        instances.append(instance)
        return instance

    cls = MagicMock(side_effect=_factory)
    cls._instances = instances
    return cls


def _ticker_bars(
    ticker: str,
    bars_15m: list[Bar],
    bars_daily: Optional[list[Bar]] = None,
    bars_1h: Optional[list[Bar]] = None,
) -> dict:
    """Build the ticker_bars dict expected by simulate_multi_ticker."""
    return {
        ticker: {
            "daily": bars_daily or [],
            "1h":    bars_1h    or [],
            "15m":   bars_15m,
        }
    }


def _run_single(
    ticker:             str,
    bars_15m:           list[Bar],
    signal_map:         dict,
    min_risk_per_share: float = 0.20,
    max_concurrent:     int   = 4,
    portfolio_value:    float = 100_000.0,
    risk_per_trade:     float = 100.0,
) -> list[Trade]:
    """
    Run simulate_multi_ticker with a patched StrategyEngine for one ticker.
    Returns all trades.
    """
    mock_cls = _mock_engine_cls(signal_map)
    tb = _ticker_bars(ticker, bars_15m)
    with patch("src.backtest.backtester.StrategyEngine", mock_cls):
        return Backtester.simulate_multi_ticker(
            ticker_bars        = tb,
            spy_bars           = [],
            engine_kwargs      = {},
            portfolio_value    = portfolio_value,
            risk_per_trade     = risk_per_trade,
            max_concurrent     = max_concurrent,
            min_risk_per_share = min_risk_per_share,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Group 1 — Pure _check_exit_static tests
# ─────────────────────────────────────────────────────────────────────────────

def test_tp_hit_within_bar():
    """
    Bar.high >= TP and bar.low > SL → TP_HIT exit at TP price.
    Neither gap-down (open > SL) nor both-within conflict.
    """
    pos = _make_position(entry_price=100.0, stop_loss=98.0, take_profit=106.0)
    # Bar touches TP (high=106.5) but low=99.0 stays above SL=98.0
    bar = _make_bar(15, 0, open_=101.0, high=106.5, low=99.0, close=104.0)
    result = Backtester._check_exit_static(pos, bar)
    assert result is not None
    assert result.action     == TradeAction.TP_HIT
    assert result.exit_price == pytest.approx(106.0)


def test_sl_hit_within_bar():
    """
    Bar.low <= SL and bar.high < TP → SL_HIT exit at SL price.
    """
    pos = _make_position(entry_price=100.0, stop_loss=98.0, take_profit=106.0)
    # Bar dips to 97.5 (low <= SL=98) but high=101 stays below TP=106
    bar = _make_bar(15, 0, open_=100.0, high=101.0, low=97.5, close=99.0)
    result = Backtester._check_exit_static(pos, bar)
    assert result is not None
    assert result.action     == TradeAction.SL_HIT
    assert result.exit_price == pytest.approx(98.0)


def test_sl_wins_when_both_hit_same_bar():
    """
    When both SL and TP fall within the bar's range, the conservative rule
    applies: SL_HIT (we assume the worst intraday path).
    """
    pos = _make_position(entry_price=100.0, stop_loss=98.0, take_profit=106.0)
    # Extreme bar: low=97.0 (below SL) and high=107.0 (above TP)
    bar = _make_bar(15, 0, open_=101.0, high=107.0, low=97.0, close=104.0)
    result = Backtester._check_exit_static(pos, bar)
    assert result is not None
    assert result.action     == TradeAction.SL_HIT
    assert result.exit_price == pytest.approx(98.0)


def test_no_exit_when_price_inside_range():
    """
    Bar stays entirely between SL and TP → no exit, returns None.
    """
    pos = _make_position(entry_price=100.0, stop_loss=98.0, take_profit=106.0)
    # Low=99.0 > SL=98 and high=103.0 < TP=106 → inside range
    bar = _make_bar(15, 0, open_=100.5, high=103.0, low=99.0, close=101.5)
    result = Backtester._check_exit_static(pos, bar)
    assert result is None


def test_exit_timestamp_stamped_at_bar_close_15m():
    """
    Exit events must be stamped at bar CLOSE (bar.timestamp + 15 min for 15m
    bars) so entries and exits share the bar-close timestamp convention.

    Without this, an entry on bar N (close-stamped) and an exit on bar N+1
    (previously open-stamped) would collide at the same timestamp.
    """
    pos = _make_position(entry_price=100.0, stop_loss=98.0, take_profit=106.0)
    bar = _make_bar(15, 0, open_=100.0, high=101.0, low=97.5, close=99.0)
    result = Backtester._check_exit_static(pos, bar)
    assert result is not None
    assert result.exit_time == bar.timestamp + timedelta(minutes=15)


def test_exit_timestamp_stamped_at_bar_close_5m():
    """
    When called with bar_dur_min=5, exit timestamps must be stamped at
    bar.timestamp + 5 min (for 5m-timeframe strategies like confluence_5m/CCS).
    """
    pos = _make_position(entry_price=100.0, stop_loss=98.0, take_profit=106.0)
    bar = _make_bar(15, 0, open_=100.0, high=101.0, low=97.5, close=99.0)
    result = Backtester._check_exit_static(pos, bar, bar_dur_min=5)
    assert result is not None
    assert result.exit_time == bar.timestamp + timedelta(minutes=5)


# ─────────────────────────────────────────────────────────────────────────────
# Group 2 — simulate_multi_ticker integration tests
# ─────────────────────────────────────────────────────────────────────────────

def test_no_entry_at_15_30_et():
    """
    A signal at 20:30 UTC (= 15:30 ET) must be blocked by the no-entry cutoff.
    No trades should result.
    """
    # 20:30 UTC = 15:30 ET in January (EST, UTC-5)
    signal_ts = datetime(2025, 1, 15, 20, 30)
    bar_signal = _make_bar(20, 30, open_=100.0, high=101.0, low=99.0, close=100.5)

    # Second bar just after — but the position was never opened
    bar_after = _make_bar(20, 45, open_=100.5, high=101.5, low=100.0, close=101.0)

    signal = _make_signal(ticker="TEST", entry_price=100.5, stop_loss=99.5, bar=bar_signal)
    signal_map = {signal_ts: signal}

    trades = _run_single("TEST", [bar_signal, bar_after], signal_map)
    # No trade should have been opened since the signal fired at 15:30 ET
    assert len(trades) == 0


def test_entry_allowed_at_15_15_et():
    """
    A signal at 20:15 UTC (= 15:15 ET) is before the 15:30 cutoff, so the
    position must open.  The 20:45 bar (15:45 ET) then forces an EOD close.
    """
    signal_ts  = datetime(2025, 1, 15, 20, 15)
    bar_signal = _make_bar(20, 15, open_=100.0, high=100.5, low=99.5, close=100.2)

    # EOD bar at 15:45 ET (20:45 UTC)
    bar_eod    = _make_bar(20, 45, open_=100.3, high=101.0, low=100.0, close=100.8)

    signal = _make_signal(ticker="TEST", entry_price=100.2, stop_loss=99.5, bar=bar_signal)
    signal_map = {signal_ts: signal}

    trades = _run_single("TEST", [bar_signal, bar_eod], signal_map)

    # Position must have been opened and then EOD-closed
    closed = [t for t in trades if t.exit_time is not None]
    assert len(closed) == 1
    assert closed[0].action == TradeAction.EOD


def test_eod_close_at_15_45_et():
    """
    When there is an open position and a bar arrives at 20:45 UTC (15:45 ET),
    the position must be force-closed via EOD at bar.open.
    """
    signal_ts  = datetime(2025, 1, 15, 18, 0)    # 13:00 ET — well before cutoff
    bar_signal = _make_bar(18, 0, open_=100.0, high=100.5, low=99.5, close=100.2)

    # Several in-range bars so SL/TP is never hit
    bar_mid1 = _make_bar(18, 15, open_=100.2, high=100.4, low=100.0, close=100.3)
    bar_mid2 = _make_bar(18, 30, open_=100.3, high=100.5, low=100.1, close=100.4)

    # EOD bar at 15:45 ET (20:45 UTC); open=100.6 is inside SL/TP range
    eod_open = 100.6
    bar_eod  = _make_bar(20, 45, open_=eod_open, high=101.0, low=100.2, close=100.8)

    signal = _make_signal(ticker="TEST", entry_price=100.2, stop_loss=99.5, bar=bar_signal)
    signal_map = {signal_ts: signal}

    trades = _run_single(
        "TEST",
        [bar_signal, bar_mid1, bar_mid2, bar_eod],
        signal_map,
    )

    assert len(trades) == 1
    t = trades[0]
    assert t.action      == TradeAction.EOD
    assert t.exit_price  == pytest.approx(eod_open)
    # EOD exit timestamp must be stamped at bar close (21:00 UTC = 16:00 ET),
    # matching the bar-close convention used for ENTRY events.
    assert t.exit_time   == bar_eod.timestamp + timedelta(minutes=15)


def test_min_risk_per_share_filter():
    """
    A signal where (entry_price - stop_loss) < min_risk_per_share ($0.20)
    must be skipped — zero trades should result.
    """
    signal_ts  = datetime(2025, 1, 15, 15, 30)    # 10:30 ET — fine timing
    bar_signal = _make_bar(15, 30, open_=100.0, high=100.5, low=99.9, close=100.1)

    # rps = 100.1 - 99.98 = $0.12 — below the $0.20 minimum
    signal = _make_signal(ticker="TEST", entry_price=100.1, stop_loss=99.98, bar=bar_signal)
    signal_map = {signal_ts: signal}

    trades = _run_single(
        "TEST",
        [bar_signal],
        signal_map,
        min_risk_per_share=0.20,
    )
    assert len(trades) == 0


def test_max_concurrent_blocks_fifth_position():
    """
    With max_concurrent=4 and 5 tickers all firing signals at the same bar
    timestamp, exactly 4 positions should open (the fifth is rejected by the
    portfolio-level concurrent limit).
    """
    tickers = [f"TICK{i}" for i in range(5)]

    # Common bar timestamp for all signals — 15:30 UTC = 10:30 ET (first valid entry)
    signal_ts = datetime(2025, 1, 15, 15, 30)

    # Each ticker needs two bars: the signal bar and a second bar at a safe time
    # so positions can be EOD-closed at 20:45 (15:45 ET)
    def _bars_for(tkr: str) -> list[Bar]:
        bar_sig = _make_bar(15, 30, open_=100.0, high=100.5, low=99.5, close=100.2,
                            date=(2025, 1, 15))
        bar_eod = _make_bar(20, 45, open_=100.2, high=101.0, low=100.0, close=100.8,
                            date=(2025, 1, 15))
        return [bar_sig, bar_eod]

    # Build a signal map per ticker.  We need per-ticker engine instances because
    # simulate_multi_ticker creates one StrategyEngine per ticker.
    # Strategy: use a closure that captures the ticker name.
    instances_map: dict[str, object] = {}   # ticker → mock engine instance

    all_ticker_bars: dict = {}
    per_ticker_signals: dict[str, dict] = {}

    for tkr in tickers:
        bar_sig = _make_bar(15, 30, open_=100.0, high=100.5, low=99.5, close=100.2)
        bar_eod = _make_bar(20, 45, open_=100.2, high=101.0, low=100.0, close=100.8)
        all_ticker_bars[tkr] = {"daily": [], "1h": [], "15m": [bar_sig, bar_eod]}
        sig = EntrySignal(
            ticker      = tkr,
            bar         = bar_sig,
            entry_price = 100.2,
            stop_loss   = 99.5,    # rps = 0.70 — well above the $0.20 minimum
            take_profit = 102.3,
            pattern     = _ET_PATTERN,
        )
        per_ticker_signals[tkr] = {signal_ts: sig}

    # Build mock class: each instance created with ticker=X uses that ticker's map
    def _factory(*args, **kwargs):
        tkr = kwargs.get("ticker", "UNKNOWN")
        instance = MagicMock()
        instance.update_daily     = MagicMock()
        instance.update_1h        = MagicMock()
        instance.update_spy_daily = MagicMock()
        instance.reset            = MagicMock()
        smap = per_ticker_signals.get(tkr, {})

        def _process(bar: Bar, _smap=smap) -> Optional[EntrySignal]:
            return _smap.get(bar.timestamp)

        instance.process_15m = _process
        return instance

    mock_cls = MagicMock(side_effect=_factory)

    with patch("src.backtest.backtester.StrategyEngine", mock_cls):
        trades = Backtester.simulate_multi_ticker(
            ticker_bars        = all_ticker_bars,
            spy_bars           = [],
            engine_kwargs      = {},
            portfolio_value    = 100_000.0,
            risk_per_trade     = 100.0,
            max_concurrent     = 4,
            min_risk_per_share = 0.20,
        )

    # Exactly 4 of the 5 tickers should have resulted in closed (EOD) trades
    assert len(trades) == 4


def test_position_sizing_basic():
    """
    With risk_per_trade=$100 and rps=$0.50, shares = floor(100 / 0.50) = 200.
    Verify the Trade recorded by simulate_multi_ticker has 200 shares.
    """
    signal_ts  = datetime(2025, 1, 15, 15, 30)    # 10:30 ET
    bar_signal = _make_bar(15, 30, open_=100.0, high=100.5, low=99.5, close=100.0)
    bar_eod    = _make_bar(20, 45, open_=100.1, high=100.5, low=99.8, close=100.2)

    # rps = 100.0 - 99.5 = $0.50 → shares = floor(100 / 0.50) = 200
    signal = _make_signal(ticker="TEST", entry_price=100.0, stop_loss=99.5, bar=bar_signal)
    signal_map = {signal_ts: signal}

    trades = _run_single(
        "TEST",
        [bar_signal, bar_eod],
        signal_map,
        risk_per_trade     = 100.0,
        min_risk_per_share = 0.20,
    )

    assert len(trades) == 1
    assert trades[0].shares == 200
