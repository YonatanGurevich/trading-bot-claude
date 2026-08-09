"""
test_daily_lookahead.py — The backtester must never leak a session's own
daily bar into that session's trading decisions.

Why this suite exists
─────────────────────
Daily bars are date-stamped at naive-UTC midnight (``2024-01-03 00:00`` is the
2024-01-03 session).  Converting that stamp to Eastern time moves it to
**19:00 on 2024-01-02**, so the harness's original flush gate —

    while daily_et[i] <= bar_et:  engine.update_daily(...)

— handed engines the session-D daily bar, *close included*, before session D's
first intraday bar.  Every engine whose daily layer reads the newest bar
(``df.iloc[-1]``, an EMA/SMA over the buffer, or a ``get_slice`` ending at
``_bar_idx_daily``) was therefore deciding session-D trades while already
knowing how session D closed.  Live trading cannot do this: the daily bar
does not exist until 16:00 ET.

The invariant these tests pin down:

    **An engine deciding a trade during session D can only ever see daily
    bars for sessions ≤ D-1.**

Both halves matter and both are asserted below:
  * no bar dated ≥ D is delivered during session D (no look-ahead), and
  * every bar dated ≤ D-1 *has* been delivered by session D's first tick
    (no over-correction — the fix must not starve the daily layer).

Companion test: ``tests/unit/test_orb_engine.py::test_daily_lookahead_defence``
covers ORBEngine's own in-engine defence, which is belt-and-braces on top of
the harness gate fixed here.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple
from unittest.mock import MagicMock, patch
from zoneinfo import ZoneInfo

import pytest

from src.backtest.backtester import Backtester, _daily_sessions, _session_gap_pct
from src.core.indicator_precomputer import IndicatorPrecomputer, PrecomputedIndicatorStore
from src.core.models import Bar
from src.strategy.strategy_engine import StrategyEngine

_UTC = ZoneInfo("UTC")
_ET  = ZoneInfo("America/New_York")

# 09:30 ET is 14:30 UTC in winter (EST, UTC-5).  All synthetic sessions in
# this module are winter sessions so the offset is constant.
_SESSION_OPEN_UTC_HOUR = 14
_SESSION_OPEN_UTC_MIN  = 30


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic bar builders
# ─────────────────────────────────────────────────────────────────────────────

def _sessions(n: int, start: date = date(2024, 1, 8)) -> List[date]:
    """``n`` consecutive weekday sessions starting at *start* (a Monday)."""
    out: List[date] = []
    d = start
    while len(out) < n:
        if d.weekday() < 5:      # Mon–Fri
            out.append(d)
        d += timedelta(days=1)
    return out


def _daily_bar(session: date, close: float = 100.0) -> Bar:
    """
    A daily bar for *session*, stamped the way BarCache/IBKR stamp them:
    naive UTC midnight on the session date.
    """
    return Bar(
        timestamp = datetime(session.year, session.month, session.day),
        open      = close - 1.0,
        high      = close + 1.0,
        low       = close - 2.0,
        close     = close,
        volume    = 10_000,
    )


def _intraday_bars(session: date, count: int = 6, minutes: int = 15) -> List[Bar]:
    """``count`` consecutive intraday bars from 09:30 ET on *session*."""
    base = datetime(
        session.year, session.month, session.day,
        _SESSION_OPEN_UTC_HOUR, _SESSION_OPEN_UTC_MIN,
    )
    return [
        Bar(
            timestamp = base + timedelta(minutes=minutes * i),
            open      = 100.0,
            high      = 100.5,
            low       =  99.5,
            close     = 100.2,
            volume    = 1_000,
        )
        for i in range(count)
    ]


def _et_session_of(bar: Bar) -> date:
    """ET session an intraday bar belongs to."""
    return bar.timestamp.replace(tzinfo=_UTC).astimezone(_ET).date()


# ─────────────────────────────────────────────────────────────────────────────
# Recording engine — captures what the harness had fed it at each decision
# ─────────────────────────────────────────────────────────────────────────────

class _RecordingEngine:
    """
    Minimal :class:`StrategyBase`-shaped stub that records, for every intraday
    tick, which daily / SPY-daily sessions the harness had already flushed.

    Never emits a signal, so the simulation runs end-to-end without opening
    positions and the recording covers every bar in the feed.
    """

    #: (ticker, intraday session, daily sessions seen, spy sessions seen)
    observations: List[Tuple[str, date, List[date], List[date]]] = []

    def __init__(self, ticker: str = "TEST", **_kwargs) -> None:
        self.ticker       = ticker
        self.daily_seen:  List[date] = []
        self.spy_seen:    List[date] = []
        # simulate_from_bars reads these for its [SWEEP] warmup diagnostics.
        self._buf_daily: List[Bar] = []
        self._buf_1h:    List[Bar] = []
        self._buf_15m:   List[Bar] = []
        self._buf_spy:   List[Bar] = []

    # ── Feed methods ─────────────────────────────────────────────────────────
    def update_daily(self, bar: Bar) -> None:
        self.daily_seen.append(bar.timestamp.date())
        self._buf_daily.append(bar)

    def update_spy_daily(self, bar: Bar) -> None:
        self.spy_seen.append(bar.timestamp.date())
        self._buf_spy.append(bar)

    def update_1h(self, bar: Bar) -> None:
        self._buf_1h.append(bar)

    def prime_15m_buffer(self, bars: List[Bar]) -> None:
        self._buf_15m.extend(bars)

    # ── Decision points — record the information set, emit nothing ───────────
    def _record(self, bar: Bar) -> None:
        _RecordingEngine.observations.append(
            (self.ticker, _et_session_of(bar), list(self.daily_seen), list(self.spy_seen))
        )

    def process_15m(self, bar: Bar, cycle_id: str = "") -> None:
        self._buf_15m.append(bar)
        self._record(bar)
        return None

    def process_5m(self, bar: Bar, cycle_id: str = "") -> None:
        self._record(bar)
        return None

    def reset(self) -> None:
        pass

    def is_emergency_exit(self, *_args, **_kwargs) -> bool:
        return False

    def get_last_scores(self) -> dict:
        return {}


@pytest.fixture(autouse=True)
def _clear_observations():
    """Each test starts with an empty observation log."""
    _RecordingEngine.observations = []
    yield
    _RecordingEngine.observations = []


# ─────────────────────────────────────────────────────────────────────────────
# Shared assertion — the invariant itself
# ─────────────────────────────────────────────────────────────────────────────

def _assert_no_lookahead(
    observations: List[Tuple[str, date, List[date], List[date]]],
    all_daily_sessions: List[date],
    all_spy_sessions: Optional[List[date]] = None,
) -> None:
    """
    Assert the two halves of the invariant over every recorded decision.

    Args:
        observations:       Records from :class:`_RecordingEngine`.
        all_daily_sessions: Every ticker daily session present in the feed.
        all_spy_sessions:   Every SPY daily session in the feed (None to skip).
    """
    assert observations, "no decisions were recorded — the feed never reached the engine"

    for ticker, session, daily_seen, spy_seen in observations:
        # ── (a) No look-ahead: nothing dated on or after the current session
        late = [d for d in daily_seen if d >= session]
        assert not late, (
            f"{ticker} saw daily bars {late} while trading session {session} — "
            f"session D's own daily bar must not be visible during session D"
        )

        # ── (b) No over-correction: every prior session HAS been delivered
        expected_prior = [d for d in all_daily_sessions if d < session]
        assert daily_seen == expected_prior, (
            f"{ticker} on {session}: daily buffer {daily_seen} != "
            f"expected prior sessions {expected_prior}"
        )

        if all_spy_sessions is not None:
            late_spy = [d for d in spy_seen if d >= session]
            assert not late_spy, (
                f"{ticker} saw SPY daily bars {late_spy} while trading "
                f"session {session} — the market gate is leaking too"
            )
            assert spy_seen == [d for d in all_spy_sessions if d < session]


# ─────────────────────────────────────────────────────────────────────────────
# Group 1 — Session-date helpers
# ─────────────────────────────────────────────────────────────────────────────

def test_daily_sessions_reads_the_date_not_the_et_conversion():
    """
    ``_daily_sessions`` must return the stamped date verbatim.  Converting a
    UTC-midnight daily stamp to ET yields the PREVIOUS calendar day — which is
    precisely the off-by-one-session bug.
    """
    bars = [_daily_bar(date(2024, 1, 3)), _daily_bar(date(2024, 1, 4))]
    assert _daily_sessions(bars) == [date(2024, 1, 3), date(2024, 1, 4)]

    # Demonstrate the trap the helper avoids.
    naive_et = bars[0].timestamp.replace(tzinfo=_UTC).astimezone(_ET).date()
    assert naive_et == date(2024, 1, 2)     # one session early — the old gate


def test_session_gap_pct_uses_the_session_open_only():
    """
    The gap field reads the entry session's OPEN (public at 09:30 ET) against
    the prior session's CLOSE.  It must never touch the session's own close.
    """
    sess  = _sessions(3)
    bars  = [_daily_bar(s, close=100.0) for s in sess]
    # Session 3 opens at 104 (its close is 105 — must be ignored).
    bars[2] = Bar(timestamp=datetime(sess[2].year, sess[2].month, sess[2].day),
                  open=104.0, high=110.0, low=103.0, close=105.0, volume=1)

    # Two sessions flushed (indices 0,1) → bars[2] is the entry session.
    assert _session_gap_pct(bars, flushed=2, session=sess[2]) == "4.00"   # 104 vs 100


def test_session_gap_pct_returns_blank_when_session_bar_is_missing():
    """A halted / missing session must not silently report a stale gap."""
    sess = _sessions(3)
    bars = [_daily_bar(s) for s in sess[:2]]
    assert _session_gap_pct(bars, flushed=2, session=sess[2]) == ""       # past the end
    assert _session_gap_pct(bars, flushed=0, session=sess[0]) == ""       # no prior bar


# ─────────────────────────────────────────────────────────────────────────────
# Group 2 — simulate_multi_ticker (the path run_backtest.py uses)
# ─────────────────────────────────────────────────────────────────────────────

def _run_multi(timeframe: str = "15m", n_sessions: int = 5) -> Tuple[List[date], List[date]]:
    """
    Drive ``simulate_multi_ticker`` with the recording engine over
    *n_sessions* synthetic sessions.  Returns (daily sessions, spy sessions).
    """
    sess        = _sessions(n_sessions)
    daily_bars  = [_daily_bar(s, close=100.0 + i) for i, s in enumerate(sess)]
    spy_bars    = [_daily_bar(s, close=500.0 + i) for i, s in enumerate(sess)]
    intraday: List[Bar] = []
    for s in sess:
        intraday.extend(_intraday_bars(s, count=6, minutes=5 if timeframe == "5m" else 15))

    ticker_bars: Dict[str, Dict[str, List[Bar]]] = {
        "TEST": {"daily": daily_bars, "1h": [], timeframe: intraday}
    }

    # The recording engine never signals, so entry-window settings are
    # irrelevant — process_15m/process_5m is called for every bar regardless.
    with patch("src.backtest.backtester.StrategyEngine", _RecordingEngine):
        Backtester.simulate_multi_ticker(ticker_bars=ticker_bars, spy_bars=spy_bars)
    return [b.timestamp.date() for b in daily_bars], [b.timestamp.date() for b in spy_bars]


def test_multi_ticker_never_leaks_the_current_session_daily_bar():
    """
    The primary backtest path: on every 15m decision, the engine's daily
    buffer must end at the PREVIOUS session.
    """
    daily_sessions, spy_sessions = _run_multi(timeframe="15m")
    _assert_no_lookahead(_RecordingEngine.observations, daily_sessions, spy_sessions)


def test_multi_ticker_5m_path_never_leaks_either():
    """5-minute triggers (confluence_5m, CCS, ORB) use the same flush loop."""
    daily_sessions, spy_sessions = _run_multi(timeframe="5m")
    _assert_no_lookahead(_RecordingEngine.observations, daily_sessions, spy_sessions)


def test_multi_ticker_first_session_has_an_empty_daily_buffer():
    """
    Nothing precedes the first session, so its daily buffer must be empty —
    the old gate handed it that session's own bar instead.
    """
    _run_multi()
    first_session = min(o[1] for o in _RecordingEngine.observations)
    first_obs = [o for o in _RecordingEngine.observations if o[1] == first_session]
    assert all(o[2] == [] for o in first_obs)
    assert all(o[3] == [] for o in first_obs)


def test_multi_ticker_poisoned_session_bar_is_invisible_all_day():
    """
    End-to-end poison test (mirrors the ORB engine's own defence test): a
    session whose daily bar carries an absurd close must not be observable
    at any tick of that session.
    """
    sess       = _sessions(4)
    poisoned   = sess[2]
    daily_bars = [_daily_bar(s, close=100.0) for s in sess]
    daily_bars[2] = Bar(timestamp=datetime(poisoned.year, poisoned.month, poisoned.day),
                        open=100.0, high=999.0, low=1.0, close=888.0, volume=9_000_000)

    intraday: List[Bar] = []
    for s in sess:
        intraday.extend(_intraday_bars(s, count=6))

    with patch("src.backtest.backtester.StrategyEngine", _RecordingEngine):
        Backtester.simulate_multi_ticker(
            ticker_bars = {"TEST": {"daily": daily_bars, "1h": [], "15m": intraday}},
            spy_bars    = [],
        )

    same_day = [o for o in _RecordingEngine.observations if o[1] == poisoned]
    assert same_day, "the poisoned session produced no ticks"
    assert all(poisoned not in o[2] for o in same_day)

    # …and it IS visible the next session, so the gate defers rather than drops.
    next_day = [o for o in _RecordingEngine.observations if o[1] == sess[3]]
    assert next_day and all(poisoned in o[2] for o in next_day)


# ─────────────────────────────────────────────────────────────────────────────
# Group 3 — simulate_from_bars (the run_sweep.py path)
# ─────────────────────────────────────────────────────────────────────────────

def test_simulate_from_bars_never_leaks_the_current_session_daily_bar():
    """The sweep path shares the bug and must share the fix."""
    sess       = _sessions(5)
    daily_bars = [_daily_bar(s, close=100.0 + i) for i, s in enumerate(sess)]
    spy_bars   = [_daily_bar(s, close=500.0 + i) for i, s in enumerate(sess)]
    intraday: List[Bar] = []
    for s in sess:
        intraday.extend(_intraday_bars(s, count=6))

    Backtester.simulate_from_bars(
        ticker        = "TEST",
        bars_daily    = daily_bars,
        bars_1h       = [],
        bars_15m      = intraday,
        spy_bars      = spy_bars,
        engine_class  = _RecordingEngine,
        engine_kwargs = {},
    )

    _assert_no_lookahead(
        _RecordingEngine.observations,
        [b.timestamp.date() for b in daily_bars],
        [b.timestamp.date() for b in spy_bars],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Group 4 — _backtest_ticker (the Backtester.run() path)
# ─────────────────────────────────────────────────────────────────────────────

def test_backtest_ticker_never_leaks_the_current_session_daily_bar():
    """
    The third flush site.  ``_load_bars`` is stubbed so the test stays fully
    offline — no IBKR connection, no cache dependency.
    """
    sess       = _sessions(5)
    daily_bars = [_daily_bar(s, close=100.0 + i) for i, s in enumerate(sess)]
    spy_bars   = [_daily_bar(s, close=500.0 + i) for i, s in enumerate(sess)]
    intraday: List[Bar] = []
    for s in sess:
        intraday.extend(_intraday_bars(s, count=6))

    bt = Backtester.__new__(Backtester)          # bypass __init__ (needs IBKR wiring)
    bt._spy_daily    = spy_bars
    bt._vix_daily    = []
    bt._daily_start  = "20240101"
    bt._1h_start     = "20240101"
    bt.start_date    = "20240108"
    bt.request_delay = 0.0
    bt.trade_logger  = MagicMock()

    def _fake_load(ticker: str, start: str, bar_size: str) -> List[Bar]:
        return {"1 day": daily_bars, "1 hour": [], "15 mins": intraday}[bar_size]

    bt._load_bars = _fake_load   # type: ignore[assignment]

    with patch("src.backtest.backtester.StrategyEngine", _RecordingEngine):
        bt._backtest_ticker("TEST")

    _assert_no_lookahead(
        _RecordingEngine.observations,
        [b.timestamp.date() for b in daily_bars],
        [b.timestamp.date() for b in spy_bars],
    )


# ─────────────────────────────────────────────────────────────────────────────
# Group 5 — the precomputed fast-path must not peek past the raw buffer
# ─────────────────────────────────────────────────────────────────────────────

def test_precomputed_daily_slice_ends_at_the_last_flushed_bar():
    """
    Engines on the precomputed fast-path read
    ``store.get_slice(ticker, "daily", self._bar_idx_daily, N)`` instead of
    their raw deque.  ``_bar_idx_daily`` is advanced *only* by
    ``update_daily``, so the harness gate governs both paths — this test pins
    that coupling: the slice's last row is the last flushed bar, never the
    unflushed session-D bar sitting in the full precomputed series.
    """
    sess       = _sessions(60)
    daily_bars = [_daily_bar(s, close=100.0 + i) for i, s in enumerate(sess)]

    store = PrecomputedIndicatorStore()
    store.add("TEST", "daily", IndicatorPrecomputer.precompute_daily(daily_bars))

    engine = StrategyEngine(ticker="TEST", indicator_store=store)

    # Flush everything up to (but excluding) the final session, exactly as the
    # fixed harness would during that final session.
    for bar in daily_bars[:-1]:
        engine.update_daily(bar)

    sliced = store.get_slice("TEST", "daily", engine._bar_idx_daily, 250)
    assert sliced is not None
    assert sliced.iloc[-1]["close"] == pytest.approx(daily_bars[-2].close)
    assert sliced.iloc[-1]["close"] != pytest.approx(daily_bars[-1].close)
    # Raw buffer and precomputed slice agree on "the newest bar I may use".
    assert engine._buf_daily[-1].close == pytest.approx(sliced.iloc[-1]["close"])
