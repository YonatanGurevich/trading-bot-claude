"""
bar_builder.py — Real-time tick aggregation into OHLCV bars.

Provides three classes and four helper functions for building bars from
streaming IBKR market data (reqMktData) rather than keepUpToDate:

  TickBarBuilder        — accumulates raw last-price / volume ticks into a
                          single OHLCV bar.  One instance per ticker.
                          Thread-safe.  Used for both 5m and 15m bars
                          depending on the active scheduler mode.

  FifteenMinAccumulator — derives 15-minute bars from three consecutive
                          5-minute bars.  Used when the 5m scheduler is
                          active (confluence_5m strategy).  Not thread-safe
                          (only accessed from the bar scheduler thread).

  H1Accumulator         — derives 1-hour bars from completed 15-minute bars.
                          One instance per ticker.  Not thread-safe (only
                          accessed from the bar scheduler thread).

Helper functions:
  next_5m_boundary(now_et)    — next 5-minute bar-close boundary in ET
  next_15m_boundary(now_et)   — next 15-minute bar-close boundary in ET
  is_15m_boundary(boundary_et)— True when a 5m boundary also closes a 15m bar
  is_1h_boundary(boundary_et) — True when a 15m boundary also closes a 1H bar

Tick-type routing (matches IBKR EWrapper tickPrice / tickSize types):
  "last"       tickPrice type 4 — last sale price  → updates OHLC
  "bid"        tickPrice type 1 — best bid         → stored for mid fallback
  "ask"        tickPrice type 2 — best ask         → stored for mid fallback
  "last_size"  tickSize  type 5 — last trade size  → fallback volume only
  "volume_cum" tickSize  type 8 — cumulative daily volume (primary volume)

Volume strategy:
  Primary:  bar_volume = volume_cumulative_at_bar_end - volume_cumulative_at_bar_start
            (tickType 8, cumulative daily volume — accurate, avoids double-counting)
  Fallback: if tickType 8 has never arrived for this symbol, sum last_size ticks
            (tickType 5 — approximate; same-price trades may be sent multiple times)

Bar timestamp convention:
  All Bar.timestamp values are naive UTC (IBKR convention throughout the system).
  The bar scheduler is responsible for converting ET boundary times to naive UTC
  before calling finalize().

Concurrency / swap-and-process:
  TickBarBuilder.update() is called from the ibapi reader thread.
  TickBarBuilder.finalize() is called from the bar scheduler thread.
  A lock protects the mutable bar state.  Inside finalize() the lock is held
  only long enough to snapshot + reset state; the Bar is constructed outside
  the lock so ticks arriving during construction go into the NEW bar.
"""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta
from typing import List, Optional
from zoneinfo import ZoneInfo

from src.core.models import Bar

logger = logging.getLogger(__name__)

_ET  = ZoneInfo("America/New_York")
_UTC = ZoneInfo("UTC")

# US equity market open: 09:30 ET.
# 1H bars use TWS alignment: first bar is 30m (09:30–10:00), subsequent bars
# are top-of-hour (10:00, 11:00, 12:00, 13:00, 14:00, 15:00 ET).
_MARKET_OPEN_HOUR:   int = 9
_MARKET_OPEN_MINUTE: int = 30


# ─────────────────────────────────────────────────────────────────────────────
# Helper functions
# ─────────────────────────────────────────────────────────────────────────────

def next_5m_boundary(now_et: datetime) -> datetime:
    """
    Return the next 5-minute bar-close boundary strictly after now_et.

    Bar boundaries fall at :00, :05, :10, :15, … :55 of every hour (ET).
    The boundary represents the CLOSE of the 5-minute bar that started
    5 minutes earlier.  Calling this function at exactly 10:30:00 returns
    10:35:00 (the NEXT boundary), ensuring the loop always sleeps at least
    ~5 minutes per iteration.

    Args:
        now_et: Current time, tz-aware ET.

    Returns:
        Next 5-minute boundary, tz-aware ET.
    """
    truncated = now_et.replace(second=0, microsecond=0)
    remainder = truncated.minute % 5
    if remainder == 0:
        return truncated + timedelta(minutes=5)
    return truncated + timedelta(minutes=(5 - remainder))


def is_15m_boundary(boundary_et: datetime) -> bool:
    """
    Return True when a 5-minute boundary also closes a 15-minute bar.

    15m bars are aligned to US equity market open (09:30 ET):
        09:45, 10:00, 10:15, 10:30, …

    A 5m boundary at 09:45 closes the 09:30–09:45 15m bar, so this
    function returns True.  09:30 returns False (elapsed = 0).

    Args:
        boundary_et: A 5-minute bar boundary, tz-aware ET.

    Returns:
        True if this boundary also closes a 15-minute bar.
    """
    market_open = boundary_et.replace(
        hour        = _MARKET_OPEN_HOUR,
        minute      = _MARKET_OPEN_MINUTE,
        second      = 0,
        microsecond = 0,
    )
    elapsed_secs = (boundary_et - market_open).total_seconds()
    return elapsed_secs > 0 and elapsed_secs % 900 == 0


def next_15m_boundary(now_et: datetime) -> datetime:
    """
    Return the next 15-minute bar-close boundary strictly after now_et.

    Bar boundaries fall at :00, :15, :30, :45 of every hour (ET).
    The boundary represents the CLOSE of the 15-minute bar that started
    15 minutes earlier.  Calling this function at exactly 10:30:00 returns
    10:45:00 (the NEXT boundary), ensuring the loop always sleeps at least
    ~15 minutes per iteration.

    Args:
        now_et: Current time, tz-aware ET.

    Returns:
        Next 15-minute boundary, tz-aware ET.
    """
    # Truncate sub-minute precision to avoid drift from seconds/microseconds.
    truncated = now_et.replace(second=0, microsecond=0)
    remainder = truncated.minute % 15
    if remainder == 0:
        # Exactly on a boundary (or fractional seconds past it) — next is +15m.
        return truncated + timedelta(minutes=15)
    return truncated + timedelta(minutes=(15 - remainder))


def prior_15m_close_et(now_et: datetime) -> Optional[datetime]:
    """
    Return the ET close time of the most recently fully-closed RTH 15m bar.

    Used by warmup to compute a *frozen* target cutoff so every ticker filters
    its today-bars against the same value (avoiding the sequential race where
    early tickers see ``now_utc`` slightly before a boundary and late tickers
    see it slightly after).

    Boundary domain: 09:45, 10:00, 10:15, …, 15:45, 16:00 ET.

    Args:
        now_et: Current time, tz-aware ET.

    Returns:
        Tz-aware ET datetime of the most recently closed RTH 15m bar, or
        ``None`` if the RTH session has not yet produced a completed bar today
        (pre-market, weekend, or before 09:45 ET).
    """
    if now_et.weekday() >= 5:
        return None

    first_close = now_et.replace(
        hour        = _MARKET_OPEN_HOUR,
        minute      = _MARKET_OPEN_MINUTE + 15,
        second      = 0,
        microsecond = 0,
    )
    last_close = now_et.replace(hour=16, minute=0, second=0, microsecond=0)

    if now_et < first_close:
        return None
    if now_et >= last_close:
        return last_close

    floored_minute = (now_et.minute // 15) * 15
    return now_et.replace(minute=floored_minute, second=0, microsecond=0)


def is_1h_boundary(boundary_et: datetime) -> bool:
    """
    Return True when a 15-minute boundary also closes a 1-hour bar.

    1H bars use TWS alignment: the first bar of the RTH session is a 30-minute
    candle (09:30–10:00); subsequent bars are top-of-hour aligned.

        09:30 ─30m─▶ 10:00 ─60m─▶ 11:00 ─60m─▶ 12:00 … 15:00 ─60m─▶ 16:00

    So boundaries that close a 1H bar are at 10:00, 11:00, 12:00, 13:00,
    14:00, 15:00, and 16:00 ET.  09:30 itself returns False (market open —
    no 1H bar has closed yet), and any non-top-of-hour 15m boundary
    (10:15, 10:30, 10:45, …) also returns False.

    This alignment matches IBKR's historical 1H bars (``reqHistoricalData``
    with ``1 hour`` barSize and RTH only) as well as the TWS chart display.

    Args:
        boundary_et: A 15-minute bar boundary, tz-aware ET.

    Returns:
        True if this boundary also closes a 1-hour bar.
    """
    # Top-of-hour during RTH only.  Market opens at 09:30 ET, so the first
    # valid 1H close is 10:00 (covers the 30-min 09:30–10:00 bar); boundaries
    # at hour 9 or earlier are always False.
    return boundary_et.minute == 0 and boundary_et.hour > _MARKET_OPEN_HOUR


def bar_1h_duration(open_et: datetime) -> timedelta:
    """
    Return the TWS-aligned duration of a 1H bar given its open time.

    The first 1H bar of the RTH session (opens at 09:30 ET) is only 30
    minutes long; every other 1H bar is 60 minutes.

    Args:
        open_et: 1H bar open time, tz-aware ET.

    Returns:
        ``timedelta(minutes=30)`` for the 09:30 session-opening bar,
        ``timedelta(hours=1)`` for all other bars.
    """
    if (open_et.hour   == _MARKET_OPEN_HOUR and
        open_et.minute == _MARKET_OPEN_MINUTE):
        return timedelta(minutes=30)
    return timedelta(hours=1)


# ─────────────────────────────────────────────────────────────────────────────
# TickBarBuilder
# ─────────────────────────────────────────────────────────────────────────────

class TickBarBuilder:
    """
    Aggregates streaming last-price and volume ticks into a single 15-minute
    OHLCV bar.  The bar is finalised by the scheduler thread at each 15-minute
    boundary; ticks continue to arrive from the ibapi reader thread at all
    times.

    Thread safety — swap-and-process pattern:
        update() is called from the ibapi reader thread.
        finalize() is called from the bar scheduler thread.
        A lock guards the mutable bar state.  Inside finalize() the lock is
        held only for the snapshot + reset phase; Bar construction happens
        outside the lock so reader-thread ticks received during construction
        are written into the already-reset (next-bar) state.

    Volume strategy:
        Primary:  tickType 8 (cumulative daily volume).
                  bar_volume = volume_cumulative_at_bar_end - volume_at_bar_start.
        Fallback: if tickType 8 has never arrived, sum tickType 5 (last_size).
                  This is approximate but better than zero.

    Mid-price fallback:
        If no LAST price has ever been received but both bid and ask are known,
        the mid-point ((bid + ask) / 2) is used as a synthetic LAST for OHLC.
        A flat bar (OHLC = mid, volume = 0) is returned from finalize().

    Args:
        symbol: Ticker symbol — used only in log output.
    """

    def __init__(self, symbol: str) -> None:
        self._symbol = symbol
        self._lock   = threading.Lock()

        # ── Bar-level state (reset by finalize) ───────────────────────────────
        self._open:    float = 0.0
        self._high:    float = 0.0
        self._low:     float = float("inf")
        self._close:   float = 0.0
        self._has_data: bool  = False          # True if at least one LAST tick arrived

        # ── Volume — primary (cumulative daily, tickType 8) ───────────────────
        self._volume_cumulative:    int  = 0   # Most recent cumulative daily volume
        self._volume_bar_start:     int  = 0   # Cumulative volume at bar start
        self._has_cumulative_volume: bool = False

        # ── Volume — fallback (sum of last_size, tickType 5) ─────────────────
        self._volume_fallback: int = 0

        # ── Cross-bar carry-forward (never reset by finalize) ─────────────────
        self._last_price: float = 0.0          # Last known LAST price
        self._last_bid:   float = 0.0          # Last known best bid
        self._last_ask:   float = 0.0          # Last known best ask

        # ── Partial-bar seeding (set by seed(); reset by finalize) ────────────
        # When seed() is called with an in-progress IBKR bar, _seeded_volume
        # holds the volume already counted in that bar.  The next volume_cum
        # (tickType 8) tick calibrates _volume_bar_start so the final bar
        # volume = seed_volume + live_ticks_volume.
        self._seeded_volume:         int  = 0
        self._awaiting_volume_calib: bool = False
        self._is_seeded:             bool = False

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def seed(self, partial_bar: Bar) -> None:
        """
        Pre-populate this builder with data from a partially-completed bar.

        Called at the end of warmup() after fetching the currently-forming
        15-minute bar from IBKR via fetch_current_partial_bar().  The
        partial_bar is the last row of a reqHistoricalData response with
        endDateTime="" — it represents all trades from the bar's open to the
        moment the request was issued.

        After seeding the builder:
          • OHLC reflects the pre-subscription portion of the bar.
          • The fallback volume accumulator is pre-loaded with the seed volume.
          • When the first volume_cum (tickType 8) tick arrives, _volume_bar_start
            is calibrated so that bar_volume = seed_volume + live_ticks_volume.
          • is_seeded returns True, telling the bar scheduler to emit (rather than
            discard) the first boundary bar.

        Must be called before run() subscribes to streaming market data so that
        subsequent ticks extend the seeded OHLC rather than starting fresh.

        Args:
            partial_bar: The in-progress partial bar from IBKR.
        """
        with self._lock:
            self._open       = partial_bar.open
            self._high       = partial_bar.high
            self._low        = partial_bar.low
            self._close      = partial_bar.close
            self._has_data   = True
            self._last_price = partial_bar.close

            # Pre-populate fallback volume with the seed so a bar is never empty
            # even if tickType 8 never arrives for this symbol.
            self._volume_fallback = partial_bar.volume

            # Mark as pending calibration: the next volume_cum tick will set
            # _volume_bar_start = C_now - seed_volume so the delta-volume
            # calculation naturally includes the pre-subscription portion.
            self._seeded_volume         = partial_bar.volume
            self._awaiting_volume_calib = True
            self._is_seeded             = True

        logger.debug(
            f"TickBarBuilder[{self._symbol}] seeded with partial bar: "
            f"O={partial_bar.open:.2f} H={partial_bar.high:.2f} "
            f"L={partial_bar.low:.2f}  C={partial_bar.close:.2f}  V={partial_bar.volume:,}"
        )

    @property
    def is_seeded(self) -> bool:
        """
        True if seed() has been called for the current bar period.

        The bar scheduler checks this at the first 15-minute boundary to decide
        whether to emit or discard the bar:
          • Seeded builder  → emit (pre-subscription data is captured)
          • Unseeded builder → discard (only raw ticks from an unknown start time)

        Reset to False by finalize() along with all other bar-level state.
        """
        with self._lock:
            return self._is_seeded

    def update(self, tick_type: str, price: float, size: int) -> None:
        """
        Ingest one market data tick.

        Called from the ibapi reader thread.  Must be non-blocking.

        Tick types and their effect:
            "last"       (tickPrice 4) — update OHLC; price > 0 required.
            "bid"        (tickPrice 1) — store for mid-price fallback.
            "ask"        (tickPrice 2) — store for mid-price fallback.
            "last_size"  (tickSize  5) — accumulate fallback volume.
            "volume_cum" (tickSize  8) — set cumulative daily volume (primary).

        Args:
            tick_type: String label describing the tick (see mapping above).
            price:     Price value (0.0 for size-only ticks).
            size:      Size value (0 for price-only ticks).
        """
        with self._lock:
            if tick_type == "last":
                if price <= 0:
                    return
                self._last_price = price
                if not self._has_data:
                    # First LAST tick for this bar — set open
                    self._open     = price
                    self._high     = price
                    self._low      = price
                    self._close    = price
                    self._has_data = True
                else:
                    if price > self._high:
                        self._high = price
                    if price < self._low:
                        self._low  = price
                    self._close = price

            elif tick_type == "bid":
                if price > 0:
                    self._last_bid = price

            elif tick_type == "ask":
                if price > 0:
                    self._last_ask = price

            elif tick_type == "last_size":
                # Fallback volume accumulator — approximate
                if size > 0:
                    self._volume_fallback += size

            elif tick_type == "volume_cum":
                # Primary volume: cumulative daily total (tickType 8).
                # IBKR sends this as a running total since midnight.
                if size > 0:
                    if self._awaiting_volume_calib:
                        # First volume_cum tick after a seed() call.
                        # At this moment C_now ≈ C_bar_start + seed_volume
                        # (a few trades may have happened between the seed
                        # fetch and this tick, but the error is negligible).
                        # Setting bar_start = C_now - seed_volume means the
                        # final delta = C_end - bar_start = seed_vol + live_vol.
                        self._volume_bar_start      = max(0, size - self._seeded_volume)
                        self._awaiting_volume_calib = False
                        logger.debug(
                            f"TickBarBuilder[{self._symbol}] volume calibrated: "
                            f"C_now={size:,}  seed_vol={self._seeded_volume:,}  "
                            f"bar_start={self._volume_bar_start:,}"
                        )
                    self._volume_cumulative     = size
                    self._has_cumulative_volume = True

    def finalize(self, bar_start_utc: datetime) -> Optional[Bar]:
        """
        Finalise the current bar and reset state for the next period.

        Called from the bar scheduler thread at each 15-minute boundary.
        Uses the swap-and-process pattern: state is snapshotted and reset
        inside the lock; the Bar is constructed outside so reader-thread ticks
        arriving during construction land in the NEW (already reset) bar.

        Fallback behaviour:
            • No LAST ticks but bid + ask both known:
              returns a flat synthetic Bar (OHLC = mid, volume = 0).
            • No price information at all (e.g. pre-subscription or halted):
              returns None — no bar is emitted.

        Args:
            bar_start_utc: The open time of the bar being finalised, naive UTC.
                           Equals (boundary_et − 15 min) converted to UTC.

        Returns:
            A completed Bar, or None if no price data is available.
        """
        with self._lock:
            # ── Snapshot ──────────────────────────────────────────────────────
            had_data   = self._has_data
            snap_open  = self._open
            snap_high  = self._high
            snap_low   = self._low
            snap_close = self._close

            if self._has_cumulative_volume:
                snap_volume = max(0, self._volume_cumulative - self._volume_bar_start)
            else:
                snap_volume = self._volume_fallback

            snap_last = self._last_price
            snap_bid  = self._last_bid
            snap_ask  = self._last_ask

            # ── Reset bar-level fields (carry-forward fields untouched) ───────
            self._open            = 0.0
            self._high            = 0.0
            self._low             = float("inf")
            self._close           = 0.0
            self._has_data        = False
            self._volume_fallback = 0
            # New bar's volume delta starts from current cumulative total
            self._volume_bar_start = self._volume_cumulative
            # Seeding state is per-bar; clear for the next period
            self._is_seeded             = False
            self._seeded_volume         = 0
            self._awaiting_volume_calib = False

        # ── Construct Bar outside the lock ────────────────────────────────────
        if had_data:
            bar = Bar(
                timestamp = bar_start_utc,
                open      = snap_open,
                high      = snap_high,
                low       = snap_low,
                close     = snap_close,
                volume    = snap_volume,
            )
            logger.debug(
                f"bar_closed  symbol={self._symbol}  "
                f"ts={bar_start_utc:%H:%M}UTC  "
                f"O={snap_open:.2f}  H={snap_high:.2f}  L={snap_low:.2f}  "
                f"C={snap_close:.2f}  V={snap_volume:,}"
            )
            return bar

        # No LAST ticks — try mid-price fallback for a synthetic flat bar
        effective_price = snap_last
        if not effective_price and snap_bid > 0 and snap_ask > 0:
            effective_price = (snap_bid + snap_ask) / 2.0

        if effective_price > 0:
            logger.debug(
                f"TickBarBuilder[{self._symbol}] no ticks — "
                f"synthetic flat bar @ {effective_price:.4f}"
            )
            return Bar(
                timestamp = bar_start_utc,
                open      = effective_price,
                high      = effective_price,
                low       = effective_price,
                close     = effective_price,
                volume    = 0,
            )

        # No price information at all — skip this bar
        logger.warning(
            f"bar_no_data  symbol={self._symbol}  ts={bar_start_utc:%H:%M}UTC  "
            f"reason=no_price_data  bar=None"
        )
        return None

    @property
    def last_price(self) -> float:
        """
        Most recently seen price: LAST if available, else bid/ask mid.
        Returns 0.0 if no price has ever been received.
        """
        with self._lock:
            if self._last_price > 0:
                return self._last_price
            if self._last_bid > 0 and self._last_ask > 0:
                return (self._last_bid + self._last_ask) / 2.0
            return 0.0


# ─────────────────────────────────────────────────────────────────────────────
# H1Accumulator
# ─────────────────────────────────────────────────────────────────────────────

class H1Accumulator:
    """
    Derives 1-hour OHLCV bars from a stream of completed 15-minute bars.

    Uses TWS RTH alignment: the first bar of each session is a 30-minute
    candle (09:30–10:00, built from 2×15m bars) and subsequent bars are
    top-of-hour aligned (10:00–11:00, 11:00–12:00, …, built from 4×15m
    bars each).  The caller drives finalization by checking
    ``is_1h_boundary()`` on each 15m bar close.

    Called only from the bar scheduler thread — no locking required.

    Usage:
        acc = H1Accumulator("TSLA")
        acc.add(bar_15m_1)       # 09:30 bar
        acc.add(bar_15m_2)       # 09:45 bar
        bar_1h = acc.finalize()  # at 10:00 close → emit 09:30–10:00 30m bar
        acc.add(bar_15m_3)       # 10:00 bar
        acc.add(bar_15m_4)       # 10:15 bar
        acc.add(bar_15m_5)       # 10:30 bar
        acc.add(bar_15m_6)       # 10:45 bar
        bar_1h = acc.finalize()  # at 11:00 close → emit 10:00–11:00 bar

    Partial hours (e.g. first hour of the day when the bot starts mid-session)
    are allowed: finalize() returns whatever bars have accumulated.  The
    strategy engine's moving-average calculations handle sparse 1H data
    gracefully because the warmup phase already filled the buffers.

    Args:
        symbol: Ticker symbol — used only in log output.
    """

    def __init__(self, symbol: str) -> None:
        self._symbol = symbol
        self._bars:  List[Bar] = []

    def add(self, bar_15m: Bar) -> None:
        """
        Append a completed 15-minute bar to the accumulator.

        Args:
            bar_15m: A completed 15-minute Bar (naive UTC timestamp).
        """
        self._bars.append(bar_15m)

    def finalize(self) -> Optional[Bar]:
        """
        Build and return the 1H bar from accumulated 15-minute bars.

        The 1H bar fields are derived as:
            timestamp — first accumulated 15m bar's timestamp (= 1H bar open)
            open      — first accumulated 15m bar's open
            high      — max of all high values
            low       — min of all low values
            close     — last accumulated 15m bar's close
            volume    — sum of all volume values

        Clears the accumulator after building.  Returns None if no 15m bars
        have been accumulated (should not occur under normal market conditions).

        Returns:
            A completed 1H Bar, or None if the accumulator is empty.
        """
        if not self._bars:
            return None

        bar_1h = Bar(
            timestamp = self._bars[0].timestamp,
            open      = self._bars[0].open,
            high      = max(b.high   for b in self._bars),
            low       = min(b.low    for b in self._bars),
            close     = self._bars[-1].close,
            volume    = sum(b.volume for b in self._bars),
        )

        logger.debug(
            f"H1Accumulator[{self._symbol}] finalised from {len(self._bars)} 15m bars: "
            f"O={bar_1h.open:.2f} H={bar_1h.high:.2f} "
            f"L={bar_1h.low:.2f} C={bar_1h.close:.2f}  V={bar_1h.volume:,}"
        )

        self._bars.clear()
        return bar_1h


def aggregate_session_1h_from_15m(bars_15m: List[Bar]) -> List[Bar]:
    """
    Build TWS-aligned 1H bars from a chronological stream of 15m bars.

    Mirrors H1Accumulator: bars are emitted at 1H boundaries following TWS
    RTH display convention — the first bar of each session is 30 minutes
    (09:30–10:00) and subsequent bars are top-of-hour aligned.

        09:30 ─30m─▶ 10:00 ─60m─▶ 11:00 ─60m─▶ 12:00 … 15:00 ─60m─▶ 16:00

    The first 1H bar of each session (09:30–10:00) is emitted from two 15m
    bars; each subsequent 1H bar (10:00–11:00, 11:00–12:00, …) is emitted
    from four 15m bars.

    Trailing 15m bars that do not complete a 1H window are discarded.
    Trading-session gaps (overnight / weekends) are handled implicitly: the
    accumulator is reset at the start of each RTH session.

    Args:
        bars_15m: Chronologically ordered 15m Bars (naive UTC timestamps).

    Returns:
        A list of TWS-aligned 1H Bars, each timestamped at the open of the
        hour (e.g. 09:30 ET for the 30-min opening bar; 10:00 ET for the
        10:00–11:00 bar).
    """
    if not bars_15m:
        return []

    acc = H1Accumulator("")
    result: List[Bar] = []
    last_day_et = None

    for bar in bars_15m:
        # Detect session changes by the open-time ET date; if we rolled over
        # without hitting a 1H boundary (e.g. a missing bar near day end),
        # drop partially-accumulated bars so we don't merge across sessions.
        open_et = bar.timestamp.replace(tzinfo=_UTC).astimezone(_ET)
        day_et  = open_et.date()
        if last_day_et is not None and day_et != last_day_et:
            acc._bars.clear()  # new session — discard any partial accumulation
        last_day_et = day_et

        acc.add(bar)

        close_et = (bar.timestamp + timedelta(minutes=15)) \
            .replace(tzinfo=_UTC).astimezone(_ET)
        if is_1h_boundary(close_et):
            bar_1h = acc.finalize()
            if bar_1h is not None:
                result.append(bar_1h)

    return result


# ─────────────────────────────────────────────────────────────────────────────
# FifteenMinAccumulator
# ─────────────────────────────────────────────────────────────────────────────

class FifteenMinAccumulator:
    """
    Derives 15-minute OHLCV bars from a stream of completed 5-minute bars.

    Used by the bar scheduler when the ``confluence_5m`` strategy is active.
    In 5m-scheduler mode the TickBarBuilder is finalised every 5 minutes;
    this accumulator collects three consecutive 5m bars and synthesises the
    equivalent 15m bar for strategies that require 15-minute candles
    (e.g. ``bullish_confluence``, ``bearish_confluence``).

    Called only from the bar scheduler thread — no locking required.

    Usage::

        acc = FifteenMinAccumulator("TSLA")
        acc.add(bar_5m_1)   # 09:30 – 09:35
        acc.add(bar_5m_2)   # 09:35 – 09:40
        acc.add(bar_5m_3)   # 09:40 – 09:45
        bar_15m = acc.finalize()   # called at the 15m boundary (09:45)

    Partial 15m periods (e.g. when the bot starts mid-bar) are permitted:
    ``finalize()`` returns whatever bars have been accumulated so far.

    Args:
        symbol: Ticker symbol — used only in log output.
    """

    def __init__(self, symbol: str) -> None:
        self._symbol = symbol
        self._bars:  List[Bar] = []

    def add(self, bar_5m: Bar) -> None:
        """
        Append a completed 5-minute bar to the accumulator.

        Args:
            bar_5m: A completed 5-minute Bar (naive UTC timestamp).
        """
        self._bars.append(bar_5m)

    def finalize(self) -> Optional[Bar]:
        """
        Build and return the 15m bar from accumulated 5-minute bars.

        The 15m bar fields are derived as:
            timestamp — first accumulated 5m bar's timestamp (= 15m bar open)
            open      — first accumulated 5m bar's open
            high      — max of all high values
            low       — min of all low values
            close     — last accumulated 5m bar's close
            volume    — sum of all volume values

        Clears the accumulator after building.  Returns None if no 5m bars
        have been accumulated (should not occur under normal market conditions).

        Returns:
            A completed 15m Bar, or None if the accumulator is empty.
        """
        if not self._bars:
            return None

        bar_15m = Bar(
            timestamp = self._bars[0].timestamp,
            open      = self._bars[0].open,
            high      = max(b.high   for b in self._bars),
            low       = min(b.low    for b in self._bars),
            close     = self._bars[-1].close,
            volume    = sum(b.volume for b in self._bars),
        )

        logger.debug(
            f"FifteenMinAccumulator[{self._symbol}] finalised from {len(self._bars)} 5m bars: "
            f"O={bar_15m.open:.2f} H={bar_15m.high:.2f} "
            f"L={bar_15m.low:.2f} C={bar_15m.close:.2f}  V={bar_15m.volume:,}"
        )

        self._bars.clear()
        return bar_15m
