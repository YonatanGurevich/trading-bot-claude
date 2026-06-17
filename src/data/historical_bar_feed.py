"""
historical_bar_feed.py — Simulated live bar feed from historical OHLCV data.

Loads a complete set of historical bars (any timeframe: 15 mins, 1 hour,
1 day, etc.) from IBKR for a given symbol and date range, then yields them
one at a time in chronological order — exactly as if they were arriving
from a real-time market feed.

This abstraction makes the StrategyEngine completely feed-agnostic: the
same strategy code runs in backtesting and (future) live mode.

Usage:
    feed = HistoricalBarFeed(connector, "AAPL", "20250101", "20250315",
                             bar_size="15 mins")
    n = feed.load()                     # Fetch all bars upfront
    print(f"Loaded {n} bars")
    for bar in feed:                    # Simulate real-time delivery
        signal = strategy.process_bar(bar)
"""

from __future__ import annotations

import logging
import math
import time
from datetime import datetime, time as dtime, timedelta
from typing import Dict, Iterator, List, Optional
from zoneinfo import ZoneInfo

from src.execution.ibkr_connector import IBKRConnector
from src.core.models import Bar

# IBKR intraday bars arrive with naive UTC timestamps (formatDate=1).
# We filter to regular trading hours (9:30 AM – 4:00 PM ET) to eliminate
# any post-close auction bars that IBKR occasionally includes despite useRTH=1.
_UTC = ZoneInfo("UTC")
_ET  = ZoneInfo("America/New_York")
_RTH_OPEN  = dtime(9, 30)    # 09:30 ET inclusive
_RTH_CLOSE = dtime(16, 0)    # 16:00 ET inclusive (bar open-time)

logger = logging.getLogger(__name__)


class HistoricalBarFeed:
    """
    Provides a sequential, bar-by-bar iterator over historical OHLCV data.

    All bars are fetched from IBKR in a single request during load(), then
    stored in memory.  Subsequent iteration is instant (no network I/O).

    Args:
        connector:     An active IBKRConnector instance.
        symbol:        Ticker symbol, e.g. "AAPL".
        start_date:    First bar must be on or after this date, "YYYYMMDD".
        end_date:      Last bar must be on or before this date, "YYYYMMDD".
        bar_size:      IBKR bar size string (default "5 mins").
        request_delay: Optional pause (seconds) before the IBKR request.
                       Useful when the caller schedules many feeds back-to-back
                       and wants to respect the per-ticker pacing rules.
    """

    def __init__(
        self,
        connector:     IBKRConnector,
        symbol:        str,
        start_date:    str,
        end_date:      str,
        bar_size:      str = "15 mins",
        request_delay: float = 0.0,
    ) -> None:
        self.connector     = connector
        self.symbol        = symbol
        self.start_date    = start_date
        self.end_date      = end_date
        self.bar_size      = bar_size
        self.request_delay = request_delay

        self._bars:         List[Bar] = []
        self._loaded:       bool      = False
        self._fetch_failed: bool      = False  # True when load() got None from IBKR

    # ─────────────────────────────────────────────────────────────────────────
    # Data loading
    # ─────────────────────────────────────────────────────────────────────────

    # IBKR imposes a hard maximum lookback per bar size.  Requesting more
    # than the limit causes IBKR to silently return 0 bars.
    #
    # Limits confirmed empirically via test_ibkr_limits.py (2026-03-22):
    #   "15 mins" → "1 Y" (365 days) returned data correctly
    #   "1 hour"  → "2 Y" (730 days) returned data correctly
    #
    # Values below include a small safety margin below the confirmed limits.
    _IBKR_MAX_DAYS: Dict[str, int] = {
        "5 mins":  30,   # IB Gateway HMDS locks up after serving ~19K 5m bars;
                         # 30 D (~2,300 bars per chunk) is confirmed safe.
                         # Yearly periods are auto-chunked via _fetch_chunked().
        "15 mins": 365,  # confirmed: at least 1 year; use 365 for safety
        "30 mins": 365,  # untested; assume same family as 15 mins
        "1 hour":  700,  # confirmed: at least 2 years; use 700 (< 730) for safety
        "1 day":   3650, # effectively unlimited for our purposes
    }
    _IBKR_DEFAULT_MAX_DAYS: int = 365  # updated conservative fallback

    # Retry configuration for transient connection drops.
    # On failure, _fetch_chunk waits _RETRY_DELAY_S seconds, attempts to
    # reconnect, then retries the same request up to _MAX_RETRIES times.
    _MAX_RETRIES:    int   = 3
    _RETRY_DELAY_S:  float = 10.0
    _RECONNECT_TIMEOUT: int = 30   # seconds passed to connector.connect_and_run()

    def load(self) -> int:
        """
        Fetch historical bars from IBKR and store them in memory.

        Must be called before iterating.  Safe to call multiple times —
        subsequent calls replace the previously stored data.

        For bar sizes with IBKR lookback limits (e.g. 15 mins → 60 days),
        the request is automatically split into chunks that each fit within
        the limit and the results are concatenated.

        Returns:
            Number of bars successfully loaded (0 on failure).
        """
        if self.request_delay > 0:
            time.sleep(self.request_delay)

        start_dt = datetime.strptime(self.start_date, "%Y%m%d")
        end_dt   = datetime.strptime(self.end_date,   "%Y%m%d")

        if end_dt < start_dt:
            logger.error(
                f"Invalid date range for {self.symbol}: "
                f"start_date ({self.start_date}) must be before end_date ({self.end_date})"
            )
            self._bars = []
            return 0

        # Determine the IBKR maximum lookback for this bar size
        max_days = self._IBKR_MAX_DAYS.get(self.bar_size, self._IBKR_DEFAULT_MAX_DAYS)
        # IBKR's duration is a lookback from end_date.  We need enough extra
        # days so the window reaches past start_date despite weekends/holidays.
        # +3 days handles a long-weekend edge; for ranges > 30 days the
        # weekends are already embedded in the calendar span.
        raw_days   = (end_dt - start_dt).days
        total_span = raw_days + 3

        if total_span <= max_days:
            # Single request — common case
            raw_bars = self._fetch_chunk(start_dt, end_dt, total_span)
        else:
            # Split into chunks of max_days to stay within IBKR's limit.
            # We walk from end_date backwards so each chunk's endDateTime is
            # exact, which is the safest IBKR pacing pattern.
            logger.info(
                f"Loading {self.bar_size} bars for {self.symbol} "
                f"| {self.start_date} → {self.end_date}  "
                f"(span={total_span}d > limit={max_days}d — chunking)"
            )
            raw_bars = self._fetch_chunked(start_dt, end_dt, max_days)

        if raw_bars is None:
            # All retries exhausted; _fetch_chunk already logged the details.
            # If the connector is no longer connected this is a network drop,
            # not a data-availability issue — surface a clear distinction.
            if not self.connector._is_connected:
                logger.error(
                    f"{self.symbol}: bar load FAILED — lost IBKR connection "
                    f"after {self._MAX_RETRIES} retries. "
                    "Check your network and restart the backtest."
                )
            self._bars         = []
            self._loaded       = True
            self._fetch_failed = True
            return 0

        # Trim to the exact requested date range
        range_start = start_dt
        range_end   = end_dt.replace(hour=23, minute=59, second=59)

        self._bars = [
            b for b in raw_bars
            if range_start <= b.timestamp <= range_end
        ]

        # For intraday bar sizes, enforce strict RTH: 09:30 – 16:00 ET.
        # IBKR occasionally leaks a post-close auction bar despite useRTH=1,
        # so we drop any bar whose open-time (converted from UTC to ET) falls
        # outside regular trading hours. Daily bars (no time component = midnight)
        # are skipped by the `b.timestamp.time() != dtime(0, 0)` guard.
        if "day" not in self.bar_size.lower():
            before = len(self._bars)
            self._bars = [
                b for b in self._bars
                if _RTH_OPEN
                   <= b.timestamp.replace(tzinfo=_UTC).astimezone(_ET).time()
                   <= _RTH_CLOSE
            ]
            dropped = before - len(self._bars)
            if dropped:
                logger.debug(
                    f"  RTH filter dropped {dropped} non-RTH bar(s) for {self.symbol}"
                )

        self._loaded = True

        logger.info(f"  → {len(self._bars)} bars in range for {self.symbol}")
        return len(self._bars)

    def _fetch_chunk(
        self,
        chunk_start: datetime,
        chunk_end:   datetime,
        days_span:   int,
    ) -> Optional[List["Bar"]]:
        """
        Fetch a single contiguous block of bars from IBKR, with automatic
        retry and reconnection on transient connection failures.

        On a RuntimeError (including connection drops surfaced immediately by
        connectionClosed), the method waits _RETRY_DELAY_S seconds, attempts
        to reconnect if the connector is offline, then retries the same request
        up to _MAX_RETRIES times before giving up and returning None.

        Args:
            chunk_start: Inclusive start of the chunk (used for logging only;
                         IBKR receives the end datetime and a backwards duration).
            chunk_end:   Inclusive end of the chunk.
            days_span:   Calendar days to request (already includes holiday buffer).

        Returns:
            List of raw Bar objects, or None if all retries failed.
        """
        # IBKR requires durations > 365 days to be expressed in years.
        # However, intraday bar sizes (15m, 30m, 1h) only support "1 Y" —
        # requesting "2 Y" causes IBKR to silently return 0 bars.
        # Daily bars support multi-year durations ("2 Y", "3 Y", etc.).
        # We therefore cap intraday chunks at "1 Y" regardless of span.
        _INTRADAY_BAR_SIZES = {"5 mins", "15 mins", "30 mins", "1 hour"}
        if days_span > 365:
            if self.bar_size in _INTRADAY_BAR_SIZES:
                duration = "1 Y"   # cap: IBKR only supports 1 Y for intraday
            else:
                duration = f"{math.ceil(days_span / 365)} Y"
        else:
            duration = f"{days_span} D"
        end_datetime_str = chunk_end.strftime("%Y%m%d") + " 23:59:59 US/Eastern"

        logger.info(
            f"Loading {self.bar_size} bars for {self.symbol} "
            f"| {chunk_start:%Y%m%d} → {chunk_end:%Y%m%d}  ({duration})"
        )

        last_exc: Optional[Exception] = None

        for attempt in range(1, self._MAX_RETRIES + 1):
            # ── Reconnect if the connection is down before attempting ─────────
            if not self.connector._is_connected:
                logger.warning(
                    f"{self.symbol}: IBKR connection is down — "
                    f"attempting reconnect (attempt {attempt}/{self._MAX_RETRIES}) …"
                )
                if not self.connector.connect_and_run(timeout=self._RECONNECT_TIMEOUT):
                    logger.error(
                        f"{self.symbol}: reconnect failed (attempt {attempt}/{self._MAX_RETRIES})"
                    )
                    if attempt < self._MAX_RETRIES:
                        time.sleep(self._RETRY_DELAY_S)
                    continue   # Try reconnecting again on the next attempt
                logger.info(f"{self.symbol}: reconnected successfully")
                # Brief pause after reconnect so TWS is fully ready
                time.sleep(2)

            try:
                return self.connector.fetch_historical_bars(
                    symbol       = self.symbol,
                    end_datetime = end_datetime_str,
                    duration     = duration,
                    bar_size     = self.bar_size,
                    what_to_show = "TRADES",
                    use_rth      = 1,
                )
            except RuntimeError as exc:
                last_exc = exc
                logger.warning(
                    f"{self.symbol}: bar request failed (attempt {attempt}/{self._MAX_RETRIES}): {exc}"
                )
                if attempt < self._MAX_RETRIES:
                    logger.info(f"  Retrying in {self._RETRY_DELAY_S:.0f}s …")
                    time.sleep(self._RETRY_DELAY_S)

        logger.error(
            f"{self.symbol}: all {self._MAX_RETRIES} attempts failed. "
            f"Last error: {last_exc}"
        )
        return None

    def _fetch_chunked(
        self,
        start_dt: datetime,
        end_dt:   datetime,
        max_days: int,
    ) -> Optional[List["Bar"]]:
        """
        Fetch bars in multiple chunks when the total span exceeds IBKR's limit.

        Walks from end_dt backwards in steps of max_days, issuing one IBKR
        request per chunk, then concatenates and deduplicates the results.

        Returns:
            Sorted, deduplicated list of Bar objects, or None if any chunk fails.
        """
        all_bars: List["Bar"] = []
        seen_ts:  set         = set()

        chunk_end = end_dt
        chunk_num = 0

        while chunk_end >= start_dt:
            chunk_start = max(start_dt, chunk_end - timedelta(days=max_days))
            span        = (chunk_end - chunk_start).days + 5   # +5 per-chunk buffer

            if chunk_num > 0:
                # Respect pacing between chunk requests
                time.sleep(self.request_delay if self.request_delay > 0 else 15)

            chunk_bars = self._fetch_chunk(chunk_start, chunk_end, span)
            if chunk_bars is None:
                return None   # Propagate failure

            for bar in chunk_bars:
                if bar.timestamp not in seen_ts:
                    seen_ts.add(bar.timestamp)
                    all_bars.append(bar)

            chunk_end  = chunk_start - timedelta(days=1)
            chunk_num += 1

        # Return bars in chronological order
        all_bars.sort(key=lambda b: b.timestamp)
        return all_bars

    # ─────────────────────────────────────────────────────────────────────────
    # Iteration interface
    # ─────────────────────────────────────────────────────────────────────────

    def __iter__(self) -> Iterator[Bar]:
        """
        Yield bars one at a time in chronological order, simulating a live feed.

        Raises:
            RuntimeError: If load() has not been called first.
        """
        if not self._loaded:
            raise RuntimeError(
                f"HistoricalBarFeed for {self.symbol} must be loaded before iterating. "
                "Call feed.load() first."
            )
        yield from self._bars

    def __len__(self) -> int:
        """Number of bars currently in the feed."""
        return len(self._bars)

    @property
    def is_empty(self) -> bool:
        """True if the feed contains no bars (either not loaded or IBKR returned nothing)."""
        return len(self._bars) == 0

    # ─────────────────────────────────────────────────────────────────────────
    # Diagnostic helpers
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def date_range(self) -> str:
        """Human-readable date range of the loaded bars."""
        if not self._bars:
            return "no data"
        return (
            f"{self._bars[0].timestamp:%Y-%m-%d %H:%M} "
            f"→ {self._bars[-1].timestamp:%Y-%m-%d %H:%M}"
        )
