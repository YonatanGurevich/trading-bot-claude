"""
bar_cache.py — Disk cache for historical IBKR bar data.

Stores fetched bars as Parquet files organised by symbol, bar size, and
calendar period so that the same data is never requested from IBKR twice.

Folder layout::

    bar_cache/
      AAPL/
        15m/
          2021.parquet      ← all 15-min bars for AAPL in the full year 2021
          2022.parquet
          ...
        1h/
          2021.parquet
          ...
        daily/
          2021.parquet
          2022.parquet
          ...
      SPY/
        daily/
          2021.parquet
          ...

Granularity
-----------
All bar sizes use **yearly** granularity (one file per ``YYYY``).

IBKR limits were verified empirically (2026-03-22):

* ``15 mins`` → supports at least 1-year requests  → ~6,500 bars per file
* ``1 hour``  → supports at least 2-year requests  → ~3,500 bars per file
* ``1 day``   → supports multi-year requests        → ~252 bars per file

Yearly granularity reduces the number of IBKR fetches from 12 per ticker per
year (monthly) to 1–2, making multi-year backtests significantly faster.

Cache validity
--------------
A file is written only when the period it covers is fully in the past
(i.e. the period's last calendar day < today).  The current month/year is
always fetched live from IBKR so that today's bars are never stale.

Pre-IPO / no-data handling
---------------------------
If IBKR returns an empty bar list for a past period (e.g. requesting a
ticker before its IPO date), an empty Parquet file is written.  On the
next run the empty file is read back instantly — no redundant IBKR call.

If an IBKR fetch fails entirely (returns ``None``, meaning a connection
error or timeout), nothing is written to disk and the period will be
retried on the next run.

Usage::

    cache = BarCache(cache_dir="bar_cache", connector=connector,
                     request_delay=15.0)
    bars = cache.load("AAPL", "15 mins", "20210101", "20260101")
"""

from __future__ import annotations

import calendar
import logging
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

from src.data.historical_bar_feed import HistoricalBarFeed
from src.execution.ibkr_connector import IBKRConnector
from src.core.models import Bar

logger = logging.getLogger(__name__)

# Mapping from IBKR bar-size string to the filesystem-safe directory name
# used inside the cache folder.
_BAR_SIZE_DIR: Dict[str, str] = {
    "5 mins":  "5m",
    "15 mins": "15m",
    "30 mins": "30m",
    "1 hour":  "1h",
    "1 day":   "daily",
}

# Bar sizes that are cached at monthly granularity (one file per YYYY-MM).
# Empty: all bar sizes now use yearly granularity after confirming that IBKR
# supports at least 1 year per request for 15m and at least 2 years for 1h
# (verified empirically via test_ibkr_limits.py, 2026-03-22).
_MONTHLY_BAR_SIZES: Set[str] = set()

# Bar sizes that are cached at yearly granularity (one file per YYYY).
# All bar sizes use this now.  One year of 15m bars ≈ 6,500 bars and loads
# in 1–2 IBKR requests (vs 12 requests at monthly granularity).
_YEARLY_BAR_SIZES: Set[str] = {"5 mins", "15 mins", "30 mins", "1 hour", "1 day"}

# Parquet column names and dtypes used for serialisation.
_PARQUET_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]


class BarCache:
    """
    Transparent disk cache for historical IBKR bar data.

    On a cache *hit* (Parquet file exists for the requested period), bars are
    loaded from disk in milliseconds.  On a cache *miss*, the period is fetched
    from IBKR via :class:`~src.historical_bar_feed.HistoricalBarFeed`, the
    result is saved to disk (if the period is fully in the past), and the bars
    are returned to the caller — all in a single ``load()`` call.

    Args:
        cache_dir:     Root directory for Parquet files (created on demand).
        connector:     Active :class:`~src.ibkr_connector.IBKRConnector`.
        request_delay: Seconds to wait between consecutive IBKR requests
                       (mirrors the pacing delay used by HistoricalBarFeed).
    """

    def __init__(
        self,
        cache_dir:     str | Path,
        connector:     Optional[IBKRConnector] = None,
        request_delay: float = 15.0,
    ) -> None:
        # ``connector`` is only consumed inside ``_fetch_missing``.  Callers that
        # have already verified full coverage via ``has_complete_coverage`` can
        # pass ``connector=None`` and skip opening an IBKR connection entirely.
        self.cache_dir     = Path(cache_dir)
        self.connector     = connector
        self.request_delay = request_delay

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def load(
        self,
        symbol:     str,
        bar_size:   str,
        start_date: str,
        end_date:   str,
    ) -> List[Bar]:
        """
        Return historical bars for *symbol* over [start_date, end_date].

        The date range is broken into calendar periods (months for intraday
        bar sizes, years for daily bars).  Each period is served from the
        disk cache when available; missing periods are fetched from IBKR,
        saved to disk, and merged into the result.

        Args:
            symbol:     Ticker symbol, e.g. ``"AAPL"``.
            bar_size:   IBKR bar-size string, e.g. ``"15 mins"`` or ``"1 day"``.
            start_date: Inclusive start, ``"YYYYMMDD"``.
            end_date:   Inclusive end,   ``"YYYYMMDD"``.

        Returns:
            Sorted, deduplicated list of :class:`~src.models.Bar` objects
            covering [start_date, end_date].
        """
        periods = self._enumerate_periods(bar_size, start_date, end_date)

        cached_bars:  List[Bar] = []
        missing_periods: List[str] = []

        for period in periods:
            path = self._cache_path(symbol, bar_size, period)
            if path.exists():
                bars = self._read_parquet(path)
                cached_bars.extend(bars)
                logger.debug(
                    f"Cache HIT  {symbol} {bar_size} {period} "
                    f"— {len(bars)} bars from {path.name}"
                )
            else:
                missing_periods.append(period)
                logger.debug(f"Cache MISS {symbol} {bar_size} {period}")

        fetched_bars: List[Bar] = []
        if missing_periods:
            fetched_bars = self._fetch_missing(
                symbol, bar_size, missing_periods,
                requested_start=start_date,
                requested_end=end_date,
            )

        # Merge, deduplicate by timestamp, sort chronologically, then trim to
        # the exact requested range (cache files cover full calendar periods
        # which may extend slightly beyond the requested window).
        all_bars = cached_bars + fetched_bars
        all_bars = self._dedupe_and_trim(all_bars, start_date, end_date)

        logger.info(
            f"{symbol} {bar_size} {start_date}→{end_date}: "
            f"{len(all_bars)} bars "
            f"({len(periods) - len(missing_periods)} periods from cache, "
            f"{len(missing_periods)} fetched)"
        )
        return all_bars

    def has_complete_coverage(
        self,
        symbol:     str,
        bar_size:   str,
        start_date: str,
        end_date:   str,
    ) -> bool:
        """
        Return True iff every cache period covering [start_date, end_date]
        is both fully-in-the-past (``_is_complete``) and present on disk.

        When this returns True, ``load()`` will serve the request without
        ever calling IBKR — so the caller can safely skip opening a
        connection.  Used by run_backtest.py to short-circuit the IBKR
        connect when all required data is already cached.
        """
        for period in self._enumerate_periods(bar_size, start_date, end_date):
            if not self._is_complete(bar_size, period):
                return False
            if not self._cache_path(symbol, bar_size, period).exists():
                return False
        return True

    # ─────────────────────────────────────────────────────────────────────────
    # Period helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _enumerate_periods(
        self, bar_size: str, start_date: str, end_date: str
    ) -> List[str]:
        """
        Return the ordered list of cache-period keys that cover [start_date, end_date].

        Monthly periods are ``"YYYY-MM"``; yearly periods are ``"YYYY"``.
        """
        start_dt = datetime.strptime(start_date, "%Y%m%d")
        end_dt   = datetime.strptime(end_date,   "%Y%m%d")

        if bar_size in _MONTHLY_BAR_SIZES:
            periods: List[str] = []
            cur = date(start_dt.year, start_dt.month, 1)
            end = date(end_dt.year,   end_dt.month,   1)
            while cur <= end:
                periods.append(f"{cur.year:04d}-{cur.month:02d}")
                # Advance to first day of next month
                if cur.month == 12:
                    cur = date(cur.year + 1, 1, 1)
                else:
                    cur = date(cur.year, cur.month + 1, 1)
            return periods

        if bar_size in _YEARLY_BAR_SIZES:
            return [str(y) for y in range(start_dt.year, end_dt.year + 1)]

        # Unknown bar size — fall back to monthly (safe conservative choice)
        logger.warning(
            f"BarCache: unknown bar_size '{bar_size}', using monthly granularity"
        )
        return self._enumerate_periods("15 mins", start_date, end_date)

    def _period_bounds(
        self, bar_size: str, period: str
    ) -> Tuple[str, str]:
        """
        Return the (start_date, end_date) strings covering a full calendar period.

        Args:
            bar_size: IBKR bar-size string.
            period:   ``"YYYY-MM"`` for monthly, ``"YYYY"`` for yearly.

        Returns:
            ``(start_yyyymmdd, end_yyyymmdd)`` for the period.
        """
        if bar_size in _MONTHLY_BAR_SIZES:
            year, month = int(period[:4]), int(period[5:])
            last_day = calendar.monthrange(year, month)[1]
            return (
                f"{year:04d}{month:02d}01",
                f"{year:04d}{month:02d}{last_day:02d}",
            )

        # Yearly
        year = int(period)
        return (f"{year:04d}0101", f"{year:04d}1231")

    def _is_complete(self, bar_size: str, period: str) -> bool:
        """
        Return True when the period's last calendar day is strictly before today.

        Only complete periods are written to disk; the current month/year is
        always re-fetched so that today's bars are never stale.
        """
        today = date.today()
        if bar_size in _MONTHLY_BAR_SIZES:
            year, month = int(period[:4]), int(period[5:])
            last_day = date(year, month, calendar.monthrange(year, month)[1])
            return last_day < today

        # Yearly
        year = int(period)
        return date(year, 12, 31) < today

    # ─────────────────────────────────────────────────────────────────────────
    # File-system helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _cache_path(self, symbol: str, bar_size: str, period: str) -> Path:
        """
        Return the Parquet file path for a specific symbol / bar-size / period.

        Example::
            bar_cache/AAPL/15m/2021-01.parquet
            bar_cache/SPY/daily/2021.parquet
        """
        dir_name = _BAR_SIZE_DIR.get(bar_size, bar_size.replace(" ", ""))
        return self.cache_dir / symbol / dir_name / f"{period}.parquet"

    def _write_parquet(self, path: Path, bars: List[Bar]) -> None:
        """Serialise bars to a Parquet file, creating parent directories as needed."""
        path.parent.mkdir(parents=True, exist_ok=True)

        if bars:
            df = pd.DataFrame(
                [
                    {
                        "timestamp": b.timestamp,
                        "open":      b.open,
                        "high":      b.high,
                        "low":       b.low,
                        "close":     b.close,
                        "volume":    b.volume,
                    }
                    for b in bars
                ]
            )
        else:
            # Empty Parquet file (e.g. pre-IPO period): correct schema, 0 rows.
            # This prevents re-fetching the same empty period on subsequent runs.
            df = pd.DataFrame(columns=_PARQUET_COLUMNS)
            df = df.astype({"open": float, "high": float,
                            "low": float, "close": float, "volume": int})

        df.to_parquet(path, index=False)

    def _read_parquet(self, path: Path) -> List[Bar]:
        """Deserialise a Parquet file back into a list of Bar objects."""
        df = pd.read_parquet(path)
        if df.empty:
            return []

        return [
            Bar(
                timestamp = row.timestamp.to_pydatetime()
                            if hasattr(row.timestamp, "to_pydatetime")
                            else row.timestamp,
                open      = float(row.open),
                high      = float(row.high),
                low       = float(row.low),
                close     = float(row.close),
                volume    = int(row.volume),
            )
            for _, row in df.iterrows()
        ]

    # ─────────────────────────────────────────────────────────────────────────
    # IBKR fetch helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _fetch_missing(
        self,
        symbol:          str,
        bar_size:        str,
        missing_periods: List[str],
        requested_start: str = "",
        requested_end:   str = "",
    ) -> List[Bar]:
        """
        Fetch each missing period from IBKR and save completable ones to disk.

        A pacing delay (``request_delay``) is inserted between consecutive IBKR
        requests.  The first request in the batch has no leading delay because
        the caller has already waited while serving cached periods.

        If IBKR returns ``None`` for a period (connection error), that period is
        skipped — no file is written — and a warning is logged.  The bars
        successfully fetched from other periods are still returned.
        """
        all_bars: List[Bar] = []
        prev_had_data = False   # True when the previous period returned actual bars

        for i, period in enumerate(missing_periods):
            # Only pace after a period that returned real data.  IBKR answers
            # "no data" (error 162) almost instantly; inserting a 15-second
            # pacing delay after it is unnecessary and slows down pre-IPO tickers
            # significantly (N missing years × 15s = minutes of wasted time).
            if i > 0 and prev_had_data:
                time.sleep(self.request_delay)

            period_start, period_end = self._period_bounds(bar_size, period)

            # Never ask IBKR for data beyond today — future dates always return
            # error 162 "no data", which wastes pacing time (15s × N chunks).
            today_str = date.today().strftime("%Y%m%d")
            if period_end > today_str:
                period_end = today_str

            # For incomplete (current) periods, clamp the fetch range to the
            # caller's requested window.  These periods are never cached to disk
            # anyway (_is_complete returns False), so fetching Jan 1 → today
            # when only Apr 6–7 is needed is pure waste — especially for 5m bars
            # where the 30-day IBKR limit triggers multiple chunked requests.
            if not self._is_complete(bar_size, period):
                if requested_start and requested_start > period_start:
                    period_start = requested_start
                if requested_end and requested_end < period_end:
                    period_end = requested_end

            # Skip the period entirely if the capped end is before the start
            # (can happen when end_date falls exactly on the first day of a year
            # and today is before that year, though unlikely in practice).
            if period_end < period_start:
                logger.debug(
                    f"  Skipping {symbol} {bar_size} {period}: "
                    f"capped end {period_end} is before period start {period_start}"
                )
                prev_had_data = False
                continue

            logger.info(
                f"Fetching {symbol} {bar_size} {period} "
                f"({period_start} → {period_end}) from IBKR …"
            )

            feed = HistoricalBarFeed(
                connector     = self.connector,
                symbol        = symbol,
                start_date    = period_start,
                end_date      = period_end,
                bar_size      = bar_size,
                request_delay = 0.0,   # pacing handled here at the period level
            )
            feed.load()
            bars = list(feed)

            # feed._fetch_failed is True when HistoricalBarFeed exhausted all
            # retries without getting a valid response (e.g. IBKR returned 0
            # bars due to an unsupported duration like "2 Y" for 15m bars, or
            # a network error).  In that case we must NOT cache the empty
            # result — the period should be retried on the next run.
            if feed._fetch_failed:
                logger.warning(
                    f"{symbol} {bar_size} {period}: fetch failed (IBKR returned "
                    f"no data after retries) — result not cached, will retry next run."
                )
                prev_had_data = False
                continue

            prev_had_data = len(bars) > 0
            all_bars.extend(bars)

            # Persist only fully completed past periods so the cache never
            # contains a partial current-month/year file.
            if self._is_complete(bar_size, period):
                path = self._cache_path(symbol, bar_size, period)
                self._write_parquet(path, bars)
                status = f"{len(bars)} bars" if bars else "empty (pre-IPO / no data)"
                logger.info(f"  Cached → {path}  [{status}]")
            else:
                logger.debug(
                    f"  {symbol} {bar_size} {period}: period not yet complete "
                    f"— result used but not cached."
                )

        return all_bars

    # ─────────────────────────────────────────────────────────────────────────
    # Merge / filter helpers
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _dedupe_and_trim(
        bars:       List[Bar],
        start_date: str,
        end_date:   str,
    ) -> List[Bar]:
        """
        Deduplicate bars by timestamp, sort chronologically, and trim to
        the exact [start_date, end_date] window requested by the caller.

        Cache files cover full calendar periods (e.g. all of January 2021),
        so bars outside the requested range are common at both ends and must
        be trimmed before returning to the caller.
        """
        start_dt = datetime.strptime(start_date, "%Y%m%d")
        end_dt   = datetime.strptime(end_date,   "%Y%m%d").replace(
                       hour=23, minute=59, second=59
                   )

        seen: Set[datetime] = set()
        unique: List[Bar]   = []

        for bar in sorted(bars, key=lambda b: b.timestamp):
            if bar.timestamp not in seen:
                seen.add(bar.timestamp)
                unique.append(bar)

        return [b for b in unique if start_dt <= b.timestamp <= end_dt]
