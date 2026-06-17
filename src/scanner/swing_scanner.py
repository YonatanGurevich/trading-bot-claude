"""
swing_scanner.py — Orchestrator for the read-only swing-trade scanner.

Responsibilities:
    * For each ticker, load bars for every timeframe used by any
      :class:`PatternDetectorBase` in ``self.detectors`` (via
      :class:`BarCache`).
    * Precompute indicator columns per timeframe via
      :class:`IndicatorPrecomputer`.
    * Run each detector against its timeframe's DataFrame, sweeping
      ``as_of_idx`` over the requested calendar dates.
    * Dedup near-duplicate same-pattern detections (cup-and-handle's
      structural anchors stay fixed across consecutive-day detections —
      only the right rim drifts).
    * Write detected setups to a tab-separated results file.

The scanner never connects to IBKR on its own — the caller passes an
already-connected :class:`BarCache` (so whichever CLI or UI entry point
runs the scan controls connection lifecycle).  Tickers with insufficient
or missing data are logged and skipped — one bad ticker never aborts a
multi-ticker run.
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence

import pandas as pd

from src.backtest.progress_reporter import ProgressReporter
from src.core.bar_cache import BarCache
from src.core.indicator_precomputer import IndicatorPrecomputer
from src.core.models import Bar, SwingSetup
from src.patterns import PatternDetectorBase

logger = logging.getLogger(__name__)

# Calendar-day buffer subtracted from the scan start date to seed indicator
# warmup.  SMA_200 is the longest daily indicator in precompute_daily; we add
# a generous cushion so that weekends / holidays never eat into the warmup.
_DEFAULT_WARMUP_DAYS = 400

# Map IBKR bar-size string → IndicatorPrecomputer method.  Centralised here
# so the orchestrator can dispatch the correct precompute() per detector.
_PRECOMPUTE_BY_TF: Dict[str, Callable[[List[Bar]], pd.DataFrame]] = {
    "1 day":   IndicatorPrecomputer.precompute_daily,
    "1 hour":  IndicatorPrecomputer.precompute_1h,
    "15 mins": IndicatorPrecomputer.precompute_15m,
    "5 mins":  IndicatorPrecomputer.precompute_5m,
}


class SwingScanner:
    """
    Scans a list of tickers for swing-trade setups using the supplied
    :class:`PatternDetectorBase` instances.
    """

    def __init__(
        self,
        bar_cache:         BarCache,
        detectors:         Sequence[PatternDetectorBase],
        progress_reporter: Optional[ProgressReporter] = None,
        warmup_days:       int = _DEFAULT_WARMUP_DAYS,
    ) -> None:
        if not detectors:
            raise ValueError("SwingScanner requires at least one detector")
        self.bar_cache   = bar_cache
        self.detectors   = list(detectors)
        self.progress    = progress_reporter
        self.warmup_days = warmup_days

        # Validate every detector's timeframe is one we can precompute.
        for d in self.detectors:
            if d.bar_timeframe not in _PRECOMPUTE_BY_TF:
                raise ValueError(
                    f"Detector {d.name!r} requested unsupported timeframe "
                    f"{d.bar_timeframe!r}. Supported: {sorted(_PRECOMPUTE_BY_TF)}"
                )

    # ─── Public API ───────────────────────────────────────────────────────────

    def scan(self, tickers: Sequence[str], as_of_date: date) -> List[SwingSetup]:
        """
        Scan a single date.  Returns all setups found, sorted by confidence desc.
        """
        return self._scan_dates(tickers, [as_of_date])

    def scan_date_range(
        self,
        tickers:    Sequence[str],
        start_date: date,
        end_date:   date,
    ) -> List[SwingSetup]:
        """
        Scan every trading day in ``[start_date, end_date]`` (inclusive).

        Trading days are inferred from the bars actually returned by BarCache
        (so weekends, IBKR holidays, and pre-IPO gaps are naturally skipped).
        """
        if end_date < start_date:
            raise ValueError(f"end_date {end_date} is before start_date {start_date}")
        days: List[date] = []
        cur = start_date
        while cur <= end_date:
            if cur.weekday() < 5:   # Mon–Fri; holidays still slip through but
                                    # the per-bar index lookup handles that.
                days.append(cur)
            cur += timedelta(days=1)
        return self._scan_dates(tickers, days)

    def write_tsv(self, setups: Iterable[SwingSetup], path: Path) -> Path:
        """
        Write setups to a tab-separated file.

        The file always has a header row even when there are no setups (so
        downstream readers can rely on the schema).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = [asdict(s) for s in setups]
        if rows:
            df = pd.DataFrame(rows)
        else:
            df = pd.DataFrame(columns=list(SwingSetup.__dataclass_fields__))
        df.to_csv(path, sep="\t", index=False)
        logger.info("Wrote %d setups to %s", len(df), path)
        return path

    # ─── Internal ─────────────────────────────────────────────────────────────

    def _scan_dates(
        self,
        tickers:    Sequence[str],
        dates:      Sequence[date],
    ) -> List[SwingSetup]:
        """
        Load each ticker's bars once per timeframe, then sweep through every
        requested as-of date.

        Bar loading dominates runtime (cache hit: ~ms per ticker; cache miss:
        tens of seconds per IBKR request).  We load each (ticker, timeframe)
        pair's full bar series once and re-use it across every as-of date.

        Date-range mode: consecutive-day detections of the *same* underlying
        pattern produce near-duplicate rows (same cup, slightly different
        right-rim drift).  We dedupe by ``(ticker, left_rim_date,
        cup_bottom_date)`` — keeping the latest detection's levels (most
        actionable entry/SL/TP) and recording the earliest detection date
        as ``first_seen_date`` so the caller can see how long the pattern
        has been forming.
        """
        if not tickers or not dates:
            return []

        load_start = min(dates) - timedelta(days=self.warmup_days)
        load_end   = max(dates)
        start_str  = load_start.strftime("%Y%m%d")
        end_str    = load_end.strftime("%Y%m%d")

        # Unique timeframes across all configured detectors.
        timeframes = sorted({d.bar_timeframe for d in self.detectors})

        all_setups: List[SwingSetup] = []
        total = len(tickers)

        for i, ticker in enumerate(tickers, start=1):
            step = f"{ticker} ({len(timeframes)} timeframe{'s' if len(timeframes) > 1 else ''})"
            if self.progress is not None:
                self.progress.update("scanning", step, current=i - 1, total=total)

            # Load bars + precompute indicators for every timeframe used by
            # any detector.  Missing-data on any one timeframe just skips the
            # detectors that need it; other timeframes still run.
            df_by_tf: Dict[str, pd.DataFrame] = {}
            ts_by_tf: Dict[str, pd.Series]    = {}

            for tf in timeframes:
                try:
                    bars = self.bar_cache.load(ticker, tf, start_str, end_str)
                except Exception as exc:   # noqa: BLE001 — never let one ticker kill the run
                    logger.warning("Failed to load %s bars for %s: %s", tf, ticker, exc)
                    continue
                if not bars or len(bars) < 10:
                    logger.debug("%s/%s: %d bars — skipping this timeframe",
                                 ticker, tf, len(bars) if bars else 0)
                    continue
                precompute = _PRECOMPUTE_BY_TF[tf]
                df_by_tf[tf] = precompute(bars)
                ts_by_tf[tf] = pd.Series(
                    [b.timestamp for b in bars],
                    dtype="datetime64[ns]",
                )

            if not df_by_tf:
                logger.info("%s: no usable bar data — skipping ticker", ticker)
                if self.progress is not None:
                    self.progress.update("scanning", step, current=i, total=total)
                continue

            # Dispatch each detector against its timeframe.
            for detector in self.detectors:
                df = df_by_tf.get(detector.bar_timeframe)
                ts = ts_by_tf.get(detector.bar_timeframe)
                if df is None or ts is None:
                    continue
                setups = self._run_detector(detector, ticker, df, ts, dates)
                all_setups.extend(setups)

            if self.progress is not None:
                self.progress.update("scanning", step, current=i, total=total)

        deduped = _dedupe_by_cup_anchors(all_setups)
        deduped.sort(key=lambda s: (-s.confidence, s.ticker, s.as_of_date))
        logger.info(
            "Scan complete: %d distinct patterns (%d raw detections) across %d tickers",
            len(deduped), len(all_setups), total,
        )
        return deduped

    @staticmethod
    def _run_detector(
        detector: PatternDetectorBase,
        ticker:   str,
        df:       pd.DataFrame,
        ts:       pd.Series,
        dates:    Sequence[date],
    ) -> List[SwingSetup]:
        """
        Sweep ``as_of_idx`` over the requested dates and call the detector
        once per date.

        For each requested calendar date we look up the latest bar with a
        timestamp on or before that date — this naturally handles
        weekends, market holidays, and intraday timeframes (where many
        bars share the same calendar date and we want the day's last one).
        """
        bar_dates = ts.dt.date.tolist()
        setups: List[SwingSetup] = []
        for as_of in dates:
            idx = _latest_idx_on_or_before(bar_dates, as_of)
            if idx is None:
                continue
            setup = detector.detect(ticker, df, ts, idx)
            if setup is not None:
                setups.append(setup)
        return setups


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _latest_idx_on_or_before(bar_dates: List[date], as_of: date) -> Optional[int]:
    """
    Return the index of the latest entry in ``bar_dates`` that is ≤ ``as_of``,
    or ``None`` if every bar is after ``as_of``.

    ``bar_dates`` is expected to be sorted ascending (BarCache guarantees this).
    On intraday timeframes multiple bars share the same calendar date; this
    function returns the last (= most recent intraday close) for that day.
    """
    idx: Optional[int] = None
    for i, d in enumerate(bar_dates):
        if d <= as_of:
            idx = i
        else:
            break
    return idx


def _dedupe_by_cup_anchors(setups: List[SwingSetup]) -> List[SwingSetup]:
    """
    Collapse near-duplicate setups that describe the same pattern detected
    on different days.

    Dedup key: ``(ticker, pattern, bar_timeframe, left_rim_date, cup_bottom_date)``.
    The two cup anchors stay fixed across consecutive-day detections — only
    the right rim drifts as new bars arrive — so any group that shares
    those keys describes one and the same pattern instance.

    For each group we keep the setup with the **latest** ``as_of_date``
    (its entry/SL/TP levels reflect the most current bars) and stamp its
    ``first_seen_date`` with the **earliest** ``as_of_date`` in the group
    (so the caller can tell how long the pattern has been forming).
    """
    if not setups:
        return []

    by_key: Dict = {}
    for s in setups:
        key = (s.ticker, s.pattern, s.bar_timeframe, s.left_rim_date, s.cup_bottom_date)
        by_key.setdefault(key, []).append(s)

    deduped: List[SwingSetup] = []
    for group in by_key.values():
        latest = max(group, key=lambda s: s.as_of_date)
        earliest_seen = min(s.as_of_date for s in group)
        latest.first_seen_date = earliest_seen
        deduped.append(latest)
    return deduped
