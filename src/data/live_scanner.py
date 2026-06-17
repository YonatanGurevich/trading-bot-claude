"""
live_scanner.py — Standalone intraday momentum scanner.

Connects to IBKR via IBKRConnector, subscribes to streaming market data for
the full ticker universe, collects price/volume snapshots, then filters and
scores tickers for bullish intraday momentum.

The scanner is designed to run on demand, typically ~30 minutes after market
open, and outputs two result files:
  - ``{timestamp}_filtered_results.csv``  — tickers that passed all filters
  - ``{timestamp}_scan.tsv``              — full scan data (all tickers)

Usage:
    scanner = LiveScanner(connector, progress_reporter=reporter)
    tickers = scanner.load_base_tickers(Path("data/schemes/scanner/base_tickers.csv"))
    results = scanner.scan(tickers)
    scanner.write_results(results, output_dir, timestamp)
"""

from __future__ import annotations

import csv
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from src.backtest.progress_reporter import ProgressReporter

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data classes
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _TickerAccumulator:
    """
    Thread-safe accumulator for tick data arriving from the ibapi reader thread.

    Fields are updated by the scanner data callback and read by the main thread
    after the collection timeout expires.  The ``lock`` protects concurrent access.
    """
    symbol:           str
    last_price:       float = 0.0
    prev_close:       float = 0.0
    open_price:       float = 0.0
    volume_today:     int   = 0
    avg_daily_volume: float = 0.0
    lock:             threading.Lock = field(default_factory=threading.Lock)

    @property
    def is_complete(self) -> bool:
        """True when we have all critical fields for filtering."""
        with self.lock:
            return (
                self.last_price > 0
                and self.prev_close > 0
                and self.volume_today > 0
                and self.avg_daily_volume > 0
            )


@dataclass
class ScannerResult:
    """Final scored result for one ticker."""
    symbol:           str
    last_price:       float
    prev_close:       float
    open_price:       float
    pct_change:       float   # (last - prev_close) / prev_close
    gap_up_pct:       float   # (open - prev_close) / prev_close
    volume_today:     int
    avg_daily_volume: float
    relative_volume:  float   # volume_today / avg_daily_volume
    score:            int
    passed_filter:    bool
    filter_reason:    str     # "" if passed, else human-readable rejection reason


# ─────────────────────────────────────────────────────────────────────────────
# LiveScanner
# ─────────────────────────────────────────────────────────────────────────────

class LiveScanner:
    """
    Intraday momentum scanner that uses IBKR streaming market data.

    Subscribes to all tickers concurrently (within IBKR's 100-subscription
    limit), waits for data to arrive, then filters and scores.

    Args:
        connector:          Connected IBKRConnector instance.
        progress_reporter:  Optional ProgressReporter for UI progress updates.
    """

    def __init__(
        self,
        connector: "IBKRConnector",  # type: ignore[name-defined]
        progress_reporter: Optional[ProgressReporter] = None,
    ) -> None:
        self._connector = connector
        self._progress  = progress_reporter

    # ── Public API ────────────────────────────────────────────────────────────

    @staticmethod
    def load_base_tickers(csv_path: Path) -> List[str]:
        """
        Read base universe tickers from a comma-separated CSV file.

        The file is expected to contain one line of comma-separated tickers.

        Args:
            csv_path: Path to the base_tickers.csv file.

        Returns:
            Deduplicated list of uppercase ticker symbols.
        """
        raw = csv_path.read_text().strip()
        tickers = [t.strip().upper() for t in raw.replace("\n", ",").split(",") if t.strip()]
        # Deduplicate while preserving order
        seen: set = set()
        unique: List[str] = []
        for t in tickers:
            if t not in seen:
                seen.add(t)
                unique.append(t)
        logger.info(f"Loaded {len(unique)} tickers from {csv_path}")
        return unique

    def scan(
        self,
        tickers: List[str],
        timeout: float = 15.0,
    ) -> List[ScannerResult]:
        """
        Run the full scan: subscribe, collect data, cancel, filter, score.

        Args:
            tickers: List of ticker symbols to scan.
            timeout: Max seconds to wait for data after subscribing.

        Returns:
            List of ScannerResult for all tickers, sorted by score descending.
        """
        total = len(tickers)
        logger.info(f"Starting scan of {total} tickers (timeout={timeout}s)")

        # 1. Build accumulators and subscribe
        accumulators: Dict[str, _TickerAccumulator] = {}
        req_ids: Dict[str, int] = {}

        if self._progress:
            self._progress.update("scanning", "Subscribing to market data...", 0, total)

        for i, symbol in enumerate(tickers):
            acc = _TickerAccumulator(symbol=symbol)
            accumulators[symbol] = acc
            req_id = self._connector.subscribe_scanner_data(
                symbol,
                self._make_tick_callback(acc),
            )
            req_ids[symbol] = req_id

            if self._progress and (i + 1) % 10 == 0:
                self._progress.update("scanning", f"Subscribed {i + 1}/{total}", i + 1, total)

        logger.info(f"All {total} subscriptions placed, collecting data...")
        if self._progress:
            self._progress.update("collecting", f"Waiting for data (0/{total} complete)...", 0, total)

        # 2. Wait for data, polling completeness
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            complete = sum(1 for a in accumulators.values() if a.is_complete)
            if self._progress:
                self._progress.update(
                    "collecting",
                    f"Receiving data ({complete}/{total} complete)...",
                    complete, total,
                )
            if complete == total:
                logger.info(f"All {total} tickers have complete data")
                break
            time.sleep(0.5)
        else:
            complete = sum(1 for a in accumulators.values() if a.is_complete)
            # Diagnostic: count how many tickers have each field
            has_last  = sum(1 for a in accumulators.values() if a.last_price > 0)
            has_prev  = sum(1 for a in accumulators.values() if a.prev_close > 0)
            has_open  = sum(1 for a in accumulators.values() if a.open_price > 0)
            has_vol   = sum(1 for a in accumulators.values() if a.volume_today > 0)
            has_adv   = sum(1 for a in accumulators.values() if a.avg_daily_volume > 0)
            logger.warning(
                f"Timeout reached: {complete}/{total} tickers have complete data  |  "
                f"last={has_last}  prev_close={has_prev}  open={has_open}  "
                f"volume={has_vol}  avg_volume={has_adv}"
            )

        # 3. Cancel all subscriptions
        for symbol, rid in req_ids.items():
            self._connector.unsubscribe_scanner_data(rid)
        logger.info("All scanner subscriptions cancelled")

        # 4. Build results: calculate metrics, filter, score
        results: List[ScannerResult] = []
        for symbol in tickers:
            acc = accumulators[symbol]
            result = self._build_result(acc)
            results.append(result)

        # Sort by score descending, then by pct_change descending
        results.sort(key=lambda r: (-r.score, -r.pct_change))

        passed = sum(1 for r in results if r.passed_filter)
        logger.info(f"Scan complete: {passed}/{total} tickers passed filters")

        if self._progress:
            self._progress.update("complete", f"Done — {passed} tickers passed", total, total)

        return results

    def write_results(
        self,
        results: List[ScannerResult],
        output_dir: Path,
        timestamp: str,
    ) -> Tuple[Path, Path]:
        """
        Write scan results to disk.

        Args:
            results:    List of ScannerResult (all tickers).
            output_dir: Directory for output files.
            timestamp:  Timestamp string for filenames (e.g. "20260407_103000").

        Returns:
            Tuple of (filtered_csv_path, full_tsv_path).
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # ── Filtered CSV (only passing tickers) ──
        filtered_path = output_dir / f"{timestamp}_filtered_results.csv"
        passed = [r for r in results if r.passed_filter]
        with open(filtered_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "ticker", "pct_change", "gap_up_pct", "volume",
                "avg_daily_volume", "rvol", "score",
            ])
            for r in passed:
                writer.writerow([
                    r.symbol,
                    f"{r.pct_change:.2f}",
                    f"{r.gap_up_pct:.2f}",
                    r.volume_today,
                    f"{r.avg_daily_volume:.0f}",
                    f"{r.relative_volume:.2f}",
                    r.score,
                ])
        logger.info(f"Wrote {len(passed)} filtered results to {filtered_path}")

        # ── Full TSV (all tickers) ──
        full_path = output_dir / f"{timestamp}_scan.tsv"
        with open(full_path, "w", newline="") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["ticker", "pct_change", "volume", "rvol", "score"])
            for r in results:
                writer.writerow([
                    r.symbol,
                    f"{r.pct_change:.2f}",
                    r.volume_today,
                    f"{r.relative_volume:.2f}",
                    r.score,
                ])
        logger.info(f"Wrote {len(results)} full scan results to {full_path}")

        return filtered_path, full_path

    # ── Internal ──────────────────────────────────────────────────────────────

    @staticmethod
    def _make_tick_callback(acc: _TickerAccumulator):
        """
        Create a tick callback that updates the accumulator.

        The callback runs on the ibapi reader thread and must be non-blocking.
        """
        def _on_tick(tick_type: str, value: float) -> None:
            with acc.lock:
                if tick_type == "last":
                    acc.last_price = value
                elif tick_type == "prev_close":
                    acc.prev_close = value
                elif tick_type == "open":
                    acc.open_price = value
                elif tick_type == "volume_cum":
                    acc.volume_today = int(value)
                elif tick_type == "avg_volume":
                    acc.avg_daily_volume = value
                logger.debug(
                    f"TICK {acc.symbol}: {tick_type}={value}  "
                    f"[last={acc.last_price} prev={acc.prev_close} "
                    f"open={acc.open_price} vol={acc.volume_today} "
                    f"adv={acc.avg_daily_volume}]"
                )
        return _on_tick

    def _build_result(self, acc: _TickerAccumulator) -> ScannerResult:
        """
        Calculate derived metrics, apply filters, and score a single ticker.
        """
        with acc.lock:
            last       = acc.last_price
            prev_close = acc.prev_close
            open_price = acc.open_price
            volume     = acc.volume_today
            adv        = acc.avg_daily_volume

        # Calculate derived metrics (safe division)
        pct_change = ((last - prev_close) / prev_close * 100) if prev_close > 0 else 0.0
        gap_up_pct = ((open_price - prev_close) / prev_close * 100) if (prev_close > 0 and open_price > 0) else 0.0
        rvol       = (volume / adv) if adv > 0 else 0.0

        # Apply filters
        passed, reason = self._apply_filters(adv, rvol, volume, pct_change, gap_up_pct)

        # Score (only if data is available; 0 otherwise)
        score = self._score(rvol, pct_change) if (last > 0 and prev_close > 0) else 0

        return ScannerResult(
            symbol           = acc.symbol,
            last_price       = last,
            prev_close       = prev_close,
            open_price       = open_price,
            pct_change       = round(pct_change, 2),
            gap_up_pct       = round(gap_up_pct, 2),
            volume_today     = volume,
            avg_daily_volume = adv,
            relative_volume  = round(rvol, 2),
            score            = score,
            passed_filter    = passed,
            filter_reason    = reason,
        )

    @staticmethod
    def _apply_filters(
        adv: float,
        rvol: float,
        volume: int,
        pct_change: float,
        gap_up_pct: float,
    ) -> Tuple[bool, str]:
        """
        Apply scanner filter criteria.

        Filters:
            1. Average daily volume > 1,000,000
            2. Activity: RVOL > 1.5  OR  volume > 30% of ADV
            3. Strength: % change > +2.5%  OR  gap up > +2%

        Returns:
            (passed, reason) — reason is "" if passed, else describes rejection.
        """
        # Must have data
        if adv <= 0:
            return False, "missing ADV data"

        # Filter 1: Minimum average volume
        if adv < 1_000_000:
            return False, f"ADV {adv:,.0f} < 1M"

        # Filter 2: Activity (must have one)
        has_rvol    = rvol > 1.5
        has_vol_pct = volume > (adv * 0.30)
        if not (has_rvol or has_vol_pct):
            return False, f"low activity: RVOL={rvol:.2f}, vol={volume:,} vs 30%ADV={adv * 0.30:,.0f}"

        # Filter 3: Strength (must have one)
        has_pct_change = pct_change > 2.5
        has_gap_up     = gap_up_pct > 2.0
        if not (has_pct_change or has_gap_up):
            return False, f"low strength: chg={pct_change:.2f}%, gap={gap_up_pct:.2f}%"

        return True, ""

    @staticmethod
    def _score(rvol: float, pct_change: float) -> int:
        """
        Score a ticker for relative ranking.

        Scoring (non-cumulative per category):
            +2 if RVOL > 2.0
            +1 if RVOL > 1.5 (but not > 2.0)
            +2 if % change > 4.0%
            +1 if % change > 2.5% (but not > 4.0%)

        Max score = 4.
        """
        score = 0

        # RVOL scoring
        if rvol > 2.0:
            score += 2
        elif rvol > 1.5:
            score += 1

        # % change scoring
        if pct_change > 4.0:
            score += 2
        elif pct_change > 2.5:
            score += 1

        return score
