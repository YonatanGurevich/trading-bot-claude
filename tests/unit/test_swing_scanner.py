"""
test_swing_scanner.py — Unit tests for SwingScanner orchestrator.

Focuses on the parts that don't require an IBKR connection: TSV writing,
date-index lookup, multi-ticker aggregation via a fake BarCache.
"""

from __future__ import annotations

from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List

import pandas as pd
import pytest

from src.core.models import Bar, SwingSetup
from src.patterns import CupHandleDetector
from src.scanner.swing_scanner import (
    SwingScanner,
    _dedupe_by_cup_anchors,
    _latest_idx_on_or_before,
)


def _default_detector() -> CupHandleDetector:
    """Build a default-config cup-and-handle detector for orchestrator tests."""
    return CupHandleDetector(config={}, bar_timeframe="1 day")


# ─────────────────────────────────────────────────────────────────────────────
# Fakes
# ─────────────────────────────────────────────────────────────────────────────

class _FakeBarCache:
    """In-memory BarCache stand-in for orchestrator tests."""

    def __init__(self, data: Dict[str, List[Bar]]) -> None:
        self.data = data
        self.load_calls: List[str] = []

    def load(self, symbol: str, bar_size: str, start_date: str, end_date: str) -> List[Bar]:
        self.load_calls.append(symbol)
        return list(self.data.get(symbol, []))


def _flat_bars(n: int, price: float = 100.0) -> List[Bar]:
    """Build *n* flat daily bars — never triggers a cup-and-handle setup."""
    start = datetime(2024, 1, 1)
    return [
        Bar(
            timestamp=start + timedelta(days=i),
            open=price, high=price + 0.5, low=price - 0.5,
            close=price, volume=1_000_000,
        )
        for i in range(n)
    ]


def _sample_setup(
    ticker:          str,
    conf:            float,
    as_of:           date,
    left_rim_date:   date | None = None,
    cup_bottom_date: date | None = None,
    right_rim_date:  date | None = None,
) -> SwingSetup:
    """Build a minimal SwingSetup for TSV-writing tests."""
    return SwingSetup(
        ticker=ticker,
        as_of_date=as_of,
        pattern="cup_and_handle",
        left_rim_date=left_rim_date or as_of,
        left_rim_price=100.0,
        cup_bottom_date=cup_bottom_date or as_of,
        cup_bottom_price=80.0,
        right_rim_date=right_rim_date or as_of,
        right_rim_price=99.5,
        handle_low=97.0,
        handle_high=99.6,
        handle_tightness_pct=0.026,
        handle_slope=-0.02,
        ema_support_value=98.0,
        current_close=98.5,
        entry_trigger=99.65,
        stop_loss=96.98,
        tp1=100.0,
        tp2=120.0,
        rr_to_tp2=7.6,
        confidence=conf,
        reason="test",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Date-index helper
# ─────────────────────────────────────────────────────────────────────────────

class TestLatestIdxOnOrBefore:
    def test_returns_exact_match(self):
        dates = [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)]
        assert _latest_idx_on_or_before(dates, date(2024, 1, 2)) == 1

    def test_returns_latest_before(self):
        dates = [date(2024, 1, 1), date(2024, 1, 3), date(2024, 1, 5)]
        # Query date (Jan 4) has no exact bar → return latest earlier (Jan 3 → idx 1)
        assert _latest_idx_on_or_before(dates, date(2024, 1, 4)) == 1

    def test_returns_none_when_all_after(self):
        dates = [date(2024, 6, 1), date(2024, 6, 2)]
        assert _latest_idx_on_or_before(dates, date(2024, 1, 1)) is None

    def test_returns_last_when_query_after_all(self):
        dates = [date(2024, 1, 1), date(2024, 1, 2)]
        assert _latest_idx_on_or_before(dates, date(2030, 1, 1)) == 1

    def test_empty_list(self):
        assert _latest_idx_on_or_before([], date(2024, 1, 1)) is None


# ─────────────────────────────────────────────────────────────────────────────
# TSV writing
# ─────────────────────────────────────────────────────────────────────────────

class TestWriteTSV:
    def test_writes_header_even_when_empty(self, tmp_path: Path):
        cache = _FakeBarCache({})
        scanner = SwingScanner(bar_cache=cache, detectors=[_default_detector()])
        out = tmp_path / "setups.tsv"
        scanner.write_tsv([], out)
        assert out.exists()
        df = pd.read_csv(out, sep="\t")
        # Header columns must match the SwingSetup fields.
        assert list(df.columns) == list(SwingSetup.__dataclass_fields__)
        assert len(df) == 0

    def test_writes_rows_in_order_received(self, tmp_path: Path):
        setups = [
            _sample_setup("AAPL", 82.5, date(2024, 3, 1)),
            _sample_setup("MSFT", 67.0, date(2024, 3, 1)),
        ]
        cache = _FakeBarCache({})
        scanner = SwingScanner(bar_cache=cache, detectors=[_default_detector()])
        out = tmp_path / "setups.tsv"
        scanner.write_tsv(setups, out)

        df = pd.read_csv(out, sep="\t")
        assert list(df["ticker"]) == ["AAPL", "MSFT"]
        assert df["confidence"].tolist() == [82.5, 67.0]

    def test_creates_output_directory(self, tmp_path: Path):
        nested = tmp_path / "a" / "b" / "c" / "results.tsv"
        cache = _FakeBarCache({})
        scanner = SwingScanner(bar_cache=cache, detectors=[_default_detector()])
        scanner.write_tsv([], nested)
        assert nested.exists()


# ─────────────────────────────────────────────────────────────────────────────
# Orchestration
# ─────────────────────────────────────────────────────────────────────────────

class TestScanOrchestration:
    def test_empty_inputs_return_empty(self):
        cache = _FakeBarCache({})
        scanner = SwingScanner(bar_cache=cache, detectors=[_default_detector()])
        assert scanner.scan([], date(2024, 3, 1)) == []
        assert scanner.scan_date_range(["AAPL"], date(2024, 3, 1), date(2024, 3, 1)) is not None

    def test_tickers_with_no_data_skipped(self):
        cache = _FakeBarCache({"AAPL": []})
        scanner = SwingScanner(bar_cache=cache, detectors=[_default_detector()])
        setups = scanner.scan(["AAPL", "MSFT"], date(2024, 6, 1))
        # Both tickers attempted, neither has data → no setups, no crash.
        assert setups == []
        assert cache.load_calls == ["AAPL", "MSFT"]

    def test_flat_bars_produce_no_setups(self):
        bars = _flat_bars(250, price=100.0)
        cache = _FakeBarCache({"FLAT": bars})
        scanner = SwingScanner(bar_cache=cache, detectors=[_default_detector()])
        setups = scanner.scan(["FLAT"], as_of_date=bars[-1].timestamp.date())
        assert setups == []

    def test_date_range_rejects_reversed_range(self):
        cache = _FakeBarCache({})
        scanner = SwingScanner(bar_cache=cache, detectors=[_default_detector()])
        with pytest.raises(ValueError):
            scanner.scan_date_range(["AAPL"], date(2024, 3, 10), date(2024, 3, 1))


# ─────────────────────────────────────────────────────────────────────────────
# Dedup helper — collapses near-duplicate same-pattern detections in range mode
# ─────────────────────────────────────────────────────────────────────────────

class TestDedupeByCupAnchors:
    def test_collapses_consecutive_day_duplicates(self):
        """
        Two detections that share (ticker, left_rim_date, cup_bottom_date)
        but differ only by a one-day right-rim drift describe the *same*
        pattern.  Dedup keeps one row, sets first_seen_date to the earliest,
        and keeps the latest detection's levels.
        """
        left  = date(2024, 7, 8)
        bot   = date(2024, 8, 5)
        early = _sample_setup(
            "AMZN", 70.0, as_of=date(2024, 9, 25),
            left_rim_date=left, cup_bottom_date=bot,
            right_rim_date=date(2024, 9, 20),
        )
        late = _sample_setup(
            "AMZN", 80.0, as_of=date(2024, 9, 26),
            left_rim_date=left, cup_bottom_date=bot,
            right_rim_date=date(2024, 9, 23),
        )
        deduped = _dedupe_by_cup_anchors([early, late])
        assert len(deduped) == 1
        kept = deduped[0]
        # Latest detection's levels (confidence 80) should be preserved.
        assert kept.as_of_date == date(2024, 9, 26)
        assert kept.confidence == 80.0
        # first_seen_date stamps the earliest detection.
        assert kept.first_seen_date == date(2024, 9, 25)

    def test_different_patterns_kept_separate(self):
        """Distinct cup anchors → distinct patterns → no collapse."""
        a = _sample_setup(
            "AAPL", 75.0, as_of=date(2024, 3, 10),
            left_rim_date=date(2024, 1, 5),
            cup_bottom_date=date(2024, 2, 1),
        )
        b = _sample_setup(
            "MSFT", 65.0, as_of=date(2024, 3, 10),
            left_rim_date=date(2024, 1, 5),
            cup_bottom_date=date(2024, 2, 1),
        )
        c = _sample_setup(
            "AAPL", 60.0, as_of=date(2024, 5, 15),
            # Different left rim → different pattern instance.
            left_rim_date=date(2024, 4, 1),
            cup_bottom_date=date(2024, 4, 25),
        )
        deduped = _dedupe_by_cup_anchors([a, b, c])
        assert len(deduped) == 3

    def test_single_detection_stamps_first_seen_date(self):
        """In single-date mode the dedupe is a no-op but still populates first_seen_date."""
        s = _sample_setup("AAPL", 70.0, as_of=date(2024, 6, 1))
        deduped = _dedupe_by_cup_anchors([s])
        assert len(deduped) == 1
        assert deduped[0].first_seen_date == date(2024, 6, 1)

    def test_empty_input(self):
        assert _dedupe_by_cup_anchors([]) == []
