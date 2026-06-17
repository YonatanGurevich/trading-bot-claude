"""
test_cup_handle_detector.py — Unit tests for the cup-and-handle detector.

Tests are built on synthetic daily bars that form hand-crafted cup-and-handle
shapes.  We feed them through IndicatorPrecomputer.precompute_daily() so the
detector sees the same indicator columns it will see in production.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import List

import numpy as np
import pandas as pd
import pytest

from src.core.indicator_precomputer import IndicatorPrecomputer
from src.core.models import Bar
from src.scanner.cup_handle_detector import CupHandleConfig, CupHandleDetector


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic bar helpers
# ─────────────────────────────────────────────────────────────────────────────

def _bar(ts: datetime, o: float, h: float, l: float, c: float, v: int = 1_000_000) -> Bar:
    return Bar(timestamp=ts, open=o, high=h, low=l, close=c, volume=v)


def _build_cup_handle_bars(
    warmup_bars:        int   = 160,
    left_rim_price:     float = 100.0,
    cup_depth_pct:      float = 0.15,
    cup_arm_bars:       int   = 25,
    right_rim_offset:   float = 0.0,      # Absolute $ offset from left_rim
    handle_bars:        int   = 8,
    handle_range_pct:   float = 0.025,
    handle_drift:       float = -0.05,   # $ drift per bar (negative = downward)
    cup_vol:            int   = 1_500_000,
    handle_vol:         int   = 700_000,
) -> List[Bar]:
    """
    Build a synthetic daily bar series: warmup flat → left rim → cup arc →
    right rim → handle consolidation (ending at `as_of`).

    Returned bars have dates advancing one calendar day at a time so
    the as-of lookup can use date comparison.
    """
    bars: List[Bar] = []
    start = datetime(2024, 1, 1)
    rng = np.random.default_rng(seed=42)

    # 1. Warmup: flat price just under the left rim so SMA_200 can stabilise.
    warmup_price = left_rim_price * 0.85
    for i in range(warmup_bars):
        ts = start + timedelta(days=i)
        jitter = rng.uniform(-0.2, 0.2)
        o = warmup_price + jitter
        c = warmup_price + jitter * 0.5
        h = max(o, c) + 0.3
        l = min(o, c) - 0.3
        bars.append(_bar(ts, o, h, l, c, v=cup_vol))

    # 2. Left rim: a clear high (takes 1 bar).
    rim_ts = start + timedelta(days=len(bars))
    bars.append(_bar(rim_ts, left_rim_price - 0.4, left_rim_price + 0.01,
                     left_rim_price - 0.6, left_rim_price - 0.2, v=cup_vol))

    # 3. Cup down-arm: smooth decline over cup_arm_bars.
    cup_bottom_price = left_rim_price * (1.0 - cup_depth_pct)
    for i in range(1, cup_arm_bars + 1):
        # Smooth arc via cosine-like curve (1→0).
        t = i / cup_arm_bars
        price = left_rim_price - (left_rim_price - cup_bottom_price) * np.sin(t * np.pi / 2)
        ts = start + timedelta(days=len(bars))
        jitter = rng.uniform(-0.15, 0.15)
        o = price + jitter
        c = price + jitter * 0.3
        h = max(o, c) + 0.25
        l = min(o, c) - 0.25
        bars.append(_bar(ts, o, h, l, c, v=cup_vol))

    # 4. Cup up-arm: smooth rise back to right rim.
    right_rim_price = left_rim_price + right_rim_offset
    for i in range(1, cup_arm_bars + 1):
        t = i / cup_arm_bars
        price = cup_bottom_price + (right_rim_price - cup_bottom_price) * np.sin(t * np.pi / 2)
        ts = start + timedelta(days=len(bars))
        jitter = rng.uniform(-0.15, 0.15)
        o = price + jitter
        c = price + jitter * 0.3
        h = max(o, c) + 0.25
        l = min(o, c) - 0.25
        bars.append(_bar(ts, o, h, l, c, v=cup_vol))

    # 5. Right rim bar: explicit high at right_rim_price.
    rim_ts = start + timedelta(days=len(bars))
    bars.append(_bar(rim_ts, right_rim_price - 0.3, right_rim_price + 0.01,
                     right_rim_price - 0.5, right_rim_price - 0.2, v=cup_vol))

    # 6. Handle: handle_bars of tight consolidation with gentle drift.
    base = right_rim_price - 0.5
    half_range = (right_rim_price * handle_range_pct) / 2
    for i in range(handle_bars):
        ts = start + timedelta(days=len(bars))
        price = base + handle_drift * i
        jitter = rng.uniform(-half_range * 0.4, half_range * 0.4)
        o = price + jitter
        c = price + jitter * 0.3
        h = max(o, c) + half_range * 0.3
        l = min(o, c) - half_range * 0.3
        bars.append(_bar(ts, o, h, l, c, v=handle_vol))

    return bars


def _build_df_and_timestamps(bars: List[Bar]) -> tuple[pd.DataFrame, pd.Series]:
    df = IndicatorPrecomputer.precompute_daily(bars)
    ts = pd.Series([b.timestamp for b in bars], dtype="datetime64[ns]")
    return df, ts


# ─────────────────────────────────────────────────────────────────────────────
# Detection tests
# ─────────────────────────────────────────────────────────────────────────────

class TestCupHandleDetection:
    """Positive / negative detection tests using synthetic bars."""

    def test_detects_clean_cup_handle(self):
        bars = _build_cup_handle_bars()
        df, ts = _build_df_and_timestamps(bars)
        detector = CupHandleDetector()

        setup = detector.detect("TEST", df, ts, as_of_idx=len(bars) - 1)

        assert setup is not None, "Clean cup-and-handle should be detected"
        assert setup.pattern == "cup_and_handle"
        assert setup.ticker == "TEST"
        # Structural levels should be in sane order.
        assert setup.cup_bottom_price < setup.left_rim_price
        assert setup.cup_bottom_price < setup.right_rim_price
        # Current close should sit below the left rim but within proximity.
        assert setup.current_close <= setup.left_rim_price
        # Entry trigger should be above current close (break of prior high).
        assert setup.entry_trigger > setup.current_close
        # Stop must be below entry.
        assert setup.stop_loss < setup.entry_trigger
        # Targets in order.
        assert setup.tp1 <= setup.tp2
        # Confidence in [0, 100].
        assert 0.0 <= setup.confidence <= 100.0

    def test_shallow_cup_rejected(self):
        # 4 % cup depth — below the 8 % default min.
        bars = _build_cup_handle_bars(cup_depth_pct=0.04)
        df, ts = _build_df_and_timestamps(bars)
        detector = CupHandleDetector()
        assert detector.detect("TEST", df, ts, as_of_idx=len(bars) - 1) is None

    def test_tight_handle_too_wide_rejected(self):
        bars = _build_cup_handle_bars(handle_range_pct=0.10)   # 10 % range
        df, ts = _build_df_and_timestamps(bars)
        detector = CupHandleDetector()
        assert detector.detect("TEST", df, ts, as_of_idx=len(bars) - 1) is None

    def test_upward_sloping_handle_rejected(self):
        # Positive drift = upward slope of close prices.
        bars = _build_cup_handle_bars(handle_drift=+0.25, handle_bars=10)
        df, ts = _build_df_and_timestamps(bars)
        detector = CupHandleDetector()
        assert detector.detect("TEST", df, ts, as_of_idx=len(bars) - 1) is None

    def test_insufficient_history_returns_none(self):
        # Only 50 bars — well under min_bars_required = 150.
        bars = _build_cup_handle_bars(warmup_bars=10, cup_arm_bars=10, handle_bars=5)
        df, ts = _build_df_and_timestamps(bars)
        detector = CupHandleDetector()
        assert detector.detect("TEST", df, ts, as_of_idx=len(bars) - 1) is None

    def test_price_above_rim_rejected(self):
        bars = _build_cup_handle_bars()
        # Inflate the final handle bar's close above the left rim.
        final_bar = bars[-1]
        bars[-1] = Bar(
            timestamp=final_bar.timestamp,
            open=final_bar.open,
            high=final_bar.high,
            low=final_bar.low,
            close=final_bar.high + 10.0,   # Closes far above the left rim
            volume=final_bar.volume,
        )
        df, ts = _build_df_and_timestamps(bars)
        detector = CupHandleDetector()
        assert detector.detect("TEST", df, ts, as_of_idx=len(bars) - 1) is None


# ─────────────────────────────────────────────────────────────────────────────
# Config plumbing tests
# ─────────────────────────────────────────────────────────────────────────────

class TestCupHandleConfig:
    def test_from_dict_uses_defaults_for_missing_keys(self):
        cfg = CupHandleConfig.from_dict({"cup_lookback_bars": 90})
        assert cfg.cup_lookback_bars == 90
        assert cfg.rim_proximity_pct == pytest.approx(0.03)   # default preserved

    def test_from_dict_ignores_unknown_keys(self):
        cfg = CupHandleConfig.from_dict({"nonsense_field": 123, "rim_proximity_pct": 0.05})
        assert cfg.rim_proximity_pct == pytest.approx(0.05)

    def test_from_dict_handles_none(self):
        assert CupHandleConfig.from_dict(None) == CupHandleConfig()


# ─────────────────────────────────────────────────────────────────────────────
# Reporting-level sanity tests
# ─────────────────────────────────────────────────────────────────────────────

class TestLevelComputation:
    def test_measured_move_formula(self):
        bars = _build_cup_handle_bars()
        df, ts = _build_df_and_timestamps(bars)
        detector = CupHandleDetector()
        setup = detector.detect("TEST", df, ts, as_of_idx=len(bars) - 1)
        assert setup is not None
        # TP2 = left_rim + (left_rim - cup_bottom).
        expected_tp2 = setup.left_rim_price + (setup.left_rim_price - setup.cup_bottom_price)
        assert setup.tp2 == pytest.approx(expected_tp2, rel=1e-9)

    def test_tp1_equals_left_rim(self):
        bars = _build_cup_handle_bars()
        df, ts = _build_df_and_timestamps(bars)
        detector = CupHandleDetector()
        setup = detector.detect("TEST", df, ts, as_of_idx=len(bars) - 1)
        assert setup is not None
        assert setup.tp1 == pytest.approx(setup.left_rim_price)

    def test_rr_calculation_matches_levels(self):
        bars = _build_cup_handle_bars()
        df, ts = _build_df_and_timestamps(bars)
        detector = CupHandleDetector()
        setup = detector.detect("TEST", df, ts, as_of_idx=len(bars) - 1)
        assert setup is not None
        risk = setup.entry_trigger - setup.stop_loss
        reward = setup.tp2 - setup.entry_trigger
        assert setup.rr_to_tp2 == pytest.approx(reward / risk, rel=1e-9)
