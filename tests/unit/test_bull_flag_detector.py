"""
test_bull_flag_detector.py — Unit tests for the bull-flag detector.

Synthetic daily bars build hand-crafted flagpole-then-flag shapes that
exercise the structural / retracement / slope / parallelism / volume
filters.  Bars run through :class:`IndicatorPrecomputer.precompute_daily`
so the detector sees production-shaped DataFrames.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import List

import numpy as np
import pandas as pd
import pytest

from src.core.indicator_precomputer import IndicatorPrecomputer
from src.core.models import Bar
from src.patterns.bull_flag import BullFlagConfig, BullFlagDetector


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic bar helpers
# ─────────────────────────────────────────────────────────────────────────────

def _bar(ts: datetime, o: float, h: float, l: float, c: float, v: int = 1_000_000) -> Bar:
    return Bar(timestamp=ts, open=o, high=h, low=l, close=c, volume=v)


def _build_bull_flag_bars(
    warmup_bars:        int   = 80,
    base_price:         float = 100.0,
    pole_gain_pct:      float = 0.15,    # 15% advance
    pole_bars:          int   = 8,
    pole_green_ratio:   float = 1.0,     # all bars close > open during pole
    flag_bars:          int   = 10,
    flag_retrace_pct:   float = 0.40,    # retrace 40 % of flagpole
    flag_drift:         float = -0.03,   # $ drift per bar (negative = down)
    flag_range_pct:     float = 0.012,   # vertical range of flag bars (% of price)
    pole_vol:           int   = 2_000_000,
    flag_vol:           int   = 800_000,
    warmup_vol:         int   = 1_000_000,
    force_retrace_on_last_bar: bool = True,
) -> List[Bar]:
    """
    Build a synthetic daily bar series:
        warmup flat → flagpole rise → flag consolidation (ending at as_of).
    """
    bars: List[Bar] = []
    start = datetime(2024, 1, 1)
    rng = np.random.default_rng(seed=42)

    # 1. Warmup: flat price to seed indicator warmup.
    for i in range(warmup_bars):
        ts = start + timedelta(days=i)
        jitter = rng.uniform(-0.2, 0.2)
        o = base_price + jitter
        c = base_price + jitter * 0.5
        h = max(o, c) + 0.3
        l = min(o, c) - 0.3
        bars.append(_bar(ts, o, h, l, c, v=warmup_vol))

    # 2. Flagpole: linear rise from base_price to pole_top across pole_bars.
    pole_top = base_price * (1.0 + pole_gain_pct)
    rise_per_bar = (pole_top - base_price) / pole_bars
    n_green_target = max(1, int(round(pole_bars * pole_green_ratio)))
    for i in range(pole_bars):
        ts = start + timedelta(days=len(bars))
        prev_close = base_price + rise_per_bar * i
        next_close = base_price + rise_per_bar * (i + 1)
        is_green = i < n_green_target
        if is_green:
            o = prev_close
            c = next_close
        else:
            # Down bar that still leaves us at next_close at the start of next bar.
            o = next_close + abs(rise_per_bar) * 0.5
            c = next_close - abs(rise_per_bar) * 0.1
        h = max(o, c) + abs(rise_per_bar) * 0.2
        l = min(o, c) - abs(rise_per_bar) * 0.2
        bars.append(_bar(ts, o, h, l, c, v=pole_vol))

    # 3. Flag: consolidate around an anchor that drifts modestly.  Place
    #    the flag's lowest low at exactly the requested retracement so we
    #    can test the retracement filter precisely.
    pole_height  = pole_top - base_price
    flag_low_target = pole_top - pole_height * flag_retrace_pct
    half_range = base_price * flag_range_pct / 2.0
    # We want the flag drift end to land near the flag_low_target.  We
    # construct close prices so that the LOWEST low of the flag matches
    # flag_low_target (touched at the last bar by default).
    for i in range(flag_bars):
        ts = start + timedelta(days=len(bars))
        anchor = pole_top + flag_drift * i
        jitter = rng.uniform(-half_range * 0.4, half_range * 0.4)
        o = anchor + jitter
        c = anchor - jitter * 0.5
        h = max(o, c) + half_range * 0.3
        l = min(o, c) - half_range * 0.3
        # Force the final flag bar to exactly hit the retracement target so
        # the filter sees the configured retrace_pct.  Tests that need a
        # cleanly-shaped flag (e.g. upward-sloping) opt out of this.
        if force_retrace_on_last_bar and i == flag_bars - 1:
            l = flag_low_target
            o = flag_low_target + half_range * 0.5
            c = flag_low_target + half_range * 0.2
            h = max(o, c) + half_range * 0.2
        bars.append(_bar(ts, o, h, l, c, v=flag_vol))

    return bars


def _build_df_and_timestamps(bars: List[Bar]) -> tuple[pd.DataFrame, pd.Series]:
    df = IndicatorPrecomputer.precompute_daily(bars)
    ts = pd.Series([b.timestamp for b in bars], dtype="datetime64[ns]")
    return df, ts


# ─────────────────────────────────────────────────────────────────────────────
# Detection tests
# ─────────────────────────────────────────────────────────────────────────────

class TestBullFlagDetection:
    """Positive / negative detection tests using synthetic bars."""

    def test_detects_clean_bull_flag(self):
        bars = _build_bull_flag_bars()
        df, ts = _build_df_and_timestamps(bars)
        detector = BullFlagDetector()

        setup = detector.detect("TEST", df, ts, as_of_idx=len(bars) - 1)

        assert setup is not None, "Clean bull flag should be detected"
        assert setup.pattern == "bull_flag"
        assert setup.ticker == "TEST"

        # Field mapping: left_rim = pole base (low), cup_bottom = pole top (high).
        assert setup.left_rim_price < setup.cup_bottom_price
        # Flag bounded between flag_low (handle_low) and flag_high (handle_high).
        assert setup.handle_low < setup.handle_high
        # Flag entirely below the pole top.
        assert setup.handle_high <= setup.cup_bottom_price + 1e-6
        # Reporting levels in sane order.
        assert setup.entry_trigger > setup.handle_high
        assert setup.stop_loss < setup.handle_low
        assert setup.tp1 < setup.tp2
        assert setup.tp2 > setup.entry_trigger
        # Confidence in [0, 100].
        assert 0.0 <= setup.confidence <= 100.0

    def test_shallow_pole_gain_rejected(self):
        # 2 % flagpole gain — well below the 5 % default min.
        bars = _build_bull_flag_bars(pole_gain_pct=0.02)
        df, ts = _build_df_and_timestamps(bars)
        assert BullFlagDetector().detect("TEST", df, ts, as_of_idx=len(bars) - 1) is None

    def test_too_deep_retracement_rejected(self):
        # Retrace 70 % of flagpole — beyond the 50 % cap.
        bars = _build_bull_flag_bars(flag_retrace_pct=0.70)
        df, ts = _build_df_and_timestamps(bars)
        assert BullFlagDetector().detect("TEST", df, ts, as_of_idx=len(bars) - 1) is None

    def test_too_shallow_retracement_rejected(self):
        # Retrace 5 % — below the 20 % floor.
        bars = _build_bull_flag_bars(flag_retrace_pct=0.05)
        df, ts = _build_df_and_timestamps(bars)
        assert BullFlagDetector().detect("TEST", df, ts, as_of_idx=len(bars) - 1) is None

    def test_upward_sloping_flag_rejected(self):
        # Positive drift turns the channel into a rising wedge — must be rejected.
        # Disable the "force last bar to retracement low" branch so the upward
        # drift is preserved cleanly across all flag bars.
        bars = _build_bull_flag_bars(
            flag_drift=+0.30, flag_bars=10,
            force_retrace_on_last_bar=False,
        )
        df, ts = _build_df_and_timestamps(bars)
        assert BullFlagDetector().detect("TEST", df, ts, as_of_idx=len(bars) - 1) is None

    def test_low_pole_green_ratio_rejected(self):
        # Only 25 % of pole bars are green — below the 60 % default.
        bars = _build_bull_flag_bars(pole_green_ratio=0.25)
        df, ts = _build_df_and_timestamps(bars)
        assert BullFlagDetector().detect("TEST", df, ts, as_of_idx=len(bars) - 1) is None

    def test_insufficient_history_returns_none(self):
        # Only 30 bars — below the default min_bars_required.
        bars = _build_bull_flag_bars(warmup_bars=10, pole_bars=6, flag_bars=8)
        df, ts = _build_df_and_timestamps(bars)
        assert BullFlagDetector().detect("TEST", df, ts, as_of_idx=len(bars) - 1) is None

    def test_volume_not_contracting_rejected(self):
        # Flag volume equal to pole volume — no contraction.
        bars = _build_bull_flag_bars(flag_vol=2_000_000, pole_vol=2_000_000)
        df, ts = _build_df_and_timestamps(bars)
        assert BullFlagDetector().detect("TEST", df, ts, as_of_idx=len(bars) - 1) is None


# ─────────────────────────────────────────────────────────────────────────────
# Config plumbing tests
# ─────────────────────────────────────────────────────────────────────────────

class TestBullFlagConfig:
    def test_from_dict_uses_defaults_for_missing_keys(self):
        cfg = BullFlagConfig.from_dict({"flag_max_bars": 25})
        assert cfg.flag_max_bars == 25
        assert cfg.flag_min_retrace_pct == pytest.approx(0.20)   # default preserved

    def test_from_dict_ignores_unknown_keys(self):
        cfg = BullFlagConfig.from_dict({"nonsense": 123, "min_flagpole_gain_pct": 0.10})
        assert cfg.min_flagpole_gain_pct == pytest.approx(0.10)

    def test_from_dict_handles_none(self):
        assert BullFlagConfig.from_dict(None) == BullFlagConfig()


# ─────────────────────────────────────────────────────────────────────────────
# Reporting-level sanity tests
# ─────────────────────────────────────────────────────────────────────────────

class TestLevelComputation:
    def test_measured_move_formula(self):
        bars = _build_bull_flag_bars()
        df, ts = _build_df_and_timestamps(bars)
        setup = BullFlagDetector().detect("TEST", df, ts, as_of_idx=len(bars) - 1)
        assert setup is not None
        # tp2 = entry + flagpole_height (where pole_height = cup_bottom - left_rim
        # under our field mapping).
        pole_height = setup.cup_bottom_price - setup.left_rim_price
        expected_tp2 = setup.entry_trigger + pole_height
        assert setup.tp2 == pytest.approx(expected_tp2, rel=1e-9)

    def test_tp1_is_half_measured_move(self):
        bars = _build_bull_flag_bars()
        df, ts = _build_df_and_timestamps(bars)
        setup = BullFlagDetector().detect("TEST", df, ts, as_of_idx=len(bars) - 1)
        assert setup is not None
        pole_height = setup.cup_bottom_price - setup.left_rim_price
        expected_tp1 = setup.entry_trigger + pole_height * 0.5
        assert setup.tp1 == pytest.approx(expected_tp1, rel=1e-9)

    def test_rr_calculation_matches_levels(self):
        bars = _build_bull_flag_bars()
        df, ts = _build_df_and_timestamps(bars)
        setup = BullFlagDetector().detect("TEST", df, ts, as_of_idx=len(bars) - 1)
        assert setup is not None
        risk = setup.entry_trigger - setup.stop_loss
        reward = setup.tp2 - setup.entry_trigger
        assert setup.rr_to_tp2 == pytest.approx(reward / risk, rel=1e-9)


# ─────────────────────────────────────────────────────────────────────────────
# Registry round-trip — ensures @register_pattern wired up correctly.
# ─────────────────────────────────────────────────────────────────────────────

class TestRegistry:
    def test_bull_flag_is_registered(self):
        from src.patterns.base import PATTERN_REGISTRY, build_detector
        assert "bull_flag" in PATTERN_REGISTRY
        det = build_detector({"type": "bull_flag", "timeframe": "1 hour",
                              "config": {"min_flagpole_gain_pct": 0.08}})
        assert isinstance(det, BullFlagDetector)
        assert det.bar_timeframe == "1 hour"
        assert det.cfg.min_flagpole_gain_pct == pytest.approx(0.08)
