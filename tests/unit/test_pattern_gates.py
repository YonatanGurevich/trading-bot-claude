"""
test_pattern_gates.py — Unit tests for the pattern-engine gates layer.

Covers:
  * GateBase / @register_gate / build_gate registry behaviour.
  * Concrete gates (SpyAboveSmaGate, TickerAboveEmaGate) under their
    pass / fail / warmup / NaN edge cases.

The PatternEngine integration (gates short-circuiting detection, td-log
lines, disabled-gate filtering) lives in test_pattern_engine.py.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import List

import numpy as np
import pandas as pd
import pytest

from src.core.indicator_precomputer import IndicatorPrecomputer
from src.core.models import Bar
from src.strategy.pattern_gates import (
    GATE_REGISTRY,
    GateBase,
    GateContext,
    SpyAboveSmaGate,
    TickerAboveEmaGate,
    build_gate,
    register_gate,
)


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic bar helpers (small + self-contained)
# ─────────────────────────────────────────────────────────────────────────────

def _flat_daily_bars(n_bars: int, price: float, start: datetime = datetime(2024, 1, 1)) -> List[Bar]:
    """N flat-price daily bars — used as a baseline for SMA / EMA tests."""
    return [
        Bar(
            timestamp = start + timedelta(days=i),
            open=price, high=price + 0.1, low=price - 0.1, close=price,
            volume=1_000_000,
        )
        for i in range(n_bars)
    ]


def _ascending_daily_bars(n_bars: int, start_price: float, step: float) -> List[Bar]:
    """N daily bars whose close climbs by `step` per bar — long-trend baseline."""
    bars = []
    for i in range(n_bars):
        price = start_price + step * i
        bars.append(Bar(
            timestamp = datetime(2024, 1, 1) + timedelta(days=i),
            open=price, high=price + 0.5, low=price - 0.5, close=price,
            volume=1_000_000,
        ))
    return bars


def _spy_df(bars: List[Bar]) -> pd.DataFrame:
    return IndicatorPrecomputer.precompute_spy_daily(bars)


def _daily_df(bars: List[Bar]) -> pd.DataFrame:
    return IndicatorPrecomputer.precompute_daily(bars)


# ─────────────────────────────────────────────────────────────────────────────
# Registry / builder
# ─────────────────────────────────────────────────────────────────────────────

class TestRegistry:
    def test_real_gates_are_registered(self):
        assert "spy_above_sma"    in GATE_REGISTRY
        assert "ticker_above_ema" in GATE_REGISTRY
        assert GATE_REGISTRY["spy_above_sma"]    is SpyAboveSmaGate
        assert GATE_REGISTRY["ticker_above_ema"] is TickerAboveEmaGate

    def test_register_decorator_rejects_missing_name(self):
        with pytest.raises(ValueError, match="name"):
            @register_gate
            class _Bad(GateBase):    # noqa: N801
                def evaluate(self, ctx):
                    return True, "ok"

    def test_register_decorator_rejects_duplicate_name(self):
        with pytest.raises(ValueError, match="already registered"):
            @register_gate
            class _Dup(GateBase):    # noqa: N801
                name = "spy_above_sma"
                def evaluate(self, ctx):
                    return True, "ok"


class TestBuildGate:
    def test_round_trip_with_minimal_spec(self):
        g = build_gate({"type": "ticker_above_ema"})
        assert isinstance(g, TickerAboveEmaGate)
        assert g.timeframe == "1 day"      # default
        assert g.period == 50              # default

    def test_passes_config_through(self):
        g = build_gate({"type": "ticker_above_ema",
                        "config": {"period": 21, "timeframe": "1 hour"}})
        assert g.timeframe == "1 hour"
        assert g.period == 21

    def test_missing_type_raises(self):
        with pytest.raises(ValueError, match="type"):
            build_gate({})

    def test_unknown_type_raises(self):
        with pytest.raises(ValueError, match="Unknown gate type"):
            build_gate({"type": "definitely_not_a_real_gate"})

    def test_non_dict_spec_raises(self):
        with pytest.raises(ValueError, match="dict"):
            build_gate("spy_above_sma")    # type: ignore[arg-type]


# ─────────────────────────────────────────────────────────────────────────────
# SpyAboveSmaGate
# ─────────────────────────────────────────────────────────────────────────────

class TestSpyAboveSmaGate:
    def test_passes_when_close_above_sma(self):
        # Ascending series — last close is well above the SMA.
        bars = _ascending_daily_bars(n_bars=250, start_price=100.0, step=0.5)
        spy_df = _spy_df(bars)
        gate = SpyAboveSmaGate(config={"period": 200})
        ctx = GateContext(ticker="X", ticker_df=None, spy_df=spy_df)
        passed, reason = gate.evaluate(ctx)
        assert passed, reason
        assert "spy_close=" in reason and ">sma200=" in reason

    def test_fails_when_close_below_sma(self):
        # Descending series — last close lies below the trailing SMA.
        bars = _ascending_daily_bars(n_bars=250, start_price=200.0, step=-0.5)
        spy_df = _spy_df(bars)
        gate = SpyAboveSmaGate(config={"period": 200})
        passed, reason = gate.evaluate(
            GateContext(ticker="X", ticker_df=None, spy_df=spy_df))
        assert not passed
        assert "<=sma200=" in reason

    def test_fails_during_warmup(self):
        # Only 100 bars — SMA(200) cannot be computed yet.
        bars = _flat_daily_bars(100, price=100.0)
        gate = SpyAboveSmaGate(config={"period": 200})
        passed, reason = gate.evaluate(
            GateContext(ticker="X", ticker_df=None, spy_df=_spy_df(bars)))
        assert not passed
        assert "warmup" in reason

    def test_fails_when_spy_df_is_none(self):
        gate = SpyAboveSmaGate(config={"period": 200})
        passed, reason = gate.evaluate(
            GateContext(ticker="X", ticker_df=None, spy_df=None))
        assert not passed
        assert "warmup" in reason

    def test_needs_spy_is_true(self):
        assert SpyAboveSmaGate().needs_spy is True


# ─────────────────────────────────────────────────────────────────────────────
# TickerAboveEmaGate
# ─────────────────────────────────────────────────────────────────────────────

class TestTickerAboveEmaGate:
    def test_passes_when_close_above_ema_with_precomputed_col(self):
        # Ascending price → EMA lags → last close > EMA.  precompute_daily()
        # ships EMA_50 by default so the gate uses the precomputed column.
        bars = _ascending_daily_bars(n_bars=120, start_price=100.0, step=0.5)
        df = _daily_df(bars)
        assert "EMA_50" in df.columns
        gate = TickerAboveEmaGate(config={"period": 50})
        passed, reason = gate.evaluate(
            GateContext(ticker="X", ticker_df=df, spy_df=None))
        assert passed, reason
        assert "ema50" in reason

    def test_fails_when_close_below_ema(self):
        # Descending series — last close drops below the lagging EMA.
        bars = _ascending_daily_bars(n_bars=120, start_price=200.0, step=-0.5)
        df = _daily_df(bars)
        gate = TickerAboveEmaGate(config={"period": 50})
        passed, reason = gate.evaluate(
            GateContext(ticker="X", ticker_df=df, spy_df=None))
        assert not passed
        assert "<=ema50=" in reason

    def test_fallback_when_ema_column_missing(self):
        # Period 33 isn't precomputed by the default daily precompute, so the
        # gate must fall back to its own ewm() computation.
        bars = _ascending_daily_bars(n_bars=120, start_price=100.0, step=0.5)
        df = _daily_df(bars)
        assert "EMA_33" not in df.columns
        gate = TickerAboveEmaGate(config={"period": 33})
        passed, reason = gate.evaluate(
            GateContext(ticker="X", ticker_df=df, spy_df=None))
        assert passed, reason
        assert "ema33" in reason

    def test_fails_during_warmup(self):
        # Only 10 bars — period 50 demands more history.
        bars = _flat_daily_bars(10, price=100.0)
        df = pd.DataFrame({
            "open":  [b.open  for b in bars],
            "high":  [b.high  for b in bars],
            "low":   [b.low   for b in bars],
            "close": [b.close for b in bars],
            "volume":[b.volume for b in bars],
        })
        gate = TickerAboveEmaGate(config={"period": 50})
        passed, reason = gate.evaluate(
            GateContext(ticker="X", ticker_df=df, spy_df=None))
        assert not passed
        assert "warmup" in reason

    def test_fails_when_ticker_df_is_none(self):
        gate = TickerAboveEmaGate(config={"period": 50})
        passed, reason = gate.evaluate(
            GateContext(ticker="X", ticker_df=None, spy_df=None))
        assert not passed
        assert "warmup" in reason

    def test_needs_spy_is_false_by_default(self):
        assert TickerAboveEmaGate().needs_spy is False
