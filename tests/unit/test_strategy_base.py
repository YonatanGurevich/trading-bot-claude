"""
test_strategy_base.py — Unit tests for StrategyBase ABC enforcement.

Validates that:
  1. Incomplete subclasses cannot be instantiated (ABC enforcement).
  2. Every concrete engine inherits from StrategyBase and sets a ``name``.
  3. Default no-op methods return expected sentinel values.
  4. StrategyEngine5Min's added process_15m / prime_15m_buffer no-ops work.
"""

from __future__ import annotations

from typing import List, Optional

import pytest

from src.core.models import Bar, EntrySignal
from src.strategy.base import StrategyBase


# ─────────────────────────────────────────────────────────────────────────────
# 1. ABC enforcement — incomplete subclass raises TypeError
# ─────────────────────────────────────────────────────────────────────────────

class _IncompleteEngine(StrategyBase):
    """Subclass that deliberately omits all abstract methods."""
    name = "incomplete"


def test_abc_enforcement_raises_on_missing_methods():
    """Instantiating a subclass without all abstract methods must raise TypeError."""
    with pytest.raises(TypeError):
        _IncompleteEngine()  # type: ignore[abstract]


# ─────────────────────────────────────────────────────────────────────────────
# 2. Concrete engines inherit from StrategyBase and set `name`
# ─────────────────────────────────────────────────────────────────────────────

_EXPECTED_NAMES = {
    "StrategyEngine":                  "confluence",
    "StrategyEngine5Min":              "confluence_5m",
    "BearishConfluenceEngine":         "bearish",
    "HigherLowsConsolidationBreakout": "bullish_consolidation",
    "LowerHighsConsolidationBreakdown":"bearish_consolidation",
    "CCSEngine":                       "ccs",
    "DummyStrategy":                   "dummy",
}


def _all_engine_classes():
    """Import and return all concrete engine classes."""
    from src.strategy.strategy_engine import StrategyEngine
    from src.strategy.strategy_engine_5m import StrategyEngine5Min
    from src.strategy.bearish_confluence_engine import BearishConfluenceEngine
    from src.strategy.higher_lows_consolidation_breakout import HigherLowsConsolidationBreakout
    from src.strategy.lower_highs_consolidation_breakdown import LowerHighsConsolidationBreakdown
    from src.strategy.ccs_engine import CCSEngine
    from src.strategy.dummy_strategy import DummyStrategy
    return [
        StrategyEngine, StrategyEngine5Min, BearishConfluenceEngine,
        HigherLowsConsolidationBreakout, LowerHighsConsolidationBreakdown,
        CCSEngine, DummyStrategy,
    ]


@pytest.mark.parametrize("cls", _all_engine_classes(), ids=lambda c: c.__name__)
def test_engine_inherits_from_strategy_base(cls):
    """Every concrete engine must be a subclass of StrategyBase."""
    assert issubclass(cls, StrategyBase)


@pytest.mark.parametrize("cls", _all_engine_classes(), ids=lambda c: c.__name__)
def test_engine_has_correct_name(cls):
    """Every engine's ``name`` class attribute must match the expected value."""
    expected = _EXPECTED_NAMES[cls.__name__]
    assert cls.name == expected


# ─────────────────────────────────────────────────────────────────────────────
# 3. Default no-ops return expected values
# ─────────────────────────────────────────────────────────────────────────────

class _MinimalEngine(StrategyBase):
    """
    Concrete subclass implementing only the required abstract methods.

    Used to verify that the optional hooks (process_5m, prime_5m_buffer,
    is_emergency_exit) return their documented defaults.
    """
    name = "minimal_test"

    def update_daily(self, bar: Bar) -> None: pass
    def update_spy_daily(self, bar: Bar) -> None: pass
    def update_1h(self, bar: Bar) -> None: pass
    def prime_15m_buffer(self, bars: List[Bar]) -> None: pass
    def process_15m(self, bar: Bar, cycle_id: str = "") -> Optional[EntrySignal]:
        return None
    def get_last_scores(self) -> dict:
        return {}
    def reset(self) -> None: pass


@pytest.fixture
def minimal_engine():
    return _MinimalEngine()


def test_default_process_5m_returns_none(minimal_engine):
    """Base process_5m() must return None."""
    dummy_bar = Bar(timestamp=None, open=1, high=2, low=0.5, close=1.5, volume=100)  # type: ignore[arg-type]
    assert minimal_engine.process_5m(dummy_bar) is None


def test_default_prime_5m_buffer_is_noop(minimal_engine):
    """Base prime_5m_buffer() must not raise."""
    minimal_engine.prime_5m_buffer([])  # should be silent no-op


def test_default_is_emergency_exit_returns_false(minimal_engine):
    """Base is_emergency_exit() must return False."""
    assert minimal_engine.is_emergency_exit() is False


# ─────────────────────────────────────────────────────────────────────────────
# 4. StrategyEngine5Min no-ops
# ─────────────────────────────────────────────────────────────────────────────

def test_strategy_engine_5m_process_15m_returns_none():
    """StrategyEngine5Min.process_15m() is a no-op returning None."""
    from src.strategy.strategy_engine_5m import StrategyEngine5Min
    engine = StrategyEngine5Min(ticker="TEST")
    dummy_bar = Bar(timestamp=None, open=1, high=2, low=0.5, close=1.5, volume=100)  # type: ignore[arg-type]
    assert engine.process_15m(dummy_bar) is None


def test_strategy_engine_5m_prime_15m_buffer_is_noop():
    """StrategyEngine5Min.prime_15m_buffer() accepts bars without error."""
    from src.strategy.strategy_engine_5m import StrategyEngine5Min
    engine = StrategyEngine5Min(ticker="TEST")
    engine.prime_15m_buffer([])  # should be silent no-op
