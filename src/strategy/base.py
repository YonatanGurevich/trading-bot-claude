"""
base.py — Abstract base class for all strategy engines.

Every strategy engine in ``src/strategy/`` inherits from :class:`StrategyBase`
and implements its seven abstract methods.  This enforces a uniform interface
that the Backtester and LiveTrader rely on, so a missing or misnamed method
is caught at instantiation time rather than at runtime deep inside a trading
loop.

Optional hooks (``process_5m``, ``prime_5m_buffer``, ``is_emergency_exit``)
have default no-op implementations that subclasses may override when needed.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List, Optional

from src.core.models import Bar, EntrySignal


class StrategyBase(ABC):
    """
    Abstract base class that every strategy engine must inherit from.

    Subclasses **must**:
      1. Set the ``name`` class attribute (e.g. ``name = "confluence"``).
      2. Implement all seven ``@abstractmethod``-decorated methods below.

    Subclasses **may** override the three optional hooks when they need
    5-minute bar processing or emergency-exit logic.
    """

    # ── Identity ────────────────────────────────────────────────────────────
    # Subclasses MUST set this as a class attribute.  It replaces the
    # isinstance chain previously used in live_trader._engine_name().
    name: str

    # ── Abstract methods — every engine must implement these ────────────────

    @abstractmethod
    def update_daily(self, bar: Bar) -> None:
        """Ingest a completed daily bar for the engine's ticker."""
        ...

    @abstractmethod
    def update_spy_daily(self, bar: Bar) -> None:
        """Ingest a completed SPY daily bar (market-wide filter)."""
        ...

    @abstractmethod
    def update_1h(self, bar: Bar) -> None:
        """Ingest a completed 1-hour bar."""
        ...

    @abstractmethod
    def prime_15m_buffer(self, bars: List[Bar]) -> None:
        """
        Bulk-load historical 15m bars into the engine's buffer.

        Used during warmup to replay cached bars cheaply without evaluating
        signals.  Engines that do not use 15m data should accept the call
        and discard the bars (no-op body).
        """
        ...

    @abstractmethod
    def process_15m(self, bar: Bar, cycle_id: str = "") -> Optional[EntrySignal]:
        """
        Evaluate a 15-minute bar and return an entry signal if all layers pass.

        Engines that trigger on a different timeframe (e.g. 5m-only) should
        buffer the bar for indicator continuity and return ``None``.
        """
        ...

    @abstractmethod
    def get_last_scores(self) -> dict:
        """Return per-layer pass/fail scores for the live dashboard."""
        ...

    @abstractmethod
    def reset(self) -> None:
        """
        Clear post-trade state (cooldown counter, state machine flags).

        Called when the position opened by this engine is closed.  Bar
        buffers must be preserved so indicator history stays continuous.
        """
        ...

    # ── Optional hooks — default no-ops ─────────────────────────────────────

    def process_5m(self, bar: Bar, cycle_id: str = "") -> Optional[EntrySignal]:
        """
        Evaluate a 5-minute bar and return an entry signal if all layers pass.

        Default implementation returns ``None`` (engine does not use 5m bars
        for signal generation).  Override in engines that trigger on 5m data
        (e.g. ``CCSEngine``, ``StrategyEngine5Min``).
        """
        return None

    def prime_5m_buffer(self, bars: List[Bar]) -> None:
        """
        Bulk-load historical 5m bars into the engine's buffer.

        Default implementation is a no-op.  Override in engines that maintain
        a 5m bar buffer (e.g. ``CCSEngine``, ``StrategyEngine5Min``).
        """

    def is_emergency_exit(self) -> bool:
        """
        Check whether an emergency-exit condition is currently active.

        Default implementation returns ``False``.  Override in engines with
        emergency-exit rules (e.g. ``CCSEngine``'s 1H EMA breach).
        """
        return False
