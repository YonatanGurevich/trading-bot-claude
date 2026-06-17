"""
dummy_strategy.py — Always-buy strategy for live data-flow testing.

Fires a long entry signal on every completed 15-minute bar, regardless of any
market conditions.  Intended exclusively for verifying the end-to-end live
data pipeline (tick ingestion → bar construction → signal → order placement)
in a paper-trading environment.

⚠  DO NOT use in production.  The strategy has no edge and will generate
   orders on every candle for every symbol in the session.

Trade parameters (fixed, not indicator-driven):
  Entry      = bar close + $0.02  (marketable limit, same convention as all engines)
  Stop-Loss  = entry − $0.50
  Take-Profit = entry + $1.00

Portfolio guards (enforced by LiveTrader, NOT this engine):
  • already-in-position per ticker
  • max concurrent open positions
"""

from __future__ import annotations

import logging
from typing import Optional

from src.core.models import Bar, EntrySignal, SetupPattern
from src.strategy.base import StrategyBase

logger = logging.getLogger(__name__)

# Fixed trade parameters — no indicators, no configuration.
_SLIPPAGE:    float = 0.02   # Marketable limit: close + slippage
_SL_OFFSET:   float = 0.50   # Stop-loss distance below entry
_TP_OFFSET:   float = 1.00   # Take-profit distance above entry


class DummyStrategy(StrategyBase):
    """
    Always-buy strategy — fires a long signal on every 15-minute bar.

    No warmup, no indicators, no layer scoring.  The only throttle is the
    position-management logic in LiveTrader (already-in-position and
    max-positions guards).

    Implements the same interface as all other strategy engines so it plugs
    into LiveTrader and the Backtester without any special-casing:
      update_daily(bar)      — no-op
      update_spy_daily(bar)  — no-op
      update_1h(bar)         — no-op
      process_15m(bar)       — always returns an EntrySignal (long)
      get_last_scores()      — returns {"ready": True} for dashboard compat
      reset()                — no-op (no cooldown to clear)

    Args:
        ticker: Ticker symbol — embedded in every EntrySignal produced.
    """

    name = "dummy"

    def __init__(self, ticker: str) -> None:
        self.ticker = ticker

    # ─────────────────────────────────────────────────────────────────────────
    # Bar-feed interface (daily / 1H are no-ops — no indicators needed)
    # ─────────────────────────────────────────────────────────────────────────

    def update_daily(self, bar: Bar) -> None:
        """No-op — DummyStrategy uses no daily indicators."""

    def update_spy_daily(self, bar: Bar) -> None:
        """No-op — DummyStrategy uses no SPY filter."""

    def update_1h(self, bar: Bar) -> None:
        """No-op — DummyStrategy uses no 1-hour indicators."""

    def prime_15m_buffer(self, bars: list) -> None:
        """No-op — DummyStrategy requires no historical warm-up."""

    # ─────────────────────────────────────────────────────────────────────────
    # Signal evaluation
    # ─────────────────────────────────────────────────────────────────────────

    def process_15m(self, bar: Bar, cycle_id: str = "") -> Optional[EntrySignal]:
        """
        Generate a long entry signal on every completed 15-minute bar.

        Entry  = bar.close + $0.02  (marketable limit)
        SL     = entry − $0.50
        TP     = entry + $1.00

        Args:
            bar:      The completed 15-minute OHLCV bar.
            cycle_id: Cycle identifier passed through for log correlation.

        Returns:
            An EntrySignal (direction="long") on every call.
        """
        entry = round(bar.close + _SLIPPAGE, 2)
        sl    = round(entry - _SL_OFFSET, 2)
        tp    = round(entry + _TP_OFFSET, 2)

        logger.debug(
            f"cycle={cycle_id}  trade_params  ticker={self.ticker}  "
            f"entry={entry:.2f}  sl={sl:.2f}  tp={tp:.2f}  rr=1:2.00"
        )

        return EntrySignal(
            ticker      = self.ticker,
            bar         = bar,
            entry_price = entry,
            stop_loss   = sl,
            take_profit = tp,
            pattern     = SetupPattern.EXTREME_CONFLUENCE,   # closest semantic match
            direction   = "long",
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Dashboard / state interface
    # ─────────────────────────────────────────────────────────────────────────

    def get_last_scores(self) -> dict:
        """
        Return a minimal scores dict for dashboard compatibility.

        DummyStrategy has no layers, so only the ``ready`` flag is meaningful.
        Always True — the engine is always eligible to fire.
        """
        return {"ready": True}

    def reset(self) -> None:
        """No-op — DummyStrategy has no cooldown counter."""
