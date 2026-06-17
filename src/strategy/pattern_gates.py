"""
pattern_gates.py — Pre-pattern filters ("gates") for :class:`PatternEngine`.

A *gate* is a small, stateless check evaluated **before** any pattern detector
runs.  When any gate fails, the engine short-circuits the tick and never even
asks the detectors to look — keeping the pattern detection focused on the
windows that already pass the macro filters (market regime, ticker trend,
volatility, support/resistance levels, …).

Configuration shape (added to the PatternEngine JSON config under ``gates``):

.. code-block:: json

    "gates": [
      {"type": "spy_above_sma",    "enabled": true, "config": {"period": 200}},
      {"type": "ticker_above_ema", "enabled": true,
       "config": {"period": 50, "timeframe": "1 day"}}
    ]

Per-spec:

* ``type``     — registered gate name (this module's ``GATE_REGISTRY``).
* ``enabled``  — defaults to ``True``; disabled gates are skipped at
                 construction (matches the per-pattern ``enabled`` flag).
* ``config``   — type-specific tunables.  The optional ``timeframe`` field
                 picks which ticker DataFrame the gate reads (default ``1 day``).

A gate's ``evaluate(ctx)`` returns ``(passed, reason)`` — the reason string
is plumbed into the trading-decisions log so a later "why didn't this fire?"
pass can read off the failure cause without re-running anything.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import ClassVar, Dict, Optional, Tuple, Type

import pandas as pd

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Per-tick context handed to every gate's evaluate()
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GateContext:
    """
    Per-tick data bundle handed to each gate's ``evaluate()``.

    Attributes:
        ticker:    Symbol (used for logging / per-ticker checks).
        ticker_df: Indicator-augmented DataFrame for the ticker at the
                   gate's own ``timeframe`` (may be ``None`` during warmup).
        spy_df:    SPY daily indicator DataFrame (may be ``None`` while SPY
                   bars are still warming up).  Only populated when at
                   least one gate declared ``needs_spy``.
    """
    ticker:    str
    ticker_df: Optional[pd.DataFrame]
    spy_df:    Optional[pd.DataFrame]


# ─────────────────────────────────────────────────────────────────────────────
# GateBase + registry + builder
# ─────────────────────────────────────────────────────────────────────────────

class GateBase(ABC):
    """
    Stateless pre-pattern filter.

    Subclasses MUST set ``name`` (the registry id) and implement
    :meth:`evaluate` returning ``(passed, reason)``.

    The optional ``timeframe`` config field picks which ticker DataFrame
    the engine slices for the gate (default ``"1 day"``).  Gates that
    consume SPY data should override :pyattr:`needs_spy` so the engine
    can skip the SPY-DataFrame build when no SPY-using gate is active.
    """

    name: ClassVar[str]

    def __init__(self, config: Optional[dict] = None) -> None:
        self._raw_config = dict(config or {})
        self.timeframe   = str(self._raw_config.get("timeframe", "1 day"))

    # ── Optional declarations ────────────────────────────────────────────────

    @property
    def needs_spy(self) -> bool:
        """Override and return ``True`` if the gate reads ``ctx.spy_df``."""
        return False

    # ── Required ─────────────────────────────────────────────────────────────

    @abstractmethod
    def evaluate(self, ctx: GateContext) -> Tuple[bool, str]:
        """
        Run the gate against ``ctx``.

        Returns:
            ``(passed, reason)`` — ``passed`` is the gate verdict;
            ``reason`` is a short, log-friendly explanation that will be
            written to the trading-decisions log alongside the verdict.
        """
        ...


# String id ("spy_above_sma") → gate class.
GATE_REGISTRY: Dict[str, Type[GateBase]] = {}


def register_gate(cls: Type[GateBase]) -> Type[GateBase]:
    """Class decorator: register a gate under its ``name`` attribute."""
    if not getattr(cls, "name", None):
        raise ValueError(
            f"Gate {cls.__name__} must set a non-empty `name` class attribute"
        )
    if cls.name in GATE_REGISTRY and GATE_REGISTRY[cls.name] is not cls:
        raise ValueError(
            f"Gate name {cls.name!r} is already registered to "
            f"{GATE_REGISTRY[cls.name].__name__}"
        )
    GATE_REGISTRY[cls.name] = cls
    logger.debug("Registered gate %r → %s", cls.name, cls.__name__)
    return cls


def build_gate(spec: dict) -> GateBase:
    """
    Instantiate a gate from a JSON-style spec.

    Spec shape::

        {"type": "spy_above_sma", "enabled": true, "config": {"period": 200}}

    Raises:
        ValueError: if ``type`` is missing or unregistered.
    """
    if not isinstance(spec, dict):
        raise ValueError(f"Gate spec must be a dict, got {type(spec).__name__}")
    gtype = spec.get("type")
    if not gtype:
        raise ValueError("Gate spec is missing required 'type' field")
    cls = GATE_REGISTRY.get(gtype)
    if cls is None:
        known = ", ".join(sorted(GATE_REGISTRY)) or "<none>"
        raise ValueError(
            f"Unknown gate type {gtype!r}. Registered types: {known}"
        )
    return cls(config=spec.get("config") or {})


# ─────────────────────────────────────────────────────────────────────────────
# Concrete gates
# ─────────────────────────────────────────────────────────────────────────────

@register_gate
class SpyAboveSmaGate(GateBase):
    """
    Market-regime filter: passes when SPY's last close is above its SMA(period).

    Use this to keep long-only patterns out of bear markets.  Period defaults
    to 200 (the classic long-term trend gauge).  SMA is computed on the SPY
    daily close series each tick — cheap, and avoids depending on whichever
    SPY columns the precomputer happens to ship.
    """

    name = "spy_above_sma"

    def __init__(self, config: Optional[dict] = None) -> None:
        super().__init__(config=config)
        self.period = int(self._raw_config.get("period", 200))
        # SPY data is daily; the timeframe field is irrelevant for this gate
        # but we keep it as "1 day" for log clarity.
        self.timeframe = "1 day"

    @property
    def needs_spy(self) -> bool:
        return True

    def evaluate(self, ctx: GateContext) -> Tuple[bool, str]:
        if ctx.spy_df is None or len(ctx.spy_df) < self.period:
            have = 0 if ctx.spy_df is None else len(ctx.spy_df)
            return False, f"spy_warmup={have}/{self.period}"

        close_series = ctx.spy_df["close"]
        sma = float(close_series.tail(self.period).mean())
        last_close = float(close_series.iloc[-1])

        if pd.isna(sma) or pd.isna(last_close):
            return False, "spy_nan"

        if last_close > sma:
            return True, f"spy_close={last_close:.2f}>sma{self.period}={sma:.2f}"
        return False, f"spy_close={last_close:.2f}<=sma{self.period}={sma:.2f}"


@register_gate
class TickerAboveEmaGate(GateBase):
    """
    Trend filter: passes when the ticker's last close > EMA(period) on the
    configured timeframe (default ``1 day`` / 50-period).

    Reads the precomputed ``EMA_<period>`` column when present (so the gate
    sees identical values to the rest of the indicator stack); falls back
    to an on-the-fly EMA computation when the column is missing — useful
    for non-default periods that the IndicatorPrecomputer doesn't ship.
    """

    name = "ticker_above_ema"

    def __init__(self, config: Optional[dict] = None) -> None:
        super().__init__(config=config)
        self.period = int(self._raw_config.get("period", 50))

    def evaluate(self, ctx: GateContext) -> Tuple[bool, str]:
        df = ctx.ticker_df
        if df is None or len(df) < self.period:
            have = 0 if df is None else len(df)
            return False, f"warmup={have}/{self.period}"

        col = f"EMA_{self.period}"
        if col in df.columns:
            ema_val = df[col].iloc[-1]
            if pd.isna(ema_val):
                return False, f"ema{self.period}_nan"
            ema = float(ema_val)
        else:
            # Compute EMA on the fly with the standard adjust=False recursion
            # (matches pandas_ta's EMA: ema_t = α·c_t + (1-α)·ema_{t-1}).
            ema = float(
                df["close"].ewm(span=self.period, adjust=False).mean().iloc[-1]
            )
            if pd.isna(ema):
                return False, f"ema{self.period}_nan"

        last_close = float(df["close"].iloc[-1])
        if last_close > ema:
            return True, f"close={last_close:.2f}>ema{self.period}={ema:.2f}"
        return False, f"close={last_close:.2f}<=ema{self.period}={ema:.2f}"
