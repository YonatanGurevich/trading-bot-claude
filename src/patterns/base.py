"""
base.py — Abstract base class + registry for chart-pattern detectors.

Every detector in :mod:`src.patterns` inherits from :class:`PatternDetectorBase`,
sets ``name`` as a class attribute, and is registered via the
:func:`register_pattern` decorator so it can be looked up by string id.

The registry exists so two things — the swing-trade scanner and the
config-driven :class:`PatternEngine` strategy — can both build detector
instances from a small JSON spec without importing concrete detector
classes themselves::

    spec = {"type": "cup_and_handle", "timeframe": "1 day", "config": {...}}
    detector = build_detector(spec)
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import ClassVar, Dict, List, Optional, Type

import pandas as pd

from src.core.models import SwingSetup

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# PatternDetectorBase
# ─────────────────────────────────────────────────────────────────────────────

class PatternDetectorBase(ABC):
    """
    Stateless detector for a single chart pattern on a single bar timeframe.

    Subclasses MUST set the ``name`` class attribute (e.g. ``"cup_and_handle"``)
    and implement :meth:`detect`.

    The "stateless" guarantee — every ``detect()`` call is independent and
    re-runs the full pattern scan — is what lets the same instance power
    both the scanner (sweep ``as_of_idx`` over a date range) and the
    :class:`PatternEngine` (call once per new bar).

    Args:
        config:        Detector-specific tunable thresholds (parsed by the
                       subclass into a typed config object).
        bar_timeframe: IBKR bar-size string identifying which timeframe the
                       caller will feed bars on (``"1 day"`` / ``"1 hour"`` /
                       ``"15 mins"`` / ``"5 mins"``).  The detector itself is
                       timeframe-agnostic — its bar-count thresholds are
                       interpreted in whatever timeframe is fed in — but the
                       caller uses this to route bars to the right detector.
    """

    # Class-level identity.  Set by subclasses; read by register_pattern().
    name: ClassVar[str]

    def __init__(self, config: Optional[dict] = None, bar_timeframe: str = "1 day") -> None:
        self.bar_timeframe: str = bar_timeframe
        self._raw_config:   dict = dict(config or {})

    # ── Optional metadata hooks ──────────────────────────────────────────────

    @property
    def required_indicators(self) -> List[str]:
        """
        DataFrame column names this detector relies on (e.g. ``"EMA_20"``).

        Default: none.  Subclasses override when they need specific
        precomputed columns.  Today this is informational only — the
        scanner always calls the full ``IndicatorPrecomputer.precompute_<tf>()``
        — but it's a cheap contract that future, fine-grained precomputation
        can build on.
        """
        return []

    # ── The detection contract ──────────────────────────────────────────────

    @abstractmethod
    def detect(
        self,
        ticker:     str,
        df:         pd.DataFrame,
        timestamps: pd.Series,
        as_of_idx:  int,
    ) -> Optional[SwingSetup]:
        """
        Run the pattern scan as of ``as_of_idx``.

        Args:
            ticker:     Symbol (used for logging / result stamping).
            df:         OHLCV + precomputed-indicator DataFrame, integer-indexed
                        with row 0 = oldest bar, row ``len(df)-1`` = newest.
            timestamps: Parallel ``pd.Series`` of bar timestamps (datetime64[ns]).
            as_of_idx:  Inclusive index of the "as-of" bar within ``df``.

        Returns:
            A :class:`SwingSetup` describing the detected pattern, or
            ``None`` if the pattern is not present at this index.
        """
        ...


# ─────────────────────────────────────────────────────────────────────────────
# Registry + builder
# ─────────────────────────────────────────────────────────────────────────────

# String id ("cup_and_handle") → detector class.  Populated by
# @register_pattern at import time.
PATTERN_REGISTRY: Dict[str, Type[PatternDetectorBase]] = {}


def register_pattern(cls: Type[PatternDetectorBase]) -> Type[PatternDetectorBase]:
    """
    Class decorator that registers a detector class under its ``name``.

    Mirrors the static dict approach used by ``run_sweep.STRATEGY_ENGINE_MAP``,
    but kept next to the base class so registration can't drift out of sync
    with the abstract contract.
    """
    if not getattr(cls, "name", None):
        raise ValueError(
            f"Pattern detector {cls.__name__} must set a non-empty `name` class attribute"
        )
    if cls.name in PATTERN_REGISTRY and PATTERN_REGISTRY[cls.name] is not cls:
        raise ValueError(
            f"Pattern name {cls.name!r} is already registered to "
            f"{PATTERN_REGISTRY[cls.name].__name__}"
        )
    PATTERN_REGISTRY[cls.name] = cls
    logger.debug("Registered pattern detector %r → %s", cls.name, cls.__name__)
    return cls


def build_detector(spec: dict) -> PatternDetectorBase:
    """
    Instantiate a detector from a JSON-style spec.

    Spec shape::

        {
            "type":      "cup_and_handle",   # required — must match a registered name
            "timeframe": "1 day",            # optional — defaults to "1 day"
            "config":    { ... }             # optional — detector-specific tunables
        }

    Raises:
        ValueError: if ``type`` is missing or unregistered.
    """
    if not isinstance(spec, dict):
        raise ValueError(f"Pattern spec must be a dict, got {type(spec).__name__}")
    pattern_type = spec.get("type")
    if not pattern_type:
        raise ValueError("Pattern spec is missing required 'type' field")
    cls = PATTERN_REGISTRY.get(pattern_type)
    if cls is None:
        known = ", ".join(sorted(PATTERN_REGISTRY)) or "<none>"
        raise ValueError(
            f"Unknown pattern type {pattern_type!r}. Registered types: {known}"
        )
    return cls(
        config=spec.get("config") or {},
        bar_timeframe=spec.get("timeframe", "1 day"),
    )
