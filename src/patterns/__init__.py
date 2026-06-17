"""
src.patterns — Domain-neutral chart-pattern detectors.

This subpackage holds stateless pattern-detection logic that's reusable
across surfaces:

  * the read-only swing-trade scanner (``src/scanner/``) iterates a detector
    over historical dates and records detected setups;
  * the config-driven ``PatternEngine`` strategy (``src/strategy/pattern_engine.py``)
    invokes the same detectors per-bar in the backtester / live trader and
    converts hits into ``EntrySignal``s.

A pattern detector is a tiny piece of code: given a precomputed-indicator
DataFrame and an "as-of" bar index, return a :class:`SwingSetup` if the
pattern is present at that bar — otherwise ``None``.

Adding a new pattern:
  1. Create ``src/patterns/<your_pattern>.py``.
  2. Subclass :class:`PatternDetectorBase`, set ``name`` as a class attribute,
     decorate with :func:`register_pattern`, implement ``detect()``.
  3. Both the scanner and the PatternEngine pick the new detector up by name
     via :func:`build_detector` — no orchestrator changes needed.
"""

from src.patterns.base import (
    PATTERN_REGISTRY,
    PatternDetectorBase,
    build_detector,
    register_pattern,
)
from src.patterns.bull_flag import BullFlagConfig, BullFlagDetector
from src.patterns.cup_and_handle import CupHandleConfig, CupHandleDetector

__all__ = [
    "PATTERN_REGISTRY",
    "PatternDetectorBase",
    "build_detector",
    "register_pattern",
    "BullFlagConfig",
    "BullFlagDetector",
    "CupHandleConfig",
    "CupHandleDetector",
]
