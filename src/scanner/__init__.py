"""
src.scanner — Read-only swing-trade scanner.

The scanner orchestrates one or more :class:`PatternDetectorBase` instances
across a list of tickers and a date range, and writes detected setups to a
TSV file.  Concrete detectors (cup-and-handle today; more in the future)
live in :mod:`src.patterns` so they're reusable from non-scanner surfaces
such as the strategy engine in ``src/strategy/pattern_engine.py``.

For backward compatibility, this module re-exports
:class:`CupHandleDetector` and :class:`CupHandleConfig` from their new
home in :mod:`src.patterns.cup_and_handle`.
"""

from src.patterns.cup_and_handle import CupHandleConfig, CupHandleDetector
from src.scanner.swing_scanner import SwingScanner

__all__ = ["CupHandleDetector", "CupHandleConfig", "SwingScanner"]
