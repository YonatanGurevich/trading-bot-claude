"""
cup_handle_detector.py — Backward-compatibility re-export shim.

The cup-and-handle detector now lives in :mod:`src.patterns.cup_and_handle`
so it can be reused outside of the scanner (notably by
:class:`PatternEngine` in ``src/strategy/pattern_engine.py``).

This module simply re-exports the same names so existing imports such as::

    from src.scanner.cup_handle_detector import CupHandleDetector, CupHandleConfig

continue to work unchanged.  New code should import from
:mod:`src.patterns.cup_and_handle` directly.
"""

from src.patterns.cup_and_handle import CupHandleConfig, CupHandleDetector

__all__ = ["CupHandleConfig", "CupHandleDetector"]
