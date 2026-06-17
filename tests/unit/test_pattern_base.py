"""
test_pattern_base.py — Unit tests for PatternDetectorBase + the registry.

Covers:
    * Subclasses are auto-registered by `@register_pattern`.
    * `build_detector()` round-trips a JSON-style spec into an instance.
    * Bad inputs (missing `type`, unknown `type`, missing `name`) raise.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd
import pytest

from src.core.models import SwingSetup
from src.patterns.base import (
    PATTERN_REGISTRY,
    PatternDetectorBase,
    build_detector,
    register_pattern,
)


# ─────────────────────────────────────────────────────────────────────────────
# Test-only detector (registered under a unique name so it can't collide
# with the real cup-and-handle detector even if both modules import).
# ─────────────────────────────────────────────────────────────────────────────

@register_pattern
class _AlwaysHitDetector(PatternDetectorBase):
    """Trivial detector that always returns a fixed SwingSetup."""

    name = "_test_always_hit"

    def detect(
        self,
        ticker:     str,
        df:         pd.DataFrame,
        timestamps: pd.Series,
        as_of_idx:  int,
    ) -> Optional[SwingSetup]:
        return None   # Never actually called in these tests.


# ─────────────────────────────────────────────────────────────────────────────
# Registration
# ─────────────────────────────────────────────────────────────────────────────

class TestRegistration:
    def test_decorator_registers_class(self):
        # The test-only detector should be discoverable by name.
        assert "_test_always_hit" in PATTERN_REGISTRY
        assert PATTERN_REGISTRY["_test_always_hit"] is _AlwaysHitDetector

    def test_real_cup_handle_is_registered(self):
        # Importing src.patterns elsewhere should have registered cup-and-handle.
        from src.patterns.cup_and_handle import CupHandleDetector
        assert "cup_and_handle" in PATTERN_REGISTRY
        assert PATTERN_REGISTRY["cup_and_handle"] is CupHandleDetector

    def test_subclass_without_name_rejected(self):
        with pytest.raises(ValueError, match="name"):
            @register_pattern
            class _MissingName(PatternDetectorBase):    # noqa: N801
                # No `name` class attribute on purpose.
                def detect(self, ticker, df, timestamps, as_of_idx):
                    return None

    def test_duplicate_name_with_different_class_rejected(self):
        with pytest.raises(ValueError, match="already registered"):
            @register_pattern
            class _DupeAlwaysHit(PatternDetectorBase):    # noqa: N801
                name = "_test_always_hit"
                def detect(self, ticker, df, timestamps, as_of_idx):
                    return None


# ─────────────────────────────────────────────────────────────────────────────
# build_detector() — JSON spec round-trip
# ─────────────────────────────────────────────────────────────────────────────

class TestBuildDetector:
    def test_round_trip_with_minimal_spec(self):
        det = build_detector({"type": "cup_and_handle"})
        from src.patterns.cup_and_handle import CupHandleDetector
        assert isinstance(det, CupHandleDetector)
        assert det.bar_timeframe == "1 day"   # default

    def test_passes_timeframe_through(self):
        det = build_detector({"type": "cup_and_handle", "timeframe": "1 hour"})
        assert det.bar_timeframe == "1 hour"

    def test_passes_inner_config_through(self):
        det = build_detector({
            "type": "cup_and_handle",
            "config": {"ema_support_period": 50, "rim_proximity_pct": 0.05},
        })
        # CupHandleDetector parses the config dict into its typed CupHandleConfig.
        assert det.cfg.ema_support_period == 50
        assert det.cfg.rim_proximity_pct == pytest.approx(0.05)

    def test_missing_type_raises(self):
        with pytest.raises(ValueError, match="type"):
            build_detector({})

    def test_unknown_type_raises(self):
        with pytest.raises(ValueError, match="Unknown pattern type"):
            build_detector({"type": "definitely_not_a_real_pattern"})

    def test_non_dict_spec_raises(self):
        with pytest.raises(ValueError, match="dict"):
            build_detector("cup_and_handle")    # type: ignore[arg-type]
