"""
cup_and_handle.py — Stateless cup-and-handle pattern detector.

Given a DataFrame of OHLCV bars (with EMA columns precomputed by
:class:`~src.core.indicator_precomputer.IndicatorPrecomputer`) and an
"as-of" bar index, the detector tries to locate a classic cup-and-handle
structure *as of that bar* and returns a
:class:`~src.core.models.SwingSetup` describing the setup, or ``None`` if
no valid pattern is present.

The algorithm is timeframe-agnostic — its thresholds are expressed in
*bar counts*, not days — so the same detector can scan daily, 1H, 15m,
or 5m bars depending on which timeframe the caller feeds in.  The
``bar_timeframe`` constructor argument exists purely so the resulting
:class:`SwingSetup` carries the timeframe it was detected on (and so
orchestrators can route the right bars to the right detector).

Detection logic (see the v1 spec docstring):

1. **Locate the cup** via a pivot scan over the recent ``cup_lookback_bars``:
   * ``left_rim`` — highest high in the earliest portion of the lookback
     that still leaves room for a full cup + handle behind it.
   * ``cup_bottom`` — lowest low between the left rim and the as-of bar,
     at least ``min_cup_duration_bars`` after the left rim.
   * ``right_rim`` — most recent local high *after* ``cup_bottom`` that is
     within ``rim_proximity_pct`` of ``left_rim``.
   * Validate symmetry (left-arm / right-arm durations within 2×) and
     depth (cup ≥ ``min_cup_depth_pct`` below left rim).

2. **Locate the handle** — bars from ``right_rim`` to the as-of bar:
   * Duration in ``[handle_min_bars, handle_max_bars]``.
   * Tightness: ``(handle_high − handle_low) / current_close < handle_tightness_max``.
   * Slope: close-price linear-regression slope ≤ ``handle_slope_max``.
   * Volume contraction: last-3 bars' avg volume < cup-window avg × ratio.

3. **Filters:**
   * ``current_close`` ∈ ``[left_rim × (1 − rim_proximity_pct), left_rim]``.
   * ``current_close > EMA(ema_support_period)``.

4. **Reporting levels** (no orders):
   * ``entry_trigger = max(high[-2], high[-1]) + 0.02``
   * ``stop_loss    = min(handle_low, current_bar_low) − 0.02``
   * ``tp1 = left_rim``
   * ``tp2 = left_rim + (left_rim − cup_bottom)`` (measured move)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from src.core.models import SwingSetup
from src.patterns.base import PatternDetectorBase, register_pattern

logger = logging.getLogger(__name__)


# Dollar buffer added/subtracted when computing proposed entry / stop levels.
# Matches the ±$0.02 convention used elsewhere in the project.
_PRICE_BUFFER = 0.02


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CupHandleConfig:
    """
    Tunable thresholds for the cup-and-handle detector.

    All defaults mirror the ``swing_scanner.cup_handle`` block in
    ``config.yaml`` so the dataclass can be built from a config dict via
    :meth:`from_dict`.
    """
    cup_lookback_bars:        int   = 120
    min_cup_duration_bars:    int   = 15
    min_cup_depth_pct:        float = 0.08
    rim_proximity_pct:        float = 0.03
    handle_min_bars:          int   = 3
    handle_max_bars:          int   = 20
    handle_tightness_max:     float = 0.04
    handle_slope_max:         float = 0.0
    volume_contraction_ratio: float = 1.0
    ema_support_period:       int   = 20
    min_bars_required:        int   = 150

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "CupHandleConfig":
        """Build a CupHandleConfig from a parsed config dict (yaml or json)."""
        if not d:
            return cls()
        # Only keep keys that map to fields on the dataclass (ignore unknowns).
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


# ─────────────────────────────────────────────────────────────────────────────
# Detector
# ─────────────────────────────────────────────────────────────────────────────

@register_pattern
class CupHandleDetector(PatternDetectorBase):
    """
    Detects a cup-and-handle setup *as of* a given bar index.

    The algorithm is timeframe-agnostic — bar-count thresholds are read
    in whatever timeframe the caller feeds in.  See the module docstring
    for the detection logic and :class:`CupHandleConfig` for the tunables.
    """

    name = "cup_and_handle"

    def __init__(
        self,
        config:        Optional[dict] = None,
        bar_timeframe: str = "1 day",
    ) -> None:
        super().__init__(config=config, bar_timeframe=bar_timeframe)
        self.cfg = CupHandleConfig.from_dict(self._raw_config)

    # ── Metadata ─────────────────────────────────────────────────────────────

    @property
    def required_indicators(self) -> List[str]:
        """The detector reads the EMA column matching ``ema_support_period``."""
        return [f"EMA_{self.cfg.ema_support_period}"]

    # ── Detection ────────────────────────────────────────────────────────────

    def detect(
        self,
        ticker:     str,
        df:         pd.DataFrame,
        timestamps: pd.Series,
        as_of_idx:  int,
    ) -> Optional[SwingSetup]:
        cfg = self.cfg

        # Need enough history for a full cup + handle + indicator warmup.
        if as_of_idx + 1 < cfg.min_bars_required:
            return None

        # Window boundaries for the cup scan.
        window_start = max(0, as_of_idx - cfg.cup_lookback_bars + 1)
        window = df.iloc[window_start : as_of_idx + 1].reset_index(drop=True)
        if len(window) < cfg.min_cup_duration_bars * 2 + cfg.handle_min_bars:
            return None

        # Map window-relative indices back to absolute indices for timestamps.
        def _abs(i: int) -> int:
            return window_start + i

        current_idx   = len(window) - 1
        current_close = float(window["close"].iloc[current_idx])
        current_low   = float(window["low"].iloc[current_idx])

        # ── 1. Find left rim: highest high within the lookback, leaving enough
        #     room for a cup (2 × min_cup_duration) and a handle.
        left_rim_search_end = len(window) - (2 * cfg.min_cup_duration_bars + cfg.handle_min_bars)
        if left_rim_search_end <= 0:
            return None
        left_rim_rel   = int(window["high"].iloc[:left_rim_search_end].idxmax())
        left_rim_price = float(window["high"].iloc[left_rim_rel])

        # ── 2. Find cup bottom: lowest low between left rim and current bar,
        #     enforcing a minimum duration from the left rim.
        bottom_search_start = left_rim_rel + cfg.min_cup_duration_bars
        bottom_search_end   = current_idx - cfg.handle_min_bars
        if bottom_search_end <= bottom_search_start:
            return None
        cup_slice = window["low"].iloc[bottom_search_start : bottom_search_end + 1]
        cup_bottom_rel   = int(cup_slice.idxmin())
        cup_bottom_price = float(window["low"].iloc[cup_bottom_rel])

        # Cup depth filter.
        cup_depth_pct = (left_rim_price - cup_bottom_price) / left_rim_price
        if cup_depth_pct < cfg.min_cup_depth_pct:
            return None

        # ── 3. Find right rim: highest high between cup bottom and current,
        #     must reach within rim_proximity_pct of left rim.
        rim_search_start = cup_bottom_rel + cfg.min_cup_duration_bars
        rim_search_end   = current_idx - cfg.handle_min_bars + 1
        if rim_search_end <= rim_search_start:
            return None
        rim_slice = window["high"].iloc[rim_search_start : rim_search_end]
        right_rim_rel   = int(rim_slice.idxmax())
        right_rim_price = float(window["high"].iloc[right_rim_rel])

        rim_gap_pct = abs(left_rim_price - right_rim_price) / left_rim_price
        if rim_gap_pct > cfg.rim_proximity_pct:
            return None

        # Cup symmetry: left-arm and right-arm durations within 2× of each other.
        left_arm  = cup_bottom_rel - left_rim_rel
        right_arm = right_rim_rel - cup_bottom_rel
        if left_arm <= 0 or right_arm <= 0:
            return None
        if max(left_arm, right_arm) > 2 * min(left_arm, right_arm):
            return None

        # ── 4. Handle: bars strictly after the right rim.
        handle_start_rel = right_rim_rel + 1
        handle_slice = window.iloc[handle_start_rel : current_idx + 1]
        handle_len = len(handle_slice)
        if handle_len < cfg.handle_min_bars or handle_len > cfg.handle_max_bars:
            return None

        handle_high = float(handle_slice["high"].max())
        handle_low  = float(handle_slice["low"].min())
        if current_close <= 0:
            return None
        handle_tightness_pct = (handle_high - handle_low) / current_close
        if handle_tightness_pct >= cfg.handle_tightness_max:
            return None

        # Handle slope: linear regression of *close* prices vs bar index.
        handle_closes = handle_slice["close"].to_numpy(dtype=float)
        x = np.arange(handle_len, dtype=float)
        handle_slope = float(np.polyfit(x, handle_closes, 1)[0])
        if handle_slope > cfg.handle_slope_max:
            return None

        # Volume contraction: last-3-bar avg volume < cup-window avg × ratio.
        cup_vol_mean = float(window["volume"].iloc[left_rim_rel : right_rim_rel + 1].mean())
        recent_vol_mean = float(handle_slice["volume"].tail(3).mean())
        if cup_vol_mean > 0 and recent_vol_mean >= cup_vol_mean * cfg.volume_contraction_ratio:
            return None

        # ── 5. Filter: price inside [left_rim × (1 - prox), left_rim].
        lower_band = left_rim_price * (1.0 - cfg.rim_proximity_pct)
        if not (lower_band <= current_close <= left_rim_price):
            return None

        # ── 6. Filter: price above the configured EMA support.
        ema_col = f"EMA_{cfg.ema_support_period}"
        if ema_col not in window.columns:
            logger.debug("%s: %s not in DataFrame — skipping EMA support filter", ticker, ema_col)
            ema_value = float("nan")
        else:
            ema_value = float(window[ema_col].iloc[current_idx])
            if not np.isfinite(ema_value) or current_close <= ema_value:
                return None

        # ── 7. Compute reporting levels.
        prev_high = float(window["high"].iloc[current_idx - 1])
        entry_trigger = max(prev_high, float(window["high"].iloc[current_idx])) + _PRICE_BUFFER
        stop_loss     = min(handle_low, current_low) - _PRICE_BUFFER
        tp1           = left_rim_price
        tp2           = left_rim_price + (left_rim_price - cup_bottom_price)
        risk          = entry_trigger - stop_loss
        rr_to_tp2     = (tp2 - entry_trigger) / risk if risk > 0 else 0.0

        # ── 8. Confidence score (0-100).
        confidence = self._score(
            rim_gap_pct=rim_gap_pct,
            handle_tightness_pct=handle_tightness_pct,
            handle_slope=handle_slope,
            cup_depth_pct=cup_depth_pct,
            vol_ratio=(recent_vol_mean / cup_vol_mean) if cup_vol_mean > 0 else 1.0,
            rr_to_tp2=rr_to_tp2,
            cfg=cfg,
        )

        # Build SwingSetup.
        as_of_ts      = timestamps.iloc[as_of_idx]
        left_rim_ts   = timestamps.iloc[_abs(left_rim_rel)]
        cup_bottom_ts = timestamps.iloc[_abs(cup_bottom_rel)]
        right_rim_ts  = timestamps.iloc[_abs(right_rim_rel)]

        reason = (
            f"cup depth {cup_depth_pct:.1%}, rim gap {rim_gap_pct:.1%}, "
            f"handle {handle_len}b tightness {handle_tightness_pct:.1%} "
            f"slope {handle_slope:+.3f}, RR→TP2 {rr_to_tp2:.1f}"
        )

        return SwingSetup(
            ticker=ticker,
            as_of_date=as_of_ts.date() if hasattr(as_of_ts, "date") else as_of_ts,
            pattern=self.name,
            left_rim_date=left_rim_ts.date() if hasattr(left_rim_ts, "date") else left_rim_ts,
            left_rim_price=left_rim_price,
            cup_bottom_date=cup_bottom_ts.date() if hasattr(cup_bottom_ts, "date") else cup_bottom_ts,
            cup_bottom_price=cup_bottom_price,
            right_rim_date=right_rim_ts.date() if hasattr(right_rim_ts, "date") else right_rim_ts,
            right_rim_price=right_rim_price,
            handle_low=handle_low,
            handle_high=handle_high,
            handle_tightness_pct=handle_tightness_pct,
            handle_slope=handle_slope,
            ema_support_value=ema_value,
            current_close=current_close,
            entry_trigger=entry_trigger,
            stop_loss=stop_loss,
            tp1=tp1,
            tp2=tp2,
            rr_to_tp2=rr_to_tp2,
            confidence=confidence,
            reason=reason,
            bar_timeframe=self.bar_timeframe,
        )

    # ── Scoring ──────────────────────────────────────────────────────────────

    @staticmethod
    def _score(
        rim_gap_pct:          float,
        handle_tightness_pct: float,
        handle_slope:         float,
        cup_depth_pct:        float,
        vol_ratio:            float,
        rr_to_tp2:            float,
        cfg:                  CupHandleConfig,
    ) -> float:
        """
        Heuristic 0-100 confidence score.

        Each component measures how comfortably a condition clears its
        threshold (0 = right at the threshold, 1 = maximally clean).
        Weights are chosen so the "structural" conditions (rim alignment
        and handle tightness) dominate over "nice-to-have" ones (reward
        ratio, volume contraction depth).
        """
        rim_score   = max(0.0, 1.0 - rim_gap_pct / cfg.rim_proximity_pct)
        tight_score = max(0.0, 1.0 - handle_tightness_pct / cfg.handle_tightness_max)
        slope_score = 1.0 if handle_slope <= 0 else 0.0
        if cup_depth_pct < cfg.min_cup_depth_pct:
            depth_score = 0.0
        elif cup_depth_pct <= 0.35:
            depth_score = 1.0
        else:
            depth_score = max(0.0, 1.0 - (cup_depth_pct - 0.35) / 0.35)
        vol_score = max(0.0, 1.0 - vol_ratio)
        rr_score  = min(1.0, max(0.0, rr_to_tp2 / 3.0))

        total = (
            0.25 * rim_score +
            0.25 * tight_score +
            0.10 * slope_score +
            0.15 * depth_score +
            0.10 * vol_score +
            0.15 * rr_score
        )
        return round(total * 100.0, 1)
