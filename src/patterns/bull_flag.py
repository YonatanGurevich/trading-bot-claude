"""
bull_flag.py — Stateless bull-flag continuation pattern detector.

A bull flag is a short-term bullish continuation pattern.  It consists of:

  1. **Flagpole** — a sharp, near-vertical advance.
  2. **Flag** — a brief, shallow consolidation that drifts sideways or
     slightly downward, bounded by two roughly parallel trendlines.
  3. **Context** — should appear inside an established or emerging up-move.

This detector operates on a precomputed-indicator DataFrame and an
"as-of" bar index, returning a :class:`~src.core.models.SwingSetup`
when a valid bull flag is present at that bar — otherwise ``None``.

Detection algorithm (timeframe-agnostic — thresholds are bar counts):

1. **Flag end** = ``as_of_idx`` (the most recent bar).
2. **Pole top** = ``argmax(high)`` over the candidate-pole-top range
   ``[as_of_idx − flag_max_bars, as_of_idx − flag_min_bars]``.  This
   forces the flag length into ``[flag_min_bars, flag_max_bars]``.
3. **Pole base** = ``argmin(low)`` over the ``flagpole_max_bars`` bars
   immediately preceding the pole top, with the constraint that the pole
   span ``pole_top_idx − pole_base_idx + 1`` falls in
   ``[flagpole_min_bars, flagpole_max_bars]``.
4. **Pole validation:**
   * Gain ``(pole_high − pole_low) / pole_low ≥ min_flagpole_gain_pct``.
   * ``≥ flagpole_min_green_ratio`` of pole bars close higher than they open.
5. **Flag validation:**
   * Length ∈ ``[flag_min_bars, flag_max_bars]`` (already enforced in step 2).
   * Retracement ``(pole_high − flag_low) / (pole_high − pole_low)``
     ∈ ``[flag_min_retrace_pct, flag_max_retrace_pct]``.
   * Linear-regression slopes of flag highs and flag lows are both
     ``≤ flag_max_slope`` (rejects upward-sloping flags / rising wedges).
   * Channel parallelism: the slopes don't diverge by more than
     ``flag_parallelism_tol`` (relative).  This rejects pennants
     (converging channels = triangle, not a flag).
6. **Volume contraction (optional):**
   * Average flag volume ``< average pole volume × volume_contraction_ratio``.
7. **Reporting levels** (no orders):
   * ``entry_trigger = flag_high + 0.02``  (breakout above flag)
   * ``stop_loss    = flag_low  − 0.02``
   * ``tp1 = entry_trigger + flagpole_height × 0.5``
   * ``tp2 = entry_trigger + flagpole_height``    (full measured-move)

Field mapping into :class:`SwingSetup` (which was originally shaped for
cup-and-handle).  The dedupe key in :class:`SwingScanner`
(``left_rim_date`` + ``cup_bottom_date``) lines up naturally with the
two stable structural anchors of a bull flag (pole base + pole top):

* ``left_rim_date / left_rim_price``   → flagpole START (pole base, low)
* ``cup_bottom_date / cup_bottom_price`` → flagpole END   (pole top, high)
* ``right_rim_date / right_rim_price`` → flag END (current as-of bar)
* ``handle_low / handle_high``         → flag low / flag high
* ``handle_tightness_pct``             → flag height as % of current_close
* ``handle_slope``                     → linear-regression slope of flag closes
* ``ema_support_value``                → NaN (no EMA filter for flags in v1)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple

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
class BullFlagConfig:
    """
    Tunable thresholds for the bull-flag detector.

    Defaults reflect the "classical" thresholds in the spec — a 5 % flagpole
    over 5–15 bars, a 5–20-bar flag retracing 20–50 % with non-positive,
    roughly-parallel channel lines.  Override per-config via JSON.
    """
    flagpole_min_bars:         int   = 5
    flagpole_max_bars:         int   = 15
    min_flagpole_gain_pct:     float = 0.05
    flagpole_min_green_ratio:  float = 0.60
    flag_min_bars:             int   = 5
    flag_max_bars:             int   = 20
    flag_min_retrace_pct:      float = 0.20
    flag_max_retrace_pct:      float = 0.50
    flag_max_slope:            float = 0.0
    flag_parallelism_tol:      float = 0.50
    volume_contraction_ratio:  float = 1.0
    min_bars_required:         int   = 60

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "BullFlagConfig":
        """Build a BullFlagConfig from a parsed config dict (yaml or json)."""
        if not d:
            return cls()
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


# ─────────────────────────────────────────────────────────────────────────────
# Detector
# ─────────────────────────────────────────────────────────────────────────────

@register_pattern
class BullFlagDetector(PatternDetectorBase):
    """
    Detects a bull-flag continuation setup *as of* a given bar index.

    Stateless and timeframe-agnostic — every threshold is expressed in
    bar counts or percentages, so the same instance can scan daily, 1H,
    15m or 5m bars depending on which timeframe the caller feeds in.
    """

    name = "bull_flag"

    def __init__(
        self,
        config:        Optional[dict] = None,
        bar_timeframe: str = "1 day",
    ) -> None:
        super().__init__(config=config, bar_timeframe=bar_timeframe)
        self.cfg = BullFlagConfig.from_dict(self._raw_config)

    # ── Metadata ─────────────────────────────────────────────────────────────

    @property
    def required_indicators(self) -> List[str]:
        """Bull-flag detection uses raw OHLCV only — no precomputed columns."""
        return []

    # ── Detection ────────────────────────────────────────────────────────────

    def detect(
        self,
        ticker:     str,
        df:         pd.DataFrame,
        timestamps: pd.Series,
        as_of_idx:  int,
    ) -> Optional[SwingSetup]:
        cfg = self.cfg

        # Need enough history for at minimum a pole + flag span.
        min_required = max(
            cfg.min_bars_required,
            cfg.flagpole_max_bars + cfg.flag_max_bars + 1,
        )
        if as_of_idx + 1 < min_required:
            return None

        # Window of recent bars wide enough to contain pole + flag.
        window_size = cfg.flagpole_max_bars + cfg.flag_max_bars + 2
        window_start = max(0, as_of_idx - window_size + 1)
        window = df.iloc[window_start : as_of_idx + 1].reset_index(drop=True)
        current_idx_rel = len(window) - 1

        def _abs(i: int) -> int:
            return window_start + i

        current_close = float(window["close"].iloc[current_idx_rel])
        if current_close <= 0:
            return None

        # ── 1. Locate pole top: highest high in the candidate range.
        #     Range is positioned so the resulting flag length lies inside
        #     [flag_min_bars, flag_max_bars].
        pole_top_search_start = current_idx_rel - cfg.flag_max_bars
        pole_top_search_end   = current_idx_rel - cfg.flag_min_bars
        if pole_top_search_start < 0 or pole_top_search_end < pole_top_search_start:
            return None
        pole_top_slice = window["high"].iloc[pole_top_search_start : pole_top_search_end + 1]
        pole_top_rel   = int(pole_top_slice.idxmax())
        pole_top_price = float(window["high"].iloc[pole_top_rel])

        # ── 2. Flag span: bars strictly after the pole top through the as-of bar.
        flag_start_rel = pole_top_rel + 1
        flag_slice     = window.iloc[flag_start_rel : current_idx_rel + 1]
        flag_len       = len(flag_slice)
        # Bounded by the search-range construction in step 1, but keep an explicit
        # guard so any future widening of that range can't silently violate the
        # contract.
        if flag_len < cfg.flag_min_bars or flag_len > cfg.flag_max_bars:
            return None

        # ── 3. Locate pole base: lowest low within flagpole_max_bars before
        #     the pole top, constrained so the pole spans ≥ flagpole_min_bars.
        pole_base_search_end   = pole_top_rel - cfg.flagpole_min_bars + 1   # exclusive
        pole_base_search_start = max(0, pole_top_rel - cfg.flagpole_max_bars + 1)
        if pole_base_search_end <= pole_base_search_start:
            return None
        pole_base_slice = window["low"].iloc[pole_base_search_start : pole_base_search_end]
        pole_base_rel   = int(pole_base_slice.idxmin())
        pole_base_price = float(window["low"].iloc[pole_base_rel])

        pole_len     = pole_top_rel - pole_base_rel + 1
        pole_height  = pole_top_price - pole_base_price
        if pole_height <= 0 or pole_base_price <= 0:
            return None
        if pole_len < cfg.flagpole_min_bars or pole_len > cfg.flagpole_max_bars:
            return None

        # ── 4. Pole validation: minimum gain + bar consistency.
        pole_gain_pct = pole_height / pole_base_price
        if pole_gain_pct < cfg.min_flagpole_gain_pct:
            return None

        pole_slice = window.iloc[pole_base_rel : pole_top_rel + 1]
        green_bars = int((pole_slice["close"] > pole_slice["open"]).sum())
        green_ratio = green_bars / pole_len
        if green_ratio < cfg.flagpole_min_green_ratio:
            return None

        # ── 5. Flag validation: retracement.
        flag_low  = float(flag_slice["low"].min())
        flag_high = float(flag_slice["high"].max())
        retrace_pct = (pole_top_price - flag_low) / pole_height
        if not (cfg.flag_min_retrace_pct <= retrace_pct <= cfg.flag_max_retrace_pct):
            return None

        # ── 6. Flag validation: channel slopes (highs + lows linear regression).
        x = np.arange(flag_len, dtype=float)
        flag_highs = flag_slice["high"].to_numpy(dtype=float)
        flag_lows  = flag_slice["low"].to_numpy(dtype=float)
        upper_slope = float(np.polyfit(x, flag_highs, 1)[0])
        lower_slope = float(np.polyfit(x, flag_lows,  1)[0])
        if upper_slope > cfg.flag_max_slope or lower_slope > cfg.flag_max_slope:
            return None

        # Parallelism: relative difference between the two slopes.  When both
        # slopes are tiny (near-zero, sideways drift) we treat the channel as
        # parallel by definition.
        denom = max(abs(upper_slope), abs(lower_slope))
        if denom < 1e-9:
            parallelism_ratio = 0.0
        else:
            parallelism_ratio = abs(upper_slope - lower_slope) / denom
        if parallelism_ratio > cfg.flag_parallelism_tol:
            return None

        # ── 7. Volume contraction.
        pole_vol_mean = float(pole_slice["volume"].mean())
        flag_vol_mean = float(flag_slice["volume"].mean())
        if pole_vol_mean > 0 and flag_vol_mean >= pole_vol_mean * cfg.volume_contraction_ratio:
            return None
        vol_ratio = (flag_vol_mean / pole_vol_mean) if pole_vol_mean > 0 else 1.0

        # ── 8. Reporting levels (breakout above the flag's upper boundary).
        entry_trigger = flag_high + _PRICE_BUFFER
        stop_loss     = flag_low - _PRICE_BUFFER
        tp1           = entry_trigger + pole_height * 0.5
        tp2           = entry_trigger + pole_height
        risk          = entry_trigger - stop_loss
        rr_to_tp2     = (tp2 - entry_trigger) / risk if risk > 0 else 0.0

        # Flag-close slope (close-on-bar-index linear regression) — a more
        # actionable summary of "drift direction" than the boundary slopes.
        flag_closes = flag_slice["close"].to_numpy(dtype=float)
        flag_close_slope = float(np.polyfit(x, flag_closes, 1)[0])

        # Flag tightness expressed the same way as cup-and-handle's handle:
        # flag height divided by the current close.
        flag_tightness_pct = (flag_high - flag_low) / current_close

        # ── 9. Confidence score (0-100).
        confidence = self._score(
            pole_gain_pct=pole_gain_pct,
            green_ratio=green_ratio,
            retrace_pct=retrace_pct,
            parallelism_ratio=parallelism_ratio,
            upper_slope=upper_slope,
            lower_slope=lower_slope,
            vol_ratio=vol_ratio,
            rr_to_tp2=rr_to_tp2,
            cfg=cfg,
        )

        # ── 10. Build SwingSetup with the documented bull-flag field mapping.
        as_of_ts        = timestamps.iloc[as_of_idx]
        pole_base_ts    = timestamps.iloc[_abs(pole_base_rel)]
        pole_top_ts     = timestamps.iloc[_abs(pole_top_rel)]
        flag_end_ts     = as_of_ts

        reason = (
            f"pole {pole_len}b +{pole_gain_pct:.1%} green={green_ratio:.0%}, "
            f"flag {flag_len}b retrace {retrace_pct:.0%} "
            f"slope_upper {upper_slope:+.3f} slope_lower {lower_slope:+.3f} "
            f"parallel={parallelism_ratio:.2f}, vol_ratio={vol_ratio:.2f}, "
            f"RR→TP2 {rr_to_tp2:.1f}"
        )

        return SwingSetup(
            ticker               = ticker,
            as_of_date           = as_of_ts.date()      if hasattr(as_of_ts,     "date") else as_of_ts,
            pattern              = self.name,
            left_rim_date        = pole_base_ts.date()  if hasattr(pole_base_ts, "date") else pole_base_ts,
            left_rim_price       = pole_base_price,
            cup_bottom_date      = pole_top_ts.date()   if hasattr(pole_top_ts,  "date") else pole_top_ts,
            cup_bottom_price     = pole_top_price,
            right_rim_date       = flag_end_ts.date()   if hasattr(flag_end_ts,  "date") else flag_end_ts,
            right_rim_price      = float(window["high"].iloc[current_idx_rel]),
            handle_low           = flag_low,
            handle_high          = flag_high,
            handle_tightness_pct = flag_tightness_pct,
            handle_slope         = flag_close_slope,
            ema_support_value    = float("nan"),
            current_close        = current_close,
            entry_trigger        = entry_trigger,
            stop_loss            = stop_loss,
            tp1                  = tp1,
            tp2                  = tp2,
            rr_to_tp2            = rr_to_tp2,
            confidence           = confidence,
            reason               = reason,
            bar_timeframe        = self.bar_timeframe,
        )

    # ── Scoring ──────────────────────────────────────────────────────────────

    @staticmethod
    def _score(
        pole_gain_pct:     float,
        green_ratio:       float,
        retrace_pct:       float,
        parallelism_ratio: float,
        upper_slope:       float,
        lower_slope:       float,
        vol_ratio:         float,
        rr_to_tp2:         float,
        cfg:               BullFlagConfig,
    ) -> float:
        """
        Heuristic 0-100 confidence score.

        Each component measures how comfortably the corresponding criterion
        clears its threshold (0 = right at the limit, 1 = ideally clean).
        Weights favour the structural conditions (pole strength, retracement
        sweet-spot, channel parallelism) over ancillary ones (volume, RR).
        """
        # Pole gain: 0 at the min threshold, 1 at 2× the min threshold or higher.
        gain_target  = max(cfg.min_flagpole_gain_pct * 2.0, cfg.min_flagpole_gain_pct + 1e-9)
        gain_extra   = pole_gain_pct - cfg.min_flagpole_gain_pct
        gain_score   = max(0.0, min(1.0, gain_extra / (gain_target - cfg.min_flagpole_gain_pct)))

        # Green-bar consistency: 0 at the min ratio, 1 at 100 % green.
        green_extra  = green_ratio - cfg.flagpole_min_green_ratio
        green_score  = max(0.0, min(
            1.0,
            green_extra / max(1e-9, 1.0 - cfg.flagpole_min_green_ratio),
        ))

        # Retracement: triangular reward peaking at the midpoint of the
        # accepted [min, max] band.
        rt_min = cfg.flag_min_retrace_pct
        rt_max = cfg.flag_max_retrace_pct
        rt_mid = (rt_min + rt_max) / 2.0
        rt_half = max(rt_max - rt_mid, 1e-9)
        retrace_score = max(0.0, 1.0 - abs(retrace_pct - rt_mid) / rt_half)

        # Parallelism: 1 at perfectly parallel, 0 when the relative gap reaches
        # the configured tolerance.
        par_score = max(0.0, 1.0 - parallelism_ratio / max(cfg.flag_parallelism_tol, 1e-9))

        # Slope: full credit when both slopes are non-positive; penalize any
        # positive slope (already gated upstream, but the score grades how
        # cleanly the channel slopes downward).
        if max(upper_slope, lower_slope) <= 0:
            slope_score = 1.0
        else:
            slope_score = 0.0

        # Volume contraction: 1 when flag volume is much lower than pole.
        vol_score = max(0.0, min(1.0, 1.0 - vol_ratio))

        # Reward ratio: same scaling as cup-and-handle (ceiling at 3R).
        rr_score = min(1.0, max(0.0, rr_to_tp2 / 3.0))

        total = (
            0.20 * gain_score    +
            0.10 * green_score   +
            0.20 * retrace_score +
            0.15 * par_score     +
            0.10 * slope_score   +
            0.10 * vol_score     +
            0.15 * rr_score
        )
        return round(total * 100.0, 1)
