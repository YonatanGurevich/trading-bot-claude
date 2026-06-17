"""
ccs_conditions.py — Condition evaluators for the Conviction Cascade Strategy.

Provides all condition evaluators used by CCSEngine: a set of base evaluators
(indicator_compare, indicator_delta, indicator_range, etc.) plus CCS-specific
evaluators for Bollinger Band squeeze detection, candle-pattern matching,
stochastic crossover, session-VWAP comparison, and multi-bar high/low breakout
checks.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BASE CONDITION TYPES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  indicator_compare          — lhs_value  op  rhs_value
  indicator_delta            — indicator[-current_offset]  op  indicator[-past_offset]
  indicator_range            — min  ≤  indicator[-offset]  ≤  max  (inclusive flag)
  indicator_compare_offset   — indicator[-lhs.offset]  op  indicator[-rhs.offset]
  retracement_range          — Fibonacci retracement % within [min, max]
  structure_higher_low       — current bar's low > min(low[-lookback:-1])
  volume_trend               — volume direction over lookback bars (up / down)
  bar_count_range            — bars since last swing high within [min, max]
  price_compare_lookback     — close  op  aggregation(field[-lookback:-exclude])

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CCS-SPECIFIC CONDITION TYPES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  bollinger_squeeze           — Bandwidth < threshold × SMA(Bandwidth)
  candle_pattern              — Directional candle with minimum body ratio
  stochastic_crossover        — %K crosses above/below %D with threshold cap
  vwap_compare                — Price vs session VWAP (from df["vwap"] column)
  price_above_previous_n_highs — Close > max(high of previous N candles)
"""

from __future__ import annotations

import logging
import operator as op_module
from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd
import pandas_ta as ta  # noqa: F401

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Operator lookup
# ---------------------------------------------------------------------------

_OPS: Dict[str, Callable[[Any, Any], bool]] = {
    ">":  op_module.gt,
    "<":  op_module.lt,
    ">=": op_module.ge,
    "<=": op_module.le,
    "==": op_module.eq,
    "!=": op_module.ne,
}


def _get_op(symbol: str) -> Callable[[Any, Any], bool]:
    """Return the comparison function for the given operator string."""
    if symbol not in _OPS:
        raise ValueError(f"Unknown operator '{symbol}'. Must be one of: {list(_OPS)}")
    return _OPS[symbol]


# ---------------------------------------------------------------------------
# Indicator computation helpers
# ---------------------------------------------------------------------------

def _get_precomputed_col(ind_name: str, length: int, source: str) -> Optional[str]:
    """
    Return the expected column name for a precomputed indicator, or None if
    the indicator type is a raw OHLCV field (always present, no precomputation).

    This must stay in sync with the column naming used by
    ``IndicatorPrecomputer.precompute_ccs()`` and the standard pandas_ta
    column-name conventions.
    """
    if ind_name == "ema":
        return f"EMA_{length}"
    elif ind_name == "sma":
        if source != "close":
            return f"SMA_VOL_{length}"
        return f"SMA_{length}"
    elif ind_name == "rsi":
        return f"RSI_{length}"
    elif ind_name == "atr":
        return f"ATRr_{length}"
    elif ind_name == "macd_hist":
        return "MACDh_12_26_9"
    elif ind_name == "obv":
        return "OBV"
    return None


def _resolve_indicator(df: pd.DataFrame, spec: dict, offset: int = 0) -> Optional[float]:
    """
    Compute the indicator described by *spec* on *df* and return the value at
    position ``-(1 + offset)`` (0 = most recent bar, 1 = one bar ago, …).

    When the DataFrame already contains the expected precomputed column
    (e.g. from ``PrecomputedIndicatorStore``), the value is read directly
    without recomputing.  This is the backtest fast-path.

    Supported indicator names (``spec["indicator"]``):
        close, open, high, low, volume — raw OHLCV columns
        ema    — Exponential Moving Average (requires ``length``)
        sma    — Simple Moving Average (requires ``length``)
        rsi    — RSI (requires ``length``, default 14)
        atr    — Average True Range (requires ``length``, default 14)
        macd_hist — MACD histogram (uses standard 12/26/9 params)
        obv    — On-Balance Volume

    Optional fields in *spec*:
        source     — alternative column to use as price series (e.g. "volume")
        multiplier — scalar multiplier applied to the final value
    """
    ind_name = spec.get("indicator", "close").lower()
    length   = spec.get("length", 14)
    source   = spec.get("source", "close")
    mult     = spec.get("multiplier", 1.0)

    idx = -(1 + offset)

    if len(df) == 0:
        return None

    try:
        if ind_name in ("close", "open", "high", "low", "volume"):
            series = df[ind_name]
            if len(series) < abs(idx):
                return None
            return float(series.iloc[idx]) * mult

        precomp_col = _get_precomputed_col(ind_name, length, source)
        if precomp_col and precomp_col in df.columns:
            if len(df) < abs(idx):
                return None
            val = df[precomp_col].iloc[idx]
            if pd.isna(val):
                return None
            return float(val) * mult

        if ind_name == "ema":
            series = df[source] if source != "close" else df["close"]
            result = ta.ema(series, length=length)
            if result is None or result.empty or pd.isna(result.iloc[idx]):
                return None
            return float(result.iloc[idx]) * mult

        elif ind_name == "sma":
            series = df[source] if source != "close" else df["close"]
            result = ta.sma(series, length=length)
            if result is None or result.empty or pd.isna(result.iloc[idx]):
                return None
            return float(result.iloc[idx]) * mult

        elif ind_name == "rsi":
            result = ta.rsi(df["close"], length=length)
            if result is None or result.empty or pd.isna(result.iloc[idx]):
                return None
            return float(result.iloc[idx]) * mult

        elif ind_name == "atr":
            result = ta.atr(df["high"], df["low"], df["close"], length=length)
            if result is None or result.empty or pd.isna(result.iloc[idx]):
                return None
            return float(result.iloc[idx]) * mult

        elif ind_name == "macd_hist":
            macd = ta.macd(df["close"], fast=12, slow=26, signal=9)
            if macd is None or macd.empty:
                return None
            hist_col = [c for c in macd.columns if "h" in c.lower() and "macd" in c.lower()]
            if not hist_col:
                return None
            val = macd[hist_col[0]].iloc[idx]
            if pd.isna(val):
                return None
            return float(val) * mult

        elif ind_name == "obv":
            result = ta.obv(df["close"], df["volume"])
            if result is None or result.empty or pd.isna(result.iloc[idx]):
                return None
            return float(result.iloc[idx]) * mult

        else:
            logger.warning("Unknown indicator '%s' — returning None", ind_name)
            return None

    except Exception as exc:
        logger.debug("Indicator '%s' computation error: %s", ind_name, exc)
        return None


def _resolve_value(df: pd.DataFrame, spec: dict, offset: int = 0) -> Optional[float]:
    """
    Resolve either a literal scalar value or a computed indicator value.

    If *spec* contains ``"value"`` it is returned directly (with ``multiplier``
    applied if present).  Otherwise ``_resolve_indicator`` is called.
    """
    if "value" in spec:
        return float(spec["value"]) * spec.get("multiplier", 1.0)
    return _resolve_indicator(df, spec, offset=offset)


# ---------------------------------------------------------------------------
# Base condition evaluators
# ---------------------------------------------------------------------------

def eval_indicator_compare(df: pd.DataFrame, cond: dict) -> bool:
    """
    Compare two computed values (indicators or scalars).

    Config keys:
        lhs      — indicator/value spec for the left-hand side
        rhs      — indicator/value spec for the right-hand side
        operator — comparison operator string (">", "<", ">=", "<=", "==")

    Example:
        { "type": "indicator_compare",
          "lhs": { "indicator": "close" },
          "rhs": { "indicator": "ema", "length": 50 },
          "operator": ">" }
    """
    lhs_val = _resolve_value(df, cond["lhs"])
    rhs_val = _resolve_value(df, cond["rhs"])
    if lhs_val is None or rhs_val is None:
        return False
    return _get_op(cond["operator"])(lhs_val, rhs_val)


def eval_indicator_delta(df: pd.DataFrame, cond: dict) -> bool:
    """
    Compare the same indicator at two different bar offsets (slope / trend check).

    Config keys:
        indicator      — indicator spec
        current_offset — bar offset for the "current" value (0 = latest)
        past_offset    — bar offset for the "past" value (1 = one bar ago)
        operator       — comparison operator string

    Example (EMA50 slope positive):
        { "type": "indicator_delta",
          "indicator": { "indicator": "ema", "length": 50 },
          "current_offset": 0,
          "past_offset": 1,
          "operator": ">" }
    """
    ind_spec = cond["indicator"]
    cur_off  = cond.get("current_offset", 0)
    past_off = cond.get("past_offset", 1)

    cur_val  = _resolve_indicator(df, ind_spec, offset=cur_off)
    past_val = _resolve_indicator(df, ind_spec, offset=past_off)
    if cur_val is None or past_val is None:
        return False
    return _get_op(cond["operator"])(cur_val, past_val)


def eval_indicator_range(df: pd.DataFrame, cond: dict) -> bool:
    """
    Check that an indicator's value falls within [min, max].

    Config keys:
        indicator — indicator spec
        min       — lower bound
        max       — upper bound
        inclusive — bool (default True); whether bounds are inclusive

    Example (RSI between 45 and 70):
        { "type": "indicator_range",
          "indicator": { "indicator": "rsi", "length": 14 },
          "min": 45, "max": 70, "inclusive": true }
    """
    ind_spec  = cond["indicator"]
    val       = _resolve_indicator(df, ind_spec)
    if val is None:
        return False
    lo        = float(cond["min"])
    hi        = float(cond["max"])
    inclusive = cond.get("inclusive", True)
    if inclusive:
        return bool(lo <= val <= hi)
    return bool(lo < val < hi)


def eval_indicator_compare_offset(df: pd.DataFrame, cond: dict) -> bool:
    """
    Compare the same indicator at two explicit bar offsets defined in lhs/rhs specs.

    Config keys:
        lhs      — indicator spec with an ``offset`` field
        rhs      — indicator spec with an ``offset`` field
        operator — comparison operator string

    Example (OBV 1 bar ago > OBV 4 bars ago):
        { "type": "indicator_compare_offset",
          "lhs": { "indicator": "obv", "offset": 1 },
          "rhs": { "indicator": "obv", "offset": 4 },
          "operator": ">" }
    """
    lhs_spec = cond["lhs"]
    rhs_spec = cond["rhs"]
    lhs_val  = _resolve_indicator(df, lhs_spec, offset=lhs_spec.get("offset", 0))
    rhs_val  = _resolve_indicator(df, rhs_spec, offset=rhs_spec.get("offset", 0))
    if lhs_val is None or rhs_val is None:
        return False
    return _get_op(cond["operator"])(lhs_val, rhs_val)


def eval_retracement_range(df: pd.DataFrame, cond: dict) -> bool:
    """
    Check that the current Fibonacci retracement from a swing high falls within
    [min, max] percent.

    Retracement % = (swing_high - close) / (swing_high - swing_low)
    where swing_high and swing_low are the highest high and lowest low over the
    last ``swing_lookback`` bars (excluding the current bar).

    Config keys:
        swing_lookback — number of bars to scan for swing pivots (default 20)
        min            — lower bound of valid retracement range (e.g. 0.3 = 30%)
        max            — upper bound of valid retracement range (e.g. 0.7 = 70%)

    Example:
        { "type": "retracement_range",
          "swing_lookback": 20, "min": 0.3, "max": 0.7 }
    """
    lookback = int(cond.get("swing_lookback", 20))
    lo       = float(cond["min"])
    hi       = float(cond["max"])

    if len(df) < lookback + 1:
        return False

    current_close = df["close"].iloc[-1]
    pivot_slice   = df.iloc[-(lookback + 1):-1]

    swing_high = float(pivot_slice["high"].max())
    swing_low  = float(pivot_slice["low"].min())

    denom = swing_high - swing_low
    if denom <= 0:
        return False

    retracement = (swing_high - current_close) / denom
    return bool(lo <= retracement <= hi)


def eval_structure_higher_low(df: pd.DataFrame, cond: dict) -> bool:
    """
    Check that the current bar's low is higher than the minimum low of the
    preceding *lookback* bars.

    Config keys:
        lookback — number of bars to scan backward (excludes current bar)

    Example:
        { "type": "structure_higher_low", "lookback": 10 }
    """
    lookback = int(cond.get("lookback", 10))

    if len(df) < lookback + 1:
        return False

    current_low    = float(df["low"].iloc[-1])
    prior_min_low  = float(df["low"].iloc[-(lookback + 1):-1].min())
    return current_low > prior_min_low


def eval_volume_trend(df: pd.DataFrame, cond: dict) -> bool:
    """
    Check that volume is trending in the specified direction over *lookback* bars.

    The trend is determined by the slope of a simple linear regression fitted to
    the volume values of the last ``lookback`` bars.

    Config keys:
        direction — "up" (slope > 0) or "down" (slope < 0)
        lookback  — number of bars to include in the regression (default 5)

    Example (declining volume on pullback):
        { "type": "volume_trend", "direction": "down", "lookback": 5 }
    """
    lookback  = int(cond.get("lookback", 5))
    direction = cond.get("direction", "up").lower()

    if len(df) < lookback:
        return False

    vol_slice = df["volume"].iloc[-lookback:].values.astype(float)
    x         = np.arange(len(vol_slice))
    slope     = float(np.polyfit(x, vol_slice, 1)[0])

    if direction == "up":
        return slope > 0
    elif direction == "down":
        return slope < 0
    else:
        logger.warning("Unknown volume_trend direction '%s'", direction)
        return False


def eval_bar_count_range(df: pd.DataFrame, cond: dict) -> bool:
    """
    Check that the number of bars since the most recent swing high falls within
    [min, max].

    Config keys:
        min — minimum bars since swing high (inclusive)
        max — maximum bars since swing high (inclusive)

    Example:
        { "type": "bar_count_range", "min": 3, "max": 10 }
    """
    lo = int(cond["min"])
    hi = int(cond["max"])

    if len(df) < 2:
        return False

    highs      = df["high"].iloc[:-1]
    swing_idx  = int(highs.values.argmax())
    bars_since = len(df) - 2 - swing_idx

    return lo <= bars_since <= hi


def eval_price_compare_lookback(df: pd.DataFrame, cond: dict) -> bool:
    """
    Compare the current bar's close (or other field) against an aggregate of a
    prior window of bars.

    Config keys:
        lhs         — { "field": "close" }
        rhs         — { "aggregation": "max"|"min", "field": "high"|"low"|"close",
                        "lookback": N, "exclude_current_bar": bool }
        operator    — comparison operator string

    Example (close > max(high[-5:-1])):
        { "type": "price_compare_lookback",
          "lhs": { "field": "close" },
          "rhs": { "aggregation": "max", "field": "high",
                   "lookback": 5, "exclude_current_bar": true },
          "operator": ">" }
    """
    lhs_spec = cond["lhs"]
    rhs_spec = cond["rhs"]

    lhs_field = lhs_spec.get("field", "close")
    if len(df) == 0:
        return False
    lhs_val = float(df[lhs_field].iloc[-1])

    rhs_field = rhs_spec.get("field", "high")
    lookback  = int(rhs_spec.get("lookback", 5))
    agg       = rhs_spec.get("aggregation", "max").lower()
    excl_cur  = rhs_spec.get("exclude_current_bar", True)

    if excl_cur:
        window = df[rhs_field].iloc[-(lookback + 1):-1]
    else:
        window = df[rhs_field].iloc[-lookback:]

    if len(window) == 0:
        return False

    if agg == "max":
        rhs_val = float(window.max())
    elif agg == "min":
        rhs_val = float(window.min())
    else:
        logger.warning("Unknown aggregation '%s'", agg)
        return False

    return _get_op(cond["operator"])(lhs_val, rhs_val)


# ---------------------------------------------------------------------------
# Base dispatch table (all standard condition types)
# ---------------------------------------------------------------------------

_BASE_EVALUATORS: Dict[str, Callable[[pd.DataFrame, dict], bool]] = {
    "indicator_compare":         eval_indicator_compare,
    "indicator_delta":           eval_indicator_delta,
    "indicator_range":           eval_indicator_range,
    "indicator_compare_offset":  eval_indicator_compare_offset,
    "retracement_range":         eval_retracement_range,
    "structure_higher_low":      eval_structure_higher_low,
    "volume_trend":              eval_volume_trend,
    "bar_count_range":           eval_bar_count_range,
    "price_compare_lookback":    eval_price_compare_lookback,
}


# ---------------------------------------------------------------------------
# CCS-specific evaluators
# ---------------------------------------------------------------------------

def eval_bollinger_squeeze(df: pd.DataFrame, cond: dict) -> bool:
    """
    Detect a Bollinger Band squeeze (volatility contraction).

    A squeeze occurs when the current Bollinger Bandwidth is below a fraction
    of its own moving average, indicating that price is compressing into a
    tight range before a potential breakout.

    Bandwidth = (Upper Band − Lower Band) / Middle Band

    Config keys:
        bb_length           — Bollinger Band period (default 20)
        bb_std              — Standard-deviation multiplier (default 2.0)
        bandwidth_sma_length — SMA period applied to the bandwidth series
                               (default 20)
        threshold           — Squeeze threshold; pass when
                              bandwidth < threshold × SMA(bandwidth)
                              (default 0.5)

    Example:
        { "type": "bollinger_squeeze",
          "bb_length": 20, "bb_std": 2.0,
          "bandwidth_sma_length": 20, "threshold": 0.5 }
    """
    bb_length   = int(cond.get("bb_length", 20))
    bb_std      = float(cond.get("bb_std", 2.0))
    bw_sma_len  = int(cond.get("bandwidth_sma_length", 20))
    threshold   = float(cond.get("threshold", 0.5))

    # Need enough bars for both the BB calculation and the SMA of bandwidth.
    min_bars = bb_length + bw_sma_len
    if len(df) < min_bars:
        return False

    # ── Precomputed fast-path ──────────────────────────────────────────
    bw_col     = f"BB_BW_{bb_length}_{bb_std}"
    bw_sma_col = f"BB_BW_SMA_{bb_length}_{bb_std}_{bw_sma_len}"
    if bw_col in df.columns and bw_sma_col in df.columns:
        cur_bw     = df[bw_col].iloc[-1]
        cur_bw_sma = df[bw_sma_col].iloc[-1]
        if pd.isna(cur_bw) or pd.isna(cur_bw_sma) or cur_bw_sma == 0:
            return False
        return bool(cur_bw < threshold * cur_bw_sma)

    # ── Legacy path: compute from scratch ──────────────────────────────
    bbands = ta.bbands(df["close"], length=bb_length, std=bb_std)
    if bbands is None or bbands.empty:
        return False

    # pandas_ta bbands returns columns: BBL_<len>_<std>, BBM_..., BBU_..., BBB_..., BBP_...
    # BBB = bandwidth (percentage), BBM = middle band.
    # We compute bandwidth manually for clarity and reliability across versions.
    upper_col = [c for c in bbands.columns if c.startswith("BBU_")]
    lower_col = [c for c in bbands.columns if c.startswith("BBL_")]
    mid_col   = [c for c in bbands.columns if c.startswith("BBM_")]

    if not (upper_col and lower_col and mid_col):
        return False

    upper  = bbands[upper_col[0]]
    lower  = bbands[lower_col[0]]
    middle = bbands[mid_col[0]]

    # Bandwidth = (upper - lower) / middle
    bandwidth = (upper - lower) / middle.replace(0, float("nan"))

    # SMA of bandwidth
    bw_sma = ta.sma(bandwidth, length=bw_sma_len)
    if bw_sma is None or bw_sma.empty:
        return False

    cur_bw     = bandwidth.iloc[-1]
    cur_bw_sma = bw_sma.iloc[-1]

    if pd.isna(cur_bw) or pd.isna(cur_bw_sma) or cur_bw_sma == 0:
        return False

    return bool(cur_bw < threshold * cur_bw_sma)


def eval_candle_pattern(df: pd.DataFrame, cond: dict) -> bool:
    """
    Check that the most recent candle matches a directional pattern with a
    minimum body-to-range ratio.

    For a *bullish* pattern:  close > open  AND  body ≥ ratio × range
    For a *bearish* pattern:  close < open  AND  body ≥ ratio × range

    Body  = |close − open|
    Range = high − low

    Config keys:
        direction      — "bullish" or "bearish" (default "bullish")
        min_body_ratio — minimum body / range ratio (default 0.6)

    Example:
        { "type": "candle_pattern",
          "direction": "bullish", "min_body_ratio": 0.6 }
    """
    direction = cond.get("direction", "bullish").lower()
    min_ratio = float(cond.get("min_body_ratio", 0.6))

    if len(df) < 1:
        return False

    o = float(df["open"].iloc[-1])
    h = float(df["high"].iloc[-1])
    l = float(df["low"].iloc[-1])
    c = float(df["close"].iloc[-1])

    body      = abs(c - o)
    full_range = h - l

    if full_range <= 0:
        return False

    # Check direction.
    if direction == "bullish" and c <= o:
        return False
    if direction == "bearish" and c >= o:
        return False

    return bool(body / full_range >= min_ratio)


def eval_stochastic_crossover(df: pd.DataFrame, cond: dict) -> bool:
    """
    Detect a Stochastic %K / %D crossover with an optional threshold gate.

    A *bullish* crossover ("above"):
        %K[-1] > %D[-1]  AND  %K[-2] ≤ %D[-2]  (cross just happened)
    with an optional cap:  %K[-1] < k_threshold  (not yet overbought)

    A *bearish* crossover ("below"):
        %K[-1] < %D[-1]  AND  %K[-2] ≥ %D[-2]
    with optional floor:   %K[-1] > k_threshold  (not yet oversold)

    Config keys:
        k_period        — %K look-back period (default 14)
        d_period        — %D smoothing period (default 3)
        smooth_k        — %K smoothing period (default 3)
        cross_direction — "above" or "below" (default "above")
        k_threshold     — threshold value for the %K gate (default 80)
        k_threshold_op  — operator for the %K gate ("<" or ">", default "<")

    Example:
        { "type": "stochastic_crossover",
          "k_period": 14, "d_period": 3, "smooth_k": 3,
          "cross_direction": "above",
          "k_threshold": 80, "k_threshold_op": "<" }
    """
    k_period  = int(cond.get("k_period", 14))
    d_period  = int(cond.get("d_period", 3))
    smooth_k  = int(cond.get("smooth_k", 3))
    cross_dir = cond.get("cross_direction", "above").lower()
    k_thresh  = float(cond.get("k_threshold", 80))
    k_op_str  = cond.get("k_threshold_op", "<")

    # Need enough bars for the stochastic calculation + 1 bar for cross detection.
    min_bars = k_period + d_period + smooth_k + 1
    if len(df) < min_bars:
        return False

    # ── Precomputed fast-path ──────────────────────────────────────────
    k_col_name = f"STOCHk_{k_period}_{d_period}_{smooth_k}"
    d_col_name = f"STOCHd_{k_period}_{d_period}_{smooth_k}"
    if k_col_name in df.columns and d_col_name in df.columns:
        k_now  = df[k_col_name].iloc[-1]
        d_now  = df[d_col_name].iloc[-1]
        k_prev = df[k_col_name].iloc[-2]
        d_prev = df[d_col_name].iloc[-2]

        if any(pd.isna(v) for v in (k_now, d_now, k_prev, d_prev)):
            return False

        # Check cross.
        if cross_dir == "above":
            crossed = (k_now > d_now) and (k_prev <= d_prev)
        elif cross_dir == "below":
            crossed = (k_now < d_now) and (k_prev >= d_prev)
        else:
            return False
        if not crossed:
            return False

        k_op = _get_op(k_op_str)
        return bool(k_op(k_now, k_thresh))

    # ── Legacy path: compute from scratch ──────────────────────────────
    stoch = ta.stoch(
        df["high"], df["low"], df["close"],
        k=k_period, d=d_period, smooth_k=smooth_k,
    )
    if stoch is None or stoch.empty:
        return False

    # pandas_ta stoch returns columns like STOCHk_14_3_3 and STOCHd_14_3_3.
    k_col = [c for c in stoch.columns if c.startswith("STOCHk")]
    d_col = [c for c in stoch.columns if c.startswith("STOCHd")]

    if not (k_col and d_col):
        return False

    k_series = stoch[k_col[0]]
    d_series = stoch[d_col[0]]

    k_now  = k_series.iloc[-1]
    d_now  = d_series.iloc[-1]
    k_prev = k_series.iloc[-2]
    d_prev = d_series.iloc[-2]

    if any(pd.isna(v) for v in (k_now, d_now, k_prev, d_prev)):
        return False

    # Check cross.
    if cross_dir == "above":
        crossed = (k_now > d_now) and (k_prev <= d_prev)
    elif cross_dir == "below":
        crossed = (k_now < d_now) and (k_prev >= d_prev)
    else:
        logger.warning("Unknown stochastic cross_direction '%s'", cross_dir)
        return False

    if not crossed:
        return False

    # Apply the %K threshold gate.
    k_op = _get_op(k_op_str)
    return bool(k_op(k_now, k_thresh))


def eval_vwap_compare(df: pd.DataFrame, cond: dict) -> bool:
    """
    Compare a price indicator against the session VWAP.

    The VWAP column must already exist in *df* (injected by the CCSEngine
    before condition evaluation).  If the column is missing the condition
    fails gracefully.

    Config keys:
        lhs      — indicator/value spec for the left-hand side
                   (default: { "indicator": "close" })
        operator — comparison operator string (default ">")

    Example:
        { "type": "vwap_compare",
          "lhs": { "indicator": "close" },
          "operator": ">" }
    """
    if "vwap" not in df.columns:
        logger.debug("vwap_compare: 'vwap' column not found in DataFrame")
        return False

    lhs_spec = cond.get("lhs", {"indicator": "close"})
    lhs_val  = _resolve_value(df, lhs_spec)
    vwap_val = df["vwap"].iloc[-1]

    if lhs_val is None or pd.isna(vwap_val):
        return False

    op_str = cond.get("operator", ">")
    return bool(_get_op(op_str)(lhs_val, float(vwap_val)))


def eval_price_above_previous_n_highs(df: pd.DataFrame, cond: dict) -> bool:
    """
    Check that the current bar's field exceeds the maximum high (or minimum
    low) of the previous N candles.

    Used for structure-break detection — e.g. "close above the high of the
    previous 2 candles".

    Config keys:
        field    — field to read from the current bar ("close", "high", etc.)
                   (default "close")
        lookback — number of *previous* bars to scan (default 2)
        operator — comparison operator (default ">")
        ref_field — field to aggregate over lookback bars (default "high")
        aggregation — "max" or "min" (default "max")

    Example (close > max(high of previous 2 candles)):
        { "type": "price_above_previous_n_highs",
          "field": "close", "lookback": 2, "operator": ">" }
    """
    field     = cond.get("field", "close")
    ref_field = cond.get("ref_field", "high")
    lookback  = int(cond.get("lookback", 2))
    op_str    = cond.get("operator", ">")
    agg       = cond.get("aggregation", "max").lower()

    # Need current bar + lookback prior bars.
    if len(df) < lookback + 1:
        return False

    current_val = float(df[field].iloc[-1])

    # Window of previous N bars (excludes current bar).
    window = df[ref_field].iloc[-(lookback + 1):-1]
    if len(window) == 0:
        return False

    if agg == "max":
        ref_val = float(window.max())
    elif agg == "min":
        ref_val = float(window.min())
    else:
        logger.warning("Unknown aggregation '%s'", agg)
        return False

    return bool(_get_op(op_str)(current_val, ref_val))


# ---------------------------------------------------------------------------
# CCS dispatch table
# ---------------------------------------------------------------------------

_CCS_EVALUATORS: Dict[str, Callable[[pd.DataFrame, dict], bool]] = {
    "bollinger_squeeze":             eval_bollinger_squeeze,
    "candle_pattern":                eval_candle_pattern,
    "stochastic_crossover":          eval_stochastic_crossover,
    "vwap_compare":                  eval_vwap_compare,
    "price_above_previous_n_highs":  eval_price_above_previous_n_highs,
}


def evaluate_ccs_condition(df: pd.DataFrame, cond: dict) -> bool:
    """
    Evaluate a single condition dict against the provided bar DataFrame.

    First checks the CCS-specific dispatch table.  If the condition type is
    not CCS-specific, falls back to the base evaluator table so that all
    standard condition types (indicator_compare, indicator_delta, etc.)
    remain usable in CCS configurations.

    Args:
        df:   Rolling bar history for the relevant timeframe.  Must contain
              at minimum columns: open, high, low, close, volume.  May also
              include a ``vwap`` column injected by the CCSEngine.
        cond: Condition spec dict from a CCS configuration layer.

    Returns:
        True if the condition passes, False otherwise.
    """
    ctype = cond.get("type", "")

    # Try CCS-specific evaluator first.
    evaluator = _CCS_EVALUATORS.get(ctype)
    if evaluator is None:
        # Fall back to the base evaluator table.
        evaluator = _BASE_EVALUATORS.get(ctype)
    if evaluator is None:
        logger.warning("Unknown CCS condition type '%s' — treated as False", ctype)
        return False

    try:
        return evaluator(df, cond)
    except Exception as exc:
        logger.debug("CCS condition '%s' evaluation error: %s", cond.get("id", ctype), exc)
        return False
