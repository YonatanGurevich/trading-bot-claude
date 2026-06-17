"""
indicator_precomputer.py — Full-series indicator precomputation for backtesting.

Instead of recomputing indicators from scratch on every 15m bar (which
involves building a 120-row DataFrame and running 6+ pandas_ta calls
~390K times per ticker), this module computes all indicators **once**
over the entire bar series before simulation starts.

Strategy engines then look up precomputed slices by integer index,
turning an O(N × W × I) cost into O(N_bars × I) for the precomputation
plus O(1) per lookup during simulation.

The indicator superset covers all four hardcoded strategies:
  • Bullish Confluence
  • Bearish Confluence
  • Higher Lows Consolidation Breakout
  • Lower Highs Consolidation Breakdown

CCS (Conviction Cascade Strategy) is also supported via config-driven
precomputation: ``scan_ccs_configs()`` parses the JSON config(s) to
enumerate all required indicators per timeframe, then ``precompute_ccs()``
computes them in a single vectorised pass.

Other config-driven strategies that compute indicators dynamically are not handled here.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import timezone
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd
import pandas_ta as ta  # noqa: F401

try:
    from zoneinfo import ZoneInfo
except ImportError:  # Python < 3.9 fallback
    from backports.zoneinfo import ZoneInfo  # type: ignore[no-redef]

from src.core.models import Bar

logger = logging.getLogger(__name__)

# ── Indicator parameters (must match the constants in all strategy engines) ───
_EMA_FAST   = 10
_EMA_MED    = 21
_EMA_SLOW   = 50
_SMA_TREND  = 200
_RSI_LENGTH = 14
_MACD_FAST  = 12
_MACD_SLOW  = 26
_MACD_SIGNAL = 9
_ATR_LENGTH = 14
_VOL_SMA    = 20
_ADX_LENGTH = 14
_BB_PERIOD  = 20
_BB_STD     = 2.0


# ─────────────────────────────────────────────────────────────────────────────
# DataFrame builder (mirrors StrategyEngine._build_df)
# ─────────────────────────────────────────────────────────────────────────────

def _bars_to_df(bars: List[Bar], include_volume: bool = True) -> pd.DataFrame:
    """
    Convert a list of Bar objects into a pandas DataFrame.

    Args:
        bars:           List of Bar objects (oldest first).
        include_volume: Whether to include the volume column.

    Returns:
        DataFrame with columns: open, high, low, close[, volume].
        Integer RangeIndex (0, 1, 2, …).
    """
    n = len(bars)
    opens  = np.empty(n, dtype=np.float64)
    highs  = np.empty(n, dtype=np.float64)
    lows   = np.empty(n, dtype=np.float64)
    closes = np.empty(n, dtype=np.float64)

    if include_volume:
        vols = np.empty(n, dtype=np.float64)
        for i, b in enumerate(bars):
            opens[i]  = b.open
            highs[i]  = b.high
            lows[i]   = b.low
            closes[i] = b.close
            vols[i]   = b.volume
        return pd.DataFrame({
            "open": opens, "high": highs, "low": lows,
            "close": closes, "volume": vols,
        })

    for i, b in enumerate(bars):
        opens[i]  = b.open
        highs[i]  = b.high
        lows[i]   = b.low
        closes[i] = b.close
    return pd.DataFrame({
        "open": opens, "high": highs, "low": lows, "close": closes,
    })


# ─────────────────────────────────────────────────────────────────────────────
# IndicatorPrecomputer — one-shot full-series computation
# ─────────────────────────────────────────────────────────────────────────────

class IndicatorPrecomputer:
    """
    Static methods that compute the *superset* of all indicators needed
    by the four hardcoded strategy engines, in a single vectorised pass
    over the full bar series.
    """

    @staticmethod
    def precompute_15m(bars: List[Bar]) -> pd.DataFrame:
        """
        Full-series 15m indicators (union of confluence + consolidation engines
        and the swing-trade scanner).

        Columns appended:
            EMA_10, EMA_20, EMA_21, RSI_14, MACDh_12_26_9 (+ MACD/MACDs),
            ATRr_14, BBL/BBM/BBU/BBB (Bollinger Bands), vol_sma

        EMA_20 is included so the cup-and-handle pattern detector (which
        defaults to ``ema_support_period=20``) works on this timeframe out
        of the box.
        """
        df = _bars_to_df(bars, include_volume=True)
        df.ta.ema(length=_EMA_FAST, append=True)
        df.ta.ema(length=20, append=True)          # EMA_20 — cup-and-handle support
        df.ta.ema(length=_EMA_MED, append=True)
        df.ta.rsi(length=_RSI_LENGTH, append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        df.ta.atr(length=_ATR_LENGTH, append=True)
        df.ta.bbands(length=_BB_PERIOD, std=_BB_STD, append=True)
        df["vol_sma"] = df["volume"].rolling(_VOL_SMA).mean()
        logger.debug("Precomputed 15m indicators: %d rows, %d columns", len(df), len(df.columns))
        return df

    @staticmethod
    def precompute_1h(bars: List[Bar]) -> pd.DataFrame:
        """
        Full-series 1H indicators (union of confluence + consolidation engines
        and the swing-trade scanner).

        Columns appended:
            EMA_10, EMA_20, EMA_21, EMA_50, RSI_14, MACDh_12_26_9,
            ADX_14, BBL/BBM/BBU/BBB, vol_sma

        EMA_20 is included so the cup-and-handle pattern detector (which
        defaults to ``ema_support_period=20``) works on this timeframe out
        of the box.
        """
        df = _bars_to_df(bars, include_volume=True)
        df.ta.ema(length=_EMA_FAST, append=True)
        df.ta.ema(length=20, append=True)          # EMA_20 — cup-and-handle support
        df.ta.ema(length=_EMA_MED, append=True)
        df.ta.ema(length=_EMA_SLOW, append=True)
        df.ta.rsi(length=_RSI_LENGTH, append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        df.ta.adx(length=_ADX_LENGTH, append=True)
        df.ta.bbands(length=_BB_PERIOD, std=_BB_STD, append=True)
        df["vol_sma"] = df["volume"].rolling(_VOL_SMA).mean()
        logger.debug("Precomputed 1H indicators: %d rows, %d columns", len(df), len(df.columns))
        return df

    @staticmethod
    def precompute_daily(bars: List[Bar]) -> pd.DataFrame:
        """
        Full-series daily indicators (union of confluence + consolidation engines
        and the swing-trade scanner).

        Columns appended:
            EMA_10, EMA_20, EMA_50, SMA_200, RSI_14, MACDh_12_26_9, OBV, ADX_14

        EMA_10 and EMA_20 are used by the swing-trade scanner (cup-and-handle
        detector) as dynamic support during handle consolidation.
        """
        df = _bars_to_df(bars, include_volume=True)
        df.ta.ema(length=_EMA_FAST, append=True)   # EMA_10 — swing-scanner support
        df.ta.ema(length=20, append=True)          # EMA_20 — swing-scanner support
        df.ta.ema(length=_EMA_SLOW, append=True)
        df.ta.sma(length=_SMA_TREND, append=True)
        df.ta.rsi(length=_RSI_LENGTH, append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        df.ta.obv(append=True)
        df.ta.adx(length=_ADX_LENGTH, append=True)
        logger.debug("Precomputed daily indicators: %d rows, %d columns", len(df), len(df.columns))
        return df

    @staticmethod
    def precompute_5m(bars: List[Bar]) -> pd.DataFrame:
        """
        Full-series 5-minute indicators for the ``confluence_5m`` trigger layer
        and the swing-trade scanner on a 5m timeframe.

        Columns appended:
            EMA_10, EMA_20, EMA_21, RSI_14, MACDh_12_26_9 (+ MACD/MACDs),
            ATRr_14, BBL/BBM/BBU/BBB (Bollinger Bands), vol_sma

        EMA_20 is included so the cup-and-handle pattern detector (which
        defaults to ``ema_support_period=20``) works on this timeframe out
        of the box.
        """
        df = _bars_to_df(bars, include_volume=True)
        df.ta.ema(length=_EMA_FAST, append=True)
        df.ta.ema(length=20, append=True)          # EMA_20 — cup-and-handle support
        df.ta.ema(length=_EMA_MED, append=True)
        df.ta.rsi(length=_RSI_LENGTH, append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        df.ta.atr(length=_ATR_LENGTH, append=True)
        df.ta.bbands(length=_BB_PERIOD, std=_BB_STD, append=True)
        df["vol_sma"] = df["volume"].rolling(_VOL_SMA).mean()
        logger.debug("Precomputed 5m indicators: %d rows, %d columns", len(df), len(df.columns))
        return df

    @staticmethod
    def precompute_ccs(bars: List[Bar], specs: List["CCSIndicatorSpec"]) -> pd.DataFrame:
        """
        Compute all indicators specified in *specs* over the full bar series.

        This is the CCS equivalent of ``precompute_15m()`` et al., but driven
        by config-parsed specs rather than a hardcoded indicator set.

        Args:
            bars:  Full bar series for one ticker/timeframe (oldest first).
            specs: List of ``CCSIndicatorSpec`` describing each indicator to
                   compute, as returned by ``scan_ccs_configs()``.

        Returns:
            DataFrame with OHLCV columns plus all requested indicator columns.
        """
        df = _bars_to_df(bars, include_volume=True)

        # Track which columns we've already added to avoid duplicate computation.
        added: Set[str] = set(df.columns)

        for spec in specs:
            if spec.name == "ema":
                col = f"EMA_{spec.length}"
                if col not in added:
                    src = spec.source if spec.source != "close" else "close"
                    df.ta.ema(close=df[src], length=spec.length, append=True)
                    added.add(col)

            elif spec.name == "sma":
                if spec.source != "close":
                    col = f"SMA_VOL_{spec.length}"
                    if col not in added:
                        result = ta.sma(df[spec.source], length=spec.length)
                        if result is not None:
                            df[col] = result
                        added.add(col)
                else:
                    col = f"SMA_{spec.length}"
                    if col not in added:
                        df.ta.sma(length=spec.length, append=True)
                        added.add(col)

            elif spec.name == "rsi":
                col = f"RSI_{spec.length}"
                if col not in added:
                    df.ta.rsi(length=spec.length, append=True)
                    added.add(col)

            elif spec.name == "atr":
                col = f"ATRr_{spec.length}"
                if col not in added:
                    df.ta.atr(length=spec.length, append=True)
                    added.add(col)

            elif spec.name == "macd":
                fast = spec.extra.get("fast", 12)
                slow = spec.extra.get("slow", 26)
                signal = spec.extra.get("signal", 9)
                col = f"MACDh_{fast}_{slow}_{signal}"
                if col not in added:
                    df.ta.macd(fast=fast, slow=slow, signal=signal, append=True)
                    added.add(col)

            elif spec.name == "obv":
                col = "OBV"
                if col not in added:
                    df.ta.obv(append=True)
                    added.add(col)

            elif spec.name == "bbands":
                bb_len = spec.length
                bb_std = spec.extra.get("std", 2.0)
                # pandas_ta names BBands columns as BBU_{len}_{std}_{std}.
                bb_tag = f"BBU_{bb_len}_{bb_std}"
                if bb_tag not in added:
                    df.ta.bbands(length=bb_len, std=bb_std, append=True)
                    added.add(bb_tag)

                # Discover the actual column names produced by pandas_ta.
                upper_col = next((c for c in df.columns if c.startswith(f"BBU_{bb_len}_{bb_std}")), None)
                lower_col = next((c for c in df.columns if c.startswith(f"BBL_{bb_len}_{bb_std}")), None)
                mid_col   = next((c for c in df.columns if c.startswith(f"BBM_{bb_len}_{bb_std}")), None)

                # Compute bandwidth and SMA of bandwidth for bollinger_squeeze.
                bw_sma_len = spec.extra.get("bw_sma_len")
                bw_col     = f"BB_BW_{bb_len}_{bb_std}"

                if bw_col not in added and all(c is not None for c in [upper_col, lower_col, mid_col]):
                    mid_safe = df[mid_col].replace(0, float("nan"))
                    df[bw_col] = (df[upper_col] - df[lower_col]) / mid_safe
                    added.add(bw_col)

                    if bw_sma_len is not None:
                        bw_sma_col = f"BB_BW_SMA_{bb_len}_{bb_std}_{bw_sma_len}"
                        if bw_sma_col not in added:
                            bw_sma = ta.sma(df[bw_col], length=bw_sma_len)
                            if bw_sma is not None:
                                df[bw_sma_col] = bw_sma
                            added.add(bw_sma_col)

            elif spec.name == "stoch":
                k_period = spec.extra.get("k", 14)
                d_period = spec.extra.get("d", 3)
                smooth_k = spec.extra.get("smooth_k", 3)
                k_col = f"STOCHk_{k_period}_{d_period}_{smooth_k}"
                if k_col not in added:
                    stoch_df = ta.stoch(
                        df["high"], df["low"], df["close"],
                        k=k_period, d=d_period, smooth_k=smooth_k,
                    )
                    if stoch_df is not None and not stoch_df.empty:
                        for c in stoch_df.columns:
                            df[c] = stoch_df[c]
                    added.add(k_col)

        logger.debug(
            "Precomputed CCS indicators: %d rows, %d columns",
            len(df), len(df.columns),
        )
        return df

    @staticmethod
    def precompute_session_vwap(bars: List[Bar]) -> pd.Series:
        """
        Precompute session VWAP over the full 5m bar series.

        Replicates the exact logic of ``CCSEngine._update_vwap()`` — cumulative
        typical_price × volume / cumulative volume, resetting at each new
        trading-day boundary (by Eastern Time date).

        Args:
            bars: Full 5m bar series (oldest first).

        Returns:
            pd.Series of VWAP values, one per bar, aligned by integer index.
        """
        _ET = ZoneInfo("America/New_York")
        _UTC = timezone.utc

        n = len(bars)
        vwap_arr = np.empty(n, dtype=np.float64)

        cum_tpv = 0.0
        cum_vol = 0.0
        prev_date = None

        for i, bar in enumerate(bars):
            bar_et = bar.timestamp.replace(tzinfo=_UTC).astimezone(_ET)
            bar_date = bar_et.date()

            if bar_date != prev_date:
                cum_tpv = 0.0
                cum_vol = 0.0
                prev_date = bar_date

            tp = (bar.high + bar.low + bar.close) / 3.0
            cum_tpv += tp * bar.volume
            cum_vol += bar.volume

            vwap_arr[i] = cum_tpv / cum_vol if cum_vol > 0 else bar.close

        return pd.Series(vwap_arr, name="vwap")

    @staticmethod
    def precompute_spy_daily(bars: List[Bar]) -> pd.DataFrame:
        """
        Full-series SPY daily indicators.

        Columns appended:
            EMA_50, RSI_14, MACDh_12_26_9
        """
        df = _bars_to_df(bars, include_volume=False)
        df.ta.ema(length=_EMA_SLOW, append=True)
        df.ta.rsi(length=_RSI_LENGTH, append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        logger.debug("Precomputed SPY daily indicators: %d rows, %d columns", len(df), len(df.columns))
        return df


# ─────────────────────────────────────────────────────────────────────────────
# PrecomputedIndicatorStore — holds results, provides fast slice lookups
# ─────────────────────────────────────────────────────────────────────────────

class PrecomputedIndicatorStore:
    """
    In-memory container for precomputed indicator DataFrames.

    Each DataFrame is indexed by integer position (matching the order bars
    were fed into the precomputer).  Strategy engines track their current
    bar index per timeframe and request slices via ``get_slice()``.

    This replaces per-bar DataFrame construction + pandas_ta calls with
    a single O(1) iloc slice into the precomputed full-series DataFrame.
    """

    def __init__(self) -> None:
        # ticker → timeframe → pd.DataFrame (full series with indicators)
        self._data: Dict[str, Dict[str, pd.DataFrame]] = {}
        # SPY daily is shared across all tickers
        self._spy_daily: Optional[pd.DataFrame] = None

    # ── Mutators ─────────────────────────────────────────────────────────────

    def add(self, ticker: str, timeframe: str, df: pd.DataFrame) -> None:
        """Register a precomputed indicator DataFrame for a ticker/timeframe."""
        if ticker not in self._data:
            self._data[ticker] = {}
        self._data[ticker][timeframe] = df
        logger.debug(
            "Store: added %s/%s — %d rows, %d cols",
            ticker, timeframe, len(df), len(df.columns),
        )

    def set_spy_daily(self, df: pd.DataFrame) -> None:
        """Register the precomputed SPY daily indicator DataFrame."""
        self._spy_daily = df
        logger.debug("Store: added SPY/daily — %d rows, %d cols", len(df), len(df.columns))

    # ── Lookups ──────────────────────────────────────────────────────────────

    def get_slice(
        self,
        ticker: str,
        timeframe: str,
        end_idx: int,
        n_bars: int,
    ) -> Optional[pd.DataFrame]:
        """
        Return a DataFrame slice ending at ``end_idx`` (inclusive) with
        up to ``n_bars`` rows.

        The returned slice has a *reset* integer index (0, 1, 2, …) so
        that ``df.iloc[-1]`` always refers to the most recent bar — exactly
        matching the access pattern used by the layer check methods.

        Args:
            ticker:    Stock symbol (e.g. "AAPL").
            timeframe: One of "15m", "1h", "daily".
            end_idx:   Integer position of the current bar in the full series.
            n_bars:    Maximum number of rows to return (window size).

        Returns:
            DataFrame slice with indicator columns, or None if no data
            is available for the requested ticker/timeframe.
        """
        tf_data = self._data.get(ticker)
        if tf_data is None:
            return None
        full_df = tf_data.get(timeframe)
        if full_df is None:
            return None

        start_idx = max(0, end_idx - n_bars + 1)
        sliced = full_df.iloc[start_idx : end_idx + 1]
        # Reset index so iloc[-1] maps to the current bar.
        return sliced.reset_index(drop=True)

    def get_spy_slice(self, end_idx: int, n_bars: int) -> Optional[pd.DataFrame]:
        """
        Return a slice of the precomputed SPY daily indicators.

        Same semantics as ``get_slice()`` but uses the shared SPY DataFrame.
        """
        if self._spy_daily is None:
            return None
        start_idx = max(0, end_idx - n_bars + 1)
        sliced = self._spy_daily.iloc[start_idx : end_idx + 1]
        return sliced.reset_index(drop=True)

    # ── Diagnostics ──────────────────────────────────────────────────────────

    def summary(self) -> str:
        """Return a human-readable summary of stored DataFrames."""
        lines = []
        for ticker in sorted(self._data):
            for tf in sorted(self._data[ticker]):
                df = self._data[ticker][tf]
                lines.append(f"  {ticker}/{tf}: {len(df)} rows, {len(df.columns)} cols")
        if self._spy_daily is not None:
            lines.append(f"  SPY/daily: {len(self._spy_daily)} rows, {len(self._spy_daily.columns)} cols")
        return "\n".join(lines) if lines else "  (empty)"


# ─────────────────────────────────────────────────────────────────────────────
# CCSIndicatorSpec — describes a single indicator to precompute
# ─────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class CCSIndicatorSpec:
    """
    Describes a single indicator that must be precomputed for CCS.

    Attributes:
        name:   Indicator type: "ema", "sma", "rsi", "atr", "macd", "obv",
                "bbands", "stoch".
        length: Primary length parameter (e.g. 200 for EMA(200)).
        extra:  Additional keyword parameters (e.g. ``{"std": 2.0}`` for BBands,
                ``{"k": 14, "d": 3, "smooth_k": 3}`` for Stochastic).
        source: Price column to operate on (default ``"close"``).
    """
    name:   str
    length: int   = 0
    extra:  dict  = field(default_factory=dict)
    source: str   = "close"

    def __hash__(self) -> int:
        # Make extra hashable via sorted tuple of items.
        return hash((self.name, self.length, tuple(sorted(self.extra.items())), self.source))


# ─────────────────────────────────────────────────────────────────────────────
# CCS config scanner — enumerates all indicators needed per timeframe
# ─────────────────────────────────────────────────────────────────────────────

# Timeframe alias normalisation (same mapping used by CCSEngine).
_TF_ALIASES: Dict[str, str] = {
    "daily": "daily", "1d": "daily",
    "h1": "1h", "1h": "1h",
    "m15": "15m", "15m": "15m",
    "m5": "5m", "5m": "5m",
}


def _extract_indicator_spec(spec: dict) -> Optional[CCSIndicatorSpec]:
    """
    Convert an indicator reference from a CCS condition into a
    ``CCSIndicatorSpec``.  Returns None for raw OHLCV fields and literal
    values (no precomputation needed).
    """
    if "value" in spec:
        return None
    ind = spec.get("indicator", "").lower()
    if ind in ("close", "open", "high", "low", "volume"):
        return None
    length = int(spec.get("length", 14))
    source = spec.get("source", "close")

    if ind == "ema":
        return CCSIndicatorSpec(name="ema", length=length, source=source)
    elif ind == "sma":
        return CCSIndicatorSpec(name="sma", length=length, source=source)
    elif ind == "rsi":
        return CCSIndicatorSpec(name="rsi", length=length)
    elif ind == "atr":
        return CCSIndicatorSpec(name="atr", length=length)
    elif ind == "macd_hist":
        return CCSIndicatorSpec(name="macd", length=0, extra={"fast": 12, "slow": 26, "signal": 9})
    elif ind == "obv":
        return CCSIndicatorSpec(name="obv")
    else:
        logger.debug("CCS scanner: unknown indicator '%s' — skipped", ind)
        return None


def _scan_condition(cond: dict) -> List[CCSIndicatorSpec]:
    """
    Extract indicator specs from a single CCS condition.

    Returns:
        List of CCSIndicatorSpec objects needed by this condition.
    """
    ctype = cond.get("type", "")
    specs: List[CCSIndicatorSpec] = []

    if ctype in ("indicator_compare",):
        for key in ("lhs", "rhs"):
            sub = cond.get(key, {})
            s = _extract_indicator_spec(sub)
            if s is not None:
                specs.append(s)

    elif ctype in ("indicator_delta", "indicator_range"):
        sub = cond.get("indicator", {})
        s = _extract_indicator_spec(sub)
        if s is not None:
            specs.append(s)

    elif ctype == "indicator_compare_offset":
        for key in ("lhs", "rhs"):
            sub = cond.get(key, {})
            s = _extract_indicator_spec(sub)
            if s is not None:
                specs.append(s)

    elif ctype == "bollinger_squeeze":
        bb_len = int(cond.get("bb_length", 20))
        bb_std = float(cond.get("bb_std", 2.0))
        bw_sma_len = int(cond.get("bandwidth_sma_length", 20))
        specs.append(CCSIndicatorSpec(
            name="bbands", length=bb_len,
            extra={"std": bb_std, "bw_sma_len": bw_sma_len},
        ))

    elif ctype == "stochastic_crossover":
        k_period = int(cond.get("k_period", 14))
        d_period = int(cond.get("d_period", 3))
        smooth_k = int(cond.get("smooth_k", 3))
        specs.append(CCSIndicatorSpec(
            name="stoch", length=0,
            extra={"k": k_period, "d": d_period, "smooth_k": smooth_k},
        ))

    elif ctype == "vwap_compare":
        # VWAP itself is handled separately; extract the lhs indicator if any.
        lhs = cond.get("lhs", {})
        s = _extract_indicator_spec(lhs)
        if s is not None:
            specs.append(s)

    # Condition types that only use raw OHLCV (candle_pattern,
    # price_above_previous_n_highs, structure_higher_low, retracement_range,
    # volume_trend, bar_count_range, price_compare_lookback) need no
    # indicator precomputation.

    return specs


def scan_ccs_configs(configs: List[dict]) -> Dict[str, List[CCSIndicatorSpec]]:
    """
    Parse one or more CCS configuration dicts and return the full set of
    indicators that must be precomputed, keyed by canonical timeframe.

    The scanner walks every layer and condition in each config, extracting
    indicator requirements.  It also inspects the ``emergency_exit`` and
    ``risk.stop_loss`` sections.  ATR(14) is always added to the ``"5m"``
    set (needed by the volatility filter in ``CCSEngine.process_5m()``).

    Args:
        configs: List of CCS config dicts (one per JSON file).

    Returns:
        Dict mapping canonical timeframe (``"daily"``, ``"1h"``, ``"15m"``,
        ``"5m"``) to a deduplicated list of ``CCSIndicatorSpec`` objects.
    """
    # Collect as sets first for deduplication.
    tf_specs: Dict[str, Set[CCSIndicatorSpec]] = {}

    for cfg in configs:
        for layer in cfg.get("layers", []):
            raw_tf = layer.get("timeframe", "m5")
            tf = _TF_ALIASES.get(raw_tf, raw_tf)

            if tf not in tf_specs:
                tf_specs[tf] = set()

            for cond in layer.get("conditions", []):
                cond_specs = _scan_condition(cond)
                tf_specs[tf].update(cond_specs)

        # Emergency exit — EMA on the specified timeframe (usually 1h).
        emerg = cfg.get("emergency_exit")
        if emerg:
            emerg_tf = _TF_ALIASES.get(emerg.get("timeframe", "h1"), "1h")
            emerg_ind = emerg.get("indicator", "ema")
            emerg_len = int(emerg.get("length", 21))
            if emerg_ind == "ema":
                tf_specs.setdefault(emerg_tf, set()).add(
                    CCSIndicatorSpec(name="ema", length=emerg_len)
                )

        # Stop-loss components — ATR on the specified timeframe.
        sl_cfg = cfg.get("risk", {}).get("stop_loss", {})
        components = sl_cfg.get("components", [sl_cfg] if sl_cfg.get("type") else [])
        for comp in components:
            ctype = comp.get("type", "")
            if ctype in ("trigger_low_atr", "atr_offset"):
                comp_tf = _TF_ALIASES.get(comp.get("timeframe", "m5"), "5m")
                comp_len = int(comp.get("length", 14))
                tf_specs.setdefault(comp_tf, set()).add(
                    CCSIndicatorSpec(name="atr", length=comp_len)
                )

    # Always add ATR(14) to 5m for the volatility filter.
    tf_specs.setdefault("5m", set()).add(CCSIndicatorSpec(name="atr", length=14))

    # Convert sets to sorted lists for deterministic ordering.
    return {tf: sorted(specs, key=lambda s: (s.name, s.length))
            for tf, specs in tf_specs.items()}
