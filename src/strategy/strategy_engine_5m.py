"""
strategy_engine_5m.py — Extreme Bullish Confluence strategy with 5-minute trigger.

Identical to the ``StrategyEngine`` (15m trigger) in every respect except
the final trigger layer, which fires on a **5-minute** bar instead of a
15-minute bar.  Layers 1–3 (daily bias, SPY filter, 1H confirmation) and all
trade parameter rules are unchanged.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STRATEGY — Extreme Bullish Confluence (5m Trigger)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

LAYER 1 — Daily bias (ALL five must pass):
  ① close > SMA(200)               — long-term uptrend
  ② EMA(50) rising today vs. yesterday — intermediate trend intact
  ③ RSI(14) > 50                   — daily momentum positive
  ④ MACD histogram > 0             — daily momentum accelerating
  ⑤ OBV rising over last 3 bars    — institutional accumulation

LAYER 2 — 1-Hour confirmation (≥ 4 of 6 must pass):
  ① close > EMA(50)                — intermediate bullish
  ② RSI(14) between 40 – 60       — healthy pullback, not exhausted
  ③ MACD histogram > 0             — hourly momentum positive
  ④ EMA(10) > EMA(21)             — short-term bullish alignment
  ⑤ bar is bullish (close > open) — buying pressure
  ⑥ volume > 1.5 × 20-bar vol SMA — above-average participation

LAYER 3 — 5-Minute trigger (≥4 of 7 must pass):
  ① close > EMA(10)               — price above fast trend line
  ② close > EMA(21)               — price above slow trend line
  ③ RSI(14) between 45 – 70      — momentum positive, not overbought
  ④ MACD histogram > 0            — 5m momentum bullish
  ⑤ volume > 1.2 × 20-bar vol SMA — above-average volume on trigger bar
  ⑥ bar is bullish (close > open) — buying pressure on trigger bar
  ⑦ close > consolidation high    — breakout above prev 5-bar high range

SPY FILTER (ALL three must pass — applied when SPY data is available):
  ① SPY daily close > EMA(50)
  ② SPY daily RSI(14) > 50
  ③ SPY daily MACD histogram > 0

TRADE PARAMETERS:
  Entry      = close of the 5m trigger bar + $0.02 slippage
  Stop-Loss  = highest of:
                  entry − 1.0 × ATR(14) on 5m
                  20-bar swing low on 5m  (lowest low of last 20 bars)
                  1H EMA(50) − 0.3 × ATR(14) on 5m
               (the highest candidate is the tightest stop → least risk)
  Take-Profit = entry + 3.0 × (entry − stop_loss)    ← fixed 1:3 R:R
  Cooldown    = 15 bars (5m) after any signal  (≈ 75 min, same as 5 × 15m)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Indicator library: pandas-ta 0.4.x (requires Python ≥ 3.12)
"""

from __future__ import annotations

import logging
from collections import deque
import numpy as np

from typing import Deque, Dict, List, Optional

import pandas as pd
import pandas_ta as ta  # noqa: F401 — registers the .ta accessor on DataFrame

from src.core.models import Bar, EntrySignal, SetupPattern, StrategyState
from src.core.indicator_precomputer import PrecomputedIndicatorStore
from src.strategy.base import StrategyBase

logger = logging.getLogger(__name__)

# ── Trading-decisions logger (separate file, active only with --log-trading-decisions)
_td = logging.getLogger("trading_decisions")
_b = lambda x: "T" if x else "F"  # noqa: E731 — compact bool formatter for td log
from src.core.trading_decisions_logger import fmt_bar_ts as _fmt_bar_ts


# ─────────────────────────────────────────────────────────────────────────────
# Indicator parameters (shared across timeframes)
# ─────────────────────────────────────────────────────────────────────────────

_EMA_FAST:      int   = 10     # Fast EMA period (5m and 1H)
_EMA_MED:       int   = 21     # Medium EMA period (5m and 1H)
_EMA_SLOW:      int   = 50     # Slow EMA period (1H and daily)
_SMA_TREND:     int   = 200    # Long-term trend filter (daily)
_RSI_LENGTH:    int   = 14
_MACD_FAST:     int   = 12
_MACD_SLOW:     int   = 26
_MACD_SIGNAL:   int   = 9
_ATR_LENGTH:    int   = 14
_VOL_SMA:       int   = 20     # Volume rolling average period
_OBV_LOOKBACK:  int   = 3      # Bars for OBV trend check (daily)

# 5m entry conditions (identical thresholds to 15m trigger)
_RSI_5M_LOW:    float = 45.0
_RSI_5M_HIGH:   float = 70.0
_VOL_MULT_5M:   float = 1.2    # Volume must exceed SMA × this
_CONSOL_BARS:   int   = 5      # Consolidation-high look-back (5m bars = 25 min)
_SWING_BARS:    int   = 20     # Swing-low look-back for SL (5m bars = 100 min)

# 1H confirmation conditions
_RSI_1H_LOW:    float = 40.0
_RSI_1H_HIGH:   float = 60.0
_VOL_MULT_1H:   float = 1.5
_H1_MIN_SCORE:  int   = 4      # Required number of 1H conditions (of 6)

# SL construction
_ATR_SL_MULT:   float = 1.0    # SL candidate: entry − ATR × this
_EMA_SL_BUFF:   float = 0.3    # 1H EMA50 SL buffer: ema50_1h − ATR × this

# Misc
# 15 bars × 5m = 75 minutes — same wall-clock cooldown as 5 × 15m.
_COOLDOWN_BARS: int   = 15

# Minimum bars required per timeframe before indicators are reliable.
# MACD slow (26) + signal (9) = 35 is the binding constraint for 5m.
# SMA(200) is the binding constraint for daily.
_MIN_BARS_5M:     int = _MACD_SLOW + _MACD_SIGNAL + 5   # ≈ 40
_MIN_BARS_1H:     int = _EMA_SLOW + 5                   # ≈ 55
_MIN_BARS_DAILY:  int = _SMA_TREND + 10                 # ≈ 210
_MIN_BARS_SPY:    int = _EMA_SLOW + 5                   # ≈ 55

# 5m rolling buffer size: 360 bars ≈ 30 hours of trading data
# (same rolling-window depth as 120 × 15m bars)
_BUF_5M_MAXLEN: int   = 360


# ─────────────────────────────────────────────────────────────────────────────
# StrategyEngine5Min
# ─────────────────────────────────────────────────────────────────────────────

class StrategyEngine5Min(StrategyBase):
    """
    Evaluates the "Extreme Bullish Confluence" strategy using a 5-minute
    trigger layer instead of the standard 15-minute trigger.

    Layers 1 (daily bias), SPY filter, and Layer 2 (1H confirmation) are
    identical to ``StrategyEngine``.  Only the trigger layer fires on 5m
    bars, giving 3× more opportunities per session to catch intraday
    momentum setups that satisfy the higher-timeframe filters.

    The Backtester drives the engine by:
      1. Calling update_daily(bar)    for each new daily bar (in order).
      2. Calling update_spy_daily(bar) for each new SPY daily bar (in order).
      3. Calling update_1h(bar)       for each new 1H bar (in order).
      4. Calling process_5m(bar)      for each 5m bar, which returns a signal
         if the configured minimum conditions per layer are all satisfied.

    The engine must receive every bar — even while a position is open — so
    rolling indicator histories stay continuous.  The Backtester ignores
    returned signals while already holding a trade.

    Condition thresholds (sweep-friendly):
      The four ``min_*_score`` parameters control how many conditions must
      pass in each layer.  Set them to the layer's maximum to require all
      conditions (strictest).  Set to 1 for the most permissive filter.

      Layer maxima:  daily=5, 1h=6, 5m=7, spy=3

    Args:
        ticker:          Ticker symbol (used in log messages and signals).
        min_daily_score: Minimum daily conditions that must pass (default 5).
        min_1h_score:    Minimum 1H conditions that must pass (default 4).
        min_5m_score:    Minimum 5m conditions that must pass (default 4).
        min_spy_score:   Minimum SPY conditions that must pass (default 3).
        cooldown_bars:   5m bars to skip after a signal fires (default 15,
                         equivalent to ~75 minutes — same wall-clock as
                         5 × 15m in the standard strategy).
    """

    name = "confluence_5m"

    def __init__(
        self,
        ticker:          str,
        min_daily_score:  int  = 5,   # all 5 daily conditions
        min_1h_score:     int  = 4,   # 4 of 6 hourly conditions
        min_5m_score:     int  = 4,   # 4 of 7 trigger conditions
        min_spy_score:    int  = 3,   # all 3 SPY conditions
        cooldown_bars:    int  = _COOLDOWN_BARS,
        track_scores:     bool = True,
        # When True (live mode), all four layers are evaluated unconditionally
        # every bar so _last_scores stays current for the dashboard.
        # When False (backtest mode), early-exit logic is used for speed.
        confluence_step5: bool = False,
        # When True, signals that also satisfy Step 5 thresholds (daily≥5,
        # 1h≥5, 5m≥5) carry a 1.5× risk_multiplier for larger position sizing.
        indicator_store: Optional[PrecomputedIndicatorStore] = None,
        # When provided (backtest mode), indicators are looked up from the
        # precomputed full-series DataFrames instead of recomputed per bar.
    ) -> None:
        self.ticker           = ticker
        self.min_daily_score  = min_daily_score
        self.min_1h_score     = min_1h_score
        self.min_5m_score     = min_5m_score
        self.min_spy_score    = min_spy_score
        self.cooldown_bars    = cooldown_bars
        self.track_scores     = track_scores
        self.confluence_step5 = confluence_step5

        # ── Precomputed indicator store (backtest optimisation) ───────────────
        # When set, get_slice() replaces _build_df + _compute_*_indicators().
        self._indicator_store: Optional[PrecomputedIndicatorStore] = indicator_store
        # Per-timeframe bar index tracking (only used in precomputed mode).
        # Incremented each time update_daily / update_1h / update_spy / process_5m
        # appends a bar, so the index stays synchronised with the full series.
        self._bar_idx_5m:    int = -1
        self._bar_idx_1h:    int = -1
        self._bar_idx_daily: int = -1
        self._bar_idx_spy:   int = -1

        # Rolling bar buffers — older bars drop off the left when full.
        # Daily needs 220+ bars for SMA(200); 1H needs 60+ for EMA(50).
        # 5m buffer: 360 bars ≈ 30 hours of data (same depth as 120 × 15m).
        self._buf_5m:    Deque[Bar] = deque(maxlen=_BUF_5M_MAXLEN)
        self._buf_1h:    Deque[Bar] = deque(maxlen=120)
        self._buf_daily: Deque[Bar] = deque(maxlen=250)
        self._buf_spy:   Deque[Bar] = deque(maxlen=250)

        # Post-signal cooldown counter (counts down in 5m bars)
        self._cooldown: int = 0
        # Emit one INFO-level layer diagnostic on the first bar that passes all gates
        self._first_eligible_logged: bool = False

        self._state: StrategyState = StrategyState.WATCHING

        # Current cycle_id (set at the top of process_5m for each evaluation).
        # Used by layer-check methods to include cycle context in DEBUG logs.
        self._current_cycle_id: str = ""

        # ── Dashboard layer scores (updated on every process_5m call) ─────────
        # Exposed via get_last_scores() for the live trading dashboard.
        # "ready" is False until all warmup gates pass (enough bars for all indicators).
        self._last_scores: dict = {
            "ready": False,
            "spy":   {"score": 0, "max": 3, "required": self.min_spy_score,   "passes": False},
            "daily": {"score": 0, "max": 5, "required": self.min_daily_score, "passes": False},
            "1h":    {"score": 0, "max": 6, "required": self.min_1h_score,    "passes": False},
            "5m":    {"score": 0, "max": 7, "required": self.min_5m_score,    "passes": False},
        }

        # ── Per-timeframe indicator cache ─────────────────────────────────────
        # Recomputing daily/1H/SPY indicators on every 5m bar wastes >80% of
        # hot-path time.  These caches store the last computed indicator
        # DataFrame for each slow-changing timeframe.  They are invalidated
        # (set to None) whenever a new bar arrives for that timeframe, then
        # lazily rebuilt on the next process_5m() call.
        self._cached_df_daily: Optional[pd.DataFrame] = None
        self._cached_df_1h:    Optional[pd.DataFrame] = None
        self._cached_df_spy:   Optional[pd.DataFrame] = None

        # Column-name resolution cache: maps prefix → full pandas-ta column name.
        # pandas-ta encodes parameters in names (e.g. "RSI_14"), so we resolve
        # once per prefix and cache rather than scanning all columns each access.
        self._col_cache: Dict[str, str] = {}

        # Cache hit/miss counters — logged at DEBUG every 500 calls for diagnostics.
        self._cache_calls:         int = 0
        self._cache_hits_daily:    int = 0
        self._cache_misses_daily:  int = 0
        self._cache_hits_1h:       int = 0
        self._cache_misses_1h:     int = 0
        self._cache_hits_spy:      int = 0
        self._cache_misses_spy:    int = 0

    # ─────────────────────────────────────────────────────────────────────────
    # Public interface — feed methods
    # ─────────────────────────────────────────────────────────────────────────

    def update_daily(self, bar: Bar) -> None:
        """Ingest a new completed daily bar for the traded ticker."""
        self._buf_daily.append(bar)
        self._bar_idx_daily += 1
        self._cached_df_daily = None   # new bar → recompute indicators on next process_5m

    def update_spy_daily(self, bar: Bar) -> None:
        """Ingest a new completed daily bar for SPY (market bias filter)."""
        self._buf_spy.append(bar)
        self._bar_idx_spy += 1
        self._cached_df_spy = None   # new bar → recompute indicators on next process_5m

    def update_1h(self, bar: Bar) -> None:
        """Ingest a new completed 1-hour bar for the traded ticker."""
        self._buf_1h.append(bar)
        self._bar_idx_1h += 1
        self._cached_df_1h = None      # new bar → recompute indicators on next process_5m

    def prime_5m_buffer(self, bars: List[Bar]) -> None:
        """
        Populate the 5m bar buffer directly without running strategy logic.

        Used during warmup to fill the rolling window cheaply.  Feeding all
        historical bars through process_5m() rebuilds and recomputes pandas-ta
        indicators from scratch on every bar — the vast majority of that work
        is discarded because the deque only holds the last 360 bars (maxlen).

        After calling this, call process_5m() once on the final live bar so
        that _last_scores and cooldown state are properly initialised.

        Args:
            bars: Historical 5m bars in chronological order (oldest first).
                  Only the last ``maxlen`` (360) bars will be retained by the
                  deque; earlier bars are accepted and silently dropped.
        """
        for bar in bars:
            self._buf_5m.append(bar)
            self._bar_idx_5m += 1

    def process_5m(self, bar: Bar, cycle_id: str = "") -> Optional[EntrySignal]:
        """
        Ingest the next 5-minute bar and evaluate all three confluence layers.

        Must be called for every 5m bar (even while in a trade) so the
        rolling indicator window remains current.

        Args:
            bar:      The latest closed 5-minute OHLCV bar.
            cycle_id: Optional cycle identifier (e.g. "C1035") for log correlation.
                      When provided, all decision logs for this evaluation include it.

        Returns:
            An EntrySignal if all conditions are satisfied, otherwise None.
        """
        self._buf_5m.append(bar)
        self._bar_idx_5m += 1
        self._current_cycle_id = cycle_id   # stored for use in layer-check methods
        self._current_bar_ts   = _fmt_bar_ts(bar.timestamp, bar_minutes=5)  # bar-close ET for td log

        # ── Cooldown: skip N bars after a signal ──────────────────────────────
        if self._cooldown > 0:
            logger.info(
                f"cycle={cycle_id}  COOLDOWN  ticker={self.ticker}  "
                f"engine={self.__class__.__name__}  remaining_bars={self._cooldown}"
            )
            self._cooldown -= 1
            return None

        # ── Warm-up: each timeframe needs sufficient history ──────────────────
        if len(self._buf_5m) < _MIN_BARS_5M:
            return None
        if len(self._buf_daily) < _MIN_BARS_DAILY:
            return None
        # 1H requires enough bars; if not loaded yet, wait
        if len(self._buf_1h) < _MIN_BARS_1H:
            return None

        # ── Build indicator DataFrames (precomputed fast-path or legacy) ─────
        if self._indicator_store is not None:
            # ── PRECOMPUTED MODE: O(1) slice lookups into full-series DFs ────
            df_5m = self._indicator_store.get_slice(
                self.ticker, "5m", self._bar_idx_5m, _BUF_5M_MAXLEN)
            if df_5m is None or df_5m.iloc[-1].isna().any():
                return None

            df_daily = self._indicator_store.get_slice(
                self.ticker, "daily", self._bar_idx_daily, 250)
            if df_daily is None or df_daily.iloc[-1].isna().any():
                return None

            df_1h = self._indicator_store.get_slice(
                self.ticker, "1h", self._bar_idx_1h, 120)
            if df_1h is None or df_1h.iloc[-1].isna().any():
                return None

            # All warmup and NaN gates cleared
            self._last_scores["ready"] = True

            df_spy: Optional[pd.DataFrame] = None
            if len(self._buf_spy) >= _MIN_BARS_SPY:
                df_spy = self._indicator_store.get_spy_slice(
                    self._bar_idx_spy, 120)
                if df_spy is not None and df_spy.iloc[-1].isna().any():
                    df_spy = None
        else:
            # ── LEGACY MODE: per-bar DataFrame build + pandas_ta calls ───────
            df_5m = self._build_df(self._buf_5m, include_volume=True)
            df_5m = self._compute_5m_indicators(df_5m)
            if df_5m.iloc[-1].isna().any():
                return None

            self._cache_calls += 1

            # Daily — rebuilt once per new daily bar (cached)
            if self._cached_df_daily is None:
                self._cache_misses_daily += 1
                _raw = self._build_df(self._buf_daily, include_volume=True)
                _df  = self._compute_daily_indicators(_raw)
                if _df.iloc[-1].isna().any():
                    return None
                self._cached_df_daily = _df
            else:
                self._cache_hits_daily += 1
            df_daily = self._cached_df_daily

            # 1H — rebuilt once per new 1H bar (cached)
            if self._cached_df_1h is None:
                self._cache_misses_1h += 1
                _raw = self._build_df(self._buf_1h, include_volume=True)
                _df  = self._compute_1h_indicators(_raw)
                if _df.iloc[-1].isna().any():
                    return None
                self._cached_df_1h = _df
            else:
                self._cache_hits_1h += 1
            df_1h = self._cached_df_1h

            # All warmup and NaN gates cleared
            self._last_scores["ready"] = True

            # SPY — rebuilt once per new SPY daily bar (cached)
            df_spy: Optional[pd.DataFrame] = None
            if len(self._buf_spy) >= _MIN_BARS_SPY:
                if self._cached_df_spy is None:
                    self._cache_misses_spy += 1
                    _raw = self._build_df(self._buf_spy, include_volume=False)
                    _df  = self._compute_spy_indicators(_raw)
                    if not _df.iloc[-1].isna().any():
                        self._cached_df_spy = _df
                else:
                    self._cache_hits_spy += 1
                df_spy = self._cached_df_spy

            if self._cache_calls % 500 == 0:
                _total_d = self._cache_hits_daily + self._cache_misses_daily
                _total_h = self._cache_hits_1h    + self._cache_misses_1h
                _total_s = self._cache_hits_spy   + self._cache_misses_spy
                logger.debug(
                    f"{self.ticker} | [CACHE STATS call#{self._cache_calls}] "
                    f"daily hits={self._cache_hits_daily}/{_total_d} "
                    f"({100*self._cache_hits_daily//_total_d if _total_d else 0}%)  "
                    f"1h hits={self._cache_hits_1h}/{_total_h} "
                    f"({100*self._cache_hits_1h//_total_h if _total_h else 0}%)  "
                    f"spy hits={self._cache_hits_spy}/{_total_s} "
                    f"({100*self._cache_hits_spy//_total_s if _total_s else 0}%)"
                )

        # ── One-time INFO diagnostic on the first bar through all warmup + NaN gates
        if not self._first_eligible_logged:
            self._first_eligible_logged = True
            _d = self._check_daily_bias(df_daily)
            _s = True if df_spy is None else self._check_spy_filter(df_spy)
            _h = self._check_1h_confirmation(df_1h)
            _t = self._check_5m_trigger(df_5m, df_1h)
            logger.info(
                f"{self.ticker} | FIRST ELIGIBLE BAR @ {bar.timestamp!r}  "
                f"daily={'PASS' if _d else 'FAIL'}  "
                f"spy={'PASS' if _s else 'FAIL'}  "
                f"1h={'PASS' if _h else 'FAIL'}  "
                f"5m_trigger={'PASS' if _t is not None else 'FAIL'}"
            )
            # Gate on higher-timeframe layers — only return the 5m trigger
            # if daily, SPY, and 1H all pass (same logic as the normal path).
            return _t if (_d and _s and _h) else None

        if self.track_scores:
            # Live mode: evaluate all layers unconditionally so _last_scores
            # stays current for the dashboard even when an early layer fails.
            daily_ok = self._check_daily_bias(df_daily)
            spy_ok   = True if df_spy is None else self._check_spy_filter(df_spy)
            h1_ok    = self._check_1h_confirmation(df_1h)
            signal   = self._check_5m_trigger(df_5m, df_1h)

            # Determine first failing layer for the evaluation summary.
            if not daily_ok:
                failed_layer = "daily"
            elif not spy_ok:
                failed_layer = "spy"
            elif not h1_ok:
                failed_layer = "1h"
            elif signal is None:
                failed_layer = "5m"
            else:
                failed_layer = None

            logger.debug(
                f"cycle={cycle_id}  eval_summary  ticker={self.ticker}  "
                f"engine={self.__class__.__name__}  "
                f"daily={'P' if daily_ok else 'F'}  "
                f"spy={'P' if spy_ok else 'F'}  "
                f"1h={'P' if h1_ok else 'F'}  "
                f"5m={'P' if signal is not None else 'F'}  "
                + (f"failed_layer={failed_layer}" if failed_layer else "result=SIGNAL")
            )

            if not daily_ok or not spy_ok or not h1_ok:
                if _td.handlers:
                    _td.debug(
                        f"{self._current_bar_ts} | ticker={self.ticker} "
                        f"engine={self.__class__.__name__} "
                        f"| NO_SIGNAL failed_layer={failed_layer}"
                    )
                return None
        else:
            # Backtest mode: early-exit on first failing layer for speed.
            if not self._check_daily_bias(df_daily):
                if _td.handlers:
                    _td.debug(
                        f"{self._current_bar_ts} | ticker={self.ticker} "
                        f"engine={self.__class__.__name__} | NO_SIGNAL failed_layer=daily"
                    )
                return None
            if df_spy is not None and not self._check_spy_filter(df_spy):
                if _td.handlers:
                    _td.debug(
                        f"{self._current_bar_ts} | ticker={self.ticker} "
                        f"engine={self.__class__.__name__} | NO_SIGNAL failed_layer=spy"
                    )
                return None
            if not self._check_1h_confirmation(df_1h):
                if _td.handlers:
                    _td.debug(
                        f"{self._current_bar_ts} | ticker={self.ticker} "
                        f"engine={self.__class__.__name__} | NO_SIGNAL failed_layer=1h"
                    )
                return None
            signal = self._check_5m_trigger(df_5m, df_1h)

        if signal is not None:
            self._cooldown = self.cooldown_bars
            self._state    = StrategyState.COOLDOWN
            # ── Step 5 high-conviction check ──────────────────────────────────
            if self.confluence_step5 and (
                self._last_scores["daily"]["score"] >= 5
                and self._last_scores["1h"]["score"]  >= 5
                and self._last_scores["5m"]["score"]  >= 5
            ):
                signal.risk_multiplier = 1.5
                logger.debug(
                    f"{self.ticker} | Step 5 confirmed "
                    f"(daily={self._last_scores['daily']['score']} "
                    f"1h={self._last_scores['1h']['score']} "
                    f"5m={self._last_scores['5m']['score']}) "
                    f"— 1.5× size multiplier applied"
                )
            if _td.handlers:
                _rr = abs(signal.take_profit - signal.entry_price) / max(
                    abs(signal.entry_price - signal.stop_loss), 0.0001)
                _td.debug(
                    f"{self._current_bar_ts} | ticker={self.ticker} "
                    f"engine={self.__class__.__name__} "
                    f"| SIGNAL entry={signal.entry_price:.2f} SL={signal.stop_loss:.2f} "
                    f"TP={signal.take_profit:.2f} RR=1:{_rr:.2f} "
                    f"risk_mult={signal.risk_multiplier:.1f}"
                )
        else:
            if _td.handlers:
                _td.debug(
                    f"{self._current_bar_ts} | ticker={self.ticker} "
                    f"engine={self.__class__.__name__} | NO_SIGNAL failed_layer=5m"
                )
        return signal

    def get_last_scores(self) -> dict:
        """
        Return the most recent per-layer pass/fail scores for the dashboard.

        Returns a dict with keys: ``ready``, ``spy``, ``daily``, ``1h``, ``5m``.
        Each layer value is ``{"score": int, "max": int, "passes": bool}``.
        ``ready`` is False until at least one bar has passed all warmup and NaN
        gates (i.e. indicators are fully warmed up and producing values).
        """
        return dict(self._last_scores)

    def reset(self) -> None:
        """
        Reset post-trade state.

        Clears the cooldown so the engine can scan for the next setup
        immediately after a position is closed.  Bar buffers are preserved
        so indicator history stays continuous.
        """
        self._cooldown = 0
        self._state    = StrategyState.WATCHING

    # ─────────────────────────────────────────────────────────────────────────
    # StrategyBase ABC no-ops — this engine triggers on 5m, not 15m
    # ─────────────────────────────────────────────────────────────────────────

    def prime_15m_buffer(self, bars: List[Bar]) -> None:
        """No-op — StrategyEngine5Min uses 5m bars, not 15m."""

    def process_15m(self, bar: Bar, cycle_id: str = "") -> Optional[EntrySignal]:
        """No-op — StrategyEngine5Min triggers on 5m bars only."""
        return None

    # ─────────────────────────────────────────────────────────────────────────
    # DataFrame construction
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_df(buf: Deque[Bar], include_volume: bool) -> pd.DataFrame:
        """
        Convert a bar deque into a pandas DataFrame.

        Args:
            buf:            Deque of Bar objects (oldest first).
            include_volume: Whether to include the volume column.

        Returns:
            DataFrame with columns: open, high, low, close[, volume].
        """
        n = len(buf)
        opens  = np.empty(n, dtype=np.float64)
        highs  = np.empty(n, dtype=np.float64)
        lows   = np.empty(n, dtype=np.float64)
        closes = np.empty(n, dtype=np.float64)
        if include_volume:
            vols = np.empty(n, dtype=np.float64)
            for i, b in enumerate(buf):
                opens[i]  = b.open
                highs[i]  = b.high
                lows[i]   = b.low
                closes[i] = b.close
                vols[i]   = b.volume
            return pd.DataFrame({
                "open": opens, "high": highs, "low": lows,
                "close": closes, "volume": vols,
            })
        for i, b in enumerate(buf):
            opens[i]  = b.open
            highs[i]  = b.high
            lows[i]   = b.low
            closes[i] = b.close
        return pd.DataFrame({
            "open": opens, "high": highs, "low": lows, "close": closes,
        })

    def _col(self, df: pd.DataFrame, prefix: str) -> str:
        """
        Return the first column name that starts with ``prefix``.

        pandas-ta encodes indicator parameters in column names
        (e.g. ``BBL_20_2.0_2.0``), so we match by prefix rather than
        hardcoding the exact name.

        Raises:
            KeyError: If no matching column is found.
        """
        if prefix not in self._col_cache:
            matches = [c for c in df.columns if c.startswith(prefix)]
            if not matches:
                raise KeyError(
                    f"No column starting with '{prefix}'. "
                    f"Available: {list(df.columns)}"
                )
            self._col_cache[prefix] = matches[0]
        return self._col_cache[prefix]

    # ─────────────────────────────────────────────────────────────────────────
    # Indicator computation (one method per timeframe)
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _compute_5m_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute all indicators needed for the 5m trigger layer.

        Identical indicator set to the 15m trigger — the same EMA, RSI, MACD,
        and ATR parameters apply naturally to 5-minute bars.

        Appended columns (via pandas-ta):
          EMA_10, EMA_21, RSI_14, MACDh_12_26_9, ATRr_14, vol_sma
        """
        df.ta.ema(length=_EMA_FAST,   append=True)
        df.ta.ema(length=_EMA_MED,    append=True)
        df.ta.rsi(length=_RSI_LENGTH, append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        df.ta.atr(length=_ATR_LENGTH, append=True)
        df["vol_sma"] = df["volume"].rolling(_VOL_SMA).mean()
        return df

    @staticmethod
    def _compute_1h_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Compute all indicators needed for the 1H confirmation layer."""
        df.ta.ema(length=_EMA_FAST,   append=True)
        df.ta.ema(length=_EMA_MED,    append=True)
        df.ta.ema(length=_EMA_SLOW,   append=True)
        df.ta.rsi(length=_RSI_LENGTH, append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        df["vol_sma"] = df["volume"].rolling(_VOL_SMA).mean()
        return df

    @staticmethod
    def _compute_daily_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Compute all indicators needed for the daily bias layer."""
        df.ta.ema(length=_EMA_SLOW,    append=True)
        df.ta.sma(length=_SMA_TREND,   append=True)
        df.ta.rsi(length=_RSI_LENGTH,  append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        df.ta.obv(append=True)
        return df

    @staticmethod
    def _compute_spy_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Compute SPY daily indicators for the market-wide bias filter."""
        df.ta.ema(length=_EMA_SLOW,   append=True)
        df.ta.rsi(length=_RSI_LENGTH, append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        return df

    # ─────────────────────────────────────────────────────────────────────────
    # Layer checks
    # ─────────────────────────────────────────────────────────────────────────

    def _check_daily_bias(self, df: pd.DataFrame) -> bool:
        """
        Evaluate the five daily bias conditions.  All must pass.

        Conditions:
          ① close > SMA(200)           — long-term uptrend confirmed
          ② EMA(50) rising             — EMA50[-1] > EMA50[-2]
          ③ RSI(14) > 50               — daily momentum positive
          ④ MACD histogram > 0         — momentum accelerating
          ⑤ OBV rising over 3 bars     — OBV[-1] > OBV[-4]

        Returns:
            True if all five conditions pass.
        """
        ema50_col  = self._col(df, "EMA_50")
        sma200_col = self._col(df, "SMA_200")
        rsi_col    = self._col(df, "RSI_")
        macdh_col  = self._col(df, "MACDh_")
        obv_col    = self._col(df, "OBV")

        last       = df.iloc[-1]
        prev       = df.iloc[-2]

        if len(df) < _OBV_LOOKBACK + 2:
            return False

        obv_now  = last[obv_col]
        obv_then = df.iloc[-1 - _OBV_LOOKBACK][obv_col]

        cond1 = last["close"]     > last[sma200_col]
        cond2 = last[ema50_col]   > prev[ema50_col]
        cond3 = last[rsi_col]     > 50.0
        cond4 = last[macdh_col]   > 0.0
        cond5 = obv_now           > obv_then

        score  = sum([cond1, cond2, cond3, cond4, cond5])
        passed = score >= self.min_daily_score
        logger.debug(
            f"cycle={self._current_cycle_id}  layer=daily  ticker={self.ticker}  "
            f"score={score}/5  need={self.min_daily_score}  result={'PASS' if passed else 'FAIL'}  "
            f"aboveSMA200={cond1}  EMA50rising={cond2}  "
            f"RSI>50={cond3}  MACDh>0={cond4}  OBVrising={cond5}"
        )
        self._last_scores["daily"] = {"score": score, "max": 5, "required": self.min_daily_score, "passes": passed}
        if _td.handlers:
            _td.debug(
                f"{self._current_bar_ts} | ticker={self.ticker} engine={self.__class__.__name__} layer=daily "
                f"| score={score}/5 need={self.min_daily_score} {'PASS' if passed else 'FAIL'} "
                f"| close={last['close']:.2f} SMA200={last[sma200_col]:.2f} "
                f"EMA50={last[ema50_col]:.2f} EMA50_prev={prev[ema50_col]:.2f} "
                f"RSI={last[rsi_col]:.1f} MACDh={last[macdh_col]:.4f} "
                f"OBV={obv_now:.0f} OBV_3ago={obv_then:.0f} "
                f"| aboveSMA200={_b(cond1)} EMA50rising={_b(cond2)} RSI>50={_b(cond3)} "
                f"MACDh>0={_b(cond4)} OBVrising={_b(cond5)}"
            )
        return passed

    def _check_spy_filter(self, df: pd.DataFrame) -> bool:
        """
        Evaluate the three SPY market-bias conditions.  All must pass.

        Conditions:
          ① SPY close > EMA(50)
          ② SPY RSI(14) > 50
          ③ SPY MACD histogram > 0

        Returns:
            True if all three conditions pass.
        """
        ema50_col = self._col(df, "EMA_50")
        rsi_col   = self._col(df, "RSI_")
        macdh_col = self._col(df, "MACDh_")

        last  = df.iloc[-1]
        cond1 = last["close"]   > last[ema50_col]
        cond2 = last[rsi_col]   > 50.0
        cond3 = last[macdh_col] > 0.0

        score  = sum([cond1, cond2, cond3])
        passed = score >= self.min_spy_score
        logger.debug(
            f"cycle={self._current_cycle_id}  layer=spy  ticker={self.ticker}  "
            f"score={score}/3  need={self.min_spy_score}  result={'PASS' if passed else 'FAIL'}  "
            f"aboveEMA50={cond1}  RSI>50={cond2}  MACDh>0={cond3}"
        )
        self._last_scores["spy"] = {"score": score, "max": 3, "required": self.min_spy_score, "passes": passed}
        if _td.handlers:
            _td.debug(
                f"{self._current_bar_ts} | ticker={self.ticker} engine={self.__class__.__name__} layer=spy "
                f"| score={score}/3 need={self.min_spy_score} {'PASS' if passed else 'FAIL'} "
                f"| close={last['close']:.2f} EMA50={last[ema50_col]:.2f} "
                f"RSI={last[rsi_col]:.1f} MACDh={last[macdh_col]:.4f} "
                f"| aboveEMA50={_b(cond1)} RSI>50={_b(cond2)} MACDh>0={_b(cond3)}"
            )
        return passed

    def _check_1h_confirmation(self, df: pd.DataFrame) -> bool:
        """
        Evaluate the six 1H confirmation conditions.  At least 4 must pass.

        Conditions:
          ① close > EMA(50)
          ② RSI(14) between 40 – 60
          ③ MACD histogram > 0
          ④ EMA(10) > EMA(21)
          ⑤ bar is bullish (close > open)
          ⑥ volume > 1.5 × 20-bar volume SMA

        Returns:
            True if at least _H1_MIN_SCORE (4) conditions pass.
        """
        ema10_col = self._col(df, "EMA_10")
        ema21_col = self._col(df, "EMA_21")
        ema50_col = self._col(df, "EMA_50")
        rsi_col   = self._col(df, "RSI_")
        macdh_col = self._col(df, "MACDh_")

        last = df.iloc[-1]

        vol_sma = last["vol_sma"]
        vol_ok  = (
            not pd.isna(vol_sma) and
            last["volume"] > _VOL_MULT_1H * vol_sma
        )

        cond1 = last["close"]    > last[ema50_col]
        cond2 = _RSI_1H_LOW     <= last[rsi_col] <= _RSI_1H_HIGH
        cond3 = last[macdh_col] > 0.0
        cond4 = last[ema10_col] > last[ema21_col]
        cond5 = last["close"]   > last["open"]
        cond6 = vol_ok

        score  = sum([cond1, cond2, cond3, cond4, cond5, cond6])
        passed = score >= self.min_1h_score

        logger.debug(
            f"cycle={self._current_cycle_id}  layer=1h  ticker={self.ticker}  "
            f"score={score}/6  need={self.min_1h_score}  result={'PASS' if passed else 'FAIL'}  "
            f"aboveEMA50={cond1}  RSI_zone={cond2}  MACDh>0={cond3}  "
            f"EMA_align={cond4}  bullish={cond5}  vol_ok={cond6}"
        )
        self._last_scores["1h"] = {"score": score, "max": 6, "required": self.min_1h_score, "passes": passed}
        if _td.handlers:
            _td.debug(
                f"{self._current_bar_ts} | ticker={self.ticker} engine={self.__class__.__name__} layer=1h "
                f"| score={score}/6 need={self.min_1h_score} {'PASS' if passed else 'FAIL'} "
                f"| close={last['close']:.2f} EMA50={last[ema50_col]:.2f} "
                f"EMA10={last[ema10_col]:.2f} EMA21={last[ema21_col]:.2f} "
                f"RSI={last[rsi_col]:.1f} MACDh={last[macdh_col]:.4f} "
                f"vol={last['volume']:.0f} vol_sma={vol_sma:.0f} "
                f"| aboveEMA50={_b(cond1)} RSI_zone={_b(cond2)} MACDh>0={_b(cond3)} "
                f"EMA_align={_b(cond4)} bullish={_b(cond5)} vol_ok={_b(cond6)}"
            )
        return passed

    def _check_5m_trigger(
        self,
        df5m: pd.DataFrame,
        df1h: pd.DataFrame,
    ) -> Optional[EntrySignal]:
        """
        Evaluate the seven 5m trigger conditions and compute trade parameters.

        Conditions (≥4 of 7 must pass):
          ① close > EMA(10)
          ② close > EMA(21)
          ③ RSI(14) between 45 – 70
          ④ MACD histogram > 0
          ⑤ volume > 1.2 × 20-bar volume SMA
          ⑥ bar is bullish (close > open)
          ⑦ close > consolidation high (max of previous 5 bars' highs = 25 min)

        SL construction (highest candidate = tightest stop):
          candidate_1 = entry − ATR(14) × 1.0
          candidate_2 = lowest low of last 20 bars on 5m (≈ 100 min)
          candidate_3 = 1H EMA(50) − ATR(14) × 0.3
          SL = max(candidate_1, candidate_2, candidate_3)

        TP = entry + 3.0 × (entry − SL)    [1:3 risk-reward]

        Returns:
            EntrySignal if all conditions pass and trade parameters are valid,
            otherwise None.
        """
        ema10_col = self._col(df5m, "EMA_10")
        ema21_col = self._col(df5m, "EMA_21")
        rsi_col   = self._col(df5m, "RSI_")
        macdh_col = self._col(df5m, "MACDh_")
        atr_col   = self._col(df5m, "ATRr_")

        ema50_1h_col = self._col(df1h, "EMA_50")

        last       = df5m.iloc[-1]
        atr        = last[atr_col]
        ema50_1h   = df1h.iloc[-1][ema50_1h_col]

        # Consolidation high: highest high of the _CONSOL_BARS bars before curr
        # Need at least _CONSOL_BARS + 1 rows (prev bars + current bar)
        if len(df5m) < _CONSOL_BARS + 2:
            return None

        consol_high = df5m["high"].iloc[-(1 + _CONSOL_BARS):-1].max()

        vol_sma = last["vol_sma"]
        vol_ok  = (
            not pd.isna(vol_sma) and
            last["volume"] > _VOL_MULT_5M * vol_sma
        )

        # ── Seven conditions ──────────────────────────────────────────────────
        cond1 = last["close"]    > last[ema10_col]
        cond2 = last["close"]    > last[ema21_col]
        cond3 = _RSI_5M_LOW     <= last[rsi_col] <= _RSI_5M_HIGH
        cond4 = last[macdh_col] > 0.0
        cond5 = vol_ok
        cond6 = last["close"]   > last["open"]
        cond7 = last["close"]   > consol_high

        score  = sum([cond1, cond2, cond3, cond4, cond5, cond6, cond7])
        logger.debug(
            f"cycle={self._current_cycle_id}  layer=5m  ticker={self.ticker}  "
            f"score={score}/7  need={self.min_5m_score}  "
            f"result={'PASS' if score >= self.min_5m_score else 'FAIL'}  "
            f"abvEMA10={cond1}  abvEMA21={cond2}  RSI_zone={cond3}  "
            f"MACDh>0={cond4}  vol_ok={cond5}  bullish={cond6}  breakout={cond7}"
        )
        self._last_scores["5m"] = {
            "score":    score,
            "max":      7,
            "required": self.min_5m_score,
            "passes":   score >= self.min_5m_score,
        }
        if _td.handlers:
            _vol_sma_str = f"{vol_sma:.0f}" if not pd.isna(vol_sma) else "NaN"
            _td.debug(
                f"{self._current_bar_ts} | ticker={self.ticker} engine={self.__class__.__name__} layer=5m "
                f"| score={score}/7 need={self.min_5m_score} "
                f"{'PASS' if score >= self.min_5m_score else 'FAIL'} "
                f"| close={last['close']:.2f} EMA10={last[ema10_col]:.2f} "
                f"EMA21={last[ema21_col]:.2f} RSI={last[rsi_col]:.1f} "
                f"MACDh={last[macdh_col]:.4f} ATR={atr:.3f} "
                f"vol={last['volume']:.0f} vol_sma={_vol_sma_str} "
                f"consol_high={consol_high:.2f} "
                f"| abvEMA10={_b(cond1)} abvEMA21={_b(cond2)} RSI_zone={_b(cond3)} "
                f"MACDh>0={_b(cond4)} vol_ok={_b(cond5)} bullish={_b(cond6)} breakout={_b(cond7)}"
            )

        if score < self.min_5m_score:
            return None

        # ── Compute trade parameters ──────────────────────────────────────────
        buf  = list(self._buf_5m)
        curr = buf[-1]

        # Entry: close of the trigger bar + $0.02 market-order slippage.
        entry = round(curr.close + 0.02, 2)

        # SL candidates (all must be below entry to be valid)
        swing_low     = df5m["low"].iloc[-_SWING_BARS:].min()
        sl_candidate1 = entry - _ATR_SL_MULT * atr
        sl_candidate2 = swing_low
        sl_candidate3 = ema50_1h - _EMA_SL_BUFF * atr

        # Highest candidate = tightest (closest to entry), fewest dollars at risk.
        valid_sls: List[float] = [
            c for c in [sl_candidate1, sl_candidate2, sl_candidate3]
            if c < entry
        ]

        if not valid_sls:
            logger.debug(
                f"cycle={self._current_cycle_id}  5m_skip  ticker={self.ticker}  "
                f"reason=all_sl_candidates_above_entry  entry={entry:.2f}"
            )
            return None

        sl = max(valid_sls)   # Tightest valid stop
        tp = entry + 3.0 * (entry - sl)

        risk   = entry - sl
        reward = tp - entry
        logger.debug(
            f"cycle={self._current_cycle_id}  trade_params  ticker={self.ticker}  "
            f"entry={entry:.2f}  SL={sl:.2f}  TP={tp:.2f}  "
            f"RR=1:{reward/risk:.2f}  ATR={atr:.3f}"
        )

        return EntrySignal(
            ticker      = self.ticker,
            bar         = curr,
            entry_price = entry,
            stop_loss   = sl,
            take_profit = tp,
            pattern     = SetupPattern.EXTREME_CONFLUENCE_5M,
        )
