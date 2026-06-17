"""
bearish_confluence_engine.py — Extreme Bearish Confluence multi-timeframe strategy engine.

Short-only, symmetric counterpart to StrategyEngine.  All positions are closed
intraday (no overnight holds).  The Backtester handles EOD force-cover.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STRATEGY — Extreme Bearish Confluence
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

LAYER 1 — Daily bias (ALL five must pass):
  ① close < SMA(200)               — long-term downtrend
  ② EMA(50) declining today vs. yesterday — intermediate trend deteriorating
  ③ RSI(14) < 50                   — daily momentum negative
  ④ MACD histogram < 0             — daily momentum decelerating
  ⑤ OBV[-1] < OBV[-4]             — institutional distribution (3-bar trend)

LAYER 2 — 1-Hour confirmation (≥ 4 of 6 must pass):
  ① close < EMA(50)                — intermediate bearish
  ② RSI(14) between 40 – 60       — healthy bounce, not oversold or exhausted
  ③ MACD histogram < 0             — hourly momentum negative
  ④ EMA(10) < EMA(21)             — short-term bearish alignment
  ⑤ bar is bearish (close < open) — selling pressure
  ⑥ volume > 1.5 × 20-bar vol SMA — above-average participation

LAYER 3 — 15-Minute entry trigger (≥ 4 of 7 must pass):
  ① close < EMA(10)               — price below fast trend line
  ② close < EMA(21)               — price below slow trend line
  ③ RSI(14) between 30 – 55      — negative momentum, not deeply oversold
  ④ MACD histogram < 0            — 15m momentum bearish
  ⑤ volume > 1.2 × 20-bar vol SMA — above-average volume on trigger bar
  ⑥ bar is bearish (close < open) — selling pressure on trigger bar
  ⑦ close < min(low of previous 5 bars) — breakdown below recent consolidation

SPY FILTER (ALL three must pass — applied when SPY data is available):
  ① SPY daily close < EMA(50)
  ② SPY daily RSI(14) < 50
  ③ SPY daily MACD histogram < 0

TRADE PARAMETERS:
  Entry      = close of the 15m trigger bar − $0.02   (slippage buffer)
  Stop-Loss  = min of:
                  entry + 1.0 × ATR(14) on 15m
                  highest high of last 20 bars on 15m
                  1H EMA(50) + 0.3 × ATR(14) on 15m
               (the lowest candidate is the tightest stop → least risk)
  Take-Profit = entry − 3.0 × (stop_loss − entry)    ← fixed 1:3 R:R
  Cooldown    = 5 bars (75 min) after any signal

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
# Indicator parameters
# ─────────────────────────────────────────────────────────────────────────────

_EMA_FAST:      int   = 10
_EMA_MED:       int   = 21
_EMA_SLOW:      int   = 50
_SMA_TREND:     int   = 200
_RSI_LENGTH:    int   = 14
_MACD_FAST:     int   = 12
_MACD_SLOW:     int   = 26
_MACD_SIGNAL:   int   = 9
_ATR_LENGTH:    int   = 14
_VOL_SMA:       int   = 20
_OBV_LOOKBACK:  int   = 3      # Bars for OBV distribution check (daily)

# 15m entry trigger thresholds
_RSI_15M_LOW:   float = 30.0   # Not deeply oversold
_RSI_15M_HIGH:  float = 55.0   # Negative momentum zone
_VOL_MULT_15M:  float = 1.2
_CONSOL_BARS:   int   = 5      # Previous bars for breakdown check
_SWING_BARS:    int   = 20     # Bars for highest-high SL candidate

# 1H confirmation thresholds
_RSI_1H_LOW:    float = 40.0   # Healthy bounce range
_RSI_1H_HIGH:   float = 60.0
_VOL_MULT_1H:   float = 1.5

# SL construction
_ATR_SL_MULT:   float = 1.0    # SL candidate: entry + ATR × this
_EMA_SL_BUFF:   float = 0.3    # 1H EMA50 SL buffer: ema50_1h + ATR × this

# Misc
_COOLDOWN_BARS: int   = 5

# Warm-up minimums (same binding constraints as the bullish engine)
_MIN_BARS_15M:   int = _MACD_SLOW + _MACD_SIGNAL + 5   # ≈ 40
_MIN_BARS_1H:    int = _EMA_SLOW + 5                   # ≈ 55
_MIN_BARS_DAILY: int = _SMA_TREND + 10                 # ≈ 210
_MIN_BARS_SPY:   int = _EMA_SLOW + 5                   # ≈ 55


# ─────────────────────────────────────────────────────────────────────────────
# BearishConfluenceEngine
# ─────────────────────────────────────────────────────────────────────────────

class BearishConfluenceEngine(StrategyBase):
    """
    Evaluates the "Extreme Bearish Confluence" strategy across three timeframes.

    Short-only counterpart to StrategyEngine.  The public interface is identical
    so the Backtester can drive both engines through the same call pattern:

      1. update_daily(bar)     — each new daily bar for the ticker
      2. update_spy_daily(bar) — each new SPY daily bar
      3. update_1h(bar)        — each new 1H bar for the ticker
      4. process_15m(bar)      — each 15m bar; returns EntrySignal or None

    Call every bar even while a position is open — rolling indicator windows
    must stay continuous.

    Condition thresholds (sweep-friendly):
      Layer maxima: daily=5, 1h=6, 15m=7, spy=3

    Args:
        ticker:          Ticker symbol (used in log messages and signals).
        min_daily_score: Minimum daily conditions that must pass (default 5).
        min_1h_score:    Minimum 1H conditions that must pass (default 4).
        min_15m_score:   Minimum 15m conditions that must pass (default 4).
        min_spy_score:   Minimum SPY conditions that must pass (default 3).
        cooldown_bars:   15m bars to skip after a signal fires (default 5).
    """

    name = "bearish"

    def __init__(
        self,
        ticker:          str,
        min_daily_score: int  = 5,
        min_1h_score:    int  = 4,
        min_15m_score:   int  = 4,
        min_spy_score:   int  = 3,
        cooldown_bars:    int  = _COOLDOWN_BARS,
        track_scores:     bool = True,
        confluence_step5: bool = False,
        # When True, signals that also satisfy Step 5 thresholds (daily≥5,
        # 1h≥5, 15m≥5) carry a 1.5× risk_multiplier for larger position sizing.
        indicator_store: Optional[PrecomputedIndicatorStore] = None,
    ) -> None:
        self.ticker           = ticker
        self.min_daily_score  = min_daily_score
        self.min_1h_score     = min_1h_score
        self.min_15m_score    = min_15m_score
        self.min_spy_score    = min_spy_score
        self.cooldown_bars    = cooldown_bars
        self.track_scores     = track_scores
        self.confluence_step5 = confluence_step5

        # ── Precomputed indicator store (backtest optimisation) ───────────────
        self._indicator_store: Optional[PrecomputedIndicatorStore] = indicator_store
        self._bar_idx_15m:   int = -1
        self._bar_idx_1h:    int = -1
        self._bar_idx_daily: int = -1
        self._bar_idx_spy:   int = -1

        self._buf_15m:   Deque[Bar] = deque(maxlen=120)
        self._buf_1h:    Deque[Bar] = deque(maxlen=120)
        self._buf_daily: Deque[Bar] = deque(maxlen=250)
        self._buf_spy:   Deque[Bar] = deque(maxlen=250)

        self._cooldown: int = 0
        self._first_eligible_logged: bool = False
        self._state: StrategyState = StrategyState.WATCHING

        # Current cycle_id (set at the top of process_15m for each evaluation).
        self._current_cycle_id: str = ""

        # ── Dashboard layer scores (updated on every process_15m call) ─────────
        # Exposed via get_last_scores() for the live trading dashboard.
        # "ready" is False until all warmup gates pass (enough bars for all indicators).
        self._last_scores: dict = {
            "ready": False,
            "spy":   {"score": 0, "max": 3, "required": self.min_spy_score,   "passes": False},
            "daily": {"score": 0, "max": 5, "required": self.min_daily_score, "passes": False},
            "1h":    {"score": 0, "max": 6, "required": self.min_1h_score,    "passes": False},
            "15m":   {"score": 0, "max": 7, "required": self.min_15m_score,   "passes": False},
        }

        # ── Per-timeframe indicator cache ─────────────────────────────────────
        # Recomputing daily/1H/SPY indicators on every 15m bar wastes >80% of
        # hot-path time.  These caches store the last computed indicator
        # DataFrame for each slow-changing timeframe.  They are invalidated
        # (set to None) whenever a new bar arrives for that timeframe, then
        # lazily rebuilt on the next process_15m() call.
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
        self._cached_df_daily = None   # new bar → recompute indicators on next process_15m

    def update_spy_daily(self, bar: Bar) -> None:
        """Ingest a new completed daily bar for SPY (market bias filter)."""
        self._buf_spy.append(bar)
        self._bar_idx_spy += 1
        self._cached_df_spy = None   # new bar → recompute indicators on next process_15m

    def update_1h(self, bar: Bar) -> None:
        """Ingest a new completed 1-hour bar for the traded ticker."""
        self._buf_1h.append(bar)
        self._bar_idx_1h += 1
        self._cached_df_1h = None      # new bar → recompute indicators on next process_15m

    def prime_15m_buffer(self, bars: List[Bar]) -> None:
        """
        Populate the 15m bar buffer directly without running strategy logic.

        Used during warmup to fill the rolling window cheaply.  Feeding all
        historical bars through process_15m() rebuilds and recomputes pandas-ta
        indicators from scratch on every bar — the vast majority of that work
        is discarded because the deque only holds the last 120 bars (maxlen).

        After calling this, call process_15m() once on the final live bar so
        that _last_scores and cooldown state are properly initialised.

        Args:
            bars: Historical 15m bars in chronological order (oldest first).
                  Only the last ``maxlen`` (120) bars will be retained by the
                  deque; earlier bars are accepted and silently dropped.
        """
        for bar in bars:
            self._buf_15m.append(bar)
            self._bar_idx_15m += 1

    def process_15m(self, bar: Bar, cycle_id: str = "") -> Optional[EntrySignal]:
        """
        Ingest the next 15-minute bar and evaluate all three confluence layers.

        Must be called for every 15m bar (even while in a trade) so the
        rolling indicator window remains current.

        Args:
            bar:      The latest closed 15-minute OHLCV bar.
            cycle_id: Optional cycle identifier for log correlation.

        Returns:
            An EntrySignal (direction="short") if all conditions are satisfied,
            otherwise None.
        """
        self._buf_15m.append(bar)
        self._bar_idx_15m += 1
        self._current_cycle_id = cycle_id
        self._current_bar_ts   = _fmt_bar_ts(bar.timestamp, bar_minutes=15)  # bar-close ET for td log

        if self._cooldown > 0:
            logger.info(
                f"cycle={cycle_id}  COOLDOWN  ticker={self.ticker}  "
                f"engine={self.__class__.__name__}  remaining_bars={self._cooldown}"
            )
            self._cooldown -= 1
            return None

        if len(self._buf_15m)   < _MIN_BARS_15M:
            return None
        if len(self._buf_daily) < _MIN_BARS_DAILY:
            return None
        if len(self._buf_1h)    < _MIN_BARS_1H:
            return None

        # ── Build indicator DataFrames (precomputed fast-path or legacy) ─────
        if self._indicator_store is not None:
            # ── PRECOMPUTED MODE ─────────────────────────────────────────────
            df_15m = self._indicator_store.get_slice(
                self.ticker, "15m", self._bar_idx_15m, 120)
            if df_15m is None or df_15m.iloc[-1].isna().any():
                return None

            df_daily = self._indicator_store.get_slice(
                self.ticker, "daily", self._bar_idx_daily, 250)
            if df_daily is None or df_daily.iloc[-1].isna().any():
                return None

            df_1h = self._indicator_store.get_slice(
                self.ticker, "1h", self._bar_idx_1h, 120)
            if df_1h is None or df_1h.iloc[-1].isna().any():
                return None

            self._last_scores["ready"] = True

            df_spy: Optional[pd.DataFrame] = None
            if len(self._buf_spy) >= _MIN_BARS_SPY:
                df_spy = self._indicator_store.get_spy_slice(
                    self._bar_idx_spy, 120)
                if df_spy is not None and df_spy.iloc[-1].isna().any():
                    df_spy = None
        else:
            # ── LEGACY MODE ──────────────────────────────────────────────────
            df_15m = self._build_df(self._buf_15m, include_volume=True)
            df_15m = self._compute_15m_indicators(df_15m)
            if df_15m.iloc[-1].isna().any():
                return None

            self._cache_calls += 1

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

            self._last_scores["ready"] = True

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
                    f"{self.ticker} | [BC CACHE STATS call#{self._cache_calls}] "
                    f"daily hits={self._cache_hits_daily}/{_total_d} "
                    f"({100*self._cache_hits_daily//_total_d if _total_d else 0}%)  "
                    f"1h hits={self._cache_hits_1h}/{_total_h} "
                    f"({100*self._cache_hits_1h//_total_h if _total_h else 0}%)  "
                    f"spy hits={self._cache_hits_spy}/{_total_s} "
                    f"({100*self._cache_hits_spy//_total_s if _total_s else 0}%)"
                )

        # One-time diagnostic on the first bar that clears all warm-up gates
        if not self._first_eligible_logged:
            self._first_eligible_logged = True
            _d = self._check_daily_bias(df_daily)
            _s = True if df_spy is None else self._check_spy_filter(df_spy)
            _h = self._check_1h_confirmation(df_1h)
            _t = self._check_15m_trigger(df_15m, df_1h)
            logger.info(
                f"{self.ticker} | BC FIRST ELIGIBLE BAR @ {bar.timestamp!r}  "
                f"daily={'PASS' if _d else 'FAIL'}  "
                f"spy={'PASS' if _s else 'FAIL'}  "
                f"1h={'PASS' if _h else 'FAIL'}  "
                f"15m_trigger={'PASS' if _t is not None else 'FAIL'}"
            )
            # Gate on higher-timeframe layers — only return the 15m trigger
            # if daily, SPY, and 1H all pass (same logic as the normal path).
            return _t if (_d and _s and _h) else None

        if self.track_scores:
            daily_ok = self._check_daily_bias(df_daily)
            spy_ok   = True if df_spy is None else self._check_spy_filter(df_spy)
            h1_ok    = self._check_1h_confirmation(df_1h)
            signal   = self._check_15m_trigger(df_15m, df_1h)

            if not daily_ok:
                failed_layer = "daily"
            elif not spy_ok:
                failed_layer = "spy"
            elif not h1_ok:
                failed_layer = "1h"
            elif signal is None:
                failed_layer = "15m"
            else:
                failed_layer = None

            logger.debug(
                f"cycle={cycle_id}  eval_summary  ticker={self.ticker}  "
                f"engine={self.__class__.__name__}  "
                f"daily={'P' if daily_ok else 'F'}  "
                f"spy={'P' if spy_ok else 'F'}  "
                f"1h={'P' if h1_ok else 'F'}  "
                f"15m={'P' if signal is not None else 'F'}  "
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
            signal = self._check_15m_trigger(df_15m, df_1h)

        if signal is not None:
            self._cooldown = self.cooldown_bars
            self._state    = StrategyState.COOLDOWN
            # ── Step 5 high-conviction check ──────────────────────────────────
            if self.confluence_step5 and (
                self._last_scores["daily"]["score"] >= 5
                and self._last_scores["1h"]["score"]  >= 5
                and self._last_scores["15m"]["score"] >= 5
            ):
                signal.risk_multiplier = 1.5
                logger.debug(
                    f"{self.ticker} | BC Step 5 confirmed "
                    f"(daily={self._last_scores['daily']['score']} "
                    f"1h={self._last_scores['1h']['score']} "
                    f"15m={self._last_scores['15m']['score']}) "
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
                    f"engine={self.__class__.__name__} | NO_SIGNAL failed_layer=15m"
                )
        return signal

    def get_last_scores(self) -> dict:
        """
        Return the most recent per-layer pass/fail scores for the dashboard.

        Returns a dict with keys: ``ready``, ``spy``, ``daily``, ``1h``, ``15m``.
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
    # DataFrame construction (identical to StrategyEngine helpers)
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _build_df(buf: Deque[Bar], include_volume: bool) -> pd.DataFrame:
        """Convert a bar deque into a pandas DataFrame."""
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

        pandas-ta encodes indicator parameters in column names, so we match
        by prefix rather than hardcoding the full name.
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
    # Indicator computation
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _compute_15m_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Compute EMA(10/21), RSI(14), MACD, ATR(14), vol_sma on 15m data."""
        df.ta.ema(length=_EMA_FAST,   append=True)
        df.ta.ema(length=_EMA_MED,    append=True)
        df.ta.rsi(length=_RSI_LENGTH, append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        df.ta.atr(length=_ATR_LENGTH, append=True)
        df["vol_sma"] = df["volume"].rolling(_VOL_SMA).mean()
        return df

    @staticmethod
    def _compute_1h_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Compute EMA(10/21/50), RSI(14), MACD, vol_sma on 1H data."""
        df.ta.ema(length=_EMA_FAST,   append=True)
        df.ta.ema(length=_EMA_MED,    append=True)
        df.ta.ema(length=_EMA_SLOW,   append=True)
        df.ta.rsi(length=_RSI_LENGTH, append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        df["vol_sma"] = df["volume"].rolling(_VOL_SMA).mean()
        return df

    @staticmethod
    def _compute_daily_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Compute EMA(50), SMA(200), RSI(14), MACD, OBV on daily data."""
        df.ta.ema(length=_EMA_SLOW,   append=True)
        df.ta.sma(length=_SMA_TREND,  append=True)
        df.ta.rsi(length=_RSI_LENGTH, append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        df.ta.obv(append=True)
        return df

    @staticmethod
    def _compute_spy_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Compute EMA(50), RSI(14), MACD on SPY daily data."""
        df.ta.ema(length=_EMA_SLOW,   append=True)
        df.ta.rsi(length=_RSI_LENGTH, append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        return df

    # ─────────────────────────────────────────────────────────────────────────
    # Layer checks
    # ─────────────────────────────────────────────────────────────────────────

    def _check_daily_bias(self, df: pd.DataFrame) -> bool:
        """
        Evaluate the five daily bearish bias conditions.  All must pass.

          ① close < SMA(200)           — long-term downtrend
          ② EMA(50) declining          — EMA50[-1] < EMA50[-2]
          ③ RSI(14) < 50               — daily momentum negative
          ④ MACD histogram < 0         — momentum decelerating
          ⑤ OBV[-1] < OBV[-4]         — institutional distribution (3-bar)
        """
        ema50_col  = self._col(df, "EMA_50")
        sma200_col = self._col(df, "SMA_200")
        rsi_col    = self._col(df, "RSI_")
        macdh_col  = self._col(df, "MACDh_")
        obv_col    = self._col(df, "OBV")

        last = df.iloc[-1]
        prev = df.iloc[-2]

        if len(df) < _OBV_LOOKBACK + 2:
            return False

        obv_now  = last[obv_col]
        obv_then = df.iloc[-1 - _OBV_LOOKBACK][obv_col]

        cond1 = last["close"]   < last[sma200_col]    # ① below SMA200
        cond2 = last[ema50_col] < prev[ema50_col]     # ② EMA50 declining
        cond3 = last[rsi_col]   < 50.0                # ③ RSI < 50
        cond4 = last[macdh_col] < 0.0                 # ④ MACD hist negative
        cond5 = obv_now         < obv_then            # ⑤ OBV falling

        score  = sum([cond1, cond2, cond3, cond4, cond5])
        passed = score >= self.min_daily_score
        logger.debug(
            f"cycle={self._current_cycle_id}  layer=daily  ticker={self.ticker}  "
            f"score={score}/5  need={self.min_daily_score}  result={'PASS' if passed else 'FAIL'}  "
            f"belowSMA200={cond1}  EMA50decl={cond2}  "
            f"RSI<50={cond3}  MACDh<0={cond4}  OBVfalling={cond5}"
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
                f"| belowSMA200={_b(cond1)} EMA50decl={_b(cond2)} RSI<50={_b(cond3)} "
                f"MACDh<0={_b(cond4)} OBVfalling={_b(cond5)}"
            )
        return passed

    def _check_spy_filter(self, df: pd.DataFrame) -> bool:
        """
        Evaluate the three SPY bearish conditions.  All must pass.

          ① SPY close < EMA(50)
          ② SPY RSI(14) < 50
          ③ SPY MACD histogram < 0
        """
        ema50_col = self._col(df, "EMA_50")
        rsi_col   = self._col(df, "RSI_")
        macdh_col = self._col(df, "MACDh_")

        last  = df.iloc[-1]
        cond1 = last["close"]   < last[ema50_col]
        cond2 = last[rsi_col]   < 50.0
        cond3 = last[macdh_col] < 0.0

        score  = sum([cond1, cond2, cond3])
        passed = score >= self.min_spy_score
        logger.debug(
            f"cycle={self._current_cycle_id}  layer=spy  ticker={self.ticker}  "
            f"score={score}/3  need={self.min_spy_score}  result={'PASS' if passed else 'FAIL'}  "
            f"belowEMA50={cond1}  RSI<50={cond2}  MACDh<0={cond3}"
        )
        self._last_scores["spy"] = {"score": score, "max": 3, "required": self.min_spy_score, "passes": passed}
        if _td.handlers:
            _td.debug(
                f"{self._current_bar_ts} | ticker={self.ticker} engine={self.__class__.__name__} layer=spy "
                f"| score={score}/3 need={self.min_spy_score} {'PASS' if passed else 'FAIL'} "
                f"| close={last['close']:.2f} EMA50={last[ema50_col]:.2f} "
                f"RSI={last[rsi_col]:.1f} MACDh={last[macdh_col]:.4f} "
                f"| belowEMA50={_b(cond1)} RSI<50={_b(cond2)} MACDh<0={_b(cond3)}"
            )
        return passed

    def _check_1h_confirmation(self, df: pd.DataFrame) -> bool:
        """
        Evaluate the six 1H bearish confirmation conditions.  At least 4 must pass.

          ① close < EMA(50)
          ② RSI(14) between 40 – 60  (not oversold, healthy bounce)
          ③ MACD histogram < 0
          ④ EMA(10) < EMA(21)
          ⑤ bar is bearish (close < open)
          ⑥ volume > 1.5 × 20-bar volume SMA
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

        cond1 = last["close"]    < last[ema50_col]
        cond2 = _RSI_1H_LOW     <= last[rsi_col] <= _RSI_1H_HIGH
        cond3 = last[macdh_col] < 0.0
        cond4 = last[ema10_col] < last[ema21_col]
        cond5 = last["close"]   < last["open"]
        cond6 = vol_ok

        score  = sum([cond1, cond2, cond3, cond4, cond5, cond6])
        passed = score >= self.min_1h_score
        logger.debug(
            f"cycle={self._current_cycle_id}  layer=1h  ticker={self.ticker}  "
            f"score={score}/6  need={self.min_1h_score}  result={'PASS' if passed else 'FAIL'}  "
            f"belowEMA50={cond1}  RSI_zone={cond2}  MACDh<0={cond3}  "
            f"EMA_align={cond4}  bearish={cond5}  vol_ok={cond6}"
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
                f"| belowEMA50={_b(cond1)} RSI_zone={_b(cond2)} MACDh<0={_b(cond3)} "
                f"EMA_align={_b(cond4)} bearish={_b(cond5)} vol_ok={_b(cond6)}"
            )
        return passed

    def _check_15m_trigger(
        self,
        df15: pd.DataFrame,
        df1h: pd.DataFrame,
    ) -> Optional[EntrySignal]:
        """
        Evaluate the seven 15m bearish trigger conditions and compute trade
        parameters when the threshold is met.

        Conditions (≥4 of 7 must pass):
          ① close < EMA(10)
          ② close < EMA(21)
          ③ RSI(14) between 30 – 55
          ④ MACD histogram < 0
          ⑤ volume > 1.2 × 20-bar volume SMA
          ⑥ bar is bearish (close < open)
          ⑦ close < min(low of previous 5 bars)   — breakdown

        SL construction (lowest candidate = tightest stop for a short):
          candidate_1 = entry + ATR(14) × 1.0
          candidate_2 = highest high of last 20 bars on 15m
          candidate_3 = 1H EMA(50) + ATR(14) × 0.3
          SL = min(valid candidates)   [must be > entry]

        TP = entry − 3.0 × (SL − entry)   [1:3 R:R]

        Returns:
            EntrySignal with direction="short" if all conditions pass and
            trade parameters are valid, otherwise None.
        """
        ema10_col = self._col(df15, "EMA_10")
        ema21_col = self._col(df15, "EMA_21")
        rsi_col   = self._col(df15, "RSI_")
        macdh_col = self._col(df15, "MACDh_")
        atr_col   = self._col(df15, "ATRr_")

        ema50_1h_col = self._col(df1h, "EMA_50")

        last     = df15.iloc[-1]
        atr      = last[atr_col]
        ema50_1h = df1h.iloc[-1][ema50_1h_col]

        # Condition ⑦: breakdown below min low of prev _CONSOL_BARS bars
        # Requires at least _CONSOL_BARS + 1 rows (prev bars + current bar)
        if len(df15) < _CONSOL_BARS + 2:
            return None

        consol_low = df15["low"].iloc[-(1 + _CONSOL_BARS):-1].min()

        vol_sma = last["vol_sma"]
        vol_ok  = (
            not pd.isna(vol_sma) and
            last["volume"] > _VOL_MULT_15M * vol_sma
        )

        # ── Seven conditions ──────────────────────────────────────────────────
        cond1 = last["close"]    < last[ema10_col]
        cond2 = last["close"]    < last[ema21_col]
        cond3 = _RSI_15M_LOW    <= last[rsi_col] <= _RSI_15M_HIGH
        cond4 = last[macdh_col] < 0.0
        cond5 = vol_ok
        cond6 = last["close"]   < last["open"]
        cond7 = last["close"]   < consol_low

        score  = sum([cond1, cond2, cond3, cond4, cond5, cond6, cond7])
        logger.debug(
            f"cycle={self._current_cycle_id}  layer=15m  ticker={self.ticker}  "
            f"score={score}/7  need={self.min_15m_score}  "
            f"result={'PASS' if score >= self.min_15m_score else 'FAIL'}  "
            f"blwEMA10={cond1}  blwEMA21={cond2}  RSI_zone={cond3}  "
            f"MACDh<0={cond4}  vol_ok={cond5}  bearish={cond6}  breakdown={cond7}"
        )
        self._last_scores["15m"] = {
            "score":    score,
            "max":      7,
            "required": self.min_15m_score,
            "passes":   score >= self.min_15m_score,
        }
        if _td.handlers:
            _vol_sma_str = f"{vol_sma:.0f}" if not pd.isna(vol_sma) else "NaN"
            _td.debug(
                f"{self._current_bar_ts} | ticker={self.ticker} engine={self.__class__.__name__} layer=15m "
                f"| score={score}/7 need={self.min_15m_score} "
                f"{'PASS' if score >= self.min_15m_score else 'FAIL'} "
                f"| close={last['close']:.2f} EMA10={last[ema10_col]:.2f} "
                f"EMA21={last[ema21_col]:.2f} RSI={last[rsi_col]:.1f} "
                f"MACDh={last[macdh_col]:.4f} ATR={atr:.3f} "
                f"vol={last['volume']:.0f} vol_sma={_vol_sma_str} "
                f"consol_low={consol_low:.2f} "
                f"| blwEMA10={_b(cond1)} blwEMA21={_b(cond2)} RSI_zone={_b(cond3)} "
                f"MACDh<0={_b(cond4)} vol_ok={_b(cond5)} bearish={_b(cond6)} breakdown={_b(cond7)}"
            )

        if score < self.min_15m_score:
            return None

        # ── Compute trade parameters ──────────────────────────────────────────
        curr = list(self._buf_15m)[-1]

        # Entry: close − $0.02 (slippage — market short fills slightly below close)
        entry = round(curr.close - 0.02, 2)

        # SL candidates (all must be strictly above entry to be valid)
        swing_high    = df15["high"].iloc[-_SWING_BARS:].max()
        sl_candidate1 = entry + _ATR_SL_MULT * atr        # 1 ATR above entry
        sl_candidate2 = swing_high                         # structural resistance
        sl_candidate3 = ema50_1h + _EMA_SL_BUFF * atr     # 1H EMA50 + buffer

        # Lowest valid candidate = tightest stop (fewest dollars at risk)
        valid_sls: List[float] = [
            c for c in [sl_candidate1, sl_candidate2, sl_candidate3]
            if c > entry
        ]

        if not valid_sls:
            logger.debug(
                f"cycle={self._current_cycle_id}  15m_skip  ticker={self.ticker}  "
                f"reason=all_sl_candidates_below_entry  entry={entry:.2f}"
            )
            return None

        sl   = min(valid_sls)                    # Tightest valid stop
        risk = sl - entry                        # Dollars at risk per share
        tp   = entry - 3.0 * risk               # Fixed 1:3 R:R

        logger.debug(
            f"cycle={self._current_cycle_id}  trade_params  ticker={self.ticker}  "
            f"entry={entry:.2f}  SL={sl:.2f}  TP={tp:.2f}  "
            f"RR=1:3.00  ATR={atr:.3f}"
        )

        return EntrySignal(
            ticker      = self.ticker,
            bar         = curr,
            entry_price = entry,
            stop_loss   = sl,
            take_profit = tp,
            pattern     = SetupPattern.BEARISH_CONFLUENCE,
            direction   = "short",
        )
