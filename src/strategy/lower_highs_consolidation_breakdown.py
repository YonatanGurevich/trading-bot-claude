"""
lower_highs_consolidation_breakdown.py — Bearish consolidation breakdown strategy engine.

Short-only, day-trade.  Identifies a downtrending stock that is forming a
descending-triangle / falling-resistance consolidation (repeated lower highs while
price compresses), then enters on the confirmed downward breakdown of that range.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
STRATEGY — Lower Highs Consolidation Breakdown
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

LAYER 1 — Daily bias (all 5 must pass):
  ① close < EMA(50) AND EMA(50) < SMA(200) — price in confirmed downtrend
  ② RSI(14) < 50                            — daily momentum negative
  ③ MACD histogram < 0                       — daily momentum decelerating
  ④ Lower highs on daily (last 30 bars)     — descending resistance structure
  ⑤ ADX(14) < 35                            — not trending too hard; room to consolidate

LAYER 2 — 1-Hour confirmation (≥ 4 of 6 must pass):
  ① Tight consolidation: BB width at 20-period low OR ADX(14) < 25
  ② At least two successive lower highs in the last 20 1H bars
  ③ close < EMA(50)                         — intermediate trend still bearish
  ④ RSI(14) between 35 – 55                 — momentum constructive (weak), not oversold
  ⑤ MACD histogram < 0 or turning negative  — momentum negative or deteriorating
  ⑥ Volume < 1.2 × 20-bar volume SMA        — subdued (coiling, not squeezing)

LAYER 3 — 15-Minute entry trigger (≥ 4 of 7 must pass):
  ① close < min(low of previous 10 bars)   — breakdown below consolidation bottom
  ② volume > 1.8 × 20-bar volume SMA       — above-average breakdown volume
  ③ close < open                            — trigger bar is bearish
  ④ RSI(14) < 45 and falling               — momentum confirming breakdown
  ⑤ MACD histogram < 0 and expanding       — momentum accelerating to downside
  ⑥ close < lower Bollinger Band           — price breaking out of the squeeze
  ⑦ Lower highs pattern on 15m (last 20 bars) — structure confirms the breakdown

SPY FILTER (≥ 2 of 3 must pass — applied when SPY data is available):
  ① SPY close < EMA(50)
  ② SPY RSI(14) < 50
  ③ SPY MACD histogram < 0

TRADE PARAMETERS:
  Entry      = close of the 15m trigger bar − $0.02   (slippage buffer)
  Stop-Loss  = min of (all candidates above entry):
                   entry + 1.0 × ATR(14) on 15m
                   highest high of last 20 bars on 15m  (consolidation ceiling)
                   1H EMA(50) + 0.3 × ATR(14) on 15m
               (the lowest candidate above entry = tightest stop, consistent
                with BearishConfluenceEngine approach for shorts)
  Take-Profit = entry − 3.0 × (stop_loss − entry)     ← fixed 1:3 R:R
  Cooldown    = 5 bars (75 min) after any signal

Short Borrow Filter (applied before any order):
  Uses IBKRConnector.query_short_availability() — fails safe (skips signal)
  if shares available or borrow fee threshold is breached.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Indicator library: pandas-ta 0.4.x (requires Python ≥ 3.12)
"""

from __future__ import annotations

import logging
from collections import deque
from typing import Deque, Dict, List, Optional

import numpy as np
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

_EMA_FAST:       int   = 10
_EMA_MED:        int   = 21
_EMA_SLOW:       int   = 50
_SMA_TREND:      int   = 200
_RSI_LENGTH:     int   = 14
_MACD_FAST:      int   = 12
_MACD_SLOW:      int   = 26
_MACD_SIGNAL:    int   = 9
_ATR_LENGTH:     int   = 14
_ADX_LENGTH:     int   = 14
_BB_PERIOD:      int   = 20
_BB_STD:         float = 2.0
_VOL_SMA:        int   = 20

# Daily layer thresholds
_ADX_MAX_DAILY:       float = 35.0   # ADX < 35 → room to consolidate
_SWING_LOOKBACK_D:    int   = 30     # Daily bars searched for swing highs

# 1H layer thresholds
_ADX_MAX_1H:          float = 25.0   # ADX < 25 → tight consolidation
_RSI_1H_LOW:          float = 35.0   # RSI range for bearish consolidation zone
_RSI_1H_HIGH:         float = 55.0
_VOL_SUBDUED_MULT:    float = 1.2    # Subdued: volume < SMA × this
_BB_WIDTH_LOOKBACK:   int   = 20     # Compare current BBW against this many prior bars
_SWING_LOOKBACK_1H:   int   = 20     # 1H bars searched for swing highs
_H1_MIN_SCORE:        int   = 4

# 15m layer thresholds
_BREAKDOWN_BARS:      int   = 10     # Look-back for consolidation-low (breakdown below)
_VOL_BREAKOUT_MULT:   float = 1.8    # Breakdown volume must exceed SMA × this
_RSI_15M_MAX:         float = 45.0   # RSI < this for breakdown condition
_SWING_LOOKBACK_15M:  int   = 20     # 15m bars searched for swing highs
_SWING_BARS:          int   = 20     # SL: highest high look-back on 15m
_ATR_SL_MULT:         float = 1.0    # SL candidate: entry + ATR × this
_EMA_SL_BUFF:         float = 0.3    # 1H EMA50 SL buffer: ema50_1h + ATR × this
_15M_MIN_SCORE:       int   = 4

# SPY filter
_SPY_MIN_SCORE:       int   = 2      # Only 2 of 3 required (looser than confluence)

# Cooldown
_COOLDOWN_BARS:       int   = 5

# Minimum bars required per timeframe before any indicators are reliable.
_MIN_BARS_15M:    int = _MACD_SLOW + _MACD_SIGNAL + 5   # ≈ 40
_MIN_BARS_1H:     int = _EMA_SLOW + 5                   # ≈ 55
_MIN_BARS_DAILY:  int = _SMA_TREND + 10                 # ≈ 210
_MIN_BARS_SPY:    int = _EMA_SLOW + 5                   # ≈ 55


# ─────────────────────────────────────────────────────────────────────────────
# LowerHighsConsolidationBreakdown
# ─────────────────────────────────────────────────────────────────────────────

class LowerHighsConsolidationBreakdown(StrategyBase):
    """
    Evaluates the "Lower Highs Consolidation Breakdown" strategy across three timeframes.

    Identifies stocks in a downtrend that are forming descending resistance (lower highs)
    while price compresses into a consolidation range, then enters short on the confirmed
    downward breakdown of that range with increased volume.

    The Backtester and LiveTrader drive the engine via the same interface as all other
    strategy engines:
      1. update_daily(bar)     — ingest each new daily bar
      2. update_spy_daily(bar) — ingest each new SPY daily bar
      3. update_1h(bar)        — ingest each new 1H bar
      4. process_15m(bar)      — evaluate all four layers; returns EntrySignal or None

    All four layers must achieve their minimum score simultaneously.  The engine
    enforces a cooldown after every signal to prevent immediate re-entry.

    Note on short borrow: the short borrow filter is enforced at the LiveTrader layer
    (same as BearishConfluenceEngine) via IBKRConnector.query_short_availability().
    The Backtester does not apply the borrow filter (no IBKR connection available).

    Args:
        ticker:          Ticker symbol (used in log messages and signals).
        min_daily_score: Minimum daily conditions that must pass (default 5 = all).
        min_1h_score:    Minimum 1H conditions that must pass (default 4 of 6).
        min_15m_score:   Minimum 15m conditions that must pass (default 4 of 7).
        min_spy_score:   Minimum SPY conditions that must pass (default 2 of 3).
        cooldown_bars:   15m bars to skip after a signal fires (default 5).
    """

    name = "bearish_consolidation"

    def __init__(
        self,
        ticker:          str,
        min_daily_score: int  = 5,
        min_1h_score:    int  = _H1_MIN_SCORE,
        min_15m_score:   int  = _15M_MIN_SCORE,
        min_spy_score:   int  = _SPY_MIN_SCORE,
        cooldown_bars:   int  = _COOLDOWN_BARS,
        track_scores:    bool = True,
        indicator_store: Optional[PrecomputedIndicatorStore] = None,
    ) -> None:
        self.ticker          = ticker
        self.min_daily_score = min_daily_score
        self.min_1h_score    = min_1h_score
        self.min_15m_score   = min_15m_score
        self.min_spy_score   = min_spy_score
        self.cooldown_bars   = cooldown_bars
        self.track_scores    = track_scores

        # ── Precomputed indicator store (backtest optimisation) ───────────────
        self._indicator_store: Optional[PrecomputedIndicatorStore] = indicator_store
        self._bar_idx_15m:   int = -1
        self._bar_idx_1h:    int = -1
        self._bar_idx_daily: int = -1
        self._bar_idx_spy:   int = -1

        # Rolling bar buffers — older bars drop off the left when full.
        self._buf_15m:   Deque[Bar] = deque(maxlen=120)
        self._buf_1h:    Deque[Bar] = deque(maxlen=120)
        self._buf_daily: Deque[Bar] = deque(maxlen=260)
        self._buf_spy:   Deque[Bar] = deque(maxlen=250)

        self._cooldown: int  = 0
        self._first_eligible_logged: bool = False
        self._state: StrategyState = StrategyState.WATCHING

        # Current cycle_id (set at the top of process_15m for each evaluation).
        self._current_cycle_id: str = ""

        # Dashboard layer scores (same structure as the other engines)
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
        """Ingest a new completed SPY daily bar (market bias filter)."""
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
        historical bars through process_15m() rebuilds indicators from scratch on
        every bar — most of that work is discarded because the deque only retains
        the last 120 bars.

        Call process_15m() once on the final live bar after this to initialise
        _last_scores and cooldown state.

        Args:
            bars: Historical 15m bars in chronological order (oldest first).
        """
        for bar in bars:
            self._buf_15m.append(bar)
            self._bar_idx_15m += 1

    def process_15m(self, bar: Bar, cycle_id: str = "") -> Optional[EntrySignal]:
        """
        Ingest the next 15-minute bar and evaluate all four strategy layers.

        Must be called for every 15m bar (even while in a trade) so the
        rolling indicator window stays current.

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

        # ── Warm-up guards ────────────────────────────────────────────────────
        if len(self._buf_15m)   < _MIN_BARS_15M:   return None
        if len(self._buf_daily) < _MIN_BARS_DAILY:  return None
        if len(self._buf_1h)    < _MIN_BARS_1H:     return None

        # ── Build indicator DataFrames (precomputed fast-path or legacy) ─────
        if self._indicator_store is not None:
            # ── PRECOMPUTED MODE ─────────────────────────────────────────────
            df_15m = self._indicator_store.get_slice(
                self.ticker, "15m", self._bar_idx_15m, 120)
            if df_15m is None or df_15m.iloc[-1].isna().any():
                return None

            df_daily = self._indicator_store.get_slice(
                self.ticker, "daily", self._bar_idx_daily, 260)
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
                    f"{self.ticker} | [CB-Bear CACHE STATS call#{self._cache_calls}] "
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
            _t = self._check_15m_trigger(df_15m, df_1h)
            logger.info(
                f"{self.ticker} | [Consolidation-Bear] FIRST ELIGIBLE BAR @ {bar.timestamp!r}  "
                f"daily={'PASS' if _d else 'FAIL'}  "
                f"spy={'PASS' if _s else 'FAIL'}  "
                f"1h={'PASS' if _h else 'FAIL'}  "
                f"15m_trigger={'PASS' if _t is not None else 'FAIL'}"
            )
            # Gate on higher-timeframe layers — only return the 15m trigger
            # if daily, SPY, and 1H all pass (same logic as the normal path).
            return _t if (_d and _s and _h) else None

        if self.track_scores:
            # ── Live/dashboard: evaluate all layers unconditionally ────────────
            # This keeps _last_scores fresh for the real-time dashboard even when
            # an earlier layer fails.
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
            # ── Backtest: early-exit on first failing layer (fast path) ────────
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
            if _td.handlers:
                _rr = abs(signal.take_profit - signal.entry_price) / max(
                    abs(signal.entry_price - signal.stop_loss), 0.0001)
                _td.debug(
                    f"{self._current_bar_ts} | ticker={self.ticker} "
                    f"engine={self.__class__.__name__} "
                    f"| SIGNAL entry={signal.entry_price:.2f} SL={signal.stop_loss:.2f} "
                    f"TP={signal.take_profit:.2f} RR=1:{_rr:.2f}"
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
        """
        return dict(self._last_scores)

    def reset(self) -> None:
        """Clear cooldown so the engine can scan for the next setup immediately."""
        self._cooldown = 0
        self._state    = StrategyState.WATCHING

    # ─────────────────────────────────────────────────────────────────────────
    # DataFrame construction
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
        """Return the first column name that starts with ``prefix``."""
        if prefix not in self._col_cache:
            matches = [c for c in df.columns if c.startswith(prefix)]
            if not matches:
                raise KeyError(
                    f"No column starting with '{prefix}'. Available: {list(df.columns)}"
                )
            self._col_cache[prefix] = matches[0]
        return self._col_cache[prefix]

    # ─────────────────────────────────────────────────────────────────────────
    # Indicator computation
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _compute_daily_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute indicators for the daily bias layer.

        Appended columns: EMA_50, SMA_200, RSI_14, MACDh_12_26_9, ADX_14
        """
        df.ta.ema(length=_EMA_SLOW,   append=True)
        df.ta.sma(length=_SMA_TREND,  append=True)
        df.ta.rsi(length=_RSI_LENGTH, append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        df.ta.adx(length=_ADX_LENGTH, append=True)
        return df

    @staticmethod
    def _compute_1h_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute indicators for the 1H confirmation layer.

        Appended columns: EMA_50, RSI_14, MACDh_12_26_9, ADX_14,
                          BBL/BBM/BBU/BBB (Bollinger Bands), vol_sma
        """
        df.ta.ema(length=_EMA_SLOW,   append=True)
        df.ta.rsi(length=_RSI_LENGTH, append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        df.ta.adx(length=_ADX_LENGTH, append=True)
        df.ta.bbands(length=_BB_PERIOD, std=_BB_STD, append=True)
        df["vol_sma"] = df["volume"].rolling(_VOL_SMA).mean()
        return df

    @staticmethod
    def _compute_15m_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute indicators for the 15m entry trigger layer.

        Appended columns: EMA_10, EMA_21, RSI_14, MACDh_12_26_9, ATRr_14,
                          BBL/BBM/BBU/BBB, vol_sma
        """
        df.ta.ema(length=_EMA_FAST,   append=True)
        df.ta.ema(length=_EMA_MED,    append=True)
        df.ta.rsi(length=_RSI_LENGTH, append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        df.ta.atr(length=_ATR_LENGTH, append=True)
        df.ta.bbands(length=_BB_PERIOD, std=_BB_STD, append=True)
        df["vol_sma"] = df["volume"].rolling(_VOL_SMA).mean()
        return df

    @staticmethod
    def _compute_spy_indicators(df: pd.DataFrame) -> pd.DataFrame:
        """Compute SPY daily indicators for the market-wide bias filter."""
        df.ta.ema(length=_EMA_SLOW,   append=True)
        df.ta.rsi(length=_RSI_LENGTH, append=True)
        df.ta.macd(fast=_MACD_FAST, slow=_MACD_SLOW, signal=_MACD_SIGNAL, append=True)
        return df

    # ─────────────────────────────────────────────────────────────────────────
    # Swing structure helper
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _has_lower_highs(high_series: pd.Series, lookback: int) -> bool:
        """
        Return True if the most recent two swing highs within ``lookback`` bars
        are descending (i.e. the later swing high is lower than the earlier one).

        A swing high is a bar whose high is strictly above both adjacent bars.
        We need at least 2 qualifying swing highs to confirm the pattern.

        Args:
            high_series: Full high series from the indicator DataFrame.
            lookback:    Number of recent bars to scan.

        Returns:
            True  — at least 2 swing highs found, and the most recent is lower.
            False — insufficient data or no descending structure.
        """
        if len(high_series) < lookback + 2:
            return False

        vals     = high_series.iloc[-lookback:].values
        mid      = vals[1:-1]
        is_swing = (mid > vals[:-2]) & (mid > vals[2:])
        swings   = mid[is_swing]

        if len(swings) < 2:
            return False

        # The most recent swing high (chronologically last) must be lower
        return bool(swings[-1] < swings[-2])

    # ─────────────────────────────────────────────────────────────────────────
    # Layer checks
    # ─────────────────────────────────────────────────────────────────────────

    def _check_daily_bias(self, df: pd.DataFrame) -> bool:
        """
        Evaluate the five daily bias conditions.  All must pass (or ≥ min_daily_score).

        Conditions:
          ① close < EMA(50) AND EMA(50) < SMA(200)  — price in confirmed downtrend
          ② RSI(14) < 50                              — daily momentum negative
          ③ MACD histogram < 0                         — daily momentum decelerating
          ④ Lower highs on daily (last 30 bars)       — descending resistance structure
          ⑤ ADX(14) < 35                              — not trending too hard; room to consolidate

        Returns:
            True if score ≥ min_daily_score.
        """
        ema50_col  = self._col(df, "EMA_50")
        sma200_col = self._col(df, "SMA_200")
        rsi_col    = self._col(df, "RSI_")
        macdh_col  = self._col(df, "MACDh_")
        adx_col    = self._col(df, "ADX_")

        last = df.iloc[-1]

        cond1 = (last["close"] < last[ema50_col]) and (last[ema50_col] < last[sma200_col])
        cond2 = last[rsi_col]   < 50.0
        cond3 = last[macdh_col] < 0.0
        cond4 = self._has_lower_highs(df["high"], lookback=_SWING_LOOKBACK_D)
        cond5 = last[adx_col]   < _ADX_MAX_DAILY

        score  = sum([cond1, cond2, cond3, cond4, cond5])
        passed = score >= self.min_daily_score
        logger.debug(
            f"cycle={self._current_cycle_id}  layer=daily  ticker={self.ticker}  "
            f"score={score}/{self.min_daily_score}  "
            f"cond1_downtrend={cond1}  cond2_rsi={cond2}  cond3_macdh={cond3}  "
            f"cond4_lower_highs={cond4}  cond5_adx={cond5}  result={'PASS' if passed else 'FAIL'}"
        )
        self._last_scores["daily"] = {"score": score, "max": 5, "required": self.min_daily_score, "passes": passed}
        if _td.handlers:
            _td.debug(
                f"{self._current_bar_ts} | ticker={self.ticker} engine={self.__class__.__name__} layer=daily "
                f"| score={score}/5 need={self.min_daily_score} {'PASS' if passed else 'FAIL'} "
                f"| close={last['close']:.2f} EMA50={last[ema50_col]:.2f} "
                f"SMA200={last[sma200_col]:.2f} RSI={last[rsi_col]:.1f} "
                f"MACDh={last[macdh_col]:.4f} ADX={last[adx_col]:.1f} "
                f"| downtrend={_b(cond1)} RSI<50={_b(cond2)} MACDh<0={_b(cond3)} "
                f"lower_highs={_b(cond4)} ADX<35={_b(cond5)}"
            )
        return passed

    def _check_spy_filter(self, df: pd.DataFrame) -> bool:
        """
        Evaluate the three SPY market-bias conditions.  At least 2 must pass.

        Conditions:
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
            f"score={score}/{self.min_spy_score}  "
            f"cond1_below_ema50={cond1}  cond2_rsi={cond2}  cond3_macdh={cond3}  "
            f"result={'PASS' if passed else 'FAIL'}"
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
        Evaluate the six 1H confirmation conditions.  At least _H1_MIN_SCORE (4) must pass.

        Conditions:
          ① Tight consolidation: BB width at 20-period low OR ADX(14) < 25
          ② At least two successive lower highs in the last 20 1H bars
          ③ close < EMA(50)                        — intermediate trend bearish
          ④ RSI(14) between 35 – 55               — momentum constructive (weak), not oversold
          ⑤ MACD histogram < 0 or turning negative — momentum negative or deteriorating
          ⑥ volume < 1.2 × 20-bar volume SMA      — subdued; coiling not squeezing
        """
        ema50_col = self._col(df, "EMA_50")
        rsi_col   = self._col(df, "RSI_")
        macdh_col = self._col(df, "MACDh_")
        adx_col   = self._col(df, "ADX_")
        bbw_col   = self._col(df, "BBB_")   # Bollinger Band Width

        last = df.iloc[-1]
        prev = df.iloc[-2] if len(df) >= 2 else last

        # Condition ①: tight consolidation
        bbw_now    = last[bbw_col]
        bbw_min_20 = df[bbw_col].iloc[-_BB_WIDTH_LOOKBACK:].min()
        bb_tight   = (not pd.isna(bbw_now)) and (bbw_now <= bbw_min_20)
        adx_tight  = last[adx_col] < _ADX_MAX_1H
        cond1      = bb_tight or adx_tight

        # Condition ②: two successive lower highs on 1H
        cond2 = self._has_lower_highs(df["high"], lookback=_SWING_LOOKBACK_1H)

        # Condition ③: price below EMA50
        cond3 = last["close"] < last[ema50_col]

        # Condition ④: RSI in bearish constructive zone (not yet oversold)
        cond4 = _RSI_1H_LOW <= last[rsi_col] <= _RSI_1H_HIGH

        # Condition ⑤: MACD negative OR deteriorating (turning down from positive territory)
        macdh_now  = last[macdh_col]
        macdh_prev = prev[macdh_col]
        cond5 = (macdh_now < 0.0) or (macdh_now < macdh_prev and macdh_prev >= 0.0)

        # Condition ⑥: subdued volume (coiling, not short-squeezing)
        vol_sma = last["vol_sma"]
        cond6   = (not pd.isna(vol_sma)) and (last["volume"] < _VOL_SUBDUED_MULT * vol_sma)

        score  = sum([cond1, cond2, cond3, cond4, cond5, cond6])
        passed = score >= self.min_1h_score
        logger.debug(
            f"cycle={self._current_cycle_id}  layer=1h  ticker={self.ticker}  "
            f"score={score}/{self.min_1h_score}  "
            f"cond1_tight={cond1}  cond2_lower_highs={cond2}  cond3_below_ema50={cond3}  "
            f"cond4_rsi_zone={cond4}  cond5_macd_neg={cond5}  cond6_subdued_vol={cond6}  "
            f"result={'PASS' if passed else 'FAIL'}"
        )
        self._last_scores["1h"] = {"score": score, "max": 6, "required": self.min_1h_score, "passes": passed}
        if _td.handlers:
            _td.debug(
                f"{self._current_bar_ts} | ticker={self.ticker} engine={self.__class__.__name__} layer=1h "
                f"| score={score}/6 need={self.min_1h_score} {'PASS' if passed else 'FAIL'} "
                f"| close={last['close']:.2f} EMA50={last[ema50_col]:.2f} "
                f"RSI={last[rsi_col]:.1f} MACDh={macdh_now:.4f} MACDh_prev={macdh_prev:.4f} "
                f"ADX={last[adx_col]:.1f} BBW={bbw_now:.4f} BBW_min20={bbw_min_20:.4f} "
                f"vol={last['volume']:.0f} vol_sma={vol_sma:.0f} "
                f"| tight={_b(cond1)} lower_highs={_b(cond2)} belowEMA50={_b(cond3)} "
                f"RSI_zone={_b(cond4)} MACD_neg={_b(cond5)} subdued_vol={_b(cond6)}"
            )
        return passed

    def _check_15m_trigger(
        self,
        df15: pd.DataFrame,
        df1h: pd.DataFrame,
    ) -> Optional[EntrySignal]:
        """
        Evaluate the seven 15m trigger conditions and compute trade parameters.

        Conditions (≥ _15M_MIN_SCORE of 7 must pass):
          ① close < min(low of previous 10 bars)    — breakdown below consolidation bottom
          ② volume > 1.8 × 20-bar volume SMA         — above-average breakdown volume
          ③ close < open                              — trigger bar is bearish
          ④ RSI(14) < 45 and falling (<[-2])          — momentum confirming breakdown
          ⑤ MACD histogram < 0 and expanding (<[-2]) — momentum accelerating to downside
          ⑥ close < lower Bollinger Band              — price breaking out of the squeeze
          ⑦ Lower highs pattern on 15m (last 20 bars)— structure confirms the breakdown

        SL construction (lowest candidate above entry = tightest short stop):
          sl_1 = entry + ATR(14)
          sl_2 = highest high of last 20 bars on 15m   (consolidation ceiling)
          sl_3 = 1H EMA(50) + 0.3 × ATR(14)
          SL = min(sl_1, sl_2, sl_3) — tightest valid stop (all must be > entry)

        TP = entry − 3.0 × (SL − entry)    [1:3 risk-reward]

        Returns:
            EntrySignal (direction="short") if conditions pass and trade parameters are
            valid, else None.
        """
        ema50_1h_col = self._col(df1h, "EMA_50")
        rsi_col      = self._col(df15, "RSI_")
        macdh_col    = self._col(df15, "MACDh_")
        atr_col      = self._col(df15, "ATRr_")
        bbl_col      = self._col(df15, "BBL_")   # Lower Bollinger Band

        last     = df15.iloc[-1]
        prev     = df15.iloc[-2] if len(df15) >= 2 else last
        atr      = last[atr_col]
        ema50_1h = df1h.iloc[-1][ema50_1h_col]

        # Need enough bars for the breakdown look-back
        if len(df15) < _BREAKDOWN_BARS + 2:
            return None

        # Consolidation bottom: lowest low of the previous _BREAKDOWN_BARS bars
        consol_low = df15["low"].iloc[-(1 + _BREAKDOWN_BARS):-1].min()

        vol_sma = last["vol_sma"]
        vol_ok  = (not pd.isna(vol_sma)) and (last["volume"] > _VOL_BREAKOUT_MULT * vol_sma)

        # Condition ①: breakdown below consolidation low
        cond1 = last["close"] < consol_low

        # Condition ②: high volume confirming the breakdown
        cond2 = vol_ok

        # Condition ③: bar is bearish
        cond3 = last["close"] < last["open"]

        # Condition ④: RSI below threshold AND falling
        rsi_now  = last[rsi_col]
        rsi_prev = prev[rsi_col]
        cond4    = (rsi_now < _RSI_15M_MAX) and (rsi_now < rsi_prev)

        # Condition ⑤: MACD histogram negative AND expanding (more negative)
        macdh_now  = last[macdh_col]
        macdh_prev = prev[macdh_col]
        cond5      = (macdh_now < 0.0) and (macdh_now < macdh_prev)

        # Condition ⑥: close below lower Bollinger Band (price breaking out of squeeze)
        bbl_now = last[bbl_col]
        cond6   = (not pd.isna(bbl_now)) and (last["close"] < bbl_now)

        # Condition ⑦: lower highs structure on 15m confirms valid breakdown
        cond7 = self._has_lower_highs(df15["high"], lookback=_SWING_LOOKBACK_15M)

        score = sum([cond1, cond2, cond3, cond4, cond5, cond6, cond7])
        logger.debug(
            f"cycle={self._current_cycle_id}  layer=15m  ticker={self.ticker}  "
            f"score={score}/{self.min_15m_score}  "
            f"cond1_breakdown={cond1}  cond2_vol={cond2}  cond3_bearish={cond3}  "
            f"cond4_rsi_falling={cond4}  cond5_macd_exp={cond5}  cond6_below_bbl={cond6}  "
            f"cond7_lower_highs={cond7}"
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
                f"| close={last['close']:.2f} open={last['open']:.2f} "
                f"RSI={rsi_now:.1f} RSI_prev={rsi_prev:.1f} "
                f"MACDh={macdh_now:.4f} MACDh_prev={macdh_prev:.4f} "
                f"ATR={atr:.3f} BBL={bbl_now:.2f} "
                f"consol_low={consol_low:.2f} "
                f"vol={last['volume']:.0f} vol_sma={_vol_sma_str} "
                f"| breakdown={_b(cond1)} vol_ok={_b(cond2)} bearish={_b(cond3)} "
                f"RSI_falling={_b(cond4)} MACD_exp={_b(cond5)} belowBBL={_b(cond6)} "
                f"lower_highs={_b(cond7)}"
            )

        if score < self.min_15m_score:
            return None

        # ── Compute trade parameters ──────────────────────────────────────────
        curr  = list(self._buf_15m)[-1]
        entry = round(curr.close - 0.02, 2)   # Market-order slippage (short: subtract)

        # SL candidates — all must be strictly above entry for a short
        swing_high    = df15["high"].iloc[-_SWING_BARS:].max()
        sl_candidate1 = entry + _ATR_SL_MULT * atr
        sl_candidate2 = swing_high
        sl_candidate3 = ema50_1h + _EMA_SL_BUFF * atr

        valid_sls: List[float] = [
            c for c in [sl_candidate1, sl_candidate2, sl_candidate3]
            if c > entry
        ]

        if not valid_sls:
            logger.debug(
                f"cycle={self._current_cycle_id}  layer=15m  ticker={self.ticker}  "
                f"result=SKIP  reason=no_valid_sl  entry={entry:.2f}"
            )
            return None

        # Tightest valid stop above entry (lowest price above entry = smallest risk per share)
        sl = min(valid_sls)
        tp = entry - 3.0 * (sl - entry)

        risk   = sl - entry
        reward = entry - tp
        logger.debug(
            f"cycle={self._current_cycle_id}  trade_params  ticker={self.ticker}  "
            f"entry={entry:.2f}  sl={sl:.2f}  tp={tp:.2f}  "
            f"rr=1:{reward/risk:.2f}  atr={atr:.3f}"
        )

        return EntrySignal(
            ticker      = self.ticker,
            bar         = curr,
            entry_price = entry,
            stop_loss   = sl,
            take_profit = tp,
            pattern     = SetupPattern.BEARISH_CONSOLIDATION,
            direction   = "short",
        )
