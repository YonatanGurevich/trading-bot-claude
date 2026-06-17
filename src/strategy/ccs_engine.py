"""
ccs_engine.py — Conviction Cascade Strategy (CCS) engine.

The engine is fully driven by a configuration dictionary loaded from a CCS
JSON file (e.g. ``data/schemes/CCS-configurations/ccs_baseline_config.json``).
It evaluates a 6-layer cascade on every closed 5-minute bar using the latest
available higher-timeframe data (Daily / 1H / 15min) and produces an
``EntrySignal`` when all enabled layers pass.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DESIGN PRINCIPLES
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. Mandatory config dict — no default constructor.
   Every CCSEngine must be fully configured at instantiation time.

2. Four-timeframe architecture.
   CCS uses daily / 1H / 15min / 5min.
   The 5-minute bar is the trigger timeframe; 15-minute bars feed the momentum
   setup layer.  The engine implements both ``process_15m`` (buffer-only,
   always returns None) and ``process_5m`` (full cascade evaluation).

3. Session VWAP.
   The engine maintains a running session VWAP that resets at the start of
   each trading day (9:30 ET).  VWAP values are injected into the 5min
   DataFrame as a ``vwap`` column so that the ``vwap_compare`` condition
   evaluator can reference them.

4. Emergency exit.
   When a 1H bar closes below the configured EMA threshold (default: 21 EMA),
   the engine raises an ``is_emergency_exit`` flag.  The Backtester checks
   this flag on every event and force-closes the open position if set.

5. Layer evaluation semantics:
   A layer passes when (a) all ``required: true`` conditions pass AND
   (b) total passing conditions ≥ the layer's ``required`` threshold.
   ALL enabled layers must pass before a signal is generated.

6. Currently long-only.  A ``direction`` field is reserved for future use.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CONFIGURATION SCHEMA (condensed)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

{
  "name": "...",
  "direction": "long",
  "timeframes": { "daily": "1d", "h1": "1h", "m15": "15m", "m5": "5m" },
  "layers": [
    {
      "name": "...",
      "enabled": true,
      "timeframe": "daily" | "h1" | "m15" | "m5",
      "symbol": "SPY",
      "required": 2,
      "conditions": [ { "id": "...", "type": "...", ... } ]
    }
  ],
  "entry": { "type": "close_plus_slippage", "slippage": 0.02 },
  "risk": {
    "stop_loss": {
      "type": "max_of",
      "components": [
        { "type": "trigger_low_atr", "timeframe": "m5", "length": 14,
          "multiplier": 0.5 },
        { "type": "lowest_low", "timeframe": "m5", "lookback": 10 }
      ]
    },
    "take_profit": { "type": "risk_reward", "ratio": 3.0 }
  },
  "filters": { "atr_pct_limit": 0.02 },
  "emergency_exit": {
    "timeframe": "h1",
    "indicator": "ema",
    "length": 21,
    "condition": "price_below"
  },
  "execution": {
    "cooldown_bars": 15,
    "no_entry_after": "15:30",
    "force_exit_time": "15:45",
    "timezone": "America/New_York"
  }
}
"""

from __future__ import annotations

import logging
from collections import deque
from datetime import date, datetime, timezone
from typing import Deque, Dict, List, Optional

import numpy as np
import pandas as pd
import pandas_ta as ta  # noqa: F401

try:
    from zoneinfo import ZoneInfo
except ImportError:  # Python < 3.9 fallback
    from backports.zoneinfo import ZoneInfo  # type: ignore[no-redef]

from src.strategy.ccs_conditions import evaluate_ccs_condition
from src.core.models import Bar, EntrySignal, SetupPattern
from src.strategy.base import StrategyBase

# Import for type hints only; avoids circular imports at runtime.
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from src.core.indicator_precomputer import PrecomputedIndicatorStore

logger = logging.getLogger(__name__)

# ── Trading-decisions logger (separate file, active only with --log-trading-decisions)
_td = logging.getLogger("trading_decisions")
_b = lambda x: "T" if x else "F"  # noqa: E731 — compact bool formatter for td log
from src.core.trading_decisions_logger import fmt_bar_ts as _fmt_bar_ts

# ── Constants ────────────────────────────────────────────────────────────────

# Maximum bars kept in each rolling buffer.
_BUFFER_MAXLEN     = 300   # daily / 1h / 15m / spy
_BUFFER_MAXLEN_5M  = 400   # 5m (≈ 33 hours of trading data)

# Minimum bars required before the engine will produce signals.
_MIN_DAILY_BARS: int = 210   # EMA(200) + buffer
_MIN_1H_BARS:   int = 55    # EMA(55) + buffer
_MIN_15M_BARS:  int = 40    # MACD(12,26,9) + RSI(14) + buffer
_MIN_5M_BARS:   int = 40    # BB(20) + SMA(20) of BB bandwidth + buffer

# Timezone for session VWAP reset.
_ET = ZoneInfo("America/New_York")
_UTC = timezone.utc


def _bars_to_df(bars: deque) -> pd.DataFrame:
    """
    Convert a deque of Bar objects into a pandas DataFrame with columns
    open, high, low, close, volume (index is a simple integer range).
    """
    return pd.DataFrame(
        {
            "open":   [b.open   for b in bars],
            "high":   [b.high   for b in bars],
            "low":    [b.low    for b in bars],
            "close":  [b.close  for b in bars],
            "volume": [b.volume for b in bars],
        }
    )


class CCSEngine(StrategyBase):
    """
    Conviction Cascade Strategy engine.

    Driven entirely by a config dict parsed from a CCS JSON file.  Evaluates
    a 6-layer cascade on every 5-minute bar with multi-timeframe confluence
    from Daily, 1H, and 15min layers.

    Args:
        ticker: The ticker symbol this engine instance trades.
        config: Mandatory CCS configuration dict.  Must not be empty or None.

    Raises:
        ValueError: If ``config`` is None/empty or contains structural errors.
    """

    name = "ccs"

    def __init__(
        self,
        ticker: str,
        config: dict,
        indicator_store: Optional["PrecomputedIndicatorStore"] = None,
    ) -> None:
        if not config:
            raise ValueError("CCSEngine requires a non-empty config dict.")

        self._ticker: str  = ticker
        self._config: dict = config

        # ── Parse and validate layers at construction time (fail-fast) ───────
        self._layers: List[dict] = self._parse_layers(config.get("layers", []))

        # ── Direction (long-only for now) ────────────────────────────────────
        self._direction: str = config.get("direction", "long")

        # ── Entry / risk / execution settings ────────────────────────────────
        entry_cfg             = config.get("entry", {})
        self._slippage: float = float(entry_cfg.get("slippage", 0.02))

        risk_cfg               = config.get("risk", {})
        tp_cfg                 = risk_cfg.get("take_profit", {})
        self._rr_ratio: float  = float(tp_cfg.get("ratio", 3.0))
        self._sl_config: dict  = risk_cfg.get("stop_loss", {})

        exec_cfg = config.get("execution", {})
        self._cooldown_total: int = int(exec_cfg.get("cooldown_bars", 15))

        # ── Filters ──────────────────────────────────────────────────────────
        filters_cfg = config.get("filters", {})
        self._atr_pct_limit: float = float(filters_cfg.get("atr_pct_limit", 0.02))

        # ── Emergency exit configuration ─────────────────────────────────────
        self._emergency_cfg: Optional[dict] = config.get("emergency_exit", None)

        # ── Rolling bar buffers ──────────────────────────────────────────────
        self._daily_bars:     Deque[Bar] = deque(maxlen=_BUFFER_MAXLEN)
        self._1h_bars:        Deque[Bar] = deque(maxlen=_BUFFER_MAXLEN)
        self._15m_bars:       Deque[Bar] = deque(maxlen=_BUFFER_MAXLEN)
        self._5m_bars:        Deque[Bar] = deque(maxlen=_BUFFER_MAXLEN_5M)
        self._spy_daily_bars: Deque[Bar] = deque(maxlen=_BUFFER_MAXLEN)

        # ── Precomputed indicator store (backtest optimisation) ───────────────
        # When set, get_slice() replaces _bars_to_df() + per-bar pandas_ta calls.
        self._indicator_store: Optional["PrecomputedIndicatorStore"] = indicator_store
        # Per-timeframe bar index tracking (only meaningful in precomputed mode).
        # Incremented each time a bar is appended, staying synchronised with the
        # full-series integer index used by the store.
        self._bar_idx_daily: int = -1
        self._bar_idx_1h:    int = -1
        self._bar_idx_15m:   int = -1
        self._bar_idx_5m:    int = -1
        self._bar_idx_spy:   int = -1

        # ── Session VWAP state ───────────────────────────────────────────────
        # Cumulative typical_price × volume and cumulative volume, reset daily.
        self._vwap_cumtpv:  float         = 0.0
        self._vwap_cumvol:  float         = 0.0
        self._vwap_date:    Optional[date] = None
        self._vwap_values:  Deque[float]  = deque(maxlen=_BUFFER_MAXLEN_5M)

        # ── Cooldown counter ─────────────────────────────────────────────────
        self._cooldown_remaining: int = 0

        # Current cycle_id (set at the top of process_5m for each evaluation).
        self._current_cycle_id: str = ""

        # ── Last evaluation scores (for dashboard / debugging) ───────────────
        self._last_scores: Dict[str, int] = {}

        logger.debug(
            "CCSEngine '%s' initialised for %s — %d layer(s)",
            config.get("name", "unnamed"),
            ticker,
            len(self._layers),
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Config validation
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _parse_layers(raw_layers: list) -> List[dict]:
        """
        Validate the layer list from the config and return only structurally
        sound entries.  Raises ValueError on critical problems.
        """
        if not isinstance(raw_layers, list):
            raise ValueError("Config 'layers' must be a list.")
        parsed: List[dict] = []
        for i, layer in enumerate(raw_layers):
            if not isinstance(layer, dict):
                raise ValueError(f"Layer {i} is not a dict.")
            if "name" not in layer:
                raise ValueError(f"Layer {i} missing 'name' field.")
            if "timeframe" not in layer:
                raise ValueError(f"Layer '{layer['name']}' missing 'timeframe' field.")
            if "conditions" not in layer or not isinstance(layer["conditions"], list):
                raise ValueError(f"Layer '{layer['name']}' missing or invalid 'conditions'.")
            parsed.append(layer)
        return parsed

    # ──────────────────────────────────────────────────────────────────────────
    # Bar ingestion — called by Backtester / LiveTrader in chronological order
    # ──────────────────────────────────────────────────────────────────────────

    def update_daily(self, bar: Bar) -> None:
        """Append a new daily bar for this ticker to the rolling buffer."""
        self._daily_bars.append(bar)
        self._bar_idx_daily += 1

    def update_1h(self, bar: Bar) -> None:
        """Append a new 1-hour bar for this ticker to the rolling buffer."""
        self._1h_bars.append(bar)
        self._bar_idx_1h += 1

    def update_spy_daily(self, bar: Bar) -> None:
        """Append a new SPY daily bar to the rolling buffer."""
        self._spy_daily_bars.append(bar)
        self._bar_idx_spy += 1

    def process_15m(self, bar: Bar, cycle_id: str = "") -> Optional[EntrySignal]:
        """
        Append a 15-minute bar to the rolling buffer.

        CCS does *not* trigger on 15m bars — they are used only by Layer 3
        (momentum setup).  This method always returns None.
        """
        self._15m_bars.append(bar)
        self._bar_idx_15m += 1
        return None

    # ──────────────────────────────────────────────────────────────────────────
    # Warmup helpers (live mode fast replay)
    # ──────────────────────────────────────────────────────────────────────────

    def prime_5m_buffer(self, bars: List[Bar]) -> None:
        """
        Pre-fill the 5m buffer without triggering signal evaluation.
        Used during live warmup to replay cached historical bars.
        """
        for bar in bars:
            self._5m_bars.append(bar)
            self._update_vwap(bar)

    def prime_15m_buffer(self, bars: List[Bar]) -> None:
        """Pre-fill the 15m buffer without triggering signal evaluation."""
        for bar in bars:
            self._15m_bars.append(bar)

    # ──────────────────────────────────────────────────────────────────────────
    # Session VWAP
    # ──────────────────────────────────────────────────────────────────────────

    def _update_vwap(self, bar: Bar) -> None:
        """
        Update the running session VWAP with the latest 5-minute bar.

        VWAP = cumulative(typical_price × volume) / cumulative(volume)
        typical_price = (high + low + close) / 3

        Resets at the start of each new trading day (by ET date boundary).
        """
        # Convert bar timestamp to Eastern Time for session detection.
        bar_et = bar.timestamp.replace(tzinfo=_UTC).astimezone(_ET)
        bar_date = bar_et.date()

        if bar_date != self._vwap_date:
            # New trading session — reset VWAP accumulator.
            self._vwap_cumtpv = 0.0
            self._vwap_cumvol = 0.0
            self._vwap_date   = bar_date

        typical_price = (bar.high + bar.low + bar.close) / 3.0
        self._vwap_cumtpv += typical_price * bar.volume
        self._vwap_cumvol += bar.volume

        vwap = (
            self._vwap_cumtpv / self._vwap_cumvol
            if self._vwap_cumvol > 0
            else bar.close
        )
        self._vwap_values.append(vwap)

    # ──────────────────────────────────────────────────────────────────────────
    # Emergency exit
    # ──────────────────────────────────────────────────────────────────────────

    def is_emergency_exit(self) -> bool:
        """
        Evaluate the emergency exit condition against the current 1H buffer.

        Called by the Backtester only when this engine has an open position.
        Returns True when the condition fires (e.g. 1H close < 21 EMA),
        indicating the position should be flattened immediately.

        This is a live check — no sticky flag.  The Backtester is responsible
        for only calling this when a position is open.
        """
        if self._emergency_cfg is None:
            return False

        if len(self._1h_bars) < 55:
            return False

        ema_length = int(self._emergency_cfg.get("length", 21))
        condition  = self._emergency_cfg.get("condition", "price_below")

        # ── Precomputed fast-path ──────────────────────────────────────────
        if self._indicator_store is not None:
            df_1h = self._indicator_store.get_slice(
                self._ticker, "1h", self._bar_idx_1h, 55)
            if df_1h is None or len(df_1h) < 55:
                return False
            ema_col = f"EMA_{ema_length}"
            if ema_col in df_1h.columns:
                ema_val = df_1h[ema_col].iloc[-1]
                if pd.isna(ema_val):
                    return False
                current_close = float(df_1h["close"].iloc[-1])
                ema_val = float(ema_val)
            else:
                # Column not precomputed — fall through to legacy.
                ema = ta.ema(df_1h["close"], length=ema_length)
                if ema is None or ema.empty or pd.isna(ema.iloc[-1]):
                    return False
                current_close = float(df_1h["close"].iloc[-1])
                ema_val = float(ema.iloc[-1])
        else:
            # ── Legacy path ────────────────────────────────────────────────
            df_1h = _bars_to_df(self._1h_bars)
            ema   = ta.ema(df_1h["close"], length=ema_length)

            if ema is None or ema.empty or pd.isna(ema.iloc[-1]):
                return False

            current_close = float(df_1h["close"].iloc[-1])
            ema_val       = float(ema.iloc[-1])

        if condition == "price_below" and current_close < ema_val:
            logger.info(
                "%s | CCS EMERGENCY EXIT: 1H close %.2f < EMA(%d) %.2f",
                self._ticker, current_close, ema_length, ema_val,
            )
            return True
        if condition == "price_above" and current_close > ema_val:
            logger.info(
                "%s | CCS EMERGENCY EXIT: 1H close %.2f > EMA(%d) %.2f",
                self._ticker, current_close, ema_length, ema_val,
            )
            return True

        return False

    # ──────────────────────────────────────────────────────────────────────────
    # Signal evaluation (5-minute trigger)
    # ──────────────────────────────────────────────────────────────────────────

    def process_5m(self, bar: Bar, cycle_id: str = "") -> Optional[EntrySignal]:
        """
        Evaluate all configured layers against the current state of the rolling
        buffers after appending the new 5-minute *bar*.

        Returns an ``EntrySignal`` when every enabled layer passes, otherwise
        returns None.

        The engine must receive every 5m bar even when in cooldown so that the
        rolling buffer and VWAP stay current.

        Args:
            bar:      The most-recent 5-minute bar.
            cycle_id: Optional cycle identifier for log correlation.

        Returns:
            EntrySignal if all enabled layers pass and the engine is not in
            cooldown, otherwise None.
        """
        self._5m_bars.append(bar)
        self._bar_idx_5m += 1
        self._update_vwap(bar)
        self._current_cycle_id = cycle_id
        self._current_bar_ts   = _fmt_bar_ts(bar.timestamp, bar_minutes=5)  # bar-close ET for td log

        # ── Cooldown check ───────────────────────────────────────────────────
        if self._cooldown_remaining > 0:
            logger.info(
                f"cycle={cycle_id}  COOLDOWN  ticker={self._ticker}  "
                f"engine=CCSEngine  remaining_bars={self._cooldown_remaining}"
            )
            self._cooldown_remaining -= 1
            return None

        # ── Warmup check ─────────────────────────────────────────────────────
        if (len(self._daily_bars) < _MIN_DAILY_BARS or
                len(self._1h_bars) < _MIN_1H_BARS or
                len(self._15m_bars) < _MIN_15M_BARS or
                len(self._5m_bars) < _MIN_5M_BARS):
            return None

        # ── Build indicator DataFrames (precomputed fast-path or legacy) ─────
        if self._indicator_store is not None:
            # ── PRECOMPUTED MODE: O(1) slice lookups into full-series DFs ────
            df_5m = self._indicator_store.get_slice(
                self._ticker, "5m", self._bar_idx_5m, _BUFFER_MAXLEN_5M)
            if df_5m is None:
                return None

            # Volatility filter: read ATR from precomputed column.
            atr_col = "ATRr_14"
            if atr_col in df_5m.columns:
                atr_val = df_5m[atr_col].iloc[-1]
                if not pd.isna(atr_val) and bar.close > 0:
                    if atr_val > self._atr_pct_limit * bar.close:
                        logger.debug(
                            f"cycle={cycle_id}  ticker={self._ticker}  result=SKIP  "
                            f"reason=volatility_filter  atr={atr_val:.4f}  "
                            f"limit={self._atr_pct_limit * bar.close:.4f}"
                        )
                        return None

            df_daily = self._indicator_store.get_slice(
                self._ticker, "daily", self._bar_idx_daily, _BUFFER_MAXLEN)
            if df_daily is None:
                df_daily = _bars_to_df(self._daily_bars)

            df_1h = self._indicator_store.get_slice(
                self._ticker, "1h", self._bar_idx_1h, _BUFFER_MAXLEN)
            if df_1h is None:
                df_1h = _bars_to_df(self._1h_bars)

            df_15m = self._indicator_store.get_slice(
                self._ticker, "15m", self._bar_idx_15m, _BUFFER_MAXLEN)
            if df_15m is None:
                df_15m = _bars_to_df(self._15m_bars)

            df_spy_daily = self._indicator_store.get_spy_slice(
                self._bar_idx_spy, _BUFFER_MAXLEN)
            if df_spy_daily is None:
                df_spy_daily = _bars_to_df(self._spy_daily_bars)

            # VWAP is already in the precomputed 5m DataFrame as a "vwap" column.

        else:
            # ── LEGACY MODE: per-bar DataFrame build + on-the-fly indicators ─
            # Volatility filter.
            df_5m_quick = _bars_to_df(self._5m_bars)
            atr_series  = ta.atr(
                df_5m_quick["high"], df_5m_quick["low"], df_5m_quick["close"],
                length=14,
            )
            if atr_series is not None and not atr_series.empty:
                atr_val = atr_series.iloc[-1]
                if not pd.isna(atr_val) and bar.close > 0:
                    if atr_val > self._atr_pct_limit * bar.close:
                        logger.debug(
                            f"cycle={cycle_id}  ticker={self._ticker}  result=SKIP  "
                            f"reason=volatility_filter  atr={atr_val:.4f}  "
                            f"limit={self._atr_pct_limit * bar.close:.4f}"
                        )
                        return None

            df_daily     = _bars_to_df(self._daily_bars)
            df_1h        = _bars_to_df(self._1h_bars)
            df_15m       = _bars_to_df(self._15m_bars)
            df_5m        = df_5m_quick
            df_spy_daily = _bars_to_df(self._spy_daily_bars)

            # Inject VWAP column into the 5m DataFrame.
            df_5m["vwap"] = list(self._vwap_values)

        # ── Map timeframe strings to DataFrames ──────────────────────────────
        tf_map: Dict[str, pd.DataFrame] = {
            "daily": df_daily,
            "1d":    df_daily,
            "h1":    df_1h,
            "1h":    df_1h,
            "m15":   df_15m,
            "15m":   df_15m,
            "m5":    df_5m,
            "5m":    df_5m,
        }

        # ── Evaluate every enabled layer ─────────────────────────────────────
        self._last_scores = {}
        for layer in self._layers:
            if not layer.get("enabled", True):
                continue

            # Select the correct bar DataFrame for this layer.
            symbol_override = layer.get("symbol", "").upper()
            if symbol_override == "SPY":
                df = df_spy_daily
                if len(df) < 5:
                    continue
            else:
                tf = layer.get("timeframe", "m5")
                df = tf_map.get(tf, df_5m)

            passed, total = self._evaluate_layer(df, layer)
            self._last_scores[layer["name"]] = passed

            required_threshold = int(layer.get("required", 1))
            if passed < required_threshold:
                logger.debug(
                    f"cycle={cycle_id}  layer={layer['name']}  ticker={self._ticker}  "
                    f"score={passed}/{total}  need={required_threshold}  result=FAIL"
                )
                if _td.handlers:
                    _td.debug(
                        f"{self._current_bar_ts} | ticker={self._ticker} "
                        f"engine=CCSEngine | NO_SIGNAL failed_layer={layer['name']}"
                    )
                return None

        # ── All layers passed — compute entry levels ─────────────────────────
        entry_price = round(bar.close + self._slippage, 4)
        stop_loss   = self._compute_stop_loss(bar, df_5m)

        if stop_loss is None:
            logger.debug(
                f"cycle={cycle_id}  ticker={self._ticker}  result=SKIP  reason=no_valid_sl"
            )
            if _td.handlers:
                _td.debug(
                    f"{self._current_bar_ts} | ticker={self._ticker} "
                    f"engine=CCSEngine | NO_SIGNAL reason=no_valid_sl"
                )
            return None

        risk_per_share = entry_price - stop_loss
        if risk_per_share < 0.20:
            logger.debug(
                f"cycle={cycle_id}  ticker={self._ticker}  result=SKIP  "
                f"reason=stop_too_tight  risk_per_share={risk_per_share:.2f}"
            )
            if _td.handlers:
                _td.debug(
                    f"{self._current_bar_ts} | ticker={self._ticker} "
                    f"engine=CCSEngine | NO_SIGNAL reason=stop_too_tight "
                    f"risk_per_share={risk_per_share:.2f}"
                )
            return None

        take_profit = entry_price + risk_per_share * self._rr_ratio

        # Engage cooldown.
        self._cooldown_remaining = self._cooldown_total

        logger.debug(
            f"cycle={cycle_id}  trade_params  ticker={self._ticker}  "
            f"entry={entry_price:.2f}  sl={stop_loss:.2f}  tp={take_profit:.2f}  "
            f"rr=1:{self._rr_ratio:.1f}"
        )

        if _td.handlers:
            _td.debug(
                f"{self._current_bar_ts} | ticker={self._ticker} "
                f"engine=CCSEngine | SIGNAL entry={entry_price:.2f} "
                f"sl={stop_loss:.2f} tp={take_profit:.2f} "
                f"rr=1:{self._rr_ratio:.1f} direction={self._direction}"
            )

        return EntrySignal(
            ticker      = self._ticker,
            bar         = bar,
            entry_price = entry_price,
            stop_loss   = stop_loss,
            take_profit = take_profit,
            pattern     = SetupPattern.CONVICTION_CASCADE,
            direction   = self._direction,
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Layer evaluation helper
    # ──────────────────────────────────────────────────────────────────────────

    def _evaluate_layer(self, df: pd.DataFrame, layer: dict) -> tuple[int, int]:
        """
        Evaluate all conditions in *layer* against *df*.

        Returns:
            (passed_count, total_count)

        A layer is considered failed when:
          - any condition with ``required: true`` evaluates to False, OR
          - the total passed count < layer["required"] threshold.

        Returns (0, total) to signal a hard-required failure.
        """
        conditions = layer.get("conditions", [])
        passed     = 0
        _cond_results = []

        for cond in conditions:
            result = evaluate_ccs_condition(df, cond)
            _cond_results.append((cond.get("id", "?"), result))
            if result:
                passed += 1
            elif cond.get("required", False):
                # A locked/required condition failed — hard reject the layer.
                logger.debug(
                    "%s layer '%s': required condition '%s' failed",
                    self._ticker, layer["name"], cond.get("id", "?"),
                )
                if _td.handlers:
                    _cond_str = " ".join(f"{cid}={_b(cr)}" for cid, cr in _cond_results)
                    required_threshold = int(layer.get("required", 1))
                    _td.debug(
                        f"{self._current_bar_ts} | ticker={self._ticker} engine=CCSEngine "
                        f"layer={layer['name']} "
                        f"| score={passed}/{len(conditions)} need={required_threshold} "
                        f"FAIL "
                        f"| {_cond_str}"
                    )
                return 0, len(conditions)

        if _td.handlers:
            _cond_str = " ".join(f"{cid}={_b(cr)}" for cid, cr in _cond_results)
            required_threshold = int(layer.get("required", 1))
            _td.debug(
                f"{self._current_bar_ts} | ticker={self._ticker} engine=CCSEngine "
                f"layer={layer['name']} "
                f"| score={passed}/{len(conditions)} need={required_threshold} "
                f"{'PASS' if passed >= required_threshold else 'FAIL'} "
                f"| {_cond_str}"
            )

        return passed, len(conditions)

    # ──────────────────────────────────────────────────────────────────────────
    # Stop-loss computation
    # ──────────────────────────────────────────────────────────────────────────

    def _compute_stop_loss(self, bar: Bar, df_5m: pd.DataFrame) -> Optional[float]:
        """
        Compute the stop-loss price from the ``risk.stop_loss`` config section.

        Supported component types:
            trigger_low_atr — bar.low − ATR(length) × multiplier
            lowest_low      — lowest low of the past *lookback* 5m bars

        When ``type: max_of`` is used (the default), the highest of all
        component values is returned (tightest stop = least risk).

        Args:
            bar:    The trigger 5m bar (entry price derived from its close).
            df_5m:  The current 5m bar DataFrame.

        Returns:
            Stop-loss price, or None if it cannot be computed.
        """
        sl_cfg = self._sl_config
        entry  = bar.close + self._slippage

        if sl_cfg.get("type") == "max_of":
            candidates: List[float] = []
            for comp in sl_cfg.get("components", []):
                val = self._compute_sl_component(bar, entry, df_5m, comp)
                if val is not None:
                    candidates.append(val)
            if not candidates:
                return None
            return max(candidates)

        # Fallback: single component.
        return self._compute_sl_component(bar, entry, df_5m, sl_cfg)

    def _compute_sl_component(
        self, bar: Bar, entry: float, df_5m: pd.DataFrame, comp: dict
    ) -> Optional[float]:
        """Compute a single stop-loss component value."""
        ctype = comp.get("type", "")

        if ctype == "trigger_low_atr":
            # SL = trigger candle low − (ATR(length) × multiplier)
            length = int(comp.get("length", 14))
            mult   = float(comp.get("multiplier", 0.5))
            atr_col = f"ATRr_{length}"
            if atr_col in df_5m.columns:
                atr_val = df_5m[atr_col].iloc[-1]
                if pd.isna(atr_val):
                    return None
                return bar.low - float(atr_val) * mult
            atr    = ta.atr(df_5m["high"], df_5m["low"], df_5m["close"], length=length)
            if atr is None or atr.empty or pd.isna(atr.iloc[-1]):
                return None
            return bar.low - float(atr.iloc[-1]) * mult

        elif ctype == "atr_offset":
            # SL = entry − ATR(length) × multiplier
            length = int(comp.get("length", 14))
            mult   = float(comp.get("multiplier", 1.0))
            atr_col = f"ATRr_{length}"
            if atr_col in df_5m.columns:
                atr_val = df_5m[atr_col].iloc[-1]
                if pd.isna(atr_val):
                    return None
                return entry - float(atr_val) * mult
            atr    = ta.atr(df_5m["high"], df_5m["low"], df_5m["close"], length=length)
            if atr is None or atr.empty or pd.isna(atr.iloc[-1]):
                return None
            return entry - float(atr.iloc[-1]) * mult

        elif ctype == "lowest_low":
            lookback = int(comp.get("lookback", 10))
            if len(df_5m) < lookback:
                return None
            return float(df_5m["low"].iloc[-lookback:].min())

        else:
            logger.warning("Unknown SL component type '%s'", ctype)
            return None

    # ──────────────────────────────────────────────────────────────────────────
    # State management
    # ──────────────────────────────────────────────────────────────────────────

    def reset(self) -> None:
        """
        Clear the cooldown counter.

        Called by the Backtester / LiveTrader when the position opened by
        this engine is closed.
        """
        self._cooldown_remaining = 0

    def get_last_scores(self) -> Dict[str, int]:
        """
        Return the passing condition counts from the most recent evaluation.

        Returns:
            Dict mapping layer name → number of passing conditions.
        """
        return dict(self._last_scores)

    # ──────────────────────────────────────────────────────────────────────────
    # Repr
    # ──────────────────────────────────────────────────────────────────────────

    def __repr__(self) -> str:
        return (
            f"CCSEngine(ticker={self._ticker!r}, "
            f"name={self._config.get('name', 'unnamed')!r}, "
            f"layers={len(self._layers)})"
        )
