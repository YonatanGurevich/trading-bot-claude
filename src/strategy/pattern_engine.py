"""
pattern_engine.py — Config-driven strategy engine that runs pattern detectors.

A :class:`StrategyBase` subclass whose entire behavior is defined by a JSON
configuration dict.  Today the config holds only a list of pattern-detector
specs (e.g. ``cup_and_handle`` on ``"1 day"``); each spec is instantiated
into a :class:`PatternDetectorBase` via :func:`build_detector`.  When a
detector matches, the engine wraps its :class:`SwingSetup` into an
:class:`EntrySignal`.

This is the **v1 iteration** described in the project plan: no entry
filters, no risk overrides, no execution constraints — those JSON sections
exist on :class:`CCSEngine` and will be added here in a future iteration.
The engine's job for now is purely "run detectors, emit signals on hits."

Bar-flow contract (mirrors :class:`CCSEngine`):

* Daily and 1H bars are flushed into the engine before each 15m/5m tick
  by the backtester / live trader.  Pattern detection on those timeframes
  runs at flush time and the resulting signal is *parked* in
  ``self._pending``.
* Signals are emitted from :meth:`process_15m` / :meth:`process_5m` —
  the same trigger ticks the rest of the strategy infrastructure expects.
  This means a daily-bar pattern detected at end-of-day Wednesday emits
  its :class:`EntrySignal` on the first 15m bar Thursday morning — the
  earliest moment the backtester can act on it.
"""

from __future__ import annotations

import logging
from collections import deque
from typing import TYPE_CHECKING, Deque, Dict, List, Optional

import pandas as pd

from src.core.indicator_precomputer import IndicatorPrecomputer
from src.core.models import Bar, EntrySignal, SetupPattern, SwingSetup
from src.core.trading_decisions_logger import fmt_bar_ts as _fmt_bar_ts
from src.patterns import PatternDetectorBase, build_detector
from src.strategy.base import StrategyBase
from src.strategy.pattern_gates import GateBase, GateContext, build_gate

if TYPE_CHECKING:
    from src.core.indicator_precomputer import PrecomputedIndicatorStore

logger = logging.getLogger(__name__)

# Trading-decisions logger.  When --log-trading-decisions is not passed,
# this logger has no handlers and every `_td.debug(...)` call is a no-op
# (Python's logging fast-path skips formatting work).
_td = logging.getLogger("trading_decisions")


# Buffer sizes — large enough to satisfy any pattern detector's lookback +
# warmup needs (cup-and-handle wants ≥ 150 bars for daily / ≥ cup_lookback
# for any timeframe).  The 5m buffer is wider because intraday strategies
# accumulate 78 bars per session.
_BUFFER_MAXLEN     = 300
_BUFFER_MAXLEN_5M  = 400

# Map an IBKR bar-size string ("1 day") onto the keys used by the
# IndicatorPrecomputer / PrecomputedIndicatorStore ("daily").  Ordered to
# match the buffer keys we maintain.
_TF_TO_STORE_KEY: Dict[str, str] = {
    "1 day":   "daily",
    "1 hour":  "1h",
    "15 mins": "15m",
    "5 mins":  "5m",
}

# Inverse: which precompute method to call on a buffer when no
# indicator_store is supplied (legacy / scanner-style fast path).
_PRECOMPUTE_BY_TF = {
    "1 day":   IndicatorPrecomputer.precompute_daily,
    "1 hour":  IndicatorPrecomputer.precompute_1h,
    "15 mins": IndicatorPrecomputer.precompute_15m,
    "5 mins":  IndicatorPrecomputer.precompute_5m,
}

# Bar duration in minutes per IBKR timeframe — used to convert bar OPEN
# timestamps to bar CLOSE timestamps for the trading-decisions log (matches
# the convention the rest of the codebase follows; see CLAUDE.md timestamp
# section).  Daily bars are date-only and bypass this map.
_TF_BAR_MINUTES: Dict[str, int] = {
    "1 day":   0,
    "1 hour":  60,
    "15 mins": 15,
    "5 mins":  5,
}


def _fmt_decision_ts(tf: str, bar_ts) -> str:
    """Format a bar timestamp for the trading-decisions log.

    Daily bars use ``YYYY-MM-DD`` (matching ``BAR_DAILY`` lines); intraday
    bars use ET ISO ``YYYY-MM-DDTHH:MM`` shifted to bar-close time.
    """
    if tf == "1 day":
        return bar_ts.strftime("%Y-%m-%d")
    return _fmt_bar_ts(bar_ts, bar_minutes=_TF_BAR_MINUTES.get(tf, 0))


# Map the detector's pattern string id → the SetupPattern enum value carried
# on the emitted EntrySignal.  Add new patterns here as they're added to the
# pattern registry.
_PATTERN_TO_ENUM: Dict[str, SetupPattern] = {
    "cup_and_handle": SetupPattern.CUP_AND_HANDLE,
    "bull_flag":      SetupPattern.BULL_FLAG,
}


class PatternEngine(StrategyBase):
    """
    A minimal config-driven strategy engine.

    Construction is identical in shape to :class:`CCSEngine`:

        * ``ticker``: the symbol this instance trades.
        * ``config``: a dict (parsed from a JSON file) listing the patterns
          to run.  v1 supports the keys ``name``, ``direction``, ``patterns``;
          richer sections (``risk``, ``filters``, ``execution``) are reserved
          for future iterations.
        * ``indicator_store``: optional precomputed-indicator cache.  When
          present, indicator DataFrames are looked up via O(1) slices; when
          absent, indicators are recomputed on the rolling buffer per tick
          (correct, just slower).

    Args:
        ticker:          Symbol traded by this instance.
        config:          JSON-parsed configuration dict.
        indicator_store: Optional precomputed-indicator store
                         (:class:`PrecomputedIndicatorStore`).  Currently
                         the engine *consumes* slices from it but does not
                         require it; v1 always falls back to live
                         precomputation on the rolling buffer.

    Raises:
        ValueError: If ``config`` is empty or ``config["patterns"]`` is
                    missing / not a list / contains an unknown pattern type.
    """

    name = "pattern_engine"

    def __init__(
        self,
        ticker:          str,
        config:          dict,
        indicator_store: Optional["PrecomputedIndicatorStore"] = None,
    ) -> None:
        if not config:
            raise ValueError("PatternEngine requires a non-empty config dict.")

        self._ticker:    str  = ticker
        self._config:    dict = config

        # Build detector instances from the JSON spec.  build_detector()
        # raises ValueError on unknown types, so a typo in the JSON config
        # surfaces immediately at engine construction time (fail-fast).
        # Per-pattern `enabled` flag (default True for back-compat) lets a
        # config keep tuned-but-currently-off patterns alongside live ones.
        pattern_specs = config.get("patterns")
        if not isinstance(pattern_specs, list) or not pattern_specs:
            raise ValueError(
                "PatternEngine config must define a non-empty 'patterns' list."
            )
        enabled_specs = [s for s in pattern_specs if s.get("enabled", True)]
        if not enabled_specs:
            raise ValueError(
                "PatternEngine config has no enabled patterns "
                "(every entry sets 'enabled': false)."
            )
        self._detectors: List[PatternDetectorBase] = [
            build_detector(spec) for spec in enabled_specs
        ]

        # Build pre-pattern gates (macro filters that run BEFORE detectors).
        # Optional + back-compat: configs without a `gates` section keep
        # behaving exactly as before.  Per-gate `enabled` defaults True.
        gate_specs = config.get("gates") or []
        if not isinstance(gate_specs, list):
            raise ValueError(
                "PatternEngine 'gates' must be a list (got "
                f"{type(gate_specs).__name__})."
            )
        self._gates: List[GateBase] = [
            build_gate(s) for s in gate_specs if s.get("enabled", True)
        ]
        # Skip the SPY-DataFrame build entirely when no enabled gate uses it.
        self._gates_need_spy: bool = any(g.needs_spy for g in self._gates)
        # Per-gate latest verdict for debugging / dashboard surfaces.
        self._last_gate_result: Dict[int, tuple] = {
            id(g): (None, "not_evaluated") for g in self._gates
        }

        # Direction (long-only patterns produce long signals; short patterns
        # produce short signals).  Default mirrors CCS.
        self._direction: str = config.get("direction", "long")

        # ── Rolling bar buffers (one per supported timeframe) ────────────────
        self._buffers: Dict[str, Deque[Bar]] = {
            "1 day":   deque(maxlen=_BUFFER_MAXLEN),
            "1 hour":  deque(maxlen=_BUFFER_MAXLEN),
            "15 mins": deque(maxlen=_BUFFER_MAXLEN),
            "5 mins":  deque(maxlen=_BUFFER_MAXLEN_5M),
        }
        self._spy_daily_bars: Deque[Bar] = deque(maxlen=_BUFFER_MAXLEN)

        # Bar-index tracking for the precomputed-indicator fast path.
        self._bar_idx: Dict[str, int] = {tf: -1 for tf in self._buffers}

        # Pending signal — set when a detector matches on an off-tick
        # timeframe (daily / 1h), drained on the next 15m or 5m tick.
        self._pending: Optional[EntrySignal] = None

        # Cooldown (in 15m bars) after a signal — prevents same-engine
        # double-fires while the position is open.
        self._cooldown_remaining: int = 0
        self._cooldown_total:     int = int(
            config.get("execution", {}).get("cooldown_bars", 5)
        )

        # Indicator store (optional fast path).
        self._indicator_store = indicator_store

        # Per-detector last setup (for get_last_scores / debugging).
        self._last_setup_by_detector: Dict[int, Optional[SwingSetup]] = {
            id(d): None for d in self._detectors
        }

        logger.info(
            "PatternEngine[%s] initialised with %d detector(s): %s%s",
            ticker, len(self._detectors),
            ", ".join(f"{d.name}@{d.bar_timeframe}" for d in self._detectors),
            (
                f" | gates: {', '.join(f'{g.name}@{g.timeframe}' for g in self._gates)}"
                if self._gates else ""
            ),
        )

    # ──────────────────────────────────────────────────────────────────────────
    # StrategyBase abstract-method implementations
    # ──────────────────────────────────────────────────────────────────────────

    def update_daily(self, bar: Bar) -> None:
        """Append a daily bar and run any detectors configured for daily."""
        self._buffers["1 day"].append(bar)
        self._bar_idx["1 day"] += 1
        self._evaluate("1 day", bar)

    def update_spy_daily(self, bar: Bar) -> None:
        """Buffer SPY daily bars (currently unused, kept for future filters)."""
        self._spy_daily_bars.append(bar)

    def update_1h(self, bar: Bar) -> None:
        """Append a 1H bar and run any 1H-timeframe detectors."""
        self._buffers["1 hour"].append(bar)
        self._bar_idx["1 hour"] += 1
        self._evaluate("1 hour", bar)

    def prime_15m_buffer(self, bars: List[Bar]) -> None:
        """Bulk-load 15m bars during warmup without triggering signal evaluation."""
        for b in bars:
            self._buffers["15 mins"].append(b)
            self._bar_idx["15 mins"] += 1

    def process_15m(self, bar: Bar, cycle_id: str = "") -> Optional[EntrySignal]:
        """
        Append a 15m bar, run any 15m-timeframe detectors, then drain pending.

        Pending signals from daily / 1H detectors are flushed here so the
        backtester sees them on the next available trade-execution tick.
        """
        # Cooldown countdown — every 15m tick decrements by 1.
        if self._cooldown_remaining > 0:
            self._cooldown_remaining -= 1

        self._buffers["15 mins"].append(bar)
        self._bar_idx["15 mins"] += 1
        self._evaluate("15 mins", bar)
        return self._pop_pending()

    def prime_5m_buffer(self, bars: List[Bar]) -> None:
        """Bulk-load 5m bars during warmup without triggering signal evaluation."""
        for b in bars:
            self._buffers["5 mins"].append(b)
            self._bar_idx["5 mins"] += 1

    def process_5m(self, bar: Bar, cycle_id: str = "") -> Optional[EntrySignal]:
        """Append a 5m bar, run 5m detectors, then drain pending."""
        self._buffers["5 mins"].append(bar)
        self._bar_idx["5 mins"] += 1
        self._evaluate("5 mins", bar)
        return self._pop_pending()

    def get_last_scores(self) -> Dict[str, int]:
        """
        Per-detector latest confidence (rounded to int 0-100).  Used by the
        live dashboard to show why an engine did or didn't fire.
        """
        out: Dict[str, int] = {}
        for det in self._detectors:
            setup = self._last_setup_by_detector.get(id(det))
            label = f"{det.name}@{det.bar_timeframe}"
            out[label] = int(round(setup.confidence)) if setup is not None else 0
        return out

    def reset(self) -> None:
        """Clear cooldown + pending signal (called when the open trade closes)."""
        self._cooldown_remaining = 0
        self._pending = None

    # ──────────────────────────────────────────────────────────────────────────
    # Internals
    # ──────────────────────────────────────────────────────────────────────────

    def _evaluate(self, tf: str, bar: Bar) -> None:
        """
        Run every enabled detector configured for timeframe ``tf`` against the
        latest bar and stash the highest-confidence hit (if any) as pending.

        Multiple detectors can match on the same bar — confidence wins, with
        detector registration order as a stable tie-break.  Cooldown gates new
        evaluations so a freshly fired pattern doesn't immediately re-fire.

        Trading-decisions logging (when ``--log-trading-decisions`` is set):
        emits one ``layer=<detector>@<tf>`` line per detector evaluated, plus
        a single ``SIGNAL`` or ``NO_SIGNAL`` summary line per tick.  Cooldown,
        no-detector-for-this-tf and warmup ticks are silent — no per-tick line
        — to match the existing CCS convention.
        """
        if self._cooldown_remaining > 0:
            return

        relevant = [d for d in self._detectors if d.bar_timeframe == tf]
        if not relevant:
            return

        df, ts = self._build_df_and_timestamps(tf)
        if df is None or ts is None or len(df) == 0:
            return

        as_of_idx = len(df) - 1
        bar_ts_str = _fmt_decision_ts(tf, bar.timestamp)

        # ── Gates: macro filters that must all pass before we run detectors ──
        # Each gate gets a ticker DataFrame at its own configured timeframe
        # and (optionally) a SPY daily DataFrame.  First failing gate
        # short-circuits the tick — patterns are not even evaluated.
        if self._gates and not self._evaluate_gates(tf, bar, bar_ts_str):
            return

        # Run every relevant detector and collect the hits.  We always run
        # all of them (even if one already matches) so each one updates
        # `_last_setup_by_detector` for the dashboard's per-pattern score view.
        matches = []        # list of (setup, signal, detector)
        layer_summary = []  # short per-detector tags for the summary line
        for det in relevant:
            layer_label = f"{det.name}@{det.bar_timeframe}"
            try:
                setup = det.detect(self._ticker, df, ts, as_of_idx)
            except Exception as exc:   # noqa: BLE001 — never let one detector kill the engine
                logger.warning(
                    "PatternEngine[%s] detector %s raised: %s",
                    self._ticker, det.name, exc,
                )
                if _td.handlers:
                    _td.debug(
                        f"{bar_ts_str} | ticker={self._ticker} engine=PatternEngine "
                        f"layer={layer_label} | result=ERROR exc={exc!r}"
                    )
                layer_summary.append(f"{det.name}:err")
                continue
            self._last_setup_by_detector[id(det)] = setup

            if setup is None:
                if _td.handlers:
                    _td.debug(
                        f"{bar_ts_str} | ticker={self._ticker} engine=PatternEngine "
                        f"layer={layer_label} | result=NO_MATCH"
                    )
                layer_summary.append(f"{det.name}:no")
                continue

            # Detector matched — log the structural summary before checking
            # whether we can build a valid signal from it.
            if _td.handlers:
                _td.debug(
                    f"{bar_ts_str} | ticker={self._ticker} engine=PatternEngine "
                    f"layer={layer_label} | result=MATCH conf={setup.confidence:.1f} "
                    f"entry={setup.entry_trigger:.2f} sl={setup.stop_loss:.2f} "
                    f"tp={setup.tp2:.2f} reason={setup.reason!r}"
                )

            signal = self._signal_from_setup(setup, bar, det)
            if signal is None:
                # _signal_from_setup logs the specific reason (bad RR, missing
                # enum mapping); add a td breadcrumb so the chain is visible.
                if _td.handlers:
                    _td.debug(
                        f"{bar_ts_str} | ticker={self._ticker} engine=PatternEngine "
                        f"layer={layer_label} | result=DISCARD reason=invalid_signal"
                    )
                layer_summary.append(f"{det.name}:bad_signal")
                continue

            matches.append((setup, signal, det))
            layer_summary.append(f"{det.name}:match({setup.confidence:.0f})")

        if not matches:
            if _td.handlers:
                _td.debug(
                    f"{bar_ts_str} | ticker={self._ticker} engine=PatternEngine "
                    f"tf={tf} | NO_SIGNAL detectors=[{', '.join(layer_summary)}]"
                )
            return

        # Highest-confidence hit wins.  Python's `max` is stable, so the
        # earlier-registered detector breaks ties deterministically.
        win_setup, win_signal, win_det = max(matches, key=lambda m: m[0].confidence)

        if self._pending is not None:
            # An earlier tick (typically a daily detector) already parked a
            # signal that hasn't been drained yet.  Don't overwrite — but log
            # so the precedence is visible in the decisions log.
            if _td.handlers:
                _td.debug(
                    f"{bar_ts_str} | ticker={self._ticker} engine=PatternEngine "
                    f"tf={tf} | MATCH_IGNORED winner={win_det.name}@{win_det.bar_timeframe} "
                    f"conf={win_setup.confidence:.1f} reason=already_pending "
                    f"pending_pattern={self._pending.pattern.value}"
                )
            return

        self._pending = win_signal
        self._cooldown_remaining = self._cooldown_total

        # Compose the human-readable "beat:" suffix once and reuse for both
        # the standard and td loggers so the two stay in sync.
        beat_str = ""
        if len(matches) > 1:
            beat_str = ", ".join(
                f"{d.name}@{d.bar_timeframe}({s.confidence:.1f})"
                for s, _, d in matches if d is not win_det
            )

        if beat_str:
            logger.info(
                "PatternEngine[%s] pending signal: %s @ %s "
                "entry=%.2f SL=%.2f TP=%.2f conf=%.1f (beat: %s)",
                self._ticker, win_det.name, win_det.bar_timeframe,
                win_signal.entry_price, win_signal.stop_loss,
                win_signal.take_profit, win_setup.confidence, beat_str,
            )
        else:
            logger.info(
                "PatternEngine[%s] pending signal: %s @ %s "
                "entry=%.2f SL=%.2f TP=%.2f conf=%.1f",
                self._ticker, win_det.name, win_det.bar_timeframe,
                win_signal.entry_price, win_signal.stop_loss,
                win_signal.take_profit, win_setup.confidence,
            )

        if _td.handlers:
            risk = win_signal.entry_price - win_signal.stop_loss
            rr   = ((win_signal.take_profit - win_signal.entry_price) / risk) if risk > 0 else 0.0
            beat_suffix = f" beat=[{beat_str}]" if beat_str else ""
            _td.debug(
                f"{bar_ts_str} | ticker={self._ticker} engine=PatternEngine "
                f"| SIGNAL pattern={win_det.name}@{win_det.bar_timeframe} "
                f"entry={win_signal.entry_price:.2f} sl={win_signal.stop_loss:.2f} "
                f"tp={win_signal.take_profit:.2f} rr=1:{rr:.2f} "
                f"conf={win_setup.confidence:.1f} direction={self._direction}{beat_suffix}"
            )

    def _signal_from_setup(
        self,
        setup:    SwingSetup,
        bar:      Bar,
        detector: PatternDetectorBase,
    ) -> Optional[EntrySignal]:
        """
        Convert a :class:`SwingSetup` (the detector's pattern-specific result)
        into a generic :class:`EntrySignal` (what the backtester / live trader
        consumes).

        Returns ``None`` if the resulting signal would be malformed (e.g.
        zero or negative risk-per-share, which can't be position-sized).
        """
        risk_per_share = setup.entry_trigger - setup.stop_loss
        if self._direction == "short":
            risk_per_share = setup.stop_loss - setup.entry_trigger
        if risk_per_share <= 0:
            logger.debug(
                "PatternEngine[%s] discarding %s setup: non-positive risk %.2f",
                self._ticker, detector.name, risk_per_share,
            )
            return None

        pattern_enum = _PATTERN_TO_ENUM.get(setup.pattern)
        if pattern_enum is None:
            # Unknown pattern → log + skip rather than crash.  Future patterns
            # must add a SetupPattern enum entry + map here.
            logger.warning(
                "PatternEngine[%s] no SetupPattern enum for %r — skipping",
                self._ticker, setup.pattern,
            )
            return None

        return EntrySignal(
            ticker      = self._ticker,
            bar         = bar,
            entry_price = setup.entry_trigger,
            stop_loss   = setup.stop_loss,
            take_profit = setup.tp2,           # measured-move target
            pattern     = pattern_enum,
            direction   = self._direction,
        )

    def _pop_pending(self) -> Optional[EntrySignal]:
        """Take and clear the pending signal (if any)."""
        sig = self._pending
        self._pending = None
        return sig

    def _evaluate_gates(self, tf: str, bar: Bar, bar_ts_str: str) -> bool:
        """
        Evaluate every enabled gate for this tick.  Returns ``True`` when
        all gates pass (and pattern detection should proceed) or ``False``
        on the first failing gate (and the engine should short-circuit).

        Per-gate verdicts are written to the trading-decisions log so a
        post-mortem can see exactly which gate blocked detection without
        re-running the simulation.
        """
        spy_df = self._build_spy_df() if self._gates_need_spy else None

        for gate in self._gates:
            ticker_df, _ = self._build_df_and_timestamps(gate.timeframe)
            ctx = GateContext(
                ticker    = self._ticker,
                ticker_df = ticker_df,
                spy_df    = spy_df,
            )
            try:
                passed, reason = gate.evaluate(ctx)
            except Exception as exc:   # noqa: BLE001 — never let one gate kill the engine
                logger.warning(
                    "PatternEngine[%s] gate %s raised: %s",
                    self._ticker, gate.name, exc,
                )
                passed, reason = False, f"err={exc!r}"

            self._last_gate_result[id(gate)] = (passed, reason)

            if _td.handlers:
                _td.debug(
                    f"{bar_ts_str} | ticker={self._ticker} engine=PatternEngine "
                    f"gate={gate.name}@{gate.timeframe} "
                    f"| result={'PASS' if passed else 'FAIL'} reason='{reason}'"
                )

            if not passed:
                if _td.handlers:
                    _td.debug(
                        f"{bar_ts_str} | ticker={self._ticker} engine=PatternEngine "
                        f"tf={tf} | NO_SIGNAL reason=gate_failed "
                        f"gate={gate.name}@{gate.timeframe} cause='{reason}'"
                    )
                return False

        return True

    def _build_spy_df(self) -> Optional[pd.DataFrame]:
        """
        Build a SPY daily indicator DataFrame from the buffered SPY bars.

        Returns ``None`` when no SPY bars have arrived yet (warmup state).
        Used only when at least one configured gate declares ``needs_spy``.
        """
        if not self._spy_daily_bars:
            return None
        return IndicatorPrecomputer.precompute_spy_daily(list(self._spy_daily_bars))

    def _build_df_and_timestamps(self, tf: str):
        """
        Build a DataFrame + parallel timestamps Series for the requested
        timeframe.  Prefers the ``indicator_store`` fast path (O(1) slice
        into a precomputed full-series DF) and falls back to per-call
        precompute over the rolling buffer when the store is not supplied
        or doesn't have the requested ticker / timeframe.
        """
        buf = self._buffers.get(tf)
        if not buf:
            return None, None

        # Build the timestamp series from the buffer (cheap; a few hundred
        # entries at most).  Precomputed mode also needs this because the
        # store's DataFrames don't carry a timestamp column.
        ts = pd.Series(
            [b.timestamp for b in buf],
            dtype="datetime64[ns]",
        )

        # Fast path: precomputed indicator store.
        store = self._indicator_store
        if store is not None:
            store_key = _TF_TO_STORE_KEY[tf]
            maxlen = _BUFFER_MAXLEN_5M if tf == "5 mins" else _BUFFER_MAXLEN
            df = store.get_slice(self._ticker, store_key, self._bar_idx[tf], maxlen)
            if df is not None and len(df) == len(ts):
                return df, ts
            # Fall through to legacy mode if the store lookup fails or the
            # row counts don't line up (e.g. mid-warmup).

        # Legacy path: precompute on the rolling buffer.  Modestly expensive
        # on every tick, but correct and self-contained.
        precompute = _PRECOMPUTE_BY_TF[tf]
        df = precompute(list(buf))
        return df, ts
