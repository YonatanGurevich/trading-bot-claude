"""
state_writer.py — Atomic JSON state writer for the live trading dashboard.

Runs a daemon thread that writes ``logs/live_state.json`` every 3 seconds so
the Streamlit dashboard can display live status without polling IBKR directly.

Responsibilities
----------------
  • Capture recent log lines via a ``_RingHandler`` attached to the root logger.
  • Assemble the full state dict (meta, bot, account, tickers, positions,
    closed_trades, system, recent_logs) by reading from LiveTrader's data
    structures (positions, engines, account summary, etc.).
  • Write the JSON file atomically (tmp → rename) to prevent partial reads.
  • Run an orphan-slot watchdog that releases stale reserved position slots.
  • Trigger periodic open-orders reconciliation and risk/PnL side-effects
    via a pre-write callback provided by LiveTrader.

Thread safety
-------------
  All LiveTrader data is read under the same locks used by the rest of the
  system (_positions_lock, _closed_trades_lock).  The _RingHandler uses its
  own internal lock.  No new locking patterns are introduced.
"""

from __future__ import annotations

import json
import logging
import threading
import time as _time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional
from zoneinfo import ZoneInfo

from src.strategy.base import StrategyBase

if TYPE_CHECKING:
    from src.execution.live_trader import LiveTrader

logger = logging.getLogger(__name__)

_ET  = ZoneInfo("America/New_York")
_UTC = ZoneInfo("UTC")

# How often the state writer writes the dashboard JSON (seconds).
_STATE_WRITE_SECS: int = 3


# ─────────────────────────────────────────────────────────────────────────────
# In-memory log capture for the dashboard
# ─────────────────────────────────────────────────────────────────────────────

class _RingHandler(logging.Handler):
    """
    Custom logging handler that retains the last N formatted log lines.

    Attached to the root logger exactly once.  The StateWriter thread reads
    from it to populate the dashboard log section.
    """

    def __init__(self, maxlen: int = 200) -> None:
        super().__init__()
        self._buf:  deque = deque(maxlen=maxlen)
        self._lock: threading.Lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
        except Exception:
            msg = record.getMessage()
        with self._lock:
            self._buf.append(msg)

    def recent(self, n: int = 50) -> List[str]:
        """Return the last n log lines (oldest first)."""
        with self._lock:
            lines = list(self._buf)
        return lines[-n:]


# Module-level singleton — attached once, survives re-imports.
_ring_handler: Optional[_RingHandler] = None


def _ensure_ring_handler() -> _RingHandler:
    """Attach the ring handler to the root logger exactly once."""
    global _ring_handler
    if _ring_handler is None:
        _ring_handler = _RingHandler(maxlen=200)
        _ring_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logging.getLogger().addHandler(_ring_handler)
    return _ring_handler


# ─────────────────────────────────────────────────────────────────────────────
# StateWriter
# ─────────────────────────────────────────────────────────────────────────────

class StateWriter:
    """
    Periodically assembles and writes the live dashboard state JSON file.

    Reads data from a LiveTrader instance (positions, engines, account summary,
    etc.) and writes ``logs/live_state.json`` atomically every 3 seconds.  Also
    provides ``write_warmup_state()`` for the synchronous warmup phase.

    The background thread additionally runs:
      • An orphan-slot watchdog that releases stale reserved position slots.
      • A pre-write callback (registered by LiveTrader) for periodic side-effects
        like risk recalculation, daily P&L tracking, and order reconciliation.

    Args:
        trader:     The LiveTrader instance to read state from.
        state_file: Path to the JSON state file (default: ``logs/live_state.json``).
        stop_event: Threading event shared with LiveTrader; set to signal shutdown.
    """

    def __init__(
        self,
        trader:     "LiveTrader",
        state_file: Path,
        stop_event: threading.Event,
    ) -> None:
        self._trader     = trader
        self._state_file = state_file
        self._stop_event = stop_event

        # Ring handler for capturing logs for the dashboard.
        self._ring = _ensure_ring_handler()

        # Pre-write callback — called each cycle before assembling the state
        # dict.  LiveTrader registers this to handle periodic side-effects
        # (risk recalc, PnL update, orphan watchdog, order reconciliation).
        self._pre_write_callback: Optional[Callable[[], None]] = None

        # Background thread handle (set by start()).
        self._thread: Optional[threading.Thread] = None

    @property
    def ring(self) -> _RingHandler:
        """Expose the ring handler so LiveTrader.__init__ can store a reference."""
        return self._ring

    def register_pre_write_callback(self, callback: Callable[[], None]) -> None:
        """
        Register a callback invoked each cycle before the state JSON is written.

        LiveTrader uses this to perform periodic side-effects that were
        historically embedded in the state-writer loop:
          • Account summary refresh + risk-dollar recalculation
          • Daily P&L tracker update (with Discord notification on breach)
          • Orphan position-slot watchdog
          • Periodic open-orders reconciliation
        """
        self._pre_write_callback = callback

    # ─────────────────────────────────────────────────────────────────────────
    # Thread lifecycle
    # ─────────────────────────────────────────────────────────────────────────

    def start(self) -> None:
        """Start the background state-writer thread."""
        self._thread = threading.Thread(
            target = self._loop,
            name   = "live_state_writer",
            daemon = True,
        )
        self._thread.start()

    def join(self, timeout: float = 5.0) -> None:
        """Wait for the state-writer thread to exit."""
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)

    def cleanup(self) -> None:
        """
        Remove the state file on shutdown so the dashboard reverts to
        'waiting for trader' rather than showing stale data.
        """
        try:
            self._state_file.unlink(missing_ok=True)
            logger.info(f"State file cleared: {self._state_file}")
        except OSError as exc:
            logger.warning(f"Could not clear state file: {exc}")

    # ─────────────────────────────────────────────────────────────────────────
    # Background loop
    # ─────────────────────────────────────────────────────────────────────────

    def _loop(self) -> None:
        """
        Background thread that writes the dashboard state JSON file every 3 s.

        The Streamlit dashboard reads this file to display:
          • Account balance (cash, net liq, excess liq, buying power)
          • Open positions table
          • Per-ticker, per-strategy layer scores (spy/daily/1h/15m)
          • Recent log lines

        Account summary is read from the persistent subscription cache
        (no network call per cycle).
        """
        logger.debug("State writer thread started")

        while not self._stop_event.is_set():
            try:
                # Invoke the pre-write callback (risk recalc, PnL, watchdog, etc.)
                if self._pre_write_callback is not None:
                    self._pre_write_callback()
            except Exception as exc:
                logger.warning(f"state_pre_write_callback_failed  error={exc}")

            try:
                _write_t0 = _time.monotonic()
                self._write_state()
                _write_ms = (_time.monotonic() - _write_t0) * 1000
                logger.debug(
                    f"state_write  path={self._state_file.name}  "
                    f"duration_ms={_write_ms:.1f}"
                )
            except Exception as exc:
                logger.warning(f"state_write_failed  error={exc}")

            _time.sleep(_STATE_WRITE_SECS)

        # Write one final snapshot on exit
        try:
            self._write_state()
        except Exception:
            pass

        logger.debug("State writer thread exiting")

    # ─────────────────────────────────────────────────────────────────────────
    # Warmup state (synchronous — called from LiveTrader.warmup())
    # ─────────────────────────────────────────────────────────────────────────

    def write_warmup_state(
        self,
        total:    int,
        completed: int,
        current:  str,
        done:     List[str],
        spy_bars: int,
    ) -> None:
        """
        Write a warmup-phase snapshot to the dashboard state file.

        Called synchronously from warmup() (no background thread) after
        each ticker completes loading.  The dashboard polls the file and
        shows a progress bar while phase == "warmup".

        Args:
            total:     Total number of tickers to warm up.
            completed: Number of tickers fully loaded so far.
            current:   Ticker currently being loaded (empty string when done).
            done:      List of tickers that have already been loaded.
            spy_bars:  Number of SPY daily bars loaded (0 until SPY is done).
        """
        state = {
            "phase":     "warmup",
            "timestamp": datetime.now(_ET).strftime("%Y-%m-%d %H:%M:%S"),
            "warmup": {
                "total":              total,
                "completed":          completed,
                "current_ticker":     current,
                "completed_tickers":  done,
                "spy_bars":           spy_bars,
            },
        }
        tmp_path = self._state_file.with_suffix(".tmp")
        with open(tmp_path, "w") as fh:
            json.dump(state, fh, indent=2)
        tmp_path.replace(self._state_file)

    # ─────────────────────────────────────────────────────────────────────────
    # State assembly + atomic write
    # ─────────────────────────────────────────────────────────────────────────

    def _write_state(self) -> None:
        """
        Collect current live-trader state and write it atomically to the JSON
        state file using the runtime_state schema.

        Schema sections:
          meta      — strategy identity and session start time
          bot       — high-level status (RUNNING/STOPPED/ERROR) and counters
          account   — account balance metrics (net liquidity, buying power, cash)
          tickers   — per-ticker price, layer evaluation, and cooldown state
          positions — open positions with P&L pre-computed (not derived in the UI)
          system    — IBKR connectivity health
        """
        trader = self._trader

        # ── Account summary (read from persistent subscription cache) ──────────
        acct_summary = trader._connector.get_cached_account_summary()

        # ── Open positions snapshot (internal metadata) ────────────────────────
        # PositionManager holds strategy metadata (SL, TP, pattern, entry_time).
        # The authoritative source for *whether* a position exists is the IBKR
        # live position dict (see positions_out below).
        positions_snap = trader._position_manager.snapshot()

        # ── IBKR live positions (authoritative source for open/closed state) ──
        # Driven by the persistent reqPositions() subscription; updated on every
        # fill (entry, partial, exit).  A qty of 0.0 means IBKR has closed the
        # position — the row must not appear in the dashboard.
        ibkr_positions = trader._connector.get_ibkr_positions()

        # ── Current time references ────────────────────────────────────────────
        now_et  = datetime.now(_ET)
        now_utc = datetime.utcnow()   # naive UTC — matches bar timestamp convention

        # ── Countdown debug (unchanged from previous implementation) ──────────
        _last_15m_bar_time = trader._bar_orchestrator.last_15m_bar_time
        if _last_15m_bar_time is not None:
            elapsed_s         = (now_utc - _last_15m_bar_time).total_seconds()
            expected_next_utc = _last_15m_bar_time + timedelta(minutes=15)
            logger.debug(
                f"[countdown] period_start={_last_15m_bar_time:%Y-%m-%d %H:%M} UTC"
                f"  now={now_utc:%H:%M} UTC"
                f"  elapsed={elapsed_s:.0f}s"
                f"  expected_close={expected_next_utc:%H:%M} UTC"
            )
        else:
            logger.debug("[countdown] period_start=None — waiting for first bar")

        # ── Helper: safely parse a float from the account summary dict ─────────
        def _safe_float(d: dict, key: str) -> Optional[float]:
            try:
                return float(d.get(key) or 0)
            except (TypeError, ValueError):
                return None

        # ── meta ──────────────────────────────────────────────────────────────
        meta: dict = {
            "strategy_name": ", ".join(trader._strategies),
            "version":       "1.0",
            "start_time":    trader._start_time.isoformat(),
            "timezone":      "America/New_York",
        }

        # ── bot ───────────────────────────────────────────────────────────────
        # Count live IBKR positions (non-zero qty) as authoritative open count.
        open_pos_count = sum(1 for qty, _ in ibkr_positions.values() if abs(qty) >= 1)
        # Derive a simple sub-status from position state.
        # "PLACING_ORDER" if any slot is reserved (None = pending fill).
        any_pending  = any(p is None for p in positions_snap.values())
        next_bar_iso = (
            (_last_15m_bar_time + timedelta(minutes=15)).isoformat()
            if _last_15m_bar_time is not None else None
        )

        # Determine whether the market is currently open (RTH 09:30–16:00 ET,
        # Mon–Fri).  Written to state so the UI can switch its display without
        # re-deriving the same logic.
        is_weekend  = now_et.weekday() >= 5
        mkt_open_t  = now_et.replace(hour=9,  minute=30, second=0, microsecond=0)
        mkt_close_t = now_et.replace(hour=16, minute=0,  second=0, microsecond=0)
        market_open = (not is_weekend) and (mkt_open_t <= now_et < mkt_close_t)

        bot: dict = {
            "status":                  "RUNNING",
            "sub_status":              "PLACING_ORDER" if any_pending else "RUNNING",
            "current_time":            now_et.isoformat(),
            "last_cycle_time":         None,
            "next_expected_bar":       next_bar_iso,
            "cooldown_active":         False,   # per-ticker detail is in tickers{}
            "cooldown_remaining_bars": 0,
            "active_tickers":          len(trader._symbols),
            "open_positions":          open_pos_count,
            # True only during regular trading hours (09:30–16:00 ET Mon–Fri).
            # UI uses this to suppress cooldown/eligible display when closed.
            "market_open":             market_open,
            # Daily loss limit kill-switch — True when portfolio drawdown
            # has breached the configured threshold for the trading day.
            "daily_loss_halted":       trader._risk_manager.is_halted(),
        }

        # ── account ───────────────────────────────────────────────────────────
        # Map IBKR account-summary key names to the schema's snake_case names.
        account: dict = {
            "net_liquidity":     _safe_float(acct_summary, "NetLiquidation"),
            "buying_power":      _safe_float(acct_summary, "BuyingPower"),
            "cash":              _safe_float(acct_summary, "TotalCashValue"),
            "currency":          "USD",
            "last_update":       now_et.isoformat(),
            # Daily P&L tracking — fed by RiskManager from NetLiquidation every 3 s.
            "daily_pnl_usd":     round(trader._risk_manager.daily_pnl_usd, 2),
            "daily_pnl_pct":     round(trader._risk_manager.daily_pnl_pct, 4),
            "daily_loss_halted": trader._risk_manager.is_halted(),
        }

        # ── tickers ───────────────────────────────────────────────────────────
        # Layer evaluation order: first failing layer in this sequence is the
        # failed_layer in the evaluation section.
        _LAYER_ORDER = ("spy", "daily", "1h", "15m")

        tickers: dict = {}
        for ticker, engines in trader._bar_orchestrator.engines.items():
            # Build per-strategy evaluation data.  Each engine runs independently
            # and produces its own layer scores — merging them into a single flat
            # dict caused mismatches between displayed layers and the eligible flag.
            # Storing them separately lets the UI render each strategy correctly.

            def _engine_name(engine: StrategyBase) -> str:
                """Return the human-readable strategy name for a given engine."""
                return engine.name

            strategies: dict = {}
            any_eligible = False

            for engine in engines:
                name   = _engine_name(engine)
                scores = engine.get_last_scores()
                ready  = bool(scores.get("ready", False))

                layers: dict = {}
                eligible     = ready
                failed_layer: Optional[str] = None

                for layer in _LAYER_ORDER:
                    ld = scores.get(layer)
                    if ld is None:
                        continue
                    # Defensive: bool or string (latter from old JSON round-trips)
                    passed = str(ld.get("passes", "False")).lower() not in ("false", "0", "")
                    score  = int(ld.get("score",    0))
                    req    = int(ld.get("required", ld.get("max", 0)))
                    layers[layer] = {
                        "enabled":  True,
                        "passed":   passed,
                        "score":    score,
                        "required": req,
                    }
                    if eligible and not passed:
                        eligible     = False
                        failed_layer = layer

                if eligible:
                    any_eligible = True

                strategies[name] = {
                    "eligible":          eligible,
                    "failed_layer":      failed_layer,
                    "failed_condition":  None,
                    "last_eval_time":    None,
                    "layers":            layers,
                }

            # Cooldown: check the private _cooldown counter on each engine.
            cooldown_remaining = max(
                (getattr(e, "_cooldown", 0) for e in engines),
                default=0,
            )

            tickers[ticker] = {
                "price": {
                    "last":      trader._bar_orchestrator.last_prices.get(ticker),
                    "bid":       None,
                    "ask":       None,
                    "timestamp": None,
                },
                "last_candle": trader._bar_orchestrator.last_candles.get(ticker),
                # Top-level eligible flag for the summary table: True if any
                # strategy considers this ticker eligible right now.
                "eligible": any_eligible,
                "strategies": strategies,
                "state": {
                    "in_position":        ticker in positions_snap,
                    "cooldown":           cooldown_remaining > 0,
                    "cooldown_remaining": cooldown_remaining,
                },
            }

        # ── positions ─────────────────────────────────────────────────────────
        # Driven by the IBKR live position dict so rows appear/disappear the
        # instant IBKR reports a fill — not just when our callback fires.
        # Strategy metadata (SL, TP, pattern, entry_time) is merged from the
        # internal _positions snapshot where available.
        positions_out: dict = {}

        # Show "pending_fill" rows for reserved slots whose IBKR position has
        # not yet arrived (race window between order placement and first push).
        for sym, pos in positions_snap.items():
            if pos is None and sym not in ibkr_positions:
                positions_out[sym] = {"status": "pending_fill"}

        # Build a row for every non-zero IBKR position, merging metadata.
        for sym, (qty, avg_cost) in ibkr_positions.items():
            if abs(qty) < 1:
                # qty == 0.0 means IBKR closed the position — skip it.
                continue

            from src.execution.position_manager import OpenPosition
            pos_meta: Optional[OpenPosition] = positions_snap.get(sym)

            # Use strategy-recorded entry price when available; fall back to
            # IBKR avgCost (which includes commissions, so it is slightly off).
            entry_price = pos_meta.entry_price if pos_meta else avg_cost
            shares      = abs(int(qty))

            # Infer direction from qty sign when internal metadata is absent.
            if pos_meta:
                direction = pos_meta.direction.upper()
            else:
                direction = "LONG" if qty > 0 else "SHORT"

            current_price = trader._bar_orchestrator.last_prices.get(sym)

            # Unrealised P&L (sign-aware for long vs short)
            unrealized: Optional[float] = None
            pnl_pct:    Optional[float] = None
            if current_price is not None:
                sign       = 1 if direction == "LONG" else -1
                unrealized = round(sign * (current_price - entry_price) * shares, 2)
                cost_basis = entry_price * shares
                if cost_basis > 0:
                    pnl_pct = round(unrealized / cost_basis * 100, 4)

            # Risk/reward ratio from bracket prices (only when metadata present)
            rr: Optional[float] = None
            stop_loss   = pos_meta.stop_loss   if pos_meta else None
            take_profit = pos_meta.take_profit if pos_meta else None
            if pos_meta and stop_loss and take_profit:
                if direction == "LONG":
                    sl_dist = entry_price - stop_loss
                    tp_dist = take_profit  - entry_price
                else:
                    sl_dist = stop_loss   - entry_price
                    tp_dist = entry_price  - take_profit
                if sl_dist and sl_dist > 0:
                    rr = round(tp_dist / sl_dist, 2)

            positions_out[sym] = {
                "direction":     direction,
                "quantity":      shares,
                "entry_price":   entry_price,
                "current_price": current_price,
                "pnl": {
                    "unrealized": unrealized,
                    "percent":    pnl_pct,
                },
                "risk": {
                    "stop_loss":         stop_loss,
                    "take_profit":       take_profit,
                    "risk_reward_ratio": rr,
                },
                "timing": {
                    "entry_time":       pos_meta.entry_time.isoformat() if pos_meta else None,
                    "bars_since_entry": None,   # not currently tracked
                },
            }

        # ── system ────────────────────────────────────────────────────────────
        system: dict = {
            "ibkr": {
                "connected":      trader._connector.isConnected(),
                "reconnecting":   trader._reconnect_handler.reconnecting.is_set(),
                "last_heartbeat": now_et.isoformat(),
            },
            "data": {
                "last_market_data":   None,
                "last_candle_update": (
                    _last_15m_bar_time.isoformat()
                    if _last_15m_bar_time is not None else None
                ),
            },
            "errors":   [],
            "warnings": [],
        }

        # ── Closed trades snapshot ────────────────────────────────────────────
        closed_trades_snap = trader._position_manager.closed_trades_snapshot()

        # ── Assemble and write atomically ─────────────────────────────────────
        state: dict = {
            "meta":          meta,
            "bot":           bot,
            "account":       account,
            "tickers":       tickers,
            "positions":     positions_out,
            "closed_trades": closed_trades_snap,
            "system":        system,
            # recent_logs is an extension beyond the schema — kept for the log
            # viewer in the control panel's live tab.
            "recent_logs":   self._ring.recent(n=50),
        }

        tmp_path = self._state_file.with_suffix(".tmp")
        with open(tmp_path, "w") as fh:
            json.dump(state, fh, indent=2, default=str)
        # Atomic rename so the dashboard never reads a partial file
        tmp_path.replace(self._state_file)
