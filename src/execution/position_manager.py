"""
position_manager.py — Thread-safe position lifecycle manager for live trading.

Owns all position-related state and logic that was previously embedded in
LiveTrader:

  • Position tracking (``_positions`` dict, reservation / promotion / removal)
  • Bracket-order fill callbacks (SL/TP child exit handling)
  • Trade log (TSV file with ENTRY / EXIT / SIGNAL rows)
  • Closed-trades list for the dashboard
  • Order ID / permId reverse-lookup indices
  • EOD flatten sequence (global cancel → verify → market close)
  • Position + order reconciliation after reconnect
  • Orphan-slot watchdog (detects stale reserved slots)
  • execDetails callback (fill logging + permId indexing)

Thread safety
-------------
  ``_positions_lock`` guards ``_positions``, ``_position_reserved_at``,
  ``_order_id_to_ticker``, and ``_perm_id_to_ticker``.
  ``_closed_trades_lock`` guards the closed-trades list independently.
  ``_trade_log_lock`` guards the TSV file writes.

  These are the same lock patterns used by the original LiveTrader code; no
  new locking is introduced.
"""

from __future__ import annotations

import logging
import threading
import time as _time
from dataclasses import dataclass
from datetime import datetime
from math import floor
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Dict, List, Optional
from zoneinfo import ZoneInfo

from src.core.models import EntrySignal
from src.execution.ibkr_connector import IBKRConnector

if TYPE_CHECKING:
    from src.execution.daily_pnl_tracker import DailyPnLTracker
    from src.notifications.discord_notifier import DiscordNotifier

logger = logging.getLogger(__name__)

_ET  = ZoneInfo("America/New_York")
_UTC = ZoneInfo("UTC")

# How often the state-writer pre-write callback triggers a full open-orders
# reconciliation (belt-and-suspenders against missed fill callbacks).
_ORDERS_RECONCILE_SECS: int = 300


# ─────────────────────────────────────────────────────────────────────────────
# Position data class
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class OpenPosition:
    """
    All data needed to track and close a live bracket position.

    Populated immediately after the entry order fills.  Removed from the
    tracker when the SL or TP child fills (via fill callback) or when EOD
    flatten fires.
    """
    ticker:          str
    direction:       str       # "long" or "short"
    shares:          int
    entry_price:     float
    stop_loss:       float
    take_profit:     float
    entry_time:      datetime
    parent_order_id: int
    sl_order_id:     int
    tp_order_id:     int
    pattern:         str = ""  # SetupPattern.value string, for logging
    parent_perm_id:  int = 0   # IBKR permanent order ID for the entry leg


# ─────────────────────────────────────────────────────────────────────────────
# PositionManager
# ─────────────────────────────────────────────────────────────────────────────

class PositionManager:
    """
    Thread-safe manager for the full lifecycle of live trading positions.

    Handles slot reservation, bracket-order placement and fill tracking,
    SL/TP exit callbacks, trade logging, EOD flatten, and position/order
    reconciliation after reconnects.

    Args:
        connector:           Connected IBKRConnector instance.
        discord:             DiscordNotifier for trade notifications.
        daily_pnl_tracker:   DailyPnLTracker for checking the daily loss halt.
        max_positions:       Maximum concurrent open positions.
        entry_timeout_secs:  Seconds to wait for an entry fill before cancelling.
        dry_run:             If True, log signals but never send real orders.
        trade_log_path:      Path to the TSV trade log file.
        risk_dollars_fn:     Callable returning the current risk-dollar amount
                             (avoids PositionManager owning risk-sizing state).
        max_pos_usd:         Hard cap on single-position notional value.
        vix_multiplier_fn:   Callable returning (enabled: bool, vix_close: float|None).
        check_short_borrow_fn: Callable(ticker, shares) -> bool for short filter.
    """

    # How long to wait after reqGlobalCancel before verifying the order book.
    _EOD_CANCEL_WAIT_S:   int = 3
    _EOD_VERIFY_RETRIES:  int = 3
    _EOD_VERIFY_SLEEP_S:  int = 2

    def __init__(
        self,
        connector:             IBKRConnector,
        discord:               "DiscordNotifier",
        daily_pnl_tracker:     "DailyPnLTracker",
        max_positions:         int   = 4,
        entry_timeout_secs:    int   = 60,
        dry_run:               bool  = False,
        trade_log_path:        Optional[Path] = None,
        risk_dollars_fn:       Optional[Callable[[], float]] = None,
        max_pos_usd:           float = 100_000.0,
        vix_multiplier_fn:     Optional[Callable[[], tuple]] = None,
        check_short_borrow_fn: Optional[Callable[[str, int], bool]] = None,
    ) -> None:
        self._connector          = connector
        self._discord            = discord
        self._daily_pnl_tracker  = daily_pnl_tracker
        self._max_positions      = max_positions
        self._entry_timeout_secs = entry_timeout_secs
        self._dry_run            = dry_run
        self._max_pos_usd        = max_pos_usd

        # ── Callables provided by LiveTrader (avoids circular ownership) ───
        self._risk_dollars_fn       = risk_dollars_fn or (lambda: 500.0)
        self._vix_multiplier_fn     = vix_multiplier_fn or (lambda: (False, None))
        self._check_short_borrow_fn = check_short_borrow_fn or (lambda t, s: True)

        # ── Position state ─────────────────────────────────────────────────
        # keyed by ticker; value is None (reserved slot) or OpenPosition.
        self._positions:      Dict[str, Optional[OpenPosition]] = {}
        self._positions_lock: threading.Lock = threading.Lock()

        # ── Position reservation timestamps ────────────────────────────────
        # monotonic() time at which a slot was reserved (positions[ticker]=None).
        # Used by the orphan-slot watchdog to release slots held too long.
        self._position_reserved_at: Dict[str, float] = {}

        # ── Order ID / permId → ticker reverse lookup ─────────────────────
        # Protected by _positions_lock.
        self._order_id_to_ticker: Dict[int, str] = {}
        self._perm_id_to_ticker:  Dict[int, str] = {}

        # ── Closed trades (round-trip records for the Trades dashboard panel)
        self._closed_trades:      List[dict]     = []
        self._closed_trades_lock: threading.Lock = threading.Lock()

        # ── Trade log (TSV file) ──────────────────────────────────────────
        if trade_log_path is not None:
            self._trade_log_path = trade_log_path
        else:
            log_dir = Path("logs")
            log_dir.mkdir(exist_ok=True)
            session_ts = datetime.now(_ET).strftime("%Y%m%d_%H%M%S")
            self._trade_log_path = log_dir / f"live_{session_ts}.tsv"
        self._trade_log_lock = threading.Lock()
        self._init_trade_log()

        # ── EOD flatten timer ─────────────────────────────────────────────
        self._eod_timer: Optional[threading.Timer] = None
        # Callback invoked after EOD flatten completes (typically LiveTrader.stop).
        self._stop_callback: Optional[Callable[[], None]] = None

        # ── Periodic orders reconciliation timer ──────────────────────────
        self._orders_last_reconcile: float = 0.0  # time.monotonic()

        # ── Reconnecting flag (shared reference from LiveTrader) ──────────
        self._reconnecting: Optional[threading.Event] = None

    # ─────────────────────────────────────────────────────────────────────────
    # Trade log helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _init_trade_log(self) -> None:
        """Create the TSV file with a header row."""
        header = "\t".join([
            "event", "ticker", "direction", "pattern",
            "shares", "entry_price", "stop_loss", "take_profit",
            "exit_price", "pnl", "timestamp",
        ])
        with open(self._trade_log_path, "w") as fh:
            fh.write(header + "\n")
        logger.info(f"Trade log: {self._trade_log_path}")

    def _log_entry(self, pos: OpenPosition) -> None:
        """Append an ENTRY row to the trade log."""
        entry_et = pos.entry_time.replace(tzinfo=_UTC).astimezone(_ET).replace(tzinfo=None)
        row = "\t".join([
            "ENTRY",
            pos.ticker, pos.direction, pos.pattern,
            str(pos.shares),
            f"{pos.entry_price:.4f}",
            f"{pos.stop_loss:.4f}",
            f"{pos.take_profit:.4f}",
            "",   # exit_price unknown
            "",   # pnl unknown
            entry_et.strftime("%Y-%m-%d %H:%M:%S"),
        ])
        with self._trade_log_lock:
            with open(self._trade_log_path, "a") as fh:
                fh.write(row + "\n")

    def _log_exit(
        self,
        pos:        OpenPosition,
        exit_price: float,
        pnl:        float,
        exit_time:  datetime,
    ) -> None:
        """Append an EXIT row to the trade log."""
        row = "\t".join([
            "EXIT",
            pos.ticker, pos.direction, pos.pattern,
            str(pos.shares),
            f"{pos.entry_price:.4f}",
            f"{pos.stop_loss:.4f}",
            f"{pos.take_profit:.4f}",
            f"{exit_price:.4f}",
            f"{pnl:+.2f}",
            exit_time.strftime("%Y-%m-%d %H:%M:%S"),
        ])
        with self._trade_log_lock:
            with open(self._trade_log_path, "a") as fh:
                fh.write(row + "\n")

    def _log_dry_run_signal(
        self,
        signal: EntrySignal,
        shares: int,
    ) -> None:
        """Append a SIGNAL row to the trade log for dry-run mode.

        Uses the same TSV format as _log_entry so the file is fully parseable
        even when no real orders are placed.  The event column is "SIGNAL"
        (instead of "ENTRY") so the caller can distinguish simulated vs real.
        """
        row = "\t".join([
            "SIGNAL",
            signal.ticker,
            signal.direction,
            signal.pattern.value,
            str(shares),
            f"{signal.entry_price:.4f}",
            f"{signal.stop_loss:.4f}",
            f"{signal.take_profit:.4f}",
            "",   # exit_price — not applicable for dry-run signals
            "",   # pnl       — not applicable for dry-run signals
            datetime.now(_ET).strftime("%Y-%m-%d %H:%M:%S"),
        ])
        with self._trade_log_lock:
            with open(self._trade_log_path, "a") as fh:
                fh.write(row + "\n")

    # ─────────────────────────────────────────────────────────────────────────
    # execDetails callback (all fills — entry and exit)
    # ─────────────────────────────────────────────────────────────────────────

    def on_exec_details(self, contract: object, execution: object) -> None:
        """
        Fires for every fill reported by IBKR via execDetails(), including
        bracket child orders (SL / TP) that are not tracked in _order_events.

        Responsibilities:
          1. Log each fill at INFO level so the execution log captures a
             complete picture of what IBKR actually did.
          2. Register the fill's permId in _perm_id_to_ticker so subsequent
             code can resolve a permId to a ticker symbol if needed.

        This callback is invoked from the ibapi reader thread and must remain
        non-blocking (no network calls, no sleeps).

        Args:
            contract:  IBKR Contract object (contract.symbol is the ticker).
            execution: IBKR Execution object with side, shares, price, orderId,
                       permId, execId, and time fields.
        """
        ticker = getattr(contract, "symbol", "?")
        side   = getattr(execution, "side",    "?")
        shares = getattr(execution, "shares",  0)
        price  = getattr(execution, "price",   0.0)
        oid    = getattr(execution, "orderId", 0)
        pid    = getattr(execution, "permId",  0)

        cum_qty   = getattr(execution, "cumQty",   shares)
        avg_price = getattr(execution, "avgPrice", price)

        logger.info(
            f"[FILL] {side} {shares} {ticker} @ {price:.4f}  "
            f"cumQty={cum_qty}  avgPrice={avg_price:.4f}  "
            f"orderId={oid}  permId={pid}"
        )

        # Keep the permId → ticker index current; the _on_child_fill callback
        # also does this but execDetails may fire first.
        if pid and ticker != "?":
            with self._positions_lock:
                self._perm_id_to_ticker[pid] = ticker

        # Send a Discord notification for every raw fill (entry, exit, partial).
        self._discord.notify_fill(
            ticker    = ticker,
            side      = side,
            shares    = shares,
            cum_qty   = cum_qty,
            price     = price,
            avg_price = avg_price,
            order_id  = oid,
            perm_id   = pid,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Position snapshot helpers (for StateWriter / dashboard)
    # ─────────────────────────────────────────────────────────────────────────

    def snapshot(self) -> Dict[str, Optional[OpenPosition]]:
        """Return a snapshot of all currently open (or reserved) positions."""
        with self._positions_lock:
            return dict(self._positions)

    def closed_trades_snapshot(self) -> List[dict]:
        """Return a snapshot of all closed trades for the dashboard."""
        with self._closed_trades_lock:
            return list(self._closed_trades)

    def count(self) -> int:
        """Return the number of open + reserved position slots."""
        with self._positions_lock:
            return len(self._positions)

    # ─────────────────────────────────────────────────────────────────────────
    # Signal handling (entry guard + bracket order + fill callbacks)
    # ─────────────────────────────────────────────────────────────────────────

    def handle_signal_safe(self, signal: EntrySignal, cycle_id: str = "") -> None:
        """
        Exception-safe wrapper around handle_signal for submission to the
        order executor.  Without this, exceptions raised inside handle_signal
        would be captured by the Future and silently swallowed (the worker
        never calls .result()), hiding real failures from the operator.
        """
        try:
            self.handle_signal(signal, cycle_id=cycle_id)
        except Exception:
            logger.exception(
                f"cycle={cycle_id}  order_exec_exception  "
                f"ticker={signal.ticker}  — signal dropped"
            )
            with self._positions_lock:
                self._positions.pop(signal.ticker, None)
                self._position_reserved_at.pop(signal.ticker, None)

    def handle_signal(self, signal: EntrySignal, cycle_id: str = "") -> None:
        """
        Process a strategy signal: check limits, calculate size, place bracket.

        Position guard rules:
          1. At most one active position per ticker at a time.
          2. Total concurrent positions ≤ max_positions.

        The slot is reserved under the lock before order placement begins to
        prevent double-entry from concurrent signals on the same ticker.

        Args:
            signal:   The EntrySignal emitted by a strategy engine.
            cycle_id: Logging correlation ID from the bar cycle.
        """
        ticker = signal.ticker

        # ── Guard: daily loss limit kill-switch (portfolio-level) ─────────
        # Checked first — no need to acquire the position lock or reserve a
        # slot if the entire portfolio is halted for the day.
        if self._daily_pnl_tracker.is_halted():
            logger.info(
                f"cycle={cycle_id}  SKIP  ticker={ticker}  "
                "reason=daily_loss_limit_halted"
            )
            return

        # ── Guard: check and reserve a position slot ───────────────────────
        with self._positions_lock:
            if ticker in self._positions:
                logger.info(
                    f"cycle={cycle_id}  SKIP  ticker={ticker}  "
                    "reason=already_in_position"
                )
                return
            if len(self._positions) >= self._max_positions:
                logger.info(
                    f"cycle={cycle_id}  SKIP  ticker={ticker}  "
                    f"reason=max_positions_reached  "
                    f"current={len(self._positions)}  max={self._max_positions}"
                )
                return
            self._positions[ticker] = None   # reserve slot
            # Record reservation time so the orphan watchdog can detect
            # slots that never progress to a filled OpenPosition.
            self._position_reserved_at[ticker] = _time.monotonic()

        # ── Calculate position size ────────────────────────────────────────
        rps = abs(signal.entry_price - signal.stop_loss)
        if rps <= 0:
            logger.warning(
                f"cycle={cycle_id}  SKIP  ticker={ticker}  "
                "reason=zero_risk_per_share"
            )
            with self._positions_lock:
                self._positions.pop(ticker, None)
                self._position_reserved_at.pop(ticker, None)
            return

        effective_risk = self._risk_dollars_fn() * signal.risk_multiplier
        # ── VIX high-conviction multiplier (opt-in) ────────────────────────
        # When enabled and VIX daily close > 25, scale risk by an extra 2×.
        vix_enabled, vix_close = self._vix_multiplier_fn()
        if vix_enabled and vix_close is not None and vix_close > 25.0:
            effective_risk *= 2.0
            logger.debug(
                "VIX=%.2f > 25 — 2× VIX high-conviction multiplier applied to %s",
                vix_close, ticker,
            )
        shares = floor(effective_risk / rps)
        shares = min(shares, floor(self._max_pos_usd / signal.entry_price))
        shares = max(shares, 1)

        entry_action = "BUY" if signal.direction == "long" else "SELL"

        # ── Short borrow filter (bearish signals only) ─────────────────────
        if signal.direction == "short":
            if not self._check_short_borrow_fn(ticker, shares):
                with self._positions_lock:
                    self._positions.pop(ticker, None)
                    self._position_reserved_at.pop(ticker, None)
                return

        logger.info(
            f"cycle={cycle_id}  ORDER_SUBMIT  ticker={ticker}  "
            f"action={entry_action}  qty={shares}  "
            f"entry={signal.entry_price:.2f}  SL={signal.stop_loss:.2f}  "
            f"TP={signal.take_profit:.2f}  risk_usd=${rps * shares:.2f}"
        )

        # ── Dry-run: log signal to TSV and release slot ────────────────────
        if self._dry_run:
            logger.info(
                f"cycle={cycle_id}  DRY_RUN  ticker={ticker}  "
                "order_sent=False"
            )
            self._log_dry_run_signal(signal, shares)
            with self._positions_lock:
                self._positions.pop(ticker, None)
                self._position_reserved_at.pop(ticker, None)
            return

        # ── Place the bracket order (blocks until entry fills or timeout) ──
        try:
            result = self._connector.place_bracket_order(
                symbol      = ticker,
                action      = entry_action,
                quantity    = shares,
                entry_limit = signal.entry_price,
                stop_loss   = signal.stop_loss,
                take_profit = signal.take_profit,
                timeout     = self._entry_timeout_secs,
            )
        except RuntimeError as exc:
            logger.error(
                f"cycle={cycle_id}  ORDER_FAILED  ticker={ticker}  "
                f"error={exc}  "
                f"timeout_s={self._entry_timeout_secs}  "
                f"entry={signal.entry_price:.2f}"
            )
            with self._positions_lock:
                self._positions.pop(ticker, None)
                self._position_reserved_at.pop(ticker, None)
            return

        # ── Record the open position ───────────────────────────────────────
        pos = OpenPosition(
            ticker          = ticker,
            direction       = signal.direction,
            shares          = int(result["filled_quantity"]),
            entry_price     = result["avg_fill_price"],
            stop_loss       = signal.stop_loss,
            take_profit     = signal.take_profit,
            entry_time      = datetime.now(_UTC).replace(tzinfo=None),
            parent_order_id = result["parent_id"],
            sl_order_id     = result["sl_id"],
            tp_order_id     = result["tp_id"],
            pattern         = signal.pattern.value,
            parent_perm_id  = result.get("perm_id", 0),
        )

        with self._positions_lock:
            self._positions[ticker] = pos
            # Slot is now a real position — clear the reservation timestamp
            self._position_reserved_at.pop(ticker, None)
            # Register all three bracket order IDs → ticker for fill-callback lookup
            self._order_id_to_ticker[result["parent_id"]] = ticker
            self._order_id_to_ticker[result["sl_id"]]     = ticker
            self._order_id_to_ticker[result["tp_id"]]     = ticker
            # Register the parent permId → ticker (child permIds added on fill)
            if pos.parent_perm_id:
                self._perm_id_to_ticker[pos.parent_perm_id] = ticker

        logger.info(
            f"cycle={cycle_id}  POSITION_OPEN  ticker={ticker}  "
            f"dir={signal.direction.upper()}  qty={pos.shares}  "
            f"entry_price={pos.entry_price:.4f}  SL={pos.stop_loss:.4f}  "
            f"TP={pos.take_profit:.4f}  sl_id={pos.sl_order_id}  tp_id={pos.tp_order_id}"
        )

        if result.get("partial_fill"):
            logger.warning(
                f"cycle={cycle_id}  PARTIAL_FILL  ticker={ticker}  "
                f"filled={pos.shares}/{result.get('original_quantity', '?')}  "
                f"independent_exit_orders=True"
            )

        # Persist to TSV trade log
        self._log_entry(pos)

        # Notify Discord of the new trade entry
        self._discord.notify_trade_entry(
            ticker      = pos.ticker,
            direction   = pos.direction,
            shares      = pos.shares,
            entry_price = pos.entry_price,
            stop_loss   = pos.stop_loss,
            take_profit = pos.take_profit,
            pattern     = pos.pattern,
        )

        # ── Register fill callbacks for SL and TP children ─────────────────
        _open_cycle_id = cycle_id
        self._register_child_fill_callbacks(pos, result, _open_cycle_id)

    def _register_child_fill_callbacks(
        self,
        pos:       OpenPosition,
        result:    dict,
        cycle_id:  str,
    ) -> None:
        """
        Register fill callbacks for SL and TP children of a bracket order.

        When either child reaches a terminal status, close the position and
        log the exit.
        """
        ticker = pos.ticker

        def _on_child_fill(result_dict: dict, _ticker: str = ticker) -> None:
            status   = result_dict.get("status", "?")
            price    = result_dict.get("avg_fill_price", 0.0)
            oid      = result_dict.get("order_id", "?")
            exit_pid = result_dict.get("perm_id", 0)

            with self._positions_lock:
                closed_pos = self._positions.pop(_ticker, None)
                # Register child permId → ticker for future cross-referencing
                if exit_pid:
                    self._perm_id_to_ticker[exit_pid] = _ticker
                # Clean up all order-ID lookup entries for this position
                if closed_pos is not None:
                    self._order_id_to_ticker.pop(closed_pos.parent_order_id, None)
                    self._order_id_to_ticker.pop(closed_pos.sl_order_id, None)
                    self._order_id_to_ticker.pop(closed_pos.tp_order_id, None)
                    if closed_pos.parent_perm_id:
                        self._perm_id_to_ticker.pop(closed_pos.parent_perm_id, None)

            if closed_pos is not None and status == "Filled":
                # Determine whether this was the SL or TP child that filled.
                if oid == closed_pos.sl_order_id:
                    exit_reason = "STOP_LOSS"
                elif oid == closed_pos.tp_order_id:
                    exit_reason = "TAKE_PROFIT"
                else:
                    exit_reason = "UNKNOWN"

                pnl_sign   = 1 if closed_pos.direction == "long" else -1
                pnl        = (price - closed_pos.entry_price) * pnl_sign * closed_pos.shares
                cost_basis = closed_pos.entry_price * closed_pos.shares
                pnl_pct    = (pnl / cost_basis * 100) if cost_basis > 0 else 0.0
                exit_time  = datetime.now(_ET)

                logger.info(
                    f"cycle={cycle_id}  POSITION_CLOSED  ticker={_ticker}  "
                    f"reason={exit_reason}  dir={closed_pos.direction.upper()}  "
                    f"qty={closed_pos.shares}  "
                    f"entry={closed_pos.entry_price:.4f}  exit={price:.4f}  "
                    f"pnl_usd={pnl:+.2f}  pnl_pct={pnl_pct:+.2f}%  "
                    f"order_id={oid}  exit_perm_id={exit_pid}"
                )
                self._log_exit(
                    closed_pos,
                    exit_price = price,
                    pnl        = pnl,
                    exit_time  = exit_time.replace(tzinfo=None),
                )
                # Append the completed round-trip to the closed-trades list so
                # the dashboard Trades panel can display it immediately.
                with self._closed_trades_lock:
                    self._closed_trades.append({
                        "ticker":         _ticker,
                        "direction":      closed_pos.direction.upper(),
                        "pattern":        closed_pos.pattern,
                        "shares":         closed_pos.shares,
                        "entry_price":    closed_pos.entry_price,
                        "entry_time":     closed_pos.entry_time.isoformat(),
                        "exit_price":     price,
                        "exit_time":      exit_time.isoformat(),
                        "exit_reason":    exit_reason,
                        "pnl":            round(pnl, 2),
                        "pnl_pct":        round(pnl_pct, 4),
                        "parent_perm_id": closed_pos.parent_perm_id,
                        "exit_perm_id":   exit_pid,
                    })
                self._discord.notify_trade_exit(
                    ticker      = _ticker,
                    direction   = closed_pos.direction,
                    shares      = closed_pos.shares,
                    entry_price = closed_pos.entry_price,
                    exit_price  = price,
                    pnl         = pnl,
                    reason      = exit_reason,
                )
            elif closed_pos is not None:
                logger.info(
                    f"cycle={cycle_id}  POSITION_REMOVED  ticker={_ticker}  "
                    f"status={status}  order_id={oid}"
                )

        self._connector.register_fill_callback(result["sl_id"], _on_child_fill)
        self._connector.register_fill_callback(result["tp_id"], _on_child_fill)

    # ─────────────────────────────────────────────────────────────────────────
    # EOD Flatten
    # ─────────────────────────────────────────────────────────────────────────

    def schedule_eod_flatten(self, stop_callback: Callable[[], None]) -> None:
        """
        Schedule the EOD flatten for 15:45 ET today.

        Args:
            stop_callback: Called after EOD flatten completes (e.g. LiveTrader.stop).
        """
        self._stop_callback = stop_callback
        now_et = datetime.now(_ET)
        eod_et = now_et.replace(hour=15, minute=45, second=0, microsecond=0)

        if now_et >= eod_et:
            logger.warning(
                "EOD time (15:45 ET) has already passed for today — "
                "no EOD timer set.  Positions remain open until manually closed."
            )
            return

        delay = (eod_et - now_et).total_seconds()
        logger.info(f"EOD flatten scheduled at 15:45 ET  (in {delay / 60:.1f} min)")
        self._eod_timer = threading.Timer(delay, self.eod_flatten)
        self._eod_timer.daemon = True
        self._eod_timer.start()

    def cancel_eod_timer(self) -> None:
        """Cancel the EOD flatten timer if it's still pending."""
        if self._eod_timer and self._eod_timer.is_alive():
            self._eod_timer.cancel()

    def eod_flatten(self) -> None:
        """
        Force-close all open positions with market orders at 15:45 ET.

        Sequence
        --------
        1. reqGlobalCancel  — wipe every open order on the account atomically.
        2. Wait             — sleep _EOD_CANCEL_WAIT_S seconds for IBKR to
                              process the cancellations asynchronously.
        3. Verify           — call reqAllOpenOrders and confirm the book is
                              empty.  Retry up to _EOD_VERIFY_RETRIES times if
                              orders still appear.  Log any survivors as CRITICAL.
        4. Market flatten   — for each position, place a covering market order.
        5. Cleanup          — remove positions from internal state and log exits.

        Using reqGlobalCancel (rather than individual cancelOrder calls) ensures
        that all bracket children (SL + TP) are cancelled atomically in one
        API call, eliminating the risk of orphaned orders creating unintended
        short positions overnight.

        Called from a threading.Timer — runs on its own thread.
        """
        logger.info("=" * 60)
        logger.info("EOD FLATTEN — 15:45 ET — closing all open positions")
        logger.info("=" * 60)

        with self._positions_lock:
            open_copy = dict(self._positions)

        # Release any reserved-but-unfilled slots (pos is None) up front.
        for ticker, pos in list(open_copy.items()):
            if pos is None:
                logger.info(f"  {ticker}: reserved slot (no fill) — releasing")
                with self._positions_lock:
                    self._positions.pop(ticker, None)
                del open_copy[ticker]

        real_positions = {t: p for t, p in open_copy.items() if p is not None}

        if not real_positions:
            logger.info("No open positions — nothing to flatten.")
            if self._stop_callback:
                self._stop_callback()
            return

        logger.info(
            f"Open positions to close: "
            f"{', '.join(f'{t} ({p.direction} {p.shares})' for t, p in real_positions.items())}"
        )

        # ── Step 1: Global cancel ─────────────────────────────────────────────
        if not self._dry_run:
            logger.info(
                f"[EOD 1/4] reqGlobalCancel → cancelling ALL open orders "
                f"(SL, TP, and any pending entries)"
            )
            try:
                self._connector.global_cancel()
            except Exception as exc:
                logger.error(f"  reqGlobalCancel raised an exception: {exc}")
        else:
            logger.info("[EOD 1/4] [DRY RUN] Would call reqGlobalCancel")

        # ── Step 2: Wait for IBKR to process cancellations ───────────────────
        logger.info(
            f"[EOD 2/4] Waiting {self._EOD_CANCEL_WAIT_S}s for IBKR to "
            f"process cancellations…"
        )
        _time.sleep(self._EOD_CANCEL_WAIT_S)

        # ── Step 3: Verify the order book is clear ────────────────────────────
        if not self._dry_run:
            logger.info("[EOD 3/4] Verifying open-order book is empty…")
            survivors: Dict[int, dict] = {}
            for attempt in range(1, self._EOD_VERIFY_RETRIES + 1):
                try:
                    survivors = self._connector.request_open_orders_refresh(timeout=10.0)
                except Exception as exc:
                    logger.warning(f"  reqAllOpenOrders attempt {attempt} failed: {exc}")
                    survivors = {}

                if not survivors:
                    logger.info(
                        f"  Order book confirmed empty "
                        f"(attempt {attempt}/{self._EOD_VERIFY_RETRIES})"
                    )
                    break

                survivor_desc = [
                    f"{o['symbol']} #{oid} {o['action']} {o['qty']} {o['order_type']}"
                    for oid, o in survivors.items()
                ]
                logger.warning(
                    f"  Attempt {attempt}/{self._EOD_VERIFY_RETRIES}: "
                    f"{len(survivors)} order(s) still open — {survivor_desc}"
                )
                if attempt < self._EOD_VERIFY_RETRIES:
                    logger.info(f"  Sleeping {self._EOD_VERIFY_SLEEP_S}s before retry…")
                    _time.sleep(self._EOD_VERIFY_SLEEP_S)

            if survivors:
                logger.critical(
                    f"  CRITICAL: {len(survivors)} order(s) could NOT be confirmed "
                    f"cancelled after {self._EOD_VERIFY_RETRIES} attempts. "
                    f"Proceeding with market flatten anyway — manual review required. "
                    f"Survivors: {list(survivors.keys())}"
                )
        else:
            logger.info("[EOD 3/4] [DRY RUN] Skipping order-book verification")

        # ── Step 4 + 5: Market flatten + cleanup ──────────────────────────────
        logger.info(f"[EOD 4/4] Placing market orders to close {len(real_positions)} position(s)…")

        for ticker, pos in real_positions.items():
            close_action = "SELL" if pos.direction == "long" else "BUY"
            exit_price   = 0.0

            logger.info(
                f"  → {ticker}: {close_action} {pos.shares} @ MKT  "
                f"(entry={pos.entry_price:.2f}  "
                f"sl_id={pos.sl_order_id}  tp_id={pos.tp_order_id})"
            )

            try:
                if not self._dry_run:
                    fill = self._connector.place_market_order(
                        symbol   = ticker,
                        action   = close_action,
                        quantity = pos.shares,
                        timeout  = 30,
                    )
                    exit_price = fill.get("avg_fill_price", 0.0) if fill else 0.0
                    logger.info(f"  ✓ {ticker} closed @ {exit_price:.4f}")
                else:
                    logger.info(
                        f"  [DRY RUN] Would close {ticker}: "
                        f"{close_action} {pos.shares} @ MKT"
                    )
            except Exception as exc:
                logger.error(f"  Market close FAILED for {ticker}: {exc}")

            # Record exit in trade log and dashboard regardless of whether we
            # got a confirmed fill price (0.0 means unknown but closed).
            if exit_price > 0.0:
                pnl_sign   = 1 if pos.direction == "long" else -1
                pnl        = (exit_price - pos.entry_price) * pnl_sign * pos.shares
                cost_basis = pos.entry_price * pos.shares
                pnl_pct    = (pnl / cost_basis * 100) if cost_basis > 0 else 0.0
                eod_time   = datetime.now(_ET)
                self._log_exit(pos, exit_price, pnl, eod_time.replace(tzinfo=None))
                with self._closed_trades_lock:
                    self._closed_trades.append({
                        "ticker":         ticker,
                        "direction":      pos.direction.upper(),
                        "pattern":        pos.pattern,
                        "shares":         pos.shares,
                        "entry_price":    pos.entry_price,
                        "entry_time":     pos.entry_time.isoformat(),
                        "exit_price":     exit_price,
                        "exit_time":      eod_time.isoformat(),
                        "exit_reason":    "EOD_FLATTEN",
                        "pnl":            round(pnl, 2),
                        "pnl_pct":        round(pnl_pct, 4),
                        "parent_perm_id": pos.parent_perm_id,
                        "exit_perm_id":   0,
                    })
                self._discord.notify_trade_exit(
                    ticker      = ticker,
                    direction   = pos.direction,
                    shares      = pos.shares,
                    entry_price = pos.entry_price,
                    exit_price  = exit_price,
                    pnl         = pnl,
                    reason      = "EOD_FLATTEN",
                )

            with self._positions_lock:
                self._positions.pop(ticker, None)
                self._order_id_to_ticker.pop(pos.parent_order_id, None)
                self._order_id_to_ticker.pop(pos.sl_order_id, None)
                self._order_id_to_ticker.pop(pos.tp_order_id, None)
                if pos.parent_perm_id:
                    self._perm_id_to_ticker.pop(pos.parent_perm_id, None)

        logger.info("=" * 60)
        logger.info("EOD flatten complete.")
        logger.info("=" * 60)
        if self._stop_callback:
            self._stop_callback()

    # ─────────────────────────────────────────────────────────────────────────
    # Position / order reconciliation (after reconnect + periodic)
    # ─────────────────────────────────────────────────────────────────────────

    def reconcile_positions(self) -> None:
        """
        Cross-check the in-memory position tracker against the live IBKR
        positions snapshot and log any discrepancies.

        Called after every successful reconnect, once start_positions_subscription()
        has returned the fresh snapshot.

        Three cases handled:

        1. We track a position (OpenPosition object, not a reserved slot) but
           IBKR reports qty = 0 for that ticker → the position was closed while
           we were disconnected.  The slot is released with a WARNING.

        2. We track a position but IBKR reports qty with the wrong sign →
           CRITICAL warning.

        3. IBKR reports a non-zero position for a ticker we are not tracking →
           CRITICAL warning (ghost position).
        """
        ibkr_snap = self._connector.get_ibkr_positions()

        with self._positions_lock:
            our_positions = {
                ticker: pos
                for ticker, pos in self._positions.items()
                if pos is not None
            }

        for ticker, pos in our_positions.items():
            ibkr_qty, ibkr_avg = ibkr_snap.get(ticker, (0.0, 0.0))

            if ibkr_qty == 0.0:
                logger.warning(
                    f"reconcile  ticker={ticker}  "
                    "IBKR reports qty=0 but we have an open slot — "
                    "position closed while disconnected.  "
                    "Releasing slot; check trade history for exit details."
                )
                with self._positions_lock:
                    self._positions.pop(ticker, None)
                    self._position_reserved_at.pop(ticker, None)
                continue

            expected_sign = 1 if pos.direction == "long" else -1
            if ibkr_qty * expected_sign < 0:
                logger.critical(
                    f"reconcile  ticker={ticker}  "
                    f"direction mismatch: we expect {pos.direction} "
                    f"but IBKR reports qty={ibkr_qty:.0f} — manual review required"
                )

        for ticker, (ibkr_qty, ibkr_avg) in ibkr_snap.items():
            if ibkr_qty == 0.0:
                continue
            if ticker not in our_positions:
                logger.critical(
                    f"reconcile  ticker={ticker}  "
                    f"IBKR reports qty={ibkr_qty:.0f} avgCost={ibkr_avg:.2f} "
                    "but we have no matching position — ghost position from prior "
                    "session or manual trade.  Manual intervention required."
                )

        if not our_positions and not any(q != 0.0 for q, _ in ibkr_snap.values()):
            logger.info("reconcile  result=clean  no open positions on either side")

    def reconcile_orders(self) -> None:
        """
        Cross-check the in-memory bracket positions against the open-orders
        snapshot and re-register any fill callbacks that may have been lost
        during a disconnect.

        Called after every successful reconnect and periodically from the
        state-writer pre-write callback every _ORDERS_RECONCILE_SECS seconds.

        For each tracked OpenPosition we check its SL and TP order IDs:

        • Both present in open orders → re-register callbacks.
        • One or both missing → bracket exited while disconnected; release slot.
        """
        open_orders = self._connector.get_cached_open_orders()

        with self._positions_lock:
            our_positions = {
                ticker: pos
                for ticker, pos in self._positions.items()
                if pos is not None
            }

        stale_tickers: List[str] = []

        for ticker, pos in our_positions.items():
            sl_open = pos.sl_order_id in open_orders
            tp_open = pos.tp_order_id in open_orders

            if sl_open and tp_open:
                # Both children still working — re-register callbacks.
                def _make_child_fill_cb(
                    _ticker: str,
                    _pos:    OpenPosition,
                ) -> Callable[[dict], None]:
                    """Factory to capture ticker and pos in the closure."""
                    def _on_child_fill(result_dict: dict) -> None:
                        status = result_dict.get("status", "?")
                        price  = result_dict.get("avg_fill_price", 0.0)
                        oid    = result_dict.get("order_id", "?")

                        if status != "Filled":
                            return

                        with self._positions_lock:
                            closed_pos = self._positions.pop(_ticker, None)

                        if closed_pos is None:
                            return

                        if oid == closed_pos.sl_order_id:
                            exit_reason = "STOP_LOSS"
                        elif oid == closed_pos.tp_order_id:
                            exit_reason = "TAKE_PROFIT"
                        else:
                            exit_reason = "UNKNOWN"

                        pnl_sign   = 1 if closed_pos.direction == "long" else -1
                        pnl        = (price - closed_pos.entry_price) * pnl_sign * closed_pos.shares
                        cost_basis = closed_pos.entry_price * closed_pos.shares
                        pnl_pct    = (pnl / cost_basis * 100) if cost_basis > 0 else 0.0
                        logger.info(
                            f"POSITION_CLOSED (re-registered cb)  ticker={_ticker}  "
                            f"reason={exit_reason}  dir={closed_pos.direction.upper()}  "
                            f"qty={closed_pos.shares}  "
                            f"entry={closed_pos.entry_price:.4f}  exit={price:.4f}  "
                            f"pnl_usd={pnl:+.2f}  pnl_pct={pnl_pct:+.2f}%  "
                            f"order_id={oid}"
                        )
                        exit_time = datetime.now(_ET)
                        self._log_exit(
                            closed_pos,
                            exit_price = price,
                            pnl        = pnl,
                            exit_time  = exit_time.replace(tzinfo=None),
                        )
                        with self._closed_trades_lock:
                            self._closed_trades.append({
                                "ticker":         _ticker,
                                "direction":      closed_pos.direction.upper(),
                                "pattern":        closed_pos.pattern,
                                "shares":         closed_pos.shares,
                                "entry_price":    closed_pos.entry_price,
                                "entry_time":     closed_pos.entry_time.isoformat(),
                                "exit_price":     price,
                                "exit_time":      exit_time.isoformat(),
                                "exit_reason":    exit_reason,
                                "pnl":            round(pnl, 2),
                                "pnl_pct":        round(pnl_pct, 4),
                                "parent_perm_id": closed_pos.parent_perm_id,
                                "exit_perm_id":   result_dict.get("perm_id", 0),
                            })
                        self._discord.notify_trade_exit(
                            ticker      = _ticker,
                            direction   = closed_pos.direction,
                            shares      = closed_pos.shares,
                            entry_price = closed_pos.entry_price,
                            exit_price  = price,
                            pnl         = pnl,
                            reason      = exit_reason,
                        )
                    return _on_child_fill

                cb = _make_child_fill_cb(ticker, pos)
                self._connector.register_fill_callback(pos.sl_order_id, cb)
                self._connector.register_fill_callback(pos.tp_order_id, cb)
                logger.info(
                    f"orders_reconcile  ticker={ticker}  "
                    f"re-registered SL/TP callbacks  "
                    f"sl_id={pos.sl_order_id}  tp_id={pos.tp_order_id}"
                )

            else:
                missing = []
                if not sl_open:
                    missing.append(f"sl_id={pos.sl_order_id}")
                if not tp_open:
                    missing.append(f"tp_id={pos.tp_order_id}")
                logger.warning(
                    f"orders_reconcile  ticker={ticker}  "
                    f"child order(s) not in open orders: {', '.join(missing)} — "
                    "bracket likely closed while disconnected.  "
                    "Releasing slot; check TWS trade history for exit details."
                )
                stale_tickers.append(ticker)

        if stale_tickers:
            with self._positions_lock:
                for ticker in stale_tickers:
                    self._positions.pop(ticker, None)
                    self._position_reserved_at.pop(ticker, None)

        if not our_positions:
            logger.info(
                "orders_reconcile  result=clean  no open positions to check"
            )

    # ─────────────────────────────────────────────────────────────────────────
    # Orphan slot watchdog + periodic reconciliation (called from pre-write)
    # ─────────────────────────────────────────────────────────────────────────

    def run_periodic_checks(self) -> None:
        """
        Run the orphan-slot watchdog and periodic open-orders reconciliation.

        Called from LiveTrader._state_writer_pre_write every 3 seconds.
        """
        # ── Orphan slot watchdog ──────────────────────────────────────────
        _ORPHAN_BUFFER_SECS = 5.0
        now_mono = _time.monotonic()
        orphan_threshold = self._entry_timeout_secs + _ORPHAN_BUFFER_SECS
        with self._positions_lock:
            orphans = [
                t for t, pos in list(self._positions.items())
                if pos is None
                and (now_mono - self._position_reserved_at.get(t, now_mono))
                    > orphan_threshold
            ]
        for t in orphans:
            logger.warning(
                f"Orphan slot watchdog: releasing stale reserved slot for {t} "
                f"(held >{orphan_threshold:.0f}s without fill — "
                "possible uncaught exception in order thread)"
            )
            with self._positions_lock:
                if self._positions.get(t) is None:
                    self._positions.pop(t, None)
                    self._position_reserved_at.pop(t, None)

        # ── Periodic open-orders reconciliation ───────────────────────────
        reconnecting = self._reconnecting and self._reconnecting.is_set()
        if (not reconnecting
                and now_mono - self._orders_last_reconcile >= _ORDERS_RECONCILE_SECS):
            try:
                self._connector.request_open_orders_refresh()
                self.reconcile_orders()
                self._orders_last_reconcile = _time.monotonic()
            except Exception as exc:
                logger.warning(f"Periodic orders reconciliation failed: {exc}")
