"""
ibkr_connector.py — IBKR TWS/Gateway connection manager.

Wraps the official ibapi EWrapper + EClient into a clean, synchronous
interface using threading.Event and queue.Queue to bridge the async
callback model.

Key design principles:
  - All public methods are synchronous from the caller's perspective.
  - Threading details are fully hidden inside this class.
  - Every request gets its own queue; no shared mutable state across requests.
  - Error codes are mapped and surfaced as Python exceptions.

Usage:
    connector = IBKRConnector(host="127.0.0.1", port=4002, client_id=1)
    if connector.connect_and_run():
        bars = connector.fetch_historical_bars("AAPL", end_datetime="",
                   duration="30 D", bar_size="15 mins")
    connector.safe_disconnect()
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

from ibapi.client import EClient
from ibapi.common import BarData
from ibapi.contract import Contract
from ibapi.execution import Execution
from ibapi.order import Order
from ibapi.scanner import ScannerSubscription
from ibapi.wrapper import EWrapper

from src.core.models import Bar

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Short availability result type
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ShortAvailability:
    """
    Result of a short-availability query for a single symbol.

    Attributes:
        available: True only when both the shares and fee conditions pass.
        factor:    Raw IBKR shortability factor from generic tick 236:
                     ≥ 2.5  → ample supply (easy to borrow, fee typically < 1 %)
                     ≥ 1.5  → near limit (> 1,000 shares, potentially elevated fee)
                     < 1.5  → not shortable / unavailable
        shares_available: Estimated shares available.  IBKR does not expose an
                     exact count via standard ibapi ticks; the value here is a
                     conservative lower-bound derived from the factor:
                       factor ≥ 2.5 → float('inf')  (unlimited)
                       factor ≥ 1.5 → 1_000          (IBKR's "near limit" threshold)
                       factor < 1.5 → 0
        borrow_fee_pct: Estimated annualised borrow fee in percent.  Standard
                     ibapi does not expose the exact rate; values here are
                     conservative upper-bound proxies:
                       factor ≥ 2.5 → 0.5 %  (easy-to-borrow stocks, empirically < 1 %)
                       factor ≥ 1.5 → 15.0 % (hard-to-borrow range, can be much higher)
                       factor < 1.5 → 999.0 % (not shortable)
        reason:    Human-readable explanation — populated on any failure.
    """
    available:        bool
    factor:           float
    shares_available: float   # float to allow inf
    borrow_fee_pct:   float
    reason:           str


# Sentinel pushed to the queue by tickSnapshotEnd so the caller does not hang
# indefinitely if TWS never sends tick 236 for a given symbol.
_SNAPSHOT_END_SENTINEL = object()

# Tags requested by both the one-shot fetch and the persistent subscription.
_ACCT_SUMMARY_TAGS = "TotalCashValue,NetLiquidation,ExcessLiquidity,BuyingPower"


# ─────────────────────────────────────────────────────────────────────────────
# Error code classification helpers
# ─────────────────────────────────────────────────────────────────────────────

# IBKR uses the entire 2000-2999 range for non-fatal system status messages
# and deprecation warnings (e.g. 2104=market data farm OK, 2174=timezone hint,
# 2176=fractional share API version notice).  None of these should abort a request.
def _is_info_code(code: int) -> bool:
    return 2000 <= code < 3000

# Info codes that are completely suppressed (not even logged at DEBUG).
# 2176: "API version does not support fractional share size rules — trimmed
#        value X to Y."  Fires once per bar chunk for any instrument that sends
#        fractional volumes.  The truncation (e.g. 2154753.3 → 2154753) has no
#        effect on strategy logic; logging it would flood the file with thousands
#        of identical lines per backtest run.
_SILENT_INFO_CODES = frozenset({2176})

# Pacing violation — surface with a helpful hint in the exception message.
_PACING_CODE = 162


# ─────────────────────────────────────────────────────────────────────────────
# IBKRConnector
# ─────────────────────────────────────────────────────────────────────────────

class IBKRConnector(EWrapper, EClient):
    """
    Manages a persistent connection to TWS / IB Gateway and exposes
    synchronous methods for fetching historical bars and scanner results.

    Thread model:
      - The ibapi reader loop runs on a daemon thread (started by connect_and_run).
      - EWrapper callbacks execute on that reader thread.
      - Public methods block the calling thread using threading.Event / queue.Queue
        until the callbacks deliver their data.

    Args:
        host:      TWS host (typically "127.0.0.1")
        port:      IB Gateway API port (4002 = paper, 4001 = live)
        client_id: Unique integer ID for this client session
    """

    def __init__(self, host: str, port: int, client_id: int) -> None:
        EWrapper.__init__(self)
        EClient.__init__(self, wrapper=self)

        # Store under private names to avoid collision with EClient.host / EClient.port.
        # ibapi's EClient.reset() (called on every disconnect) sets self.host = None
        # and self.port = -1, wiping these values and breaking reconnection attempts.
        self._conn_host = host
        self._conn_port = port
        self.client_id  = client_id

        # ── Connection state ──────────────────────────────────────────────────
        self._connected_event = threading.Event()
        self._is_connected    = False

        # ── Request ID management (thread-safe) ───────────────────────────────
        # Start from a timestamp-derived offset so that successive connections
        # to the same IB Gateway session never reuse reqIds.  IB Gateway's HMDS
        # remembers recently-processed reqIds and silently drops duplicates.
        self._req_id_lock  = threading.Lock()
        self._next_req_id  = int(time.time()) % 100_000

        # ── Per-request data containers (keyed by reqId) ──────────────────────
        # Each active request gets its own queue/event so they never interfere.
        self._bar_queues:     Dict[int, queue.Queue]     = {}
        self._scanner_queues: Dict[int, queue.Queue]     = {}
        self._errors:         Dict[int, Tuple[int, str]] = {}

        # ── Order tracking (keyed by orderId) ─────────────────────────────────
        # Each in-flight order gets an Event (signalled on terminal status) and
        # a result dict populated by orderStatus / execDetails callbacks.
        self._order_events:  Dict[int, threading.Event] = {}
        self._order_results: Dict[int, dict]            = {}

        # ── Real-time bar subscriptions (keyed by reqId) ───────────────────────
        # Maps each active reqRealTimeBars subscription to its callback.
        # The callback receives a fully-parsed Bar object.
        self._rt_bar_callbacks: Dict[int, Callable[[Any], None]] = {}

        # ── keepUpToDate live bar subscriptions (keyed by reqId) ──────────────
        # Used by subscribe_live_bars().  reqHistoricalData(keepUpToDate=True)
        # pushes bar updates via historicalDataUpdate().  We detect bar
        # completion by tracking the last-seen timestamp per reqId.
        self._live_bar_callbacks:    Dict[int, Callable[[Any], None]] = {}
        self._live_bar_pending:      Dict[int, Any]                   = {}
        self._live_bar_history_phase: set                             = set()
        # reqIds that have received at least one update (for first-update log)
        self._live_bar_first_seen:   set                             = set()

        # ── Account summary (keyed by reqId) ──────────────────────────────────
        # One-shot fetch queues used by fetch_account_summary().
        self._acct_summary_queues: Dict[int, queue.Queue] = {}

        # ── Persistent account-summary subscription ────────────────────────────
        # start_account_summary_subscription() subscribes once and never cancels.
        # IBKR pushes an initial batch immediately, then re-pushes ~every 3 min
        # (faster after fills or account-changing events).  Each push updates
        # _live_acct_summary in-place; callers read via get_cached_account_summary()
        # without any network round-trip.
        self._live_acct_summary:      Dict[str, str] = {}
        self._live_acct_summary_lock: threading.Lock = threading.Lock()
        self._acct_sub_req_id:        Optional[int]  = None

        # ── Persistent positions subscription ─────────────────────────────────
        # start_positions_subscription() calls reqPositions() once.  IBKR fires
        # position() for every currently open position, then positionEnd() to
        # signal the initial snapshot is complete.  After that, any position
        # change pushes a new position() callback automatically.
        # _ibkr_positions is keyed by symbol; value is (qty, avgCost).
        # qty == 0.0 means IBKR closed the position (a zero update is pushed).
        self._ibkr_positions:      Dict[str, Tuple[float, float]] = {}
        self._ibkr_positions_lock: threading.Lock                 = threading.Lock()
        self._positions_ready_event: threading.Event              = threading.Event()

        # ── Open orders cache ─────────────────────────────────────────────────
        # Kept current by two paths:
        #   • openOrder() upserts an entry whenever IBKR acknowledges an order
        #     (at placement time, or when reqAllOpenOrders() refreshes).
        #   • orderStatus() removes the entry when the order reaches a terminal
        #     status (Filled / Cancelled / Inactive / ApiCancelled).
        # This gives a near-live view of open orders with no periodic polling.
        # request_open_orders_refresh() explicitly resynchronises by calling
        # reqAllOpenOrders() and waiting for openOrderEnd().
        # Each entry: orderId → {symbol, action, qty, order_type, status}.
        self._open_orders_cache:       Dict[int, dict]   = {}
        self._open_orders_lock:        threading.Lock    = threading.Lock()
        self._open_orders_ready_event: threading.Event   = threading.Event()

        # ── Fill callbacks (keyed by orderId) ─────────────────────────────────
        # One-shot callbacks registered for bracket child orders (SL / TP).
        # Fired — and removed — when the order reaches a terminal status.
        self._fill_callbacks: Dict[int, Callable[[dict], None]] = {}

        # ── Global execDetails callbacks ───────────────────────────────────────
        # Any callable registered here receives (contract, execution) for every
        # fill that arrives via execDetails(), regardless of whether the order is
        # tracked in _order_events.  Used by LiveTrader for diagnostic logging
        # and permId → ticker bookkeeping.
        self._exec_details_callbacks: List[Callable] = []
        self._exec_details_lock: threading.Lock = threading.Lock()

        # ── Short availability queries (keyed by reqId) ────────────────────────
        # Used by query_short_availability().  Each active reqMktData snapshot
        # gets its own queue.  tickGeneric(236) pushes the factor; tickSnapshotEnd
        # pushes _SNAPSHOT_END_SENTINEL so the caller never hangs.
        self._short_avail_queues: Dict[int, queue.Queue] = {}

        # ── Streaming market data tick callbacks (keyed by reqId) ───────────────
        # Used by subscribe_mkt_data().  Each persistent reqMktData subscription
        # maps its reqId to a callback: (tick_type: str, price: float, size: int) → None.
        # tickPrice routes LAST/BID/ASK; tickSize routes LAST_SIZE and VOLUME_CUM.
        # Snapshot queries (query_short_availability) use separate reqIds in
        # _short_avail_queues and are not registered here, so there is no conflict.
        self._mkt_data_tick_callbacks: Dict[int, Callable[[str, float, int], None]] = {}

        # ── Scanner data callbacks (keyed by reqId) ──────────────────────────
        # Used by subscribe_scanner_data().  Each reqMktData subscription for the
        # scanner maps its reqId to a callback: (tick_type: str, value: float) → None.
        # Routes price ticks (LAST=4, OPEN=14, CLOSE/prev_close=9) and size ticks
        # (VOLUME=8, AVG_VOLUME=21).
        self._scanner_data_callbacks: Dict[int, Callable[[str, float], None]] = {}

        # ── Connectivity-restored callbacks (fired on IBKR error code 1102) ────
        # Called when IBKR signals that connectivity was restored but data was
        # lost — subscriptions must be re-established by the caller.
        self._data_restored_callbacks: List[Callable[[], None]] = []

        # ── Connection-lost callbacks (fired on connectionClosed()) ────────────
        # Called when the TWS socket drops unexpectedly (TWS crash / network cut).
        # The callback must be non-blocking; it is invoked on the ibapi reader thread.
        self._connection_lost_callbacks: List[Callable[[], None]] = []

        # ── Server time synchronisation (reqCurrentTime / currentTime) ────────
        # fetch_server_time_offset() sets this event after recording the offset.
        # _server_time_result[0] holds the float offset (ibkr_epoch - local_epoch)
        # so it can be written from the ibapi reader thread without a lock.
        self._server_time_event:  threading.Event      = threading.Event()
        self._server_time_result: List[Optional[float]] = [None]

    # ─────────────────────────────────────────────────────────────────────────
    # Connection Management
    # ─────────────────────────────────────────────────────────────────────────

    def connect_and_run(self, timeout: int = 30) -> bool:
        """
        Establish a connection to TWS and start the message-processing thread.

        The method blocks until TWS confirms the connection via nextValidId()
        or the timeout expires.

        Args:
            timeout: Maximum seconds to wait for connection confirmation.

        Returns:
            True if connected successfully, False if it timed out.
        """
        logger.info(
            f"Connecting to IBKR @ {self._conn_host}:{self._conn_port}  (clientId={self.client_id})"
        )

        # Reset the connection-ready event so wait() below actually blocks until
        # nextValidId fires.  Without this, on a reconnect the event is already
        # set from the previous session and wait() returns True immediately.
        self._connected_event.clear()

        try:
            self.connect(self._conn_host, self._conn_port, self.client_id)
        except Exception as exc:
            logger.error(f"Could not initiate socket connection: {exc}")
            return False

        # Start the ibapi run-loop in a background daemon thread.
        # It reads messages from TWS and dispatches them to EWrapper callbacks.
        api_thread = threading.Thread(
            target=self.run,
            name="ibkr_api_reader",
            daemon=True,   # Automatically killed when the main thread exits
        )
        api_thread.start()

        # Wait for nextValidId to fire — that signals a fully ready connection.
        ok = self._connected_event.wait(timeout=timeout)
        if ok:
            self._is_connected = True
            logger.info("IBKR connection established successfully")
        else:
            logger.error(
                f"Connection timed out after {timeout}s. "
                "Is TWS/Gateway running with API enabled?"
            )
        return ok

    def safe_disconnect(self) -> None:
        """Gracefully close the connection to TWS."""
        if self._is_connected:
            logger.info("Disconnecting from IBKR...")
            self.disconnect()
            self._is_connected = False
            logger.info("Disconnected")

    def fetch_server_time_offset(self, timeout: float = 5.0) -> float:
        """
        Measure the offset between the IBKR server clock and the local machine.

        Sends reqCurrentTime() and waits for the currentTime() EWrapper callback.
        Returns the signed offset in seconds:

            offset = ibkr_server_epoch − local_epoch

        A positive offset means IBKR's clock is ahead of local time.  The bar
        scheduler adds this value to its sleep duration so the boundary fires
        after IBKR's last tick for the period has been delivered.

        Should be called once after connect_and_run() succeeds, before the bar
        scheduler thread is started.

        Args:
            timeout: Maximum seconds to wait for the TWS response (default 5).

        Returns:
            Clock offset in seconds, or 0.0 on timeout (with a warning logged).
        """
        self._server_time_event.clear()
        self._server_time_result[0] = None

        self.reqCurrentTime()

        got_response = self._server_time_event.wait(timeout=timeout)
        if not got_response or self._server_time_result[0] is None:
            logger.warning(
                f"fetch_server_time_offset: no response within {timeout}s — "
                "using 0.0s offset (scheduler may fire slightly early)"
            )
            return 0.0

        offset = float(self._server_time_result[0])
        logger.info(f"Server time offset: {offset:+.3f}s  (ibkr − local)")
        return offset

    # ─────────────────────────────────────────────────────────────────────────
    # EWrapper Callbacks — Connection lifecycle
    # ─────────────────────────────────────────────────────────────────────────

    def connectAck(self) -> None:
        """First callback after the TCP socket connects."""
        logger.debug("connectAck received from TWS")

    def nextValidId(self, orderId: int) -> None:
        """
        Called by TWS after authentication with the next safe order ID.
        We treat this as the "connection is ready" signal.

        Always adopts the IBKR-suggested value (or keeps our counter if
        it's already higher).  Using ``max()`` instead of a one-sided
        ``>`` guard ensures a fresh connection never reuses a reqId that
        IB Gateway's HMDS has already processed in this Gateway session —
        which would cause subsequent requests to be silently dropped.
        """
        super().nextValidId(orderId)
        with self._req_id_lock:
            self._next_req_id = max(self._next_req_id, orderId)
        self._connected_event.set()
        logger.debug(f"nextValidId={orderId} — connection ready")

    def connectionClosed(self) -> None:
        """
        Called when TWS drops the connection (e.g. network drop, TWS restart).

        Immediately unblocks any requests that are waiting on bar data so they
        surface a RuntimeError instead of silently hanging for 30 seconds and
        returning a truncated (partial) bar list.
        """
        logger.warning("IBKR connection closed unexpectedly")
        self._is_connected = False

        # Notify LiveTrader (or any other caller) so it can attempt a full reconnect.
        for cb in list(self._connection_lost_callbacks):
            try:
                cb()
            except Exception as exc:
                logger.error(f"connection_lost callback raised: {exc}", exc_info=True)

        # Unblock every in-flight historical data request with an error sentinel.
        # Without this, each pending fetch_historical_bars() call would sit silently
        # until its 30-second timeout expires, then return a partial (corrupt) bar list.
        for req_id, q in list(self._bar_queues.items()):
            self._errors[req_id] = (-1, "Connection closed by TWS")
            q.put(None)   # Sentinel — unblocks the draining loop immediately

        # Unblock any pending place_bracket_order / place_market_order calls
        # so they surface a RuntimeError instead of blocking until timeout.
        for order_id, event in list(self._order_events.items()):
            if order_id not in self._order_results:
                self._order_results[order_id] = {
                    "status":    "Error",
                    "error_msg": "Connection closed by TWS",
                }
            event.set()

    def currentTime(self, time: int) -> None:
        """
        EWrapper callback fired in response to reqCurrentTime().

        Computes the offset between the IBKR server clock and the local machine
        clock, stores it, and signals fetch_server_time_offset() to return.

        The offset is defined as:
            offset = ibkr_server_epoch − local_epoch   (seconds, float)

        A positive offset means IBKR's clock is ahead of the local machine.
        The bar scheduler adds this offset to its sleep duration so that it
        wakes up at the boundary *from IBKR's perspective* — ensuring all ticks
        for a 15m period have been delivered before finalize() is called.

        Args:
            time: IBKR server time as Unix epoch seconds (UTC).
        """
        from datetime import timezone as _tz
        local_ts = datetime.now(_tz.utc).timestamp()
        offset   = time - local_ts
        logger.debug(
            f"currentTime: ibkr={time}  local={local_ts:.3f}  offset={offset:+.3f}s"
        )
        self._server_time_result[0] = offset
        self._server_time_event.set()

    # ─────────────────────────────────────────────────────────────────────────
    # EWrapper Callbacks — Errors
    # ─────────────────────────────────────────────────────────────────────────

    def error(
        self,
        reqId: int,
        errorCode: int,
        errorString: str,
        advancedOrderRejectJson: str = "",
    ) -> None:
        """
        Central error handler for all IBKR error/status messages.

        Notable codes:
          2xxx : Non-fatal TWS status/warning messages — always ignored
          162  : Two very different meanings depending on the message text:
                   "pacing violation"        → genuine error, abort request
                   "different IP address"    → harmless session warning, data
                                               still arrives; do NOT abort
          200  : No security definition found — abort
          354  : Market data not subscribed — abort
        """
        if _is_info_code(errorCode):
            if errorCode not in _SILENT_INFO_CODES:
                logger.debug(f"IBKR info [{errorCode}]: {errorString}")
            return

        # ── Special case: error 162 can be a warning OR a real error ─────────
        # "Trading TWS session is connected from a different IP address" is a
        # harmless paper-account session notice — IBKR still sends bar data.
        # A genuine pacing violation contains "pacing" in the message and means
        # no data will follow; in that case we do abort the request.
        if errorCode == 162:
            if "pacing" in errorString.lower():
                logger.warning(
                    f"IBKR pacing violation (reqId={reqId}) — "
                    "request aborted. Increase request_delay_seconds in config."
                )
                # Fall through to the abort logic below
            elif "different ip" in errorString.lower():
                # IBKR's HMDS sees a session IP mismatch.  Data will NOT follow.
                # Abort so we don't block the full timeout.
                logger.error(
                    f"IBKR 162 session conflict (reqId={reqId}): {errorString}\n"
                    "  ► Troubleshooting checklist:\n"
                    "    1. Log out of IBKR Mobile app and Client Portal (web)\n"
                    "    2. In TWS: Edit → Global Config → API → Settings\n"
                    "         • Add 127.0.0.1 to Trusted IPs\n"
                    "         • Untick 'Read-Only API' if ticked\n"
                    "    3. Try changing client_id in config.yaml (e.g. 42)\n"
                    "    4. Restart TWS, then re-run"
                )
                # Fall through to the abort logic below (don't hang for 90 s)
            elif "no data" in errorString.lower():
                # "HMDS query returned no data" — pre-IPO or no data for this period.
                # IBKR will NOT send historicalDataEnd after this message, so without
                # a sentinel the caller would block for the full 30-second timeout.
                # Put the sentinel immediately so we return [] without any delay.
                logger.warning(f"IBKR 162 no-data (reqId={reqId}): {errorString}")
                if reqId in self._bar_queues:
                    self._bar_queues[reqId].put(None)
                return
            else:
                # Other 162 variants — log and let the request continue
                logger.warning(f"IBKR 162 notice (reqId={reqId}): {errorString}")
                return

        logger.error(f"IBKR error | reqId={reqId} | [{errorCode}] {errorString}")

        # ── Connectivity-restored notification (global, not tied to a request) ──
        # Code 1102: IBKR reconnected but data was lost — streaming market data
        # subscriptions (reqMktData) must be re-established by the caller.
        # Code 1101: reconnected with data maintained — no action needed.
        if reqId <= 0 and errorCode == 1102:
            logger.warning(
                "IBKR connectivity restored with data loss (1102) — "
                "notifying registered callbacks to resubscribe"
            )
            for cb in list(self._data_restored_callbacks):
                try:
                    cb()
                except Exception as exc:
                    logger.error(f"data_restored callback raised: {exc}", exc_info=True)

        if reqId <= 0:
            return  # Global error, no specific request to unblock

        # Store the error so the waiting thread can inspect it
        self._errors[reqId] = (errorCode, errorString)

        # Unblock any thread waiting on this reqId
        if reqId in self._bar_queues:
            self._bar_queues[reqId].put(None)       # Sentinel → end of stream

        if reqId in self._scanner_queues:
            self._scanner_queues[reqId].put(None)   # Sentinel → end of stream

        # reqId doubles as orderId for order-related errors (e.g. 201 = rejected)
        if reqId in self._order_events:
            self._order_results[reqId] = {
                "status":      "Error",
                "error_code":  errorCode,
                "error_msg":   errorString,
            }
            self._order_events[reqId].set()

    # ─────────────────────────────────────────────────────────────────────────
    # EWrapper Callbacks — Historical Data
    # ─────────────────────────────────────────────────────────────────────────

    def historicalData(self, reqId: int, bar: BarData) -> None:
        """
        Called once for each bar in a historical data response.

        Two code paths:
          • Regular fetch  (reqId in _bar_queues)          → enqueue the bar.
          • keepUpToDate history replay (reqId in
            _live_bar_history_phase)                        → silently track the
            most recent bar in _live_bar_pending so that
            historicalDataEnd can emit it as the last
            completed bar before going live.  This prevents
            missing a bar that closed just before the
            subscription was set up.
        """
        from datetime import timezone as _tz

        # Parse bar regardless of path (avoids duplicating the parsing logic).
        try:
            date_str = bar.date.strip()
            if len(date_str) > 8 and date_str.isdigit():
                ts = datetime.fromtimestamp(int(date_str), tz=_tz.utc).replace(tzinfo=None)
            else:
                ts = datetime.strptime(date_str[:8], "%Y%m%d")
            parsed = Bar(
                timestamp = ts,
                open      = float(bar.open),
                high      = float(bar.high),
                low       = float(bar.low),
                close     = float(bar.close),
                volume    = int(bar.volume),
            )
        except Exception as exc:
            logger.error(f"Failed to parse bar for reqId={reqId}: {exc} | raw={bar.date!r}")
            return

        if reqId in self._bar_queues:
            # Regular historical fetch path.
            self._bar_queues[reqId].put(parsed)
        elif reqId in self._live_bar_history_phase:
            # keepUpToDate history replay: track the most recent bar so
            # historicalDataEnd can emit it as a completion.  Only intraday
            # bars (with a full datetime timestamp) are relevant here.
            if hasattr(parsed.timestamp, "hour"):
                self._live_bar_pending[reqId] = parsed

    def historicalDataEnd(self, reqId: int, start: str, end: str) -> None:
        """
        Called once when all bars for a historical data request have been sent.

        For regular fetches: puts a sentinel None into the queue.
        For keepUpToDate subscriptions: marks the history phase as complete
        so that subsequent historicalDataUpdate() calls fire live callbacks.
        """
        logger.debug(f"historicalDataEnd reqId={reqId}  ({start} → {end})")
        if reqId in self._bar_queues:
            self._bar_queues[reqId].put(None)  # Sentinel for fetch_historical_bars
        if reqId in self._live_bar_history_phase:
            # Before going live, emit the last completed bar from the history
            # replay so callers don't miss a bar that closed just before the
            # subscription was set up (e.g. warmup ends at T=14:30:20 UTC,
            # the 14:15→14:30 bar completed at T=14:30:00 — 20 s gap).
            last_history_bar = self._live_bar_pending.get(reqId)
            if last_history_bar is not None:
                cb = self._live_bar_callbacks.get(reqId)
                if cb:
                    try:
                        logger.debug(
                            f"historicalDataEnd: emitting last history bar "
                            f"reqId={reqId}  ts={last_history_bar.timestamp:%H:%M}"
                        )
                        cb(last_history_bar)
                    except Exception as exc:
                        logger.error(
                            f"live_bar callback error at history-end reqId={reqId}: {exc}",
                            exc_info=True,
                        )
            # Reset pending so the first real live update isn't mistaken for
            # a second tick of the just-emitted bar.
            self._live_bar_pending[reqId] = None

            self._live_bar_history_phase.discard(reqId)
            logger.info(f"Live bar feed ready: reqId={reqId} — history phase complete")

    def historicalDataUpdate(self, reqId: int, bar) -> None:
        """
        Called by TWS for every periodic update to a keepUpToDate bar.

        TWS pushes the *current in-progress* bar repeatedly until its period
        ends.  We detect bar completion when the bar's timestamp advances to
        a new bucket, at which point the previously pending bar is emitted to
        the registered callback.

        Args:
            reqId: Subscription ID (maps to the registered callback).
            bar:   BarData with the current state of the in-progress bar.
        """
        if reqId not in self._live_bar_callbacks:
            return
        if reqId in self._live_bar_history_phase:
            return   # Still in history phase — live mode not yet started

        # Log once per subscription the first time a live update arrives,
        # so the operator can confirm data is flowing without waiting for a
        # full bar boundary (which may be up to 15 minutes away).
        if reqId not in self._live_bar_first_seen:
            self._live_bar_first_seen.add(reqId)
            logger.info(f"Live update received: reqId={reqId} — data is flowing")

        from datetime import timezone as _tz
        date_str = bar.date.strip()
        try:
            if len(date_str) > 8 and date_str.isdigit():
                ts = datetime.fromtimestamp(int(date_str), tz=_tz.utc).replace(tzinfo=None)
            else:
                ts = datetime.strptime(date_str[:8], "%Y%m%d")
        except Exception as exc:
            logger.error(f"historicalDataUpdate: bad timestamp '{date_str}': {exc}")
            return

        parsed = Bar(
            timestamp = ts,
            open      = float(bar.open),
            high      = float(bar.high),
            low       = float(bar.low),
            close     = float(bar.close),
            volume    = int(bar.volume),
        )

        prev = self._live_bar_pending.get(reqId)
        if prev is not None and parsed.timestamp != prev.timestamp:
            # The previous in-progress bar just closed — emit it
            logger.debug(
                f"historicalDataUpdate: bar completed reqId={reqId} "
                f"ts={prev.timestamp:%H:%M}  C={prev.close:.2f}"
            )
            try:
                self._live_bar_callbacks[reqId](prev)
            except Exception as exc:
                logger.error(
                    f"live_bar callback error reqId={reqId}: {exc}",
                    exc_info=True,
                )

        self._live_bar_pending[reqId] = parsed

    # ─────────────────────────────────────────────────────────────────────────
    # EWrapper Callbacks — Scanner
    # ─────────────────────────────────────────────────────────────────────────

    def scannerData(
        self,
        reqId:           int,
        rank:            int,
        contractDetails,
        distance:        str,
        benchmark:       str,
        projection:      str,
        legsStr:         str,
    ) -> None:
        """Called for each result row returned by a scanner subscription."""
        if reqId in self._scanner_queues:
            symbol = contractDetails.contract.symbol
            self._scanner_queues[reqId].put(symbol)

    def scannerDataEnd(self, reqId: int) -> None:
        """Called when all scanner rows have been delivered."""
        logger.debug(f"scannerDataEnd reqId={reqId}")
        if reqId in self._scanner_queues:
            self._scanner_queues[reqId].put(None)  # Sentinel

    # ─────────────────────────────────────────────────────────────────────────
    # EWrapper Callbacks — Orders
    # ─────────────────────────────────────────────────────────────────────────

    def openOrder(
        self,
        orderId:  int,
        contract: Contract,
        order:    Order,
        orderState,
    ) -> None:
        """
        Called when TWS acknowledges a new order or reports an order state change.

        Fires at order placement time (for our own orders) and also for every
        order returned by reqAllOpenOrders().  We log the acknowledgment and
        upsert into _open_orders_cache so get_cached_open_orders() always
        reflects the current working-order set.

        Terminal-status removal is handled in orderStatus().
        """
        logger.debug(
            f"openOrder orderId={orderId} | {order.action} {order.totalQuantity} "
            f"{contract.symbol} @ {order.orderType} | state={orderState.status}"
        )
        with self._open_orders_lock:
            self._open_orders_cache[orderId] = {
                "order_id":   orderId,
                "symbol":     contract.symbol,
                "action":     order.action,
                "qty":        float(order.totalQuantity),
                "order_type": order.orderType,
                "status":     orderState.status,
            }

    def openOrderEnd(self) -> None:
        """
        Called after all open orders have been delivered by reqAllOpenOrders().

        Signals request_open_orders_refresh() that the snapshot is complete.
        """
        with self._open_orders_lock:
            count = len(self._open_orders_cache)
        logger.info(f"openOrderEnd — open orders snapshot complete  count={count}")
        self._open_orders_ready_event.set()

    def orderStatus(
        self,
        orderId:        int,
        status:         str,
        filled:         float,
        remaining:      float,
        avgFillPrice:   float,
        permId:         int,
        parentId:       int,
        lastFillPrice:  float,
        clientId:       int,
        whyHeld:        str,
        mktCapPrice:    float,
    ) -> None:
        """
        Called on every status change for an order.

        Terminal statuses that unblock place_market_order():
          Filled         — fully filled; avgFillPrice is valid
          Cancelled      — cancelled by user or TWS
          Inactive       — rejected before being submitted to the exchange
          ApiCancelled   — cancelled via the API
        """
        logger.debug(
            f"orderStatus orderId={orderId} | status={status} | "
            f"filled={filled} remaining={remaining} avgFill={avgFillPrice:.4f}"
        )

        _TERMINAL = {"Filled", "Cancelled", "Inactive", "ApiCancelled"}

        # Fire one-shot fill callbacks BEFORE the _order_events guard so that
        # bracket child orders (SL / TP) — which are NOT added to _order_events —
        # still trigger their callbacks when they reach a terminal status.
        if status in _TERMINAL and orderId in self._fill_callbacks:
            result = {
                "order_id":        orderId,
                "status":          status,
                "filled":          filled,
                "remaining":       remaining,
                "avg_fill_price":  avgFillPrice,
                "last_fill_price": lastFillPrice,
                "perm_id":         permId,
            }
            cb = self._fill_callbacks.pop(orderId, None)
            if cb:
                try:
                    cb(result)
                except Exception as exc:
                    logger.error(
                        f"fill_callback error orderId={orderId}: {exc}",
                        exc_info=True,
                    )

        if orderId not in self._order_events:
            return   # Not one of our tracked orders — nothing more to do.

        # Update the result dict with the latest status (may be called several times)
        self._order_results[orderId] = {
            "order_id":      orderId,
            "status":        status,
            "filled":        filled,
            "remaining":     remaining,
            "avg_fill_price": avgFillPrice,
            "last_fill_price": lastFillPrice,
            "perm_id":       permId,
        }

        # Signal the waiting thread on any terminal status
        if status in _TERMINAL:
            self._order_events[orderId].set()
            # Remove from open-orders cache — the order is no longer working.
            with self._open_orders_lock:
                self._open_orders_cache.pop(orderId, None)

    def execDetails(self, reqId: int, contract: Contract, execution: Execution) -> None:
        """
        Called for each individual execution (fill) of an order.

        Fires all globally-registered exec-details callbacks so LiveTrader can
        maintain its permId → ticker index and log every fill regardless of
        whether the order is tracked in _order_events (e.g. SL/TP children).
        """
        oid = execution.orderId
        logger.info(
            f"execDetails orderId={oid} | permId={execution.permId} | "
            f"{execution.side} {execution.shares} "
            f"{contract.symbol} @ {execution.price:.4f} | execId={execution.execId}"
        )
        # Merge execution info into the order result if we're tracking this order
        if oid in self._order_results:
            self._order_results[oid]["exec_price"] = execution.price
            self._order_results[oid]["exec_shares"] = execution.shares
            self._order_results[oid]["exec_id"] = execution.execId

        # Fire all globally-registered callbacks (non-order-specific)
        with self._exec_details_lock:
            callbacks = list(self._exec_details_callbacks)
        for cb in callbacks:
            try:
                cb(contract, execution)
            except Exception as exc:
                logger.error(
                    f"exec_details_callback error orderId={oid}: {exc}",
                    exc_info=True,
                )

    # ─────────────────────────────────────────────────────────────────────────
    # EWrapper Callbacks — Account Summary
    # ─────────────────────────────────────────────────────────────────────────

    def accountSummary(
        self,
        reqId:    int,
        account:  str,
        tag:      str,
        value:    str,
        currency: str,
    ) -> None:
        """
        Called for each tag-value pair returned by reqAccountSummary.

        Routes to two consumers:
          • One-shot fetch queue  — used by fetch_account_summary()
          • Persistent sub cache  — updated in-place for the live subscription
        """
        # One-shot fetch path
        if reqId in self._acct_summary_queues:
            self._acct_summary_queues[reqId].put((tag, value, currency))
        # Persistent subscription path
        if reqId == self._acct_sub_req_id:
            with self._live_acct_summary_lock:
                self._live_acct_summary[tag] = value

    def accountSummaryEnd(self, reqId: int) -> None:
        """
        Called when a full batch of account-summary tags has been delivered.

        For one-shot fetches: pushes a None sentinel to unblock the waiting thread.
        For the persistent subscription: logs the batch completion at DEBUG level.
        """
        if reqId in self._acct_summary_queues:
            self._acct_summary_queues[reqId].put(None)  # Sentinel
        if reqId == self._acct_sub_req_id:
            with self._live_acct_summary_lock:
                tags = list(self._live_acct_summary.keys())
            logger.debug(
                f"accountSummaryEnd  sub_reqId={reqId}  tags={tags}"
            )

    # ─────────────────────────────────────────────────────────────────────────
    # EWrapper Callbacks — Positions
    # ─────────────────────────────────────────────────────────────────────────

    def position(
        self,
        account:  str,
        contract: "Contract",
        pos:      float,
        avgCost:  float,
    ) -> None:
        """
        Called for each open position when reqPositions() is active.

        Fired once per position for the initial snapshot (before positionEnd),
        then again automatically whenever a position changes (entry fill, exit
        fill, partial fill).  A pos of 0.0 means IBKR has closed the position.

        Args:
            account:  IBKR account code (e.g. "DU123456").
            contract: The contract object (contract.symbol is the ticker).
            pos:      Current position quantity.  Positive = long, negative = short.
            avgCost:  Average cost per share (including commissions).
        """
        symbol = contract.symbol
        with self._ibkr_positions_lock:
            self._ibkr_positions[symbol] = (pos, avgCost)
        logger.debug(
            f"position  symbol={symbol}  qty={pos}  avgCost={avgCost:.4f}  "
            f"account={account}"
        )

    def positionEnd(self) -> None:
        """
        Called after the initial position snapshot from reqPositions() is complete.

        Signals start_positions_subscription() that the initial load is done so
        callers waiting for the snapshot can proceed.  Subsequent position()
        callbacks (for live position changes) arrive without a matching
        positionEnd.
        """
        with self._ibkr_positions_lock:
            count = len(self._ibkr_positions)
        logger.info(f"positionEnd — initial snapshot complete  positions={count}")
        self._positions_ready_event.set()

    # ─────────────────────────────────────────────────────────────────────────
    # EWrapper Callbacks — Real-Time Bars
    # ─────────────────────────────────────────────────────────────────────────

    def realtimeBar(
        self,
        reqId:  int,
        time:   int,
        open_:  float,
        high:   float,
        low:    float,
        close:  float,
        volume,         # ibapi delivers this as Decimal
        wap,            # ibapi delivers this as Decimal — unused
        count:  int,
    ) -> None:
        """
        Called by the ibapi reader thread for every 5-second bar arriving from
        a reqRealTimeBars subscription.

        Parses the raw IBKR data into a Bar (UTC timestamp) and dispatches it
        to the callback registered by subscribe_realtime_bars().

        The callback must be fast and non-blocking — it runs on the ibapi
        reader thread.  The recommended pattern is to put the bar onto a
        queue.Queue and process it on a dedicated worker thread.

        Args:
            reqId:  Subscription ID (maps to the registered callback).
            time:   Bar open-time as Unix epoch seconds (UTC).
            open_:  Open price.
            high:   High price.
            low:    Low price.
            close:  Close price.
            volume: Volume as Decimal — converted to int.
            wap:    VWAP — not used by our strategies.
            count:  Number of trades in the 5s window — not used.
        """
        if reqId not in self._rt_bar_callbacks:
            return

        from datetime import timezone as _tz
        ts = datetime.fromtimestamp(time, tz=_tz.utc).replace(tzinfo=None)

        bar = Bar(
            timestamp = ts,
            open      = float(open_),
            high      = float(high),
            low       = float(low),
            close     = float(close),
            volume    = int(volume),
        )

        try:
            self._rt_bar_callbacks[reqId](bar)
        except Exception as exc:
            logger.error(
                f"realtimeBar callback error reqId={reqId}: {exc}",
                exc_info=True,
            )

    # ─────────────────────────────────────────────────────────────────────────
    # EWrapper Callbacks — Streaming Market Data (price / size ticks)
    # ─────────────────────────────────────────────────────────────────────────

    def tickPrice(self, reqId: int, tickType: int, price: float, attrib: Any) -> None:
        """
        Called by TWS for price ticks on persistent reqMktData subscriptions.

        Routes LAST (type 4), BID (type 1), and ASK (type 2) to callbacks
        registered via subscribe_mkt_data().  Additionally routes LAST (4),
        CLOSE/prev_close (9), and OPEN (14) to scanner callbacks registered
        via subscribe_scanner_data().

        Short-availability snapshot queries use tickGeneric (tick 236) and are
        not affected by this callback.

        Args:
            reqId:    Identifies the reqMktData subscription.
            tickType: IBKR price tick type: 1=BID, 2=ASK, 4=LAST, 9=CLOSE, 14=OPEN.
            price:    The price value; values ≤ 0 are ignored.
            attrib:   Additional tick attributes (unused).
        """
        if price <= 0:
            return

        # Log ALL tickPrice types arriving for scanner reqIds for diagnostics.
        if reqId in self._scanner_data_callbacks:
            logger.debug(f"scanner tickPrice reqId={reqId} tickType={tickType} price={price}")

        # ── Streaming mkt data routing (live trader) ──
        label = {1: "bid", 2: "ask", 4: "last"}.get(tickType)
        if label is not None:
            cb = self._mkt_data_tick_callbacks.get(reqId)
            if cb is not None:
                try:
                    cb(label, price, 0)
                except Exception as exc:
                    logger.error(
                        f"tickPrice callback error reqId={reqId} type={tickType}: {exc}",
                        exc_info=True,
                    )

        # ── Scanner data routing ──
        scanner_label = {4: "last", 9: "prev_close", 14: "open"}.get(tickType)
        if scanner_label is not None:
            scanner_cb = self._scanner_data_callbacks.get(reqId)
            if scanner_cb is not None:
                try:
                    scanner_cb(scanner_label, price)
                except Exception as exc:
                    logger.error(
                        f"scanner tickPrice callback error reqId={reqId} type={tickType}: {exc}",
                        exc_info=True,
                    )

    def tickSize(self, reqId: int, tickType: int, size: Any) -> None:
        """
        Called by TWS for size ticks on reqMktData subscriptions.

        Routes LAST_SIZE (type 5, fallback volume) and VOLUME (type 8,
        primary cumulative daily volume) to callbacks registered via
        subscribe_mkt_data().  Additionally routes VOLUME (type 8) and
        AVG_VOLUME (type 21) to scanner callbacks registered via
        subscribe_scanner_data().

        The ``size`` parameter may be a Decimal in newer ibapi versions;
        it is cast to int safely.

        Args:
            reqId:    Identifies the reqMktData subscription.
            tickType: IBKR size tick type: 5=LAST_SIZE, 8=VOLUME, 21=AVG_VOLUME.
            size:     The size value.
        """
        try:
            int_size = int(float(size))
        except (TypeError, ValueError):
            int_size = 0
        if int_size <= 0:
            return

        # ── Streaming mkt data routing (live trader) ──
        label = {5: "last_size", 8: "volume_cum"}.get(tickType)
        if label is not None:
            cb = self._mkt_data_tick_callbacks.get(reqId)
            if cb is not None:
                try:
                    cb(label, 0.0, int_size)
                except Exception as exc:
                    logger.error(
                        f"tickSize callback error reqId={reqId} type={tickType}: {exc}",
                        exc_info=True,
                    )

        # ── Scanner data routing (volume + avg volume) ──
        # Log ALL tickSize types arriving for scanner reqIds for diagnostics.
        if reqId in self._scanner_data_callbacks:
            logger.debug(f"scanner tickSize reqId={reqId} tickType={tickType} size={int_size}")
        scanner_label = {8: "volume_cum", 21: "avg_volume"}.get(tickType)
        if scanner_label is not None:
            scanner_cb = self._scanner_data_callbacks.get(reqId)
            if scanner_cb is not None:
                try:
                    scanner_cb(scanner_label, float(int_size))
                except Exception as exc:
                    logger.error(
                        f"scanner tickSize callback error reqId={reqId}: {exc}",
                        exc_info=True,
                    )

    # ─────────────────────────────────────────────────────────────────────────
    # EWrapper Callbacks — Market Data (short availability)
    # ─────────────────────────────────────────────────────────────────────────

    def tickGeneric(self, reqId: int, tickType: int, value: float) -> None:
        """
        Called by TWS for generic (non-price, non-size) market data ticks.

        Routes tickType 236 (shortableStocks) to short-availability queries.

        Args:
            reqId:    The reqId used in reqMktData, identifies the query.
            tickType: IBKR tick type enum value.  236 = shortableStocks.
            value:    The tick value (float).
        """
        if tickType != 236:
            return
        if reqId in self._short_avail_queues:
            self._short_avail_queues[reqId].put(value)

    def tickSnapshotEnd(self, reqId: int) -> None:
        """
        Called by TWS when all ticks for a snapshot reqMktData have been sent.

        Pushes a sentinel to the short-availability queue so the waiting caller
        is not blocked indefinitely when tick 236 is absent (e.g. TWS has no
        shortability data for the symbol).

        Args:
            reqId: The reqId used in reqMktData.
        """
        logger.debug(f"tickSnapshotEnd reqId={reqId}")
        if reqId in self._short_avail_queues:
            self._short_avail_queues[reqId].put(_SNAPSHOT_END_SENTINEL)

    # ─────────────────────────────────────────────────────────────────────────
    # Public API — Short Availability
    # ─────────────────────────────────────────────────────────────────────────

    def query_short_availability(
        self,
        symbol:  str,
        timeout: float = 5.0,
    ) -> ShortAvailability:
        """
        Query IBKR for the short-sale availability of ``symbol``.

        Issues a snapshot reqMktData with generic tick 236 (shortableStocks)
        and waits for TWS to deliver the shortability factor via tickGeneric.
        The market data subscription is cancelled immediately after the value
        arrives or the timeout expires, leaving no persistent subscription open.

        Factor → availability mapping
        ─────────────────────────────
        The factor is a categorical float returned by IBKR (not an exact count):

            factor ≥ 2.5 → "ample supply"
                            shares_available = inf  (any quantity)
                            borrow_fee_pct   ≈ 0.5 % (easy-to-borrow, empirically)
            factor ≥ 1.5 → "near limit"
                            shares_available ≈ 1,000  (IBKR's stated threshold)
                            borrow_fee_pct   ≈ 15 %   (conservative hard-to-borrow est.)
            factor < 1.5 → "not available"
                            shares_available = 0
                            borrow_fee_pct   = 999 %  (not shortable)

        Limitation:
            Standard ibapi does not expose the *exact* share count or the
            precise annualised borrow rate.  The values above are the finest-
            grained short-sale data available without an IBKR prime services
            or Short-Sale Report subscription.  The factor ≥ 2.5 gate is a
            safe proxy: easy-to-borrow stocks virtually always satisfy both
            the share-availability and borrow-fee requirements.

        Fail-safe behaviour:
            On timeout, connection error, or no data, returns
            ShortAvailability(available=False, ...) so the caller skips the
            short rather than risking an unverified entry.

        Args:
            symbol:  Ticker symbol, e.g. "TSLA".
            timeout: Seconds to wait for TWS to respond (default 5).

        Returns:
            A ShortAvailability dataclass describing the result.
        """
        req_id   = self._next_id()
        contract = self._stock_contract(symbol)
        q: queue.Queue = queue.Queue()

        # Register the queue before the request so the callback never races it
        self._short_avail_queues[req_id] = q

        logger.debug(
            f"query_short_availability: reqMktData snapshot reqId={req_id} {symbol}"
        )
        try:
            self.reqMktData(
                reqId              = req_id,
                contract           = contract,
                genericTickList    = "236",
                snapshot           = True,
                regulatorySnapshot = False,
                mktDataOptions     = [],
            )

            # Drain the queue until we see the factor (float) or the snapshot ends
            factor: Optional[float] = None
            deadline = time.monotonic() + timeout
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                try:
                    item = q.get(timeout=remaining)
                except queue.Empty:
                    break
                if item is _SNAPSHOT_END_SENTINEL:
                    break          # Snapshot finished — exit even if factor is None
                factor = item      # First real value wins; keep draining to sentinel

        except Exception as exc:
            logger.warning(
                f"query_short_availability: exception for {symbol}: {exc} — "
                "defaulting to NOT shortable (fail-safe)"
            )
            return ShortAvailability(
                available=False, factor=0.0,
                shares_available=0.0, borrow_fee_pct=999.0,
                reason=f"query raised exception: {exc}",
            )
        finally:
            self.cancelMktData(req_id)
            self._short_avail_queues.pop(req_id, None)

        # ── Classify the factor ───────────────────────────────────────────────
        if factor is None:
            logger.warning(
                f"query_short_availability: no data received for {symbol} "
                f"(snapshot ended without tick 236) — defaulting to NOT shortable"
            )
            return ShortAvailability(
                available=False, factor=0.0,
                shares_available=0.0, borrow_fee_pct=999.0,
                reason="no shortability data returned by TWS",
            )

        if factor >= 2.5:
            return ShortAvailability(
                available=True,
                factor=factor,
                shares_available=float("inf"),
                borrow_fee_pct=0.5,
                reason="ample supply, easy to borrow",
            )
        if factor >= 1.5:
            return ShortAvailability(
                available=False,
                factor=factor,
                shares_available=1_000.0,
                borrow_fee_pct=15.0,
                reason=(
                    f"near limit (factor={factor:.1f}): limited supply and "
                    "potentially high borrow fee"
                ),
            )
        return ShortAvailability(
            available=False,
            factor=factor,
            shares_available=0.0,
            borrow_fee_pct=999.0,
            reason=f"not shortable (factor={factor:.1f})",
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Public API — Order Placement
    # ─────────────────────────────────────────────────────────────────────────

    def place_market_order(
        self,
        symbol:   str,
        action:   str,
        quantity: int,
        timeout:  int = 30,
    ) -> dict:
        """
        Place a day market order and block until it reaches a terminal status.

        Uses IBKR's SMART router with DAY time-in-force.  Suitable for both
        paper and live accounts.  Caller is responsible for ensuring this is
        only called on a paper account during testing.

        Args:
            symbol:   Ticker, e.g. "TSLA"
            action:   "BUY" or "SELL"
            quantity: Number of whole shares
            timeout:  Max seconds to wait for a terminal fill/cancel status.

        Returns:
            dict with keys:
              order_id, status, filled, remaining, avg_fill_price,
              last_fill_price, perm_id  (and exec_price/exec_shares if filled)

        Raises:
            RuntimeError: If the order is rejected, errors, or times out.
        """
        if action not in ("BUY", "SELL"):
            raise ValueError(f"action must be 'BUY' or 'SELL', got {action!r}")
        if quantity <= 0:
            raise ValueError(f"quantity must be positive, got {quantity}")

        order_id = self._next_id()
        contract = self._stock_contract(symbol)

        order               = Order()
        order.action        = action
        order.totalQuantity = quantity
        order.orderType     = "MKT"
        order.tif           = "DAY"
        # Transmit immediately (default True, but explicit for clarity)
        order.transmit      = True
        # ibapi >= 9.81 still initialises these to True but the TWS API no
        # longer accepts them — must explicitly disable to avoid error 10268.
        order.eTradeOnly    = False
        order.firmQuoteOnly = False

        # Register the tracking structures BEFORE calling placeOrder to avoid
        # the race condition where orderStatus fires before we're ready.
        event = threading.Event()
        self._order_events[order_id]  = event
        self._order_results[order_id] = {}

        logger.info(
            f"Placing MKT {action} {quantity} {symbol}  (orderId={order_id})"
        )
        self.placeOrder(order_id, contract, order)

        # Block until the order reaches a terminal status or we time out
        filled = event.wait(timeout=timeout)

        result = self._order_results.pop(order_id, {})
        self._order_events.pop(order_id, None)

        if not filled:
            raise RuntimeError(
                f"Order {order_id} ({action} {quantity} {symbol}) did not reach "
                f"a terminal status within {timeout}s.  Last known state: {result}"
            )

        status = result.get("status", "Unknown")
        if status != "Filled":
            error_msg = result.get("error_msg", "")
            raise RuntimeError(
                f"Order {order_id} not filled — status={status!r}  "
                f"error={error_msg!r}"
            )

        logger.info(
            f"Order {order_id} FILLED: {action} {quantity} {symbol} "
            f"@ avg ${result.get('avg_fill_price', 0):.4f}"
        )
        return result

    def place_bracket_order(
        self,
        symbol:       str,
        action:       str,     # "BUY" for long entry, "SELL" for short entry
        quantity:     int,
        entry_limit:  float,   # Marketable limit price for the entry leg
        stop_loss:    float,   # Trigger price for the SL stop-market child
        take_profit:  float,   # Limit price for the TP limit child
        timeout:      int = 30,
    ) -> dict:
        """
        Place a bracket order (entry + SL + TP) and block until the entry leg fills.

        Order structure:
          Parent  — Marketable Limit (entry_limit), transmit=False
          Child 1 — Stop Market at stop_loss, transmit=False
          Child 2 — Limit at take_profit, transmit=True  ← triggers all three

        IBKR automatically OCA-groups the two children: when one fills the
        other is cancelled.

        Blocks until the *parent* order reaches a terminal status (typically
        "Filled" within a second or two for a marketable limit).  The child
        orders (SL / TP) are left open and tracked via register_fill_callback().

        Args:
            symbol:      Ticker, e.g. "TSLA"
            action:      "BUY" (long entry) or "SELL" (short entry).
            quantity:    Number of shares.
            entry_limit: Limit price for the entry order (close ± $0.02).
            stop_loss:   Stop-market trigger price.
            take_profit: Take-profit limit price.
            timeout:     Max seconds to wait for entry fill.

        Returns:
            dict with keys:
              parent_id, sl_id, tp_id, avg_fill_price, filled_quantity

        Raises:
            RuntimeError: If the entry is not filled within timeout or is rejected.
        """
        if action not in ("BUY", "SELL"):
            raise ValueError(f"action must be 'BUY' or 'SELL', got {action!r}")
        if quantity <= 0:
            raise ValueError(f"quantity must be positive, got {quantity}")

        # Determine the exit side (opposite of entry)
        exit_action = "SELL" if action == "BUY" else "BUY"

        # Allocate three consecutive order IDs
        parent_id = self._next_id()
        sl_id     = self._next_id()
        tp_id     = self._next_id()

        contract = self._stock_contract(symbol)

        # ── Parent: marketable limit entry ─────────────────────────────────
        parent              = Order()
        parent.action       = action
        parent.totalQuantity = quantity
        parent.orderType    = "LMT"
        parent.lmtPrice     = round(entry_limit, 2)
        parent.tif          = "DAY"
        parent.transmit     = False  # Hold — will be transmitted with the TP child
        parent.eTradeOnly   = False
        parent.firmQuoteOnly = False

        # ── Child 1: stop-market stop-loss ─────────────────────────────────
        sl              = Order()
        sl.action       = exit_action
        sl.totalQuantity = quantity
        sl.orderType    = "STP"
        sl.auxPrice     = round(stop_loss, 2)    # Stop trigger price
        sl.tif          = "DAY"
        sl.parentId     = parent_id
        sl.transmit     = False
        sl.eTradeOnly   = False
        sl.firmQuoteOnly = False

        # ── Child 2: limit take-profit ──────────────────────────────────────
        tp              = Order()
        tp.action       = exit_action
        tp.totalQuantity = quantity
        tp.orderType    = "LMT"
        tp.lmtPrice     = round(take_profit, 2)
        tp.tif          = "DAY"
        tp.parentId     = parent_id
        tp.transmit     = True   # Transmits the entire bracket atomically
        tp.eTradeOnly   = False
        tp.firmQuoteOnly = False

        # Register event/result for the parent before placing (avoid race)
        entry_event = threading.Event()
        self._order_events[parent_id]  = entry_event
        self._order_results[parent_id] = {}

        logger.info(
            f"Placing bracket {action} {quantity} {symbol} | "
            f"entry={entry_limit:.2f}  SL={stop_loss:.2f}  TP={take_profit:.2f}  "
            f"(parent={parent_id} sl={sl_id} tp={tp_id})"
        )

        self.placeOrder(parent_id, contract, parent)
        self.placeOrder(sl_id,     contract, sl)
        self.placeOrder(tp_id,     contract, tp)

        # Block until the entry leg fills (or times out / errors)
        filled = entry_event.wait(timeout=timeout)

        if filled:
            # ── Happy path: terminal status reached within timeout ─────────
            result = self._order_results.pop(parent_id, {})
            self._order_events.pop(parent_id, None)

            status = result.get("status", "Unknown")
            if status != "Filled":
                raise RuntimeError(
                    f"Bracket entry {parent_id} not filled — status={status!r}  "
                    f"error={result.get('error_msg', '')!r}"
                )

            logger.info(
                f"Bracket entry FILLED: {action} {quantity} {symbol} "
                f"@ avg ${result.get('avg_fill_price', 0):.4f}  "
                f"[SL={sl_id} TP={tp_id} now active]"
            )

            return {
                "parent_id":      parent_id,
                "sl_id":          sl_id,
                "tp_id":          tp_id,
                "avg_fill_price": result.get("avg_fill_price", entry_limit),
                "filled_quantity": result.get("filled", quantity),
                # permId of the parent entry order — stored by LiveTrader in
                # OpenPosition so fills can be cross-referenced by permId.
                "perm_id":        result.get("perm_id", 0),
            }

        # ── Timeout path: check for partial fill before cancelling ─────────
        # Read _order_results WITHOUT popping — orderStatus may still update it.
        current = self._order_results.get(parent_id, {})
        partial_filled = int(current.get("filled", 0))

        if partial_filled == 0:
            # No shares filled at all — cancel bracket and raise.
            result = self._order_results.pop(parent_id, {})
            self._order_events.pop(parent_id, None)
            self.cancelOrder(parent_id)
            raise RuntimeError(
                f"Bracket entry {parent_id} ({action} {quantity} {symbol}) "
                f"did not fill within {timeout}s — 0 shares filled. "
                f"Bracket cancelled."
            )

        # ── Partial fill detected ──────────────────────────────────────────
        logger.warning(
            f"Bracket entry {parent_id} PARTIAL FILL: "
            f"{partial_filled}/{quantity} {symbol} filled after {timeout}s. "
            f"Cancelling unfilled remainder and creating independent exit orders."
        )

        # Step 1: Cancel the parent (kills unfilled remainder + IBKR
        #         auto-cancels the bracket children).
        self.cancelOrder(parent_id)

        # Step 2: Grace period — the cancel (or a last-second complete fill)
        #         will trigger a terminal status on the event.
        _GRACE_SECONDS = 3
        entry_event.wait(timeout=_GRACE_SECONDS)

        # Step 3: Read final state and clean up tracking.
        result = self._order_results.pop(parent_id, {})
        self._order_events.pop(parent_id, None)

        final_status = result.get("status", "Unknown")
        final_filled = int(result.get("filled", partial_filled))

        if final_status == "Filled" or final_filled >= quantity:
            # Full fill completed during grace period — original bracket
            # children are now active.  Return normally.
            logger.info(
                f"Bracket entry {parent_id} completed FULL FILL during "
                f"grace period: {action} {quantity} {symbol} "
                f"@ avg ${result.get('avg_fill_price', 0):.4f}  "
                f"[SL={sl_id} TP={tp_id} now active]"
            )
            return {
                "parent_id":      parent_id,
                "sl_id":          sl_id,
                "tp_id":          tp_id,
                "avg_fill_price": result.get("avg_fill_price", entry_limit),
                "filled_quantity": final_filled,
                "perm_id":        result.get("perm_id", 0),
            }

        # ── Confirmed partial fill — replace bracket children ──────────────
        # Old SL/TP children are auto-cancelled by IBKR (parent cancelled).
        # Place new independent OCA-grouped exits sized to actual fill qty.
        actual_qty = final_filled
        avg_price  = result.get("avg_fill_price", entry_limit)

        new_sl_id, new_tp_id = self._place_independent_exit_pair(
            symbol      = symbol,
            exit_action = exit_action,
            quantity    = actual_qty,
            stop_loss   = stop_loss,
            take_profit = take_profit,
        )

        logger.info(
            f"Bracket entry {parent_id} partial fill recovery complete: "
            f"{actual_qty}/{quantity} {symbol} @ avg ${avg_price:.4f}  "
            f"[new SL={new_sl_id} TP={new_tp_id}]"
        )

        return {
            "parent_id":        parent_id,
            "sl_id":            new_sl_id,
            "tp_id":            new_tp_id,
            "avg_fill_price":   avg_price,
            "filled_quantity":  actual_qty,
            "perm_id":          result.get("perm_id", 0),
            "partial_fill":     True,
            "original_quantity": quantity,
        }

    def _place_independent_exit_pair(
        self,
        symbol:       str,
        exit_action:  str,      # "SELL" to close a long, "BUY" to close a short
        quantity:     int,
        stop_loss:    float,
        take_profit:  float,
    ) -> tuple[int, int]:
        """
        Place two independent exit orders (STP + LMT) linked by an OCA group.

        Used when a bracket entry partially fills and the original bracket
        children are auto-cancelled by IBKR.  These independent orders replace
        the bracket children with proper OCA grouping so that when one fills,
        IBKR automatically cancels the other.

        Unlike bracket children (which stay PreSubmitted until the parent fully
        fills), these are immediately active because they have no parentId.

        Args:
            symbol:      Ticker, e.g. "TSLA".
            exit_action: "SELL" (closing a long) or "BUY" (closing a short).
            quantity:    Number of shares (the actual partial-fill quantity).
            stop_loss:   Stop-market trigger price.
            take_profit: Take-profit limit price.

        Returns:
            (sl_order_id, tp_order_id)
        """
        sl_id = self._next_id()
        tp_id = self._next_id()

        contract  = self._stock_contract(symbol)
        oca_group = f"PartialFill_{sl_id}_{tp_id}"

        # ── Stop-loss: stop-market order ───────────────────────────────────
        sl              = Order()
        sl.action       = exit_action
        sl.totalQuantity = quantity
        sl.orderType    = "STP"
        sl.auxPrice     = round(stop_loss, 2)
        sl.tif          = "DAY"
        sl.ocaGroup     = oca_group
        sl.ocaType      = 1          # Cancel others on fill
        sl.transmit     = True
        sl.eTradeOnly   = False
        sl.firmQuoteOnly = False

        # ── Take-profit: limit order ───────────────────────────────────────
        tp              = Order()
        tp.action       = exit_action
        tp.totalQuantity = quantity
        tp.orderType    = "LMT"
        tp.lmtPrice     = round(take_profit, 2)
        tp.tif          = "DAY"
        tp.ocaGroup     = oca_group
        tp.ocaType      = 1          # Cancel others on fill
        tp.transmit     = True
        tp.eTradeOnly   = False
        tp.firmQuoteOnly = False

        logger.info(
            f"Placing independent exit pair for {quantity} {symbol}: "
            f"SL={stop_loss:.2f} (id={sl_id})  TP={take_profit:.2f} (id={tp_id})  "
            f"oca_group={oca_group}"
        )

        self.placeOrder(sl_id, contract, sl)
        self.placeOrder(tp_id, contract, tp)

        return sl_id, tp_id

    def register_fill_callback(
        self,
        order_id: int,
        callback: Callable[[dict], None],
    ) -> None:
        """
        Register a one-shot callback for when an order reaches a terminal status.

        Used by LiveTrader to know when a bracket child order (SL or TP) fills,
        so the open position can be removed from the tracker.

        The callback is invoked from the ibapi reader thread with the order's
        result dict (same shape as the place_* return values).  It is removed
        immediately after firing.

        Args:
            order_id: The orderId to watch (e.g. sl_id or tp_id from place_bracket_order).
            callback: Function accepting a dict of fill details.
        """
        self._fill_callbacks[order_id] = callback

    def register_exec_details_callback(
        self,
        callback: Callable,
    ) -> None:
        """
        Register a persistent callback that fires for every fill arriving via
        execDetails(), regardless of whether the order is tracked in
        _order_events.

        The callback signature must be: callback(contract, execution) → None.
        It is invoked from the ibapi reader thread, so it must be non-blocking.

        Used by LiveTrader to maintain a permId → ticker lookup index and to
        log every fill (entry and exit) for diagnostic purposes.

        Args:
            callback: Callable receiving (contract, execution).
        """
        with self._exec_details_lock:
            self._exec_details_callbacks.append(callback)

    def get_ibkr_positions(self) -> Dict[str, Tuple[float, float]]:
        """
        Return a thread-safe snapshot of the live IBKR position dict.

        The dict is keyed by symbol (str); each value is a (qty, avgCost) tuple.
        IBKR pushes updates via the position() callback whenever a position
        changes (fill, partial fill, exit).  A qty of 0.0 means IBKR has fully
        closed the position.

        Returns:
            A shallow copy of _ibkr_positions at the moment of the call.
        """
        with self._ibkr_positions_lock:
            return dict(self._ibkr_positions)

    def cancel_order(self, order_id: int) -> None:
        """
        Request IBKR to cancel a single open order.  Fire-and-forget.

        Used for the bracket-timeout path (place_bracket_order) where only
        one specific bracket needs to be cancelled.  For EOD flatten use
        global_cancel() instead.

        Args:
            order_id: The orderId of the order to cancel.
        """
        logger.info(f"Cancelling order {order_id}")
        self.cancelOrder(order_id)

    def global_cancel(self) -> None:
        """
        Cancel every open order on the account via reqGlobalCancel.

        This is the IBKR-recommended way to atomically wipe all working orders
        regardless of which client session placed them.  Used by the EOD
        flatten routine to ensure no SL/TP child orders remain live after
        market-close positions are covered.

        Fire-and-forget: IBKR processes cancellations asynchronously.
        The caller must wait (e.g. sleep + reqAllOpenOrders verification)
        before assuming the book is clear.
        """
        logger.info("reqGlobalCancel → cancelling ALL open orders on the account")
        self.reqGlobalCancel()

    # ─────────────────────────────────────────────────────────────────────────
    # Public API — Real-Time Bar Subscriptions
    # ─────────────────────────────────────────────────────────────────────────

    def subscribe_realtime_bars(
        self,
        symbol:   str,
        callback: Callable[[Any], None],
        use_rth:  int = 1,
    ) -> int:
        """
        Subscribe to 5-second real-time bars for a symbol.

        IBKR pushes a new bar every 5 seconds via the realtimeBar() callback,
        which immediately invokes the registered callback with a parsed Bar.

        The callback MUST be fast and non-blocking (it runs on the ibapi reader
        thread).  Recommended: put each Bar onto a queue.Queue and process it
        on a separate worker thread.

        Args:
            symbol:   Ticker symbol, e.g. "TSLA".
            callback: Function accepting a Bar.  Called from the ibapi thread.
            use_rth:  1 = regular trading hours only (default), 0 = all hours.

        Returns:
            The reqId for this subscription (needed to unsubscribe later).
        """
        req_id   = self._next_id()
        contract = self._stock_contract(symbol)
        self._rt_bar_callbacks[req_id] = callback

        logger.info(f"Subscribing to real-time 5s bars: {symbol}  (reqId={req_id})")
        self.reqRealTimeBars(
            reqId              = req_id,
            contract           = contract,
            barSize            = 5,            # Only valid value for reqRealTimeBars
            whatToShow         = "TRADES",
            useRTH             = use_rth,
            realTimeBarsOptions = [],
        )
        return req_id

    def unsubscribe_realtime_bars(self, req_id: int) -> None:
        """
        Cancel a real-time bar subscription.

        Args:
            req_id: The reqId returned by subscribe_realtime_bars().
        """
        logger.info(f"Unsubscribing real-time bars reqId={req_id}")
        self._rt_bar_callbacks.pop(req_id, None)
        self.cancelRealTimeBars(req_id)

    def subscribe_live_bars(
        self,
        symbol:   str,
        bar_size: str,
        callback: Callable[[Any], None],
        use_rth:  int = 1,
    ) -> int:
        """
        Subscribe to live bar updates via reqHistoricalData(keepUpToDate=True).

        Does NOT require a paid market data subscription (unlike reqRealTimeBars).
        TWS pushes each bar as it builds and fires historicalDataUpdate().  We
        detect bar completion when the timestamp advances to a new bucket, then
        call the registered callback with the just-completed Bar.

        Internally requests ``1 D`` of history first (replayed through
        historicalDataEnd), then enters live mode automatically.

        Args:
            symbol:   Ticker symbol, e.g. "TSLA".
            bar_size: IBKR bar-size string, e.g. "15 mins" or "1 hour".
            callback: Function accepting a completed Bar.  Called from the
                      ibapi reader thread — must be non-blocking.
            use_rth:  1 = regular trading hours only (default), 0 = all hours.

        Returns:
            The reqId for this subscription (pass to unsubscribe_live_bars).
        """
        req_id   = self._next_id()
        contract = self._stock_contract(symbol)

        self._live_bar_callbacks[req_id]  = callback
        self._live_bar_pending[req_id]    = None
        self._live_bar_history_phase.add(req_id)   # Silence until history done

        logger.info(
            f"Subscribing live bars (keepUpToDate): {symbol} {bar_size}  "
            f"(reqId={req_id})"
        )
        self.reqHistoricalData(
            reqId          = req_id,
            contract       = contract,
            endDateTime    = "",
            durationStr    = "1 D",
            barSizeSetting = bar_size,
            whatToShow     = "TRADES",
            useRTH         = use_rth,
            formatDate     = 2,
            keepUpToDate   = True,
            chartOptions   = [],
        )
        return req_id

    def unsubscribe_live_bars(self, req_id: int) -> None:
        """
        Cancel a keepUpToDate live bar subscription.

        Args:
            req_id: The reqId returned by subscribe_live_bars().
        """
        logger.info(f"Unsubscribing live bars reqId={req_id}")
        self._live_bar_callbacks.pop(req_id,   None)
        self._live_bar_pending.pop(req_id,     None)
        self._live_bar_history_phase.discard(req_id)
        self._live_bar_first_seen.discard(req_id)
        self.cancelHistoricalData(req_id)

    # ─────────────────────────────────────────────────────────────────────────
    # Public API — Streaming Market Data (reqMktData)
    # ─────────────────────────────────────────────────────────────────────────

    def register_connection_lost_callback(self, cb: Callable[[], None]) -> None:
        """
        Register a callback invoked when the TWS socket drops unexpectedly.

        Fired from connectionClosed() — the physical TCP connection to TWS has
        gone away (TWS crash, machine sleep, network cut).  The caller must
        reconnect from scratch (connect_and_run, then resubscribe).

        The callback is called on the ibapi reader thread and must not block.

        Args:
            cb: Zero-argument callable invoked on connection loss.
        """
        self._connection_lost_callbacks.append(cb)

    def register_data_restored_callback(self, cb: Callable[[], None]) -> None:
        """
        Register a callback invoked when IBKR signals data was lost on reconnect.

        IBKR error code 1102 ("Connectivity between IB and TWS has been
        restored — data lost") means all streaming market data subscriptions
        (reqMktData) have been dropped and must be re-established.

        The callback is called from the ibapi reader thread.  It must be
        non-blocking.

        Args:
            cb: Zero-argument callable.  Typically calls subscribe_mkt_data()
                for each active symbol.
        """
        self._data_restored_callbacks.append(cb)

    def subscribe_mkt_data(
        self,
        symbol:        str,
        tick_callback: Callable[[str, float, int], None],
    ) -> int:
        """
        Subscribe to persistent streaming market data ticks for a symbol.

        Calls reqMktData with snapshot=False, creating a continuous subscription
        that delivers tickPrice and tickSize updates as trades and quote changes
        occur.  The callback is called with (tick_type, price, size) for each
        relevant tick:

            tick_type "last"       — last sale price (tickPrice type 4)
            tick_type "bid"        — best bid price  (tickPrice type 1)
            tick_type "ask"        — best ask price  (tickPrice type 2)
            tick_type "last_size"  — last trade size (tickSize  type 5)
            tick_type "volume_cum" — cumulative daily volume (tickSize type 8)

        Requires a paid market data subscription:
            US Securities Snapshot and Futures Value Bundle (NP, L1)
            US Equity and Options Add-On Streaming Bundle (NP)

        The callback runs on the ibapi reader thread — it must be non-blocking.

        Args:
            symbol:        Ticker symbol, e.g. "TSLA".
            tick_callback: Called with (tick_type: str, price: float, size: int)
                           for each relevant tick.

        Returns:
            The reqId for this subscription (pass to unsubscribe_mkt_data).
        """
        req_id   = self._next_id()
        contract = self._stock_contract(symbol)

        self._mkt_data_tick_callbacks[req_id] = tick_callback

        logger.info(f"Subscribing streaming mkt data: {symbol}  (reqId={req_id})")
        self.reqMktData(
            reqId              = req_id,
            contract           = contract,
            genericTickList    = "",      # default tick set: bid/ask/last/volume/...
            snapshot           = False,   # persistent streaming (not one-shot snapshot)
            regulatorySnapshot = False,
            mktDataOptions     = [],
        )
        return req_id

    def unsubscribe_mkt_data(self, req_id: int) -> None:
        """
        Cancel a streaming market data subscription.

        Args:
            req_id: The reqId returned by subscribe_mkt_data().
        """
        self._mkt_data_tick_callbacks.pop(req_id, None)
        self.cancelMktData(req_id)
        logger.info(f"Unsubscribed streaming mkt data reqId={req_id}")

    # ─────────────────────────────────────────────────────────────────────────
    # Public API — Scanner Market Data
    # ─────────────────────────────────────────────────────────────────────────

    def subscribe_scanner_data(
        self,
        symbol:        str,
        tick_callback: Callable[[str, float], None],
    ) -> int:
        """
        Subscribe to market data ticks needed by the stock scanner.

        Requests streaming market data with generic tick "100" (avg volume).
        The callback receives (tick_type, value) where tick_type is one of:

            "last"        — last sale price          (tickPrice type 4)
            "prev_close"  — previous session close   (tickPrice type 9)
            "open"        — today's open price       (tickPrice type 14)
            "volume_cum"  — cumulative daily volume  (tickSize  type 8)
            "avg_volume"  — average daily volume     (tickSize  type 21)

        The callback runs on the ibapi reader thread — it must be non-blocking.

        Args:
            symbol:        Ticker symbol, e.g. "NVDA".
            tick_callback: Called with (tick_type: str, value: float).

        Returns:
            The reqId for this subscription (pass to unsubscribe_scanner_data).
        """
        req_id   = self._next_id()
        contract = self._stock_contract(symbol)

        self._scanner_data_callbacks[req_id] = tick_callback

        logger.debug(f"Subscribing scanner mkt data: {symbol}  (reqId={req_id})")
        self.reqMktData(
            reqId              = req_id,
            contract           = contract,
            genericTickList    = "100",    # 100 = request avg volume (tickSize type 21)
            snapshot           = False,
            regulatorySnapshot = False,
            mktDataOptions     = [],
        )
        return req_id

    def unsubscribe_scanner_data(self, req_id: int) -> None:
        """
        Cancel a scanner market data subscription.

        Args:
            req_id: The reqId returned by subscribe_scanner_data().
        """
        self._scanner_data_callbacks.pop(req_id, None)
        self.cancelMktData(req_id)

    # ─────────────────────────────────────────────────────────────────────────
    # Public API — Account Summary
    # ─────────────────────────────────────────────────────────────────────────

    def start_account_summary_subscription(self) -> None:
        """
        Start a persistent account-summary subscription.

        Calls reqAccountSummary without ever cancelling it.  IBKR pushes an
        initial batch of all requested tags immediately, then re-pushes the full
        set approximately every 3 minutes (and sooner after fills or other
        account-changing events).  Each push writes directly into
        _live_acct_summary via accountSummary(); callers read the latest values
        via get_cached_account_summary() with no network round-trip.

        If a subscription is already active it is cancelled first, so this
        method is safe to call again after a reconnect.
        """
        self.stop_account_summary_subscription()
        req_id = self._next_id()
        self._acct_sub_req_id = req_id
        self.reqAccountSummary(req_id, "All", _ACCT_SUMMARY_TAGS)
        logger.info(f"Account summary subscription started  reqId={req_id}")

    def stop_account_summary_subscription(self) -> None:
        """
        Cancel the persistent account-summary subscription if one is active.

        Should be called on clean shutdown and before a reconnect so that the
        stale reqId is not reused after the new connection assigns a fresh ID.
        Silently no-ops if no subscription is active.
        """
        if self._acct_sub_req_id is not None:
            try:
                self.cancelAccountSummary(self._acct_sub_req_id)
            except Exception as exc:
                # May fail when called during a disconnect; that is fine —
                # the connection is gone anyway.
                logger.debug(
                    f"cancelAccountSummary failed (likely disconnected): {exc}"
                )
            logger.info(
                f"Account summary subscription stopped  reqId={self._acct_sub_req_id}"
            )
            self._acct_sub_req_id = None

    def get_cached_account_summary(self) -> dict:
        """
        Return the latest account-summary values from the persistent subscription.

        Keys match the tag names requested in _ACCT_SUMMARY_TAGS:
          TotalCashValue   — cash position
          NetLiquidation   — net liquidation value
          ExcessLiquidity  — excess liquidity (margin buffer)
          BuyingPower      — available buying power

        Values are floats where parseable, raw strings otherwise.  Returns an
        empty dict if no data has arrived yet (e.g. before the first IBKR push).
        Thread-safe; never blocks.
        """
        with self._live_acct_summary_lock:
            raw = dict(self._live_acct_summary)
        result: dict = {}
        for tag, value in raw.items():
            try:
                result[tag] = float(value)
            except (ValueError, TypeError):
                result[tag] = value
        return result

    def fetch_account_summary(self, timeout: int = 10) -> dict:
        """
        Fetch account balance metrics from the paper/live account.

        One-shot request: subscribes, collects all tags, then immediately
        cancels.  Useful for an initial synchronous read before the persistent
        subscription has received its first push, or for testing.

        Returns a dict with the following keys (float USD values):
          TotalCashValue    — cash position
          NetLiquidation    — net liquidation value
          ExcessLiquidity   — excess liquidity (margin buffer)
          BuyingPower       — available buying power

        Returns an empty dict on timeout or connection error.

        Args:
            timeout: Max seconds to wait for all tags to arrive.
        """
        req_id = self._next_id()
        acct_q: queue.Queue = queue.Queue()
        self._acct_summary_queues[req_id] = acct_q

        self.reqAccountSummary(req_id, "All", _ACCT_SUMMARY_TAGS)

        result: dict = {}
        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            try:
                item = acct_q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                break   # accountSummaryEnd sentinel
            tag, value, _currency = item
            try:
                result[tag] = float(value)
            except ValueError:
                result[tag] = value

        self.cancelAccountSummary(req_id)
        self._acct_summary_queues.pop(req_id, None)
        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Public API — Positions
    # ─────────────────────────────────────────────────────────────────────────

    def start_positions_subscription(self, timeout: float = 10.0) -> Dict[str, Tuple[float, float]]:
        """
        Start a persistent positions subscription and wait for the initial snapshot.

        Clears any previous snapshot and calls reqPositions().  IBKR fires
        position() for every currently open position, then positionEnd() to
        signal the snapshot is complete.  After that, any position change
        (fill, exit) pushes a new position() callback automatically without
        another positionEnd.

        Blocks until positionEnd fires or ``timeout`` expires so callers get
        an immediately usable snapshot.  Safe to call again after a reconnect
        (no explicit cancel needed — the new reqPositions() supersedes the old
        subscription).

        Args:
            timeout: Seconds to wait for the initial positionEnd signal.

        Returns:
            Snapshot dict: symbol → (qty, avgCost).  Empty if no positions.
        """
        with self._ibkr_positions_lock:
            self._ibkr_positions.clear()
        self._positions_ready_event.clear()

        self.reqPositions()
        logger.info("Positions subscription started  (waiting for initial snapshot…)")

        ok = self._positions_ready_event.wait(timeout=timeout)
        if not ok:
            logger.warning(
                f"start_positions_subscription: positionEnd not received within "
                f"{timeout}s — snapshot may be incomplete"
            )
        return self.get_ibkr_positions()

    def stop_positions_subscription(self) -> None:
        """
        Cancel the positions subscription.

        Calls cancelPositions() so IBKR stops sending live position() updates.
        Called on clean shutdown.  On reconnect it is not strictly necessary
        because start_positions_subscription() re-calls reqPositions() which
        re-establishes the feed; however calling stop first is cleaner.
        """
        try:
            self.cancelPositions()
            logger.info("Positions subscription stopped")
        except Exception as exc:
            logger.debug(f"cancelPositions failed (likely disconnected): {exc}")

    def get_ibkr_positions(self) -> Dict[str, Tuple[float, float]]:
        """
        Return a thread-safe snapshot of the current IBKR positions.

        Returns:
            Dict mapping symbol → (qty, avgCost).
            Includes only symbols that have received at least one position()
            callback (including zero-qty updates for closed positions).
            Returns an empty dict if the subscription has not started yet.
        """
        with self._ibkr_positions_lock:
            return dict(self._ibkr_positions)

    # ─────────────────────────────────────────────────────────────────────────
    # Public API — Open Orders
    # ─────────────────────────────────────────────────────────────────────────

    def request_open_orders_refresh(self, timeout: float = 10.0) -> Dict[int, dict]:
        """
        Synchronise the open-orders cache with IBKR and return the snapshot.

        Clears the ready event, calls reqAllOpenOrders(), then blocks until
        openOrderEnd() fires or ``timeout`` expires.  During this window IBKR
        fires openOrder() for every working order across all clients; each
        upserts into _open_orders_cache.  Orders that were already known
        (placed during normal operation) are refreshed in-place; orders that
        reached a terminal status before this call are absent.

        The cache remains live after this call: openOrder() continues to
        upsert on new placements and orderStatus() removes entries on fills/
        cancels, so get_cached_open_orders() is always current.

        Args:
            timeout: Seconds to wait for openOrderEnd (default 10).

        Returns:
            Snapshot dict: orderId → {order_id, symbol, action, qty,
            order_type, status}.
        """
        self._open_orders_ready_event.clear()
        self.reqAllOpenOrders()
        logger.info("reqAllOpenOrders sent — waiting for openOrderEnd…")

        ok = self._open_orders_ready_event.wait(timeout=timeout)
        if not ok:
            logger.warning(
                f"request_open_orders_refresh: openOrderEnd not received within "
                f"{timeout}s — snapshot may be incomplete"
            )
        return self.get_cached_open_orders()

    def get_cached_open_orders(self) -> Dict[int, dict]:
        """
        Return a thread-safe snapshot of the current open-orders cache.

        Each value is a dict with keys:
          order_id   — IBKR orderId
          symbol     — ticker (e.g. "TSLA")
          action     — "BUY" or "SELL"
          qty        — total order quantity (float)
          order_type — "LMT", "STP", "MKT", etc.
          status     — last-seen order state string from IBKR

        Returns an empty dict if no orders have been placed or refreshed yet.
        Thread-safe; never blocks.
        """
        with self._open_orders_lock:
            return dict(self._open_orders_cache)

    # ─────────────────────────────────────────────────────────────────────────
    # Public API — Historical Bars
    # ─────────────────────────────────────────────────────────────────────────

    def fetch_historical_bars(
        self,
        symbol:       str,
        end_datetime: str,
        duration:     str,
        bar_size:     str,
        what_to_show: str = "TRADES",
        use_rth:      int = 1,
        timeout:      int = 30,
    ) -> List[Bar]:
        """
        Fetch historical OHLCV bars from IBKR (synchronous).

        Blocks the calling thread until all bars are delivered or the timeout
        expires.  Bars are returned sorted by timestamp ascending.

        Args:
            symbol:       Ticker symbol, e.g. "AAPL"
            end_datetime: End of the requested range, "YYYYMMDD HH:MM:SS"
                          or "" to use the most recent available data.
            duration:     How far back to fetch, e.g. "30 D", "6 M", "1 Y"
            bar_size:     IBKR bar size string, e.g. "5 mins", "1 day"
            what_to_show: Data type: "TRADES" | "MIDPOINT" | "BID" | "ASK"
            use_rth:      1 = regular trading hours only, 0 = include extended
            timeout:      Max seconds to wait before giving up.

        Returns:
            List of Bar objects, sorted chronologically (oldest first).

        Raises:
            RuntimeError: On IBKR error or timeout.
        """
        req_id   = self._next_id()
        contract = self._stock_contract(symbol)

        # Prepare the per-request queue BEFORE sending the request to avoid
        # a race condition where the callback fires before we're ready.
        bar_queue: queue.Queue = queue.Queue()
        self._bar_queues[req_id] = bar_queue

        logger.debug(
            f"reqHistoricalData reqId={req_id} | {symbol} | {bar_size} | "
            f"{duration} ending '{end_datetime or 'NOW'}'"
        )

        self.reqHistoricalData(
            reqId          = req_id,
            contract       = contract,
            endDateTime    = end_datetime,
            durationStr    = duration,
            barSizeSetting = bar_size,
            whatToShow     = what_to_show,
            useRTH         = use_rth,
            formatDate     = 2,          # 2 = Unix epoch seconds (UTC) — avoids TWS timezone issues
            keepUpToDate   = False,
            chartOptions   = [],
        )

        # Drain the queue until we get the None sentinel or time out
        bars: List[Bar] = []
        deadline = time.monotonic() + timeout
        timed_out = True

        while time.monotonic() < deadline:
            try:
                item = bar_queue.get(timeout=1.0)
            except queue.Empty:
                continue  # Still waiting…

            if item is None:
                timed_out = False
                break      # End-of-stream sentinel received
            bars.append(item)

        # Clean up the queue slot
        self._bar_queues.pop(req_id, None)

        if timed_out:
            logger.warning(
                f"  ⚠ {symbol} {bar_size}: IBKR did not respond within {timeout}s "
                f"(no historicalDataEnd / no error callback) — returning {len(bars)} bars. "
                f"Check IBKR Gateway connection and consider restarting TWS."
            )

        # Surface any IBKR error that arrived while we were waiting
        if req_id in self._errors:
            code, msg = self._errors.pop(req_id)
            # Pacing violation: surface with a helpful hint
            if code == _PACING_CODE:
                hint = " (pacing violation — increase request_delay_seconds in config)"
            elif "different ip" in msg.lower():
                hint = " (session IP conflict — see checklist in the ERROR lines above)"
            else:
                hint = ""
            raise RuntimeError(f"IBKR [{code}] for {symbol}: {msg}{hint}")

        bars.sort(key=lambda b: b.timestamp)
        logger.debug(f"  → {len(bars)} bars received for {symbol}")
        return bars

    def fetch_index_bars(
        self,
        symbol:       str,
        end_datetime: str,
        duration:     str,
        bar_size:     str,
        what_to_show: str = "TRADES",
        use_rth:      int = 1,
        timeout:      int = 30,
    ) -> List[Bar]:
        """
        Fetch historical bars for an index contract (secType='IND').

        Identical to fetch_historical_bars() except the contract is built
        via _index_contract() instead of _stock_contract().  Used for
        market indices like VIX that are not tradeable stocks.

        Args:
            symbol:       Index symbol, e.g. "VIX".
            end_datetime: End of the requested range, "YYYYMMDD HH:MM:SS" or "".
            duration:     How far back to fetch, e.g. "30 D", "6 M", "1 Y".
            bar_size:     IBKR bar size string, e.g. "1 day".
            what_to_show: Data type (default "TRADES").
            use_rth:      1 = regular trading hours only.
            timeout:      Max seconds to wait.

        Returns:
            List of Bar objects, sorted chronologically (oldest first).
        """
        req_id   = self._next_id()
        contract = self._index_contract(symbol)

        bar_queue: queue.Queue = queue.Queue()
        self._bar_queues[req_id] = bar_queue

        logger.debug(
            f"reqHistoricalData (IND) reqId={req_id} | {symbol} | {bar_size} | "
            f"{duration} ending '{end_datetime or 'NOW'}'"
        )

        self.reqHistoricalData(
            reqId          = req_id,
            contract       = contract,
            endDateTime    = end_datetime,
            durationStr    = duration,
            barSizeSetting = bar_size,
            whatToShow     = what_to_show,
            useRTH         = use_rth,
            formatDate     = 2,
            keepUpToDate   = False,
            chartOptions   = [],
        )

        bars: List[Bar] = []
        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            try:
                item = bar_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            if item is None:
                break
            bars.append(item)

        self._bar_queues.pop(req_id, None)

        if req_id in self._errors:
            code, msg = self._errors.pop(req_id)
            if code == _PACING_CODE:
                hint = " (pacing violation — increase request_delay_seconds in config)"
            elif "different ip" in msg.lower():
                hint = " (session IP conflict — see checklist in the ERROR lines above)"
            else:
                hint = ""
            raise RuntimeError(f"IBKR [{code}] for {symbol} (IND): {msg}{hint}")

        bars.sort(key=lambda b: b.timestamp)
        logger.debug(f"  → {len(bars)} index bars received for {symbol}")
        return bars

    def fetch_current_partial_bar(
        self,
        symbol:  str,
        timeout: int = 15,
    ) -> Optional[Bar]:
        """
        Fetch the currently-forming 15-minute bar for ``symbol``.

        Uses reqHistoricalData with endDateTime="" (most recent) and a 30-minute
        window.  IBKR includes the in-progress bar at the end of the response
        when the request covers the current time.

        The bar is validated to ensure it falls within the current 15-minute
        period: if the last bar's timestamp is more than 15 minutes in the past
        it is a completed bar (not the in-progress one), and None is returned.

        Returns None (rather than raising) in all failure cases so the caller
        can fall back gracefully to the discarded-first-bar strategy.

        Args:
            symbol:  Ticker symbol, e.g. "TSLA".
            timeout: Seconds to wait for IBKR to respond (default 15).

        Returns:
            The partially-completed Bar for the current 15-minute period,
            or None if not available (market closed, no data, timeout).
        """
        from datetime import timezone as _tz

        try:
            bars = self.fetch_historical_bars(
                symbol       = symbol,
                end_datetime = "",        # most recent available
                duration     = "1800 S",  # 30 min window — always covers current bar
                bar_size     = "15 mins",
                what_to_show = "TRADES",
                use_rth      = 1,
                timeout      = timeout,
            )
        except RuntimeError as exc:
            logger.debug(f"fetch_current_partial_bar {symbol}: {exc}")
            return None

        if not bars:
            return None

        partial = bars[-1]

        # Validate: the bar must have started within the last 15 minutes.
        now_utc     = datetime.now(_tz.utc).replace(tzinfo=None)
        bar_age_s   = (now_utc - partial.timestamp).total_seconds()
        if bar_age_s < 0 or bar_age_s >= 900:
            logger.debug(
                f"fetch_current_partial_bar {symbol}: last bar at "
                f"{partial.timestamp:%H:%M} UTC is {bar_age_s:.0f}s old — "
                "not the current period, skipping"
            )
            return None

        logger.debug(
            f"fetch_current_partial_bar {symbol}: partial bar at "
            f"{partial.timestamp:%H:%M} UTC ({bar_age_s:.0f}s into period)  "
            f"O={partial.open:.2f} H={partial.high:.2f} "
            f"L={partial.low:.2f} C={partial.close:.2f}  V={partial.volume:,}"
        )
        return partial

    # ─────────────────────────────────────────────────────────────────────────
    # Public API — Scanner
    # ─────────────────────────────────────────────────────────────────────────

    def fetch_scanner_results(
        self,
        scan_code:                str   = "TOP_VOLUME_RATE",
        num_rows:                 int   = 50,
        timeout:                  int   = 30,
        market_cap_above_million: float = 0.0,   # 0 = no filter; caller converts billions → millions
    ) -> List[str]:
        """
        Run an IBKR scanner subscription and return the resulting symbols.

        Args:
            scan_code:               IBKR scan code.
                                     Common useful codes:
                                       "TOP_VOLUME_RATE"  — highest volume today
                                       "HOT_BY_VOLUME"    — unusual vs average
                                       "HIGH_VS_13W_HL"   — near 13-week highs
            num_rows:                Maximum number of results requested.
            timeout:                 Max seconds to wait.
            market_cap_above_million: Minimum market cap in USD millions.
                                     Default 2000 = $2 billion minimum.

        Returns:
            List of ticker symbols (strings).
        """
        req_id = self._next_id()

        sub = ScannerSubscription()
        sub.instrument        = "STK"
        sub.locationCode      = "STK.US.MAJOR"   # NYSE + NASDAQ main boards
        sub.scanCode          = scan_code
        sub.numberOfRows      = num_rows
        if market_cap_above_million > 0:
            sub.marketCapAbove = market_cap_above_million
            logger.debug(f"Scanner market cap floor: > ${market_cap_above_million:,.0f}M")

        scanner_queue: queue.Queue = queue.Queue()
        self._scanner_queues[req_id] = scanner_queue

        logger.info(f"Starting IBKR scanner: {scan_code!r} (top {num_rows})")
        self.reqScannerSubscription(req_id, sub, [], [])

        tickers: List[str] = []
        deadline = time.monotonic() + timeout

        while time.monotonic() < deadline:
            try:
                item = scanner_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            if item is None:
                break
            tickers.append(item)

        # Always cancel — scanner subscriptions stay active otherwise
        self.cancelScannerSubscription(req_id)
        self._scanner_queues.pop(req_id, None)

        logger.info(f"Scanner returned {len(tickers)} symbols")
        return tickers

    # ─────────────────────────────────────────────────────────────────────────
    # Internal Helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _next_id(self) -> int:
        """Thread-safe incrementing request ID."""
        with self._req_id_lock:
            rid = self._next_req_id
            self._next_req_id += 1
        return rid

    @staticmethod
    def _stock_contract(symbol: str) -> Contract:
        """
        Build a minimal IBKR Contract object for a US-listed stock.

        primaryExch is set to "ISLAND" (NASDAQ's electronic market) which covers
        the majority of large-cap US equities (AAPL, MSFT, NVDA, GOOGL, …).
        Providing primaryExch lets the SMART router skip the contract-lookup step,
        which avoids the HMDS IP-session conflict that triggers error 162 on some
        paper-account configurations.

        If you need NYSE-primary stocks, either override this in a subclass or
        populate a symbol→primaryExch mapping and pass it in.
        """
        c = Contract()
        c.symbol      = symbol
        c.secType     = "STK"
        c.currency    = "USD"
        c.exchange    = "SMART"
        c.primaryExch = "ISLAND"    # NASDAQ ECN; avoids HMDS contract lookup
        return c

    @staticmethod
    def _index_contract(symbol: str) -> "Contract":
        """
        Build an IBKR index Contract (secType='IND') for market indices.

        Used for fetching historical data for indices like VIX (CBOE) that
        are not tradeable stocks and require IND contract type.

        Args:
            symbol: Index symbol, e.g. "VIX".
        """
        c = Contract()
        c.symbol   = symbol
        c.secType  = "IND"
        c.currency = "USD"
        c.exchange = "CBOE"
        return c
