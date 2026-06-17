"""
reconnect_handler.py — IBKR connection-loss and reconnection logic.

Extracted from LiveTrader to give the reconnect concern its own clean home.
LiveTrader registers callbacks via ``register_callbacks()`` and otherwise never
touches reconnect state directly.

Responsibilities
----------------
  • Register ``_on_data_restored`` and ``_on_connection_lost`` callbacks with
    IBKRConnector so the ibapi reader thread can fire them when connectivity events
    occur.
  • Manage the ``_reconnecting`` threading.Event shared with PositionManager
    (skips order reconciliation while disconnected) and StateWriter (shows the
    reconnecting flag on the dashboard).
  • Handle TWS data-loss (IBKR error code 1102): resubscribe all streaming
    reqMktData subscriptions via BarOrchestrator.
  • Handle full socket drops (TWS crash / network outage): exponential back-off
    reconnect loop that restores the full session state on success:
        1. Reconnect socket
        2. Re-measure server time offset
        3. Reseed TickBarBuilders with current partial bars
        4. Resubscribe account summary, positions, and open orders
        5. Reconcile position metadata and fill callbacks
        6. Resubscribe streaming market data
        7. Send Discord notification

Thread safety
-------------
  ``_on_data_restored`` and ``_on_connection_lost`` are called on the ibapi
  reader thread — they must be non-blocking.  ``_reconnect_loop`` runs on its
  own short-lived daemon thread and may block on network I/O.  The
  ``_reconnecting`` event is the only shared mutable state; it is a
  threading.Event (lock-free set/clear/is_set).
"""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

from src.execution.ibkr_connector import IBKRConnector
from src.execution.bar_orchestrator import BarOrchestrator
from src.notifications.discord_notifier import DiscordNotifier

# PositionManager imported for type hints only to avoid a heavy circular chain
# at module load time; the runtime reference is passed in __init__.
if TYPE_CHECKING:
    from src.execution.position_manager import PositionManager

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# ReconnectHandler
# ─────────────────────────────────────────────────────────────────────────────

class ReconnectHandler:
    """
    Owns all IBKR reconnection logic for the live trading session.

    LiveTrader delegates the entire connection-loss and recovery lifecycle to
    this class.  After construction LiveTrader calls ``register_callbacks()``
    once in ``run()`` to hook the handler into the ibapi reader thread's
    notification stream.  Beyond that, LiveTrader never needs to know whether
    a reconnect is in progress.

    Design principles:
      - Dependency injection: ``connector``, ``bar_orchestrator``,
        ``position_manager``, and ``discord`` are passed in rather than looked up.
        This keeps ReconnectHandler independently testable.
      - The ``reconnecting`` property exposes the internal ``threading.Event``
        so PositionManager and StateWriter can check connectivity status without
        holding a reference to the full handler.
      - ``_on_data_restored`` and ``_on_connection_lost`` are registered as
        callbacks so this class never polls — it only reacts.

    Args:
        connector:        Connected IBKRConnector for reconnect attempts and
                          resubscription calls.
        bar_orchestrator: Owns streaming market data subscriptions and
                          TickBarBuilder seeding.
        position_manager: Owns position metadata; reconcile_positions() and
                          reconcile_orders() are called after each successful
                          reconnect.
        discord:          Discord notifier for connection-lost / restored alerts.
        stop_event:       Shared stop event; the reconnect loop exits immediately
                          when set.
    """

    def __init__(
        self,
        connector:        IBKRConnector,
        bar_orchestrator: BarOrchestrator,
        position_manager: "PositionManager",
        discord:          DiscordNotifier,
        stop_event:       threading.Event,
    ) -> None:
        self._connector        = connector
        self._bar_orchestrator = bar_orchestrator
        self._position_manager = position_manager
        self._discord          = discord
        self._stop_event       = stop_event

        # Set while a reconnect attempt is in progress; cleared on success.
        # Shared (by reference) with PositionManager and StateWriter so they
        # can skip blocking IBKR calls while the socket is down.
        self._reconnecting: threading.Event = threading.Event()

    # ─────────────────────────────────────────────────────────────────────────
    # Public interface
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def reconnecting(self) -> threading.Event:
        """
        The ``threading.Event`` that is set while a reconnect is in progress.

        PositionManager and StateWriter hold a reference to this event so they
        can check connectivity status without coupling to ReconnectHandler.
        """
        return self._reconnecting

    def register_callbacks(self) -> None:
        """
        Register connection-loss and data-restored callbacks with IBKRConnector.

        Must be called once from ``LiveTrader.run()`` after the socket is
        connected and market data subscriptions are active.  Two events are
        wired up:

          • ``_on_data_restored``  — fired by IBKRConnector when it receives
            IBKR error code 1102 (connectivity restored, data was lost).
            Resubscribes streaming market data.

          • ``_on_connection_lost`` — fired by IBKRConnector when the TCP
            socket closes unexpectedly (TWS crash, machine sleep, network cut).
            Spawns the exponential back-off reconnect thread.
        """
        self._connector.register_data_restored_callback(self._on_data_restored)
        self._connector.register_connection_lost_callback(self._on_connection_lost)
        logger.debug("ReconnectHandler: callbacks registered with IBKRConnector")

    # ─────────────────────────────────────────────────────────────────────────
    # IBKR notification callbacks (called on the ibapi reader thread)
    # ─────────────────────────────────────────────────────────────────────────

    def _on_data_restored(self) -> None:
        """
        Called from the ibapi reader thread when IBKR signals connectivity was
        restored but data was lost (error code 1102).

        All persistent reqMktData subscriptions have been silently dropped by
        IBKR.  Delegates resubscription to BarOrchestrator so tick flow resumes.
        Must be non-blocking.
        """
        logger.warning("IBKR data loss (code 1102) — resubscribing all streaming market data…")
        self._bar_orchestrator.resubscribe_all()
        logger.info("Resubscription complete after IBKR data loss.")

    def _on_connection_lost(self) -> None:
        """
        Called from the ibapi reader thread when the TWS socket closes
        unexpectedly (TWS crash, machine sleep, network outage).

        Sets ``_reconnecting`` and spawns a daemon thread to attempt reconnection
        with exponential back-off.  Must be non-blocking.
        """
        if self._reconnecting.is_set():
            return   # Already reconnecting — do not spawn a second thread.

        logger.warning("TWS connection lost — starting reconnect loop…")
        self._reconnecting.set()
        self._discord.notify_connection_lost()

        t = threading.Thread(target=self._reconnect_loop, name="reconnect", daemon=True)
        t.start()

    # ─────────────────────────────────────────────────────────────────────────
    # Reconnect loop (runs on its own daemon thread)
    # ─────────────────────────────────────────────────────────────────────────

    def _reconnect_loop(self) -> None:
        """
        Background thread: attempts to reconnect to TWS until successful.

        Back-off schedule: 5 s → 10 s → 20 s → 30 s → 30 s … (capped at 30 s).

        On a successful reconnect, the full session state is restored in order:
          1. Re-measure IBKR server time offset (for bar-boundary alignment).
          2. Reseed all TickBarBuilders with current in-progress partial bars.
          3. Resubscribe account summary (for risk sizing + P&L tracking).
          4. Resubscribe positions + reconcile internal slot metadata.
          5. Refresh open orders + re-register fill callbacks.
          6. Resubscribe all streaming reqMktData subscriptions.
          7. Discord "connection restored" notification.
          8. Clear ``_reconnecting`` so normal operation resumes.
        """
        delay   = 5
        attempt = 0

        while not self._stop_event.is_set():
            attempt += 1
            logger.info(f"Reconnect attempt {attempt} — waiting {delay} s before connecting…")
            self._stop_event.wait(timeout=delay)
            if self._stop_event.is_set():
                break
            delay = min(delay * 2, 30)

            logger.info(f"Reconnect attempt {attempt}: connecting to IBKR…")
            ok = self._connector.connect_and_run(timeout=15)
            if not ok:
                logger.warning(f"Reconnect attempt {attempt} failed — will retry.")
                continue

            logger.info(f"Reconnect attempt {attempt}: connection restored.")

            # ── 1. Server time offset ──────────────────────────────────────
            # BarOrchestrator uses this to align bar-boundary sleep to IBKR
            # clock so late ticks from the closing window are not missed.
            try:
                self._bar_orchestrator.server_time_offset = (
                    self._connector.fetch_server_time_offset()
                )
            except Exception as exc:
                logger.warning(f"Could not refresh server time offset: {exc}")

            # ── 2. Reseed TickBarBuilders ──────────────────────────────────
            # Fetch current partial bars so the first bar after reconnect
            # correctly aggregates all trades from the bar's open, not just
            # from the reconnect time.
            self._bar_orchestrator.reseed_tickers()

            # ── 3. Account summary ─────────────────────────────────────────
            logger.info("Resubscribing account summary after reconnect…")
            self._connector.start_account_summary_subscription()

            # ── 4. Positions + reconciliation ─────────────────────────────
            logger.info("Resubscribing positions after reconnect…")
            self._connector.start_positions_subscription()
            self._position_manager.reconcile_positions()

            # ── 5. Open orders + fill callbacks ───────────────────────────
            logger.info("Refreshing open orders after reconnect…")
            self._connector.request_open_orders_refresh()
            self._position_manager.reconcile_orders()

            # ── 6. Streaming market data ───────────────────────────────────
            logger.info("Resubscribing market data after reconnect…")
            self._bar_orchestrator.resubscribe_all()

            # ── 7–8. Notify + clear flag ───────────────────────────────────
            logger.info("Reconnect complete — resuming normal operation.")
            self._discord.notify_connection_restored()
            self._reconnecting.clear()
            return

        logger.warning("Reconnect loop exiting (stop event set).")
