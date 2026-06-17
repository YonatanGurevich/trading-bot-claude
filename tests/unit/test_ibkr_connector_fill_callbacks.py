"""
test_ibkr_connector_fill_callbacks.py — Unit tests for IBKRConnector fill-callback
and execDetails callback behaviour.

Key scenario tested:
  orderStatus() must fire one-shot fill callbacks for bracket child orders (SL /
  TP) even when those order IDs are NOT tracked in _order_events.  This was a
  critical bug: the previous implementation guarded the callback block behind
  ``if orderId not in self._order_events: return``, so SL/TP children whose IDs
  were never added to _order_events would silently drop their callbacks and leave
  positions open in the dashboard forever.

  The fix moves the fill-callback block BEFORE the _order_events guard.

These tests use a minimal subclass of IBKRConnector that skips the network
connection entirely (no EClient.connect call), so they run offline and fast.
"""

from __future__ import annotations

import threading
from typing import Any
from unittest.mock import MagicMock, patch


# ── Minimal IBKRConnector without network connection ──────────────────────────

def _make_connector():
    """
    Return an IBKRConnector instance with the network layer mocked out.

    Patches EClient.__init__ and EWrapper.__init__ so no socket is opened.
    The returned connector has all the internal state dicts initialised but
    is not actually connected to TWS/IB Gateway.
    """
    with patch("ibapi.client.EClient.__init__", return_value=None), \
         patch("ibapi.wrapper.EWrapper.__init__", return_value=None):

        from src.execution.ibkr_connector import IBKRConnector
        conn = IBKRConnector.__new__(IBKRConnector)
        # Manually call our __init__ (skipping EClient/EWrapper network setup)
        IBKRConnector.__init__(conn, host="127.0.0.1", port=4002, client_id=99)
    return conn


# ── Test: fill callbacks fire for untracked orders ────────────────────────────

class TestOrderStatusFillCallbackUntracked:
    """
    orderStatus() must fire registered fill callbacks for order IDs that are
    NOT in _order_events (i.e. SL/TP bracket children).
    """

    def test_fill_callback_fires_for_untracked_order(self):
        """
        Registering a fill callback for an orderId that has no entry in
        _order_events must still fire when orderStatus reaches "Filled".
        """
        conn = _make_connector()
        sl_order_id = 9001
        received: list[dict] = []

        conn.register_fill_callback(sl_order_id, lambda result: received.append(result))

        # sl_order_id is deliberately NOT in _order_events
        assert sl_order_id not in conn._order_events

        conn.orderStatus(
            orderId      = sl_order_id,
            status       = "Filled",
            filled       = 100.0,
            remaining    = 0.0,
            avgFillPrice = 172.50,
            permId       = 555,
            parentId     = 9000,
            lastFillPrice= 172.50,
            clientId     = 1,
            whyHeld      = "",
            mktCapPrice  = 0.0,
        )

        assert len(received) == 1, "Callback must fire exactly once"
        r = received[0]
        assert r["order_id"]       == sl_order_id
        assert r["status"]         == "Filled"
        assert r["avg_fill_price"] == 172.50
        assert r["perm_id"]        == 555

    def test_fill_callback_fires_for_cancelled_child(self):
        """
        Callback fires on Cancelled status (not just Filled).

        IBKRConnector correctly delivers the Cancelled event to any registered
        callback.  It is the *handler's* responsibility (e.g. live_trader's
        _on_child_fill) to decide whether to act on it.  As of the race-condition
        fix, _on_child_fill returns early when status != "Filled", so a Cancelled
        notification for the auto-cancelled SL sibling no longer pops the open
        position — the TP's own Filled callback handles the exit and TSV logging.
        """
        conn = _make_connector()
        tp_order_id = 9002
        received: list[dict] = []

        conn.register_fill_callback(tp_order_id, lambda r: received.append(r))

        conn.orderStatus(
            orderId=tp_order_id, status="Cancelled",
            filled=0.0, remaining=100.0, avgFillPrice=0.0,
            permId=556, parentId=9000, lastFillPrice=0.0,
            clientId=1, whyHeld="", mktCapPrice=0.0,
        )

        assert len(received) == 1
        assert received[0]["status"] == "Cancelled"

    def test_tp_fills_after_sl_cancelled_both_callbacks_fire(self):
        """
        Regression test for the TP-exit-missing-from-TSV race condition.

        Scenario: a bracket order's TP fills in two partial executions.  Between
        the two fills IBKR sends a Cancelled orderStatus for the SL (which is
        auto-cancelled when the TP starts filling).  Both the SL-Cancelled and
        the TP-Filled callbacks must be delivered by the connector in the order
        they arrive.  The handler (live_trader._on_child_fill) must only act on
        status=="Filled".

        This test verifies the connector delivers callbacks correctly; the handler
        logic is tested implicitly by the order of events matching the real log:
          1. TP partial fill  (execDetails — no orderStatus yet)
          2. SL Cancelled     (orderStatus → connector fires SL callback)
          3. TP Filled        (orderStatus → connector fires TP callback)
        """
        conn = _make_connector()
        sl_id = 9010
        tp_id = 9011

        sl_events: list[dict] = []
        tp_events: list[dict] = []

        conn.register_fill_callback(sl_id, lambda r: sl_events.append(r))
        conn.register_fill_callback(tp_id, lambda r: tp_events.append(r))

        # Step 1: SL auto-cancelled because TP started filling
        conn.orderStatus(
            orderId=sl_id, status="Cancelled",
            filled=0.0, remaining=130.0, avgFillPrice=0.0,
            permId=9010, parentId=9009, lastFillPrice=0.0,
            clientId=1, whyHeld="", mktCapPrice=0.0,
        )

        # Step 2: TP fully filled
        conn.orderStatus(
            orderId=tp_id, status="Filled",
            filled=130.0, remaining=0.0, avgFillPrice=230.16,
            permId=9011, parentId=9009, lastFillPrice=230.16,
            clientId=1, whyHeld="", mktCapPrice=0.0,
        )

        assert len(sl_events) == 1
        assert sl_events[0]["status"] == "Cancelled"

        assert len(tp_events) == 1
        assert tp_events[0]["status"] == "Filled"
        assert tp_events[0]["avg_fill_price"] == 230.16

    def test_fill_callback_not_fired_for_non_terminal_status(self):
        """
        Callbacks must NOT fire for intermediate statuses like "Submitted"
        or "PreSubmitted" — only for terminal statuses.
        """
        conn = _make_connector()
        order_id = 9003
        received: list[dict] = []

        conn.register_fill_callback(order_id, lambda r: received.append(r))

        conn.orderStatus(
            orderId=order_id, status="Submitted",
            filled=0.0, remaining=100.0, avgFillPrice=0.0,
            permId=557, parentId=9000, lastFillPrice=0.0,
            clientId=1, whyHeld="", mktCapPrice=0.0,
        )

        assert received == [], "Callback must NOT fire for non-terminal status"

    def test_fill_callback_is_one_shot(self):
        """A fill callback fires exactly once and is removed afterwards."""
        conn = _make_connector()
        order_id = 9004
        received: list[dict] = []

        conn.register_fill_callback(order_id, lambda r: received.append(r))

        for _ in range(3):
            conn.orderStatus(
                orderId=order_id, status="Filled",
                filled=100.0, remaining=0.0, avgFillPrice=170.0,
                permId=558, parentId=9000, lastFillPrice=170.0,
                clientId=1, whyHeld="", mktCapPrice=0.0,
            )

        assert len(received) == 1, "One-shot callback must fire only once"

    def test_tracked_order_still_signals_event(self):
        """
        For orders that ARE in _order_events, the event must still be signalled
        on a terminal status (regression guard on the existing behaviour).
        """
        conn = _make_connector()
        parent_id = 9000
        event = threading.Event()
        conn._order_events[parent_id] = event
        conn._order_results[parent_id] = {}

        conn.orderStatus(
            orderId=parent_id, status="Filled",
            filled=100.0, remaining=0.0, avgFillPrice=171.04,
            permId=559, parentId=0, lastFillPrice=171.04,
            clientId=1, whyHeld="", mktCapPrice=0.0,
        )

        assert event.is_set(), "_order_events event must be set for tracked orders"
        assert conn._order_results[parent_id]["avg_fill_price"] == 171.04


# ── Test: execDetails global callbacks ────────────────────────────────────────

class TestExecDetailsCallbacks:
    """
    register_exec_details_callback() must persist callbacks that fire for
    every fill arriving via execDetails(), including fills for untracked orders.
    """

    def _make_execution(self, order_id: int, perm_id: int, symbol: str) -> Any:
        """Build a minimal mock Execution object."""
        ex = MagicMock()
        ex.orderId  = order_id
        ex.permId   = perm_id
        ex.side     = "BOT"
        ex.shares   = 100
        ex.price    = 170.0
        ex.execId   = f"exec_{order_id}"
        return ex

    def _make_contract(self, symbol: str) -> Any:
        c = MagicMock()
        c.symbol = symbol
        return c

    def test_exec_details_callback_fires(self):
        """Registered execDetails callbacks receive (contract, execution)."""
        conn = _make_connector()
        calls: list[tuple] = []

        conn.register_exec_details_callback(lambda c, e: calls.append((c.symbol, e.orderId)))

        contract  = self._make_contract("COIN")
        execution = self._make_execution(order_id=9001, perm_id=555, symbol="COIN")
        conn.execDetails(reqId=1, contract=contract, execution=execution)

        assert len(calls) == 1
        assert calls[0] == ("COIN", 9001)

    def test_multiple_exec_details_callbacks(self):
        """Multiple registered callbacks all fire for the same fill."""
        conn = _make_connector()
        calls_a: list = []
        calls_b: list = []

        conn.register_exec_details_callback(lambda c, e: calls_a.append(e.orderId))
        conn.register_exec_details_callback(lambda c, e: calls_b.append(e.permId))

        contract  = self._make_contract("TSLA")
        execution = self._make_execution(order_id=8001, perm_id=444, symbol="TSLA")
        conn.execDetails(reqId=1, contract=contract, execution=execution)

        assert calls_a == [8001]
        assert calls_b == [444]

    def test_exec_details_callback_survives_exception(self):
        """A failing callback must not prevent subsequent callbacks from firing."""
        conn = _make_connector()
        calls: list = []

        def bad_cb(c, e):
            raise RuntimeError("boom")

        conn.register_exec_details_callback(bad_cb)
        conn.register_exec_details_callback(lambda c, e: calls.append(e.orderId))

        contract  = self._make_contract("NVDA")
        execution = self._make_execution(order_id=7001, perm_id=333, symbol="NVDA")
        conn.execDetails(reqId=1, contract=contract, execution=execution)

        assert calls == [7001], "Second callback must fire even after first raises"


# ── Test: get_ibkr_positions snapshot ────────────────────────────────────────

class TestGetIbkrPositions:
    """get_ibkr_positions() returns a safe copy of the live position dict."""

    def test_returns_empty_dict_initially(self):
        conn = _make_connector()
        assert conn.get_ibkr_positions() == {}

    def test_returns_snapshot_after_position_update(self):
        conn = _make_connector()
        contract = MagicMock()
        contract.symbol = "AAPL"

        conn.position(account="DU123", contract=contract, pos=50.0, avgCost=175.00)

        snapshot = conn.get_ibkr_positions()
        assert "AAPL" in snapshot
        assert snapshot["AAPL"] == (50.0, 175.00)

    def test_snapshot_is_a_copy(self):
        """Mutating the returned dict must not affect the internal state."""
        conn = _make_connector()
        contract = MagicMock()
        contract.symbol = "MSFT"
        conn.position(account="DU123", contract=contract, pos=25.0, avgCost=370.00)

        snapshot = conn.get_ibkr_positions()
        snapshot["MSFT"] = (999.0, 0.0)   # mutate the copy

        internal = conn.get_ibkr_positions()
        assert internal["MSFT"] == (25.0, 370.00), "Internal dict must be unchanged"
