"""
test_bracket_partial_fill.py — Unit tests for partial fill handling in
place_bracket_order and the new _place_independent_exit_pair helper.

Scenarios tested:
  1. Entry partially fills and times out → independent OCA-grouped SL/TP
     orders are created with the actual filled quantity.
  2. Entry partially fills, times out, but completes during 3s grace period
     → original bracket children are used (no independent orders).
  3. Zero fills at timeout → RuntimeError raised (existing behavior).
  4. _place_independent_exit_pair creates correct OCA-grouped orders.
  5. Return dict from partial-fill path has all keys handle_signal expects.

Uses the same minimal IBKRConnector subclass pattern from
test_ibkr_connector_fill_callbacks.py (no network connection).
"""

from __future__ import annotations

import threading
from unittest.mock import MagicMock, patch, call

import pytest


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
        IBKRConnector.__init__(conn, host="127.0.0.1", port=4002, client_id=99)
    return conn


# ── Test: partial fill creates independent exit orders ────────────────────────

class TestPartialFillCreatesIndependentExits:
    """
    When the entry order partially fills and times out, place_bracket_order
    must cancel the remainder, create independent OCA-grouped SL/TP, and
    return the actual filled quantity with the new order IDs.
    """

    def test_partial_fill_creates_independent_exits(self):
        """
        Timeout with 80/100 filled → returns partial_fill=True, new SL/TP IDs.
        """
        conn = _make_connector()

        # Track all placeOrder and cancelOrder calls
        placed_orders: list[tuple] = []
        original_place = conn.placeOrder

        def mock_place_order(oid, contract, order):
            placed_orders.append((oid, getattr(order, "orderType", "?"),
                                  getattr(order, "totalQuantity", 0),
                                  getattr(order, "ocaGroup", "")))

        conn.placeOrder = mock_place_order

        cancelled: list[int] = []
        conn.cancelOrder = lambda oid: cancelled.append(oid)

        # Simulate: entry partially fills (80/100), then cancel confirms.
        # We need to:
        #  1. Make entry_event.wait(timeout) return False (timeout)
        #  2. Have _order_results show partial fill (filled=80)
        #  3. Make the grace-period wait trigger "Cancelled" terminal status

        # Capture the parent_id by intercepting _next_id
        id_counter = [100]
        def mock_next_id():
            id_counter[0] += 1
            return id_counter[0]
        conn._next_id = mock_next_id

        # Mock _stock_contract to return a dummy
        conn._stock_contract = lambda sym: MagicMock()

        # We need to intercept the entry_event.wait calls.
        # First call (main timeout) returns False.
        # Second call (grace period) should simulate the cancel confirmation.
        wait_call_count = [0]
        original_event_class = threading.Event

        # Pre-seed _order_results to simulate partial fill status updates
        # that would have arrived during the main timeout period.
        # parent_id will be 101 (first _next_id call)
        parent_id = 101

        def patched_event_wait(self_event, timeout=None):
            wait_call_count[0] += 1
            if wait_call_count[0] == 1:
                # Main timeout: simulate partial fill state in _order_results
                conn._order_results[parent_id] = {
                    "order_id":       parent_id,
                    "status":         "Submitted",
                    "filled":         80.0,
                    "remaining":      20.0,
                    "avg_fill_price": 250.50,
                    "last_fill_price": 250.50,
                    "perm_id":        9999,
                }
                return False  # Timeout — no terminal status
            else:
                # Grace period: simulate cancel confirmation
                conn._order_results[parent_id] = {
                    "order_id":       parent_id,
                    "status":         "Cancelled",
                    "filled":         80.0,
                    "remaining":      20.0,
                    "avg_fill_price": 250.50,
                    "last_fill_price": 250.50,
                    "perm_id":        9999,
                }
                return True  # Event signalled (Cancelled is terminal)

        with patch.object(threading.Event, "wait", patched_event_wait):
            result = conn.place_bracket_order(
                symbol      = "TSLA",
                action      = "BUY",
                quantity    = 100,
                entry_limit = 250.52,
                stop_loss   = 248.00,
                take_profit = 258.00,
                timeout     = 30,
            )

        # Verify partial fill result
        assert result["partial_fill"] is True
        assert result["filled_quantity"] == 80
        assert result["original_quantity"] == 100
        assert result["avg_fill_price"] == 250.50
        assert result["parent_id"] == parent_id
        assert result["perm_id"] == 9999

        # SL/TP IDs should be NEW (not the original bracket children)
        # Original children: sl_id=102, tp_id=103
        # New independent exits: sl_id=104, tp_id=105
        assert result["sl_id"] == 104
        assert result["tp_id"] == 105

        # Parent should have been cancelled
        assert parent_id in cancelled

        # Should have placed 5 orders total:
        # 3 original bracket (parent + SL + TP) + 2 independent exits
        assert len(placed_orders) == 5

        # Last 2 orders should be independent exits with OCA group
        sl_order = placed_orders[3]
        tp_order = placed_orders[4]
        assert sl_order[1] == "STP"      # Stop-market
        assert sl_order[2] == 80         # Partial fill quantity
        assert tp_order[1] == "LMT"      # Limit
        assert tp_order[2] == 80         # Partial fill quantity
        assert sl_order[3] == tp_order[3]  # Same OCA group
        assert sl_order[3] != ""          # OCA group is not empty


class TestFullFillDuringGracePeriod:
    """
    If the entry completes during the 3s grace period after our cancel
    request, place_bracket_order must return the original bracket children
    (not create independent orders).
    """

    def test_full_fill_during_grace_uses_original_children(self):
        conn = _make_connector()

        placed_orders: list[tuple] = []
        conn.placeOrder = lambda oid, c, o: placed_orders.append(
            (oid, getattr(o, "orderType", "?"))
        )
        conn.cancelOrder = lambda oid: None

        id_counter = [100]
        def mock_next_id():
            id_counter[0] += 1
            return id_counter[0]
        conn._next_id = mock_next_id
        conn._stock_contract = lambda sym: MagicMock()

        parent_id = 101
        sl_id_orig = 102
        tp_id_orig = 103
        wait_call_count = [0]

        def patched_event_wait(self_event, timeout=None):
            wait_call_count[0] += 1
            if wait_call_count[0] == 1:
                # Main timeout: partial fill
                conn._order_results[parent_id] = {
                    "order_id":       parent_id,
                    "status":         "Submitted",
                    "filled":         80.0,
                    "remaining":      20.0,
                    "avg_fill_price": 250.50,
                    "last_fill_price": 250.50,
                    "perm_id":        9999,
                }
                return False
            else:
                # Grace period: FULL fill arrived just in time!
                conn._order_results[parent_id] = {
                    "order_id":       parent_id,
                    "status":         "Filled",
                    "filled":         100.0,
                    "remaining":      0.0,
                    "avg_fill_price": 250.48,
                    "last_fill_price": 250.45,
                    "perm_id":        9999,
                }
                return True

        with patch.object(threading.Event, "wait", patched_event_wait):
            result = conn.place_bracket_order(
                symbol      = "TSLA",
                action      = "BUY",
                quantity    = 100,
                entry_limit = 250.52,
                stop_loss   = 248.00,
                take_profit = 258.00,
                timeout     = 30,
            )

        # Should use ORIGINAL bracket children
        assert result["sl_id"] == sl_id_orig
        assert result["tp_id"] == tp_id_orig
        assert result["filled_quantity"] == 100
        assert "partial_fill" not in result

        # Should have placed only 3 orders (original bracket, no independents)
        assert len(placed_orders) == 3


class TestZeroFillTimeoutRaises:
    """
    Zero fills at timeout must raise RuntimeError (existing behavior preserved).
    """

    def test_zero_fill_raises_runtime_error(self):
        conn = _make_connector()

        conn.placeOrder = lambda oid, c, o: None
        cancelled: list[int] = []
        conn.cancelOrder = lambda oid: cancelled.append(oid)

        id_counter = [100]
        def mock_next_id():
            id_counter[0] += 1
            return id_counter[0]
        conn._next_id = mock_next_id
        conn._stock_contract = lambda sym: MagicMock()

        parent_id = 101

        def patched_event_wait(self_event, timeout=None):
            # No fills at all — _order_results is empty or has filled=0
            conn._order_results[parent_id] = {
                "order_id":       parent_id,
                "status":         "Submitted",
                "filled":         0.0,
                "remaining":      100.0,
                "avg_fill_price": 0.0,
                "last_fill_price": 0.0,
                "perm_id":        0,
            }
            return False

        with patch.object(threading.Event, "wait", patched_event_wait):
            with pytest.raises(RuntimeError, match="0 shares filled"):
                conn.place_bracket_order(
                    symbol      = "TSLA",
                    action      = "BUY",
                    quantity    = 100,
                    entry_limit = 250.52,
                    stop_loss   = 248.00,
                    take_profit = 258.00,
                    timeout     = 1,
                )

        # Parent should have been cancelled
        assert parent_id in cancelled

    def test_zero_fill_no_order_results_raises(self):
        """Timeout with no orderStatus updates at all still raises."""
        conn = _make_connector()

        conn.placeOrder = lambda oid, c, o: None
        conn.cancelOrder = lambda oid: None

        id_counter = [100]
        conn._next_id = lambda: (id_counter.__setitem__(0, id_counter[0] + 1) or id_counter[0])
        conn._stock_contract = lambda sym: MagicMock()

        def patched_event_wait(self_event, timeout=None):
            return False  # Timeout, no results at all

        with patch.object(threading.Event, "wait", patched_event_wait):
            with pytest.raises(RuntimeError, match="0 shares filled"):
                conn.place_bracket_order(
                    symbol="TSLA", action="BUY", quantity=100,
                    entry_limit=250.52, stop_loss=248.00, take_profit=258.00,
                    timeout=1,
                )


class TestIndependentExitPairOCAGrouping:
    """
    _place_independent_exit_pair must create two orders with matching OCA
    group, ocaType=1, transmit=True, and no parentId.
    """

    def test_oca_grouping_and_order_properties(self):
        conn = _make_connector()

        placed: list[tuple] = []

        def capture_place(oid, contract, order):
            placed.append({
                "order_id":      oid,
                "action":        order.action,
                "totalQuantity": order.totalQuantity,
                "orderType":     order.orderType,
                "ocaGroup":      order.ocaGroup,
                "ocaType":       order.ocaType,
                "transmit":      order.transmit,
                "parentId":      getattr(order, "parentId", 0),
                "tif":           order.tif,
            })

        conn.placeOrder = capture_place
        conn._stock_contract = lambda sym: MagicMock()

        id_counter = [200]
        def mock_next_id():
            id_counter[0] += 1
            return id_counter[0]
        conn._next_id = mock_next_id

        sl_id, tp_id = conn._place_independent_exit_pair(
            symbol      = "NVDA",
            exit_action = "SELL",
            quantity    = 50,
            stop_loss   = 120.00,
            take_profit = 140.00,
        )

        assert sl_id == 201
        assert tp_id == 202
        assert len(placed) == 2

        sl_order = placed[0]
        tp_order = placed[1]

        # Both share the same OCA group
        assert sl_order["ocaGroup"] == tp_order["ocaGroup"]
        assert sl_order["ocaGroup"] != ""

        # Both have ocaType=1 (cancel on fill)
        assert sl_order["ocaType"] == 1
        assert tp_order["ocaType"] == 1

        # Both transmit immediately
        assert sl_order["transmit"] is True
        assert tp_order["transmit"] is True

        # Neither has a parentId
        assert sl_order["parentId"] == 0
        assert tp_order["parentId"] == 0

        # Correct order types
        assert sl_order["orderType"] == "STP"
        assert tp_order["orderType"] == "LMT"

        # Correct quantity (partial fill amount)
        assert sl_order["totalQuantity"] == 50
        assert tp_order["totalQuantity"] == 50

        # Correct action
        assert sl_order["action"] == "SELL"
        assert tp_order["action"] == "SELL"

        # DAY time-in-force
        assert sl_order["tif"] == "DAY"
        assert tp_order["tif"] == "DAY"


class TestPartialFillResultDictShape:
    """
    The return dict from the partial-fill path must contain all keys that
    handle_signal expects: parent_id, sl_id, tp_id, avg_fill_price,
    filled_quantity, perm_id, plus partial_fill and original_quantity.
    """

    def test_result_has_all_required_keys(self):
        conn = _make_connector()

        conn.placeOrder = lambda oid, c, o: None
        conn.cancelOrder = lambda oid: None

        id_counter = [100]
        def mock_next_id():
            id_counter[0] += 1
            return id_counter[0]
        conn._next_id = mock_next_id
        conn._stock_contract = lambda sym: MagicMock()

        parent_id = 101
        wait_call_count = [0]

        def patched_event_wait(self_event, timeout=None):
            wait_call_count[0] += 1
            if wait_call_count[0] == 1:
                conn._order_results[parent_id] = {
                    "order_id": parent_id, "status": "Submitted",
                    "filled": 60.0, "remaining": 40.0,
                    "avg_fill_price": 175.25, "last_fill_price": 175.20,
                    "perm_id": 8888,
                }
                return False
            else:
                conn._order_results[parent_id] = {
                    "order_id": parent_id, "status": "Cancelled",
                    "filled": 60.0, "remaining": 40.0,
                    "avg_fill_price": 175.25, "last_fill_price": 175.20,
                    "perm_id": 8888,
                }
                return True

        with patch.object(threading.Event, "wait", patched_event_wait):
            result = conn.place_bracket_order(
                symbol="AAPL", action="BUY", quantity=100,
                entry_limit=175.27, stop_loss=173.00, take_profit=182.00,
                timeout=30,
            )

        # All keys that handle_signal accesses
        required_keys = {
            "parent_id", "sl_id", "tp_id",
            "avg_fill_price", "filled_quantity", "perm_id",
        }
        assert required_keys.issubset(result.keys())

        # Partial fill specific keys
        assert result["partial_fill"] is True
        assert result["original_quantity"] == 100
        assert result["filled_quantity"] == 60
        assert result["avg_fill_price"] == 175.25
        assert result["perm_id"] == 8888
