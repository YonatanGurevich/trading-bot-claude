"""
test.py — Minimal IBKR connectivity + data test.

Connects to TWS, requests today's 5-minute bars for AAPL, prints them.
Run with:
    source .venv/bin/activate
    python test.py
"""

import queue
import threading
import time
from datetime import datetime

from ibapi.client import EClient
from ibapi.common import BarData
from ibapi.contract import Contract
from ibapi.wrapper import EWrapper


class _TestApp(EWrapper, EClient):
    def __init__(self):
        EWrapper.__init__(self)
        EClient.__init__(self, wrapper=self)
        self._ready   = threading.Event()
        self._bars    = queue.Queue()

    # ── Connection ────────────────────────────────────────────────
    def nextValidId(self, orderId):
        print(f"[✓] Connected — next valid order id: {orderId}")
        self._ready.set()

    def connectionClosed(self):
        print("[!] Connection closed by TWS")

    # ── Errors ────────────────────────────────────────────────────
    def error(self, reqId, errorCode, errorString, advancedOrderRejectJson=""):
        # 2xxx = informational status messages, not errors
        if 2000 <= errorCode < 3000:
            print(f"    [info {errorCode}] {errorString}")
            return
        print(f"[ERROR {errorCode}] reqId={reqId}: {errorString}")
        # Unblock the bar collector on any real error
        if reqId == 1:
            self._bars.put(None)

    # ── Historical data ───────────────────────────────────────────
    def historicalData(self, reqId, bar: BarData):
        self._bars.put(bar)

    def historicalDataEnd(self, reqId, start, end):
        print(f"\n[✓] All bars received  ({start} → {end})\n")
        self._bars.put(None)   # sentinel


def main():
    app = _TestApp()

    print("Connecting to IB Gateway on 127.0.0.1:4002 …")
    app.connect("127.0.0.1", 4002, clientId=99)   # clientId=99 avoids conflicts

    thread = threading.Thread(target=app.run, daemon=True)
    thread.start()

    if not app._ready.wait(timeout=15):
        print("[✗] Timed out waiting for connection. Is TWS running with API enabled?")
        return

    # ── Build contract ────────────────────────────────────────────
    contract        = Contract()
    contract.symbol      = "AAPL"
    contract.secType     = "STK"
    contract.currency    = "USD"
    contract.exchange    = "SMART"
    contract.primaryExch = "ISLAND"

    # ── Request today's 5-min bars (RTH only) ─────────────────────
    # endDateTime="" → use latest available; durationStr="1 D" → one trading day
    print("Requesting today's 5-min bars for AAPL …\n")
    app.reqHistoricalData(
        reqId          = 1,
        contract       = contract,
        endDateTime    = "",          # latest available
        durationStr    = "1 D",
        barSizeSetting = "5 mins",
        whatToShow     = "TRADES",
        useRTH         = 1,
        formatDate     = 1,
        keepUpToDate   = False,
        chartOptions   = [],
    )

    # ── Collect and print bars ────────────────────────────────────
    print(f"{'TIME':<22} {'OPEN':>8} {'HIGH':>8} {'LOW':>8} {'CLOSE':>8} {'VOLUME':>10}")
    print("-" * 70)

    bar_count = 0
    while True:
        try:
            item = app._bars.get(timeout=30)
        except queue.Empty:
            print("[✗] Timed out waiting for bars — check TWS and the error messages above.")
            break

        if item is None:
            break

        ts = datetime.strptime(item.date.strip(), "%Y%m%d %H:%M:%S")
        print(
            f"{ts:%Y-%m-%d %H:%M:%S}   "
            f"{item.open:>8.2f} {item.high:>8.2f} "
            f"{item.low:>8.2f} {item.close:>8.2f} "
            f"{int(item.volume):>10,}"
        )
        bar_count += 1

    print(f"\nTotal bars received: {bar_count}")
    app.disconnect()


if __name__ == "__main__":
    main()
