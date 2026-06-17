"""
place_test_order.py — Standalone script to test live order placement via IBKR paper account.

Places a single MKT BUY 10 TSLA order, waits for fill confirmation, prints the
result, and disconnects cleanly.

Usage:
    python place_test_order.py

Prerequisites:
    - IB Gateway must be running on the paper trading port (4002).
    - API access must be enabled in TWS: File → Global Configuration → API → Settings
      → "Enable ActiveX and Socket Clients" must be checked.
"""

from __future__ import annotations

import logging
import sys
import yaml

from src.ibkr_connector import IBKRConnector

# ─── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("place_test_order")


def main() -> None:
    # ── Load config ────────────────────────────────────────────────────────────
    with open("config.yaml") as fh:
        cfg = yaml.safe_load(fh)

    host      = cfg["ibkr"]["host"]
    port      = cfg["ibkr"]["port"]
    client_id = cfg["ibkr"]["client_id"]

    logger.info("Connecting to IBKR paper account — %s:%d  (client_id=%d)", host, port, client_id)

    connector = IBKRConnector(host=host, port=port, client_id=client_id)

    if not connector.connect_and_run():
        logger.error("Connection failed — is TWS / IB Gateway running on port %d?", port)
        sys.exit(1)

    logger.info("Connected.  Placing MKT BUY 10 TSLA …")

    try:
        result = connector.place_market_order(symbol="TSLA", action="BUY", quantity=10, timeout=30)
    except RuntimeError as exc:
        logger.error("Order failed: %s", exc)
        connector.safe_disconnect()
        sys.exit(1)
    finally:
        connector.safe_disconnect()

    # ── Print fill details ─────────────────────────────────────────────────────
    print()
    print("=" * 55)
    print("  ORDER FILL CONFIRMATION")
    print("=" * 55)
    print(f"  Order ID       : {result.get('order_id')}")
    print(f"  Perm ID        : {result.get('perm_id')}")
    print(f"  Status         : {result.get('status')}")
    print(f"  Filled         : {result.get('filled')}")
    print(f"  Remaining      : {result.get('remaining')}")
    print(f"  Avg Fill Price : ${result.get('avg_fill_price', 0):.2f}")
    print(f"  Last Fill Price: ${result.get('last_fill_price', 0):.2f}")
    print("=" * 55)
    print()

    logger.info("Done.")


if __name__ == "__main__":
    main()
