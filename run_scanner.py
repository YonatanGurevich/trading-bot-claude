"""
run_scanner.py — Entry point for the standalone stock scanner.

Connects to IB Gateway, scans the base ticker universe for bullish intraday
momentum candidates, writes results to disk, and disconnects.

Designed to be run on demand ~30 minutes after market open, either from the
terminal or spawned as a subprocess by the Streamlit control panel.

Usage examples
--------------
# Default scan (85 tickers from base_tickers.csv):
python run_scanner.py

# Custom progress file path (used by the control panel UI):
python run_scanner.py --progress-file logs/scanner/scanner_progress.json

Options
-------
  --progress-file  Path to progress JSON for UI polling (default: logs/scanner/scanner_progress.json)
  --timeout        Max seconds to wait for data per scan (default: 15)
  --port           TWS API port override (default: from config.yaml)
  --client-id      Client ID override (default: config + 10 to avoid conflicts)
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import yaml

from src.backtest.progress_reporter import ProgressReporter
from src.data.live_scanner import LiveScanner
from src.execution.ibkr_connector import IBKRConnector


# ─────────────────────────────────────────────────────────────────────────────
# Paths
# ─────────────────────────────────────────────────────────────────────────────

_BASE_TICKERS_CSV = Path("data/schemes/scanner/base_tickers.csv")
_RESULTS_DIR      = Path("data/schemes/scanner/scanner_results")
_LOG_DIR          = Path("logs/scanner")


# ─────────────────────────────────────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────────────────────────────────────

def _configure_logging(log_file: Path, debug: bool = False) -> None:
    """
    Configure root logger: console (stdout) + file handler.

    Console output goes to stdout so the Streamlit SimulationRunner can
    capture it line-by-line for the UI console widget.

    When ``debug=True`` the root logger is set to DEBUG so that per-tick
    diagnostics from ibkr_connector and live_scanner are written to the
    log file.  Console stays at INFO to avoid flooding the terminal.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)

    fmt       = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s"
    datefmt   = "%H:%M:%S"
    formatter = logging.Formatter(fmt, datefmt=datefmt)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    console_handler.setLevel(logging.INFO)

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(logging.DEBUG if debug else logging.INFO)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    root.addHandler(console_handler)
    root.addHandler(file_handler)

    # Silence noisy ibapi internals
    for name in (
        "ibapi.client", "ibapi.wrapper", "ibapi.decoder",
        "ibapi.connection", "ibapi.reader", "ibapi.comm", "ibapi.utils",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="IBKR Intraday Momentum Scanner")
    parser.add_argument(
        "--progress-file",
        type=str,
        default=str(_LOG_DIR / "scanner_progress.json"),
        help="Path to progress JSON for UI polling",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=15.0,
        help="Max seconds to wait for market data (default: 15)",
    )
    parser.add_argument("--port", type=int, default=None, help="TWS API port override")
    parser.add_argument("--client-id", type=int, default=None, help="Client ID override")
    parser.add_argument("--debug", action="store_true", help="Enable DEBUG logging (per-tick diagnostics in log file)")
    args = parser.parse_args()

    # Timestamp for filenames
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Setup logging
    log_file = _LOG_DIR / f"{timestamp}_scan.log"
    _configure_logging(log_file, debug=args.debug)
    logger = logging.getLogger("run_scanner")

    logger.info("=" * 60)
    logger.info("IBKR Intraday Momentum Scanner")
    logger.info("=" * 60)

    # Load config
    config_path = Path("config.yaml")
    if not config_path.exists():
        logger.error("config.yaml not found — cannot read IBKR connection settings")
        sys.exit(1)
    with open(config_path) as f:
        config = yaml.safe_load(f)

    ibkr_cfg  = config.get("ibkr", {})
    host      = ibkr_cfg.get("host", "127.0.0.1")
    port      = args.port or ibkr_cfg.get("port", 4002)
    client_id = args.client_id or (ibkr_cfg.get("client_id", 1) + 10)

    # Verify base tickers file exists
    if not _BASE_TICKERS_CSV.exists():
        logger.error(f"Base tickers file not found: {_BASE_TICKERS_CSV}")
        sys.exit(1)

    # Progress reporter for UI
    progress = ProgressReporter(args.progress_file)
    progress.clear()

    # Connect to IBKR
    logger.info(f"Connecting to IBKR at {host}:{port} (client_id={client_id})...")
    connector = IBKRConnector(host=host, port=port, client_id=client_id)

    if not connector.connect_and_run(timeout=30):
        logger.error(
            "Could not connect to IBKR. "
            "Is TWS / IB Gateway running and accepting connections?"
        )
        sys.exit(1)

    logger.info("Connected to IBKR successfully")

    try:
        # Load tickers
        tickers = LiveScanner.load_base_tickers(_BASE_TICKERS_CSV)

        # Run scan
        scanner = LiveScanner(connector, progress_reporter=progress)
        results = scanner.scan(tickers, timeout=args.timeout)

        # Write results
        filtered_path, full_path = scanner.write_results(results, _RESULTS_DIR, timestamp)

        # Print summary
        passed = [r for r in results if r.passed_filter]
        print()
        print("=" * 60)
        print(f"SCAN COMPLETE: {len(passed)} / {len(results)} tickers passed filters")
        print(f"Results:   {filtered_path}")
        print(f"Full scan: {full_path}")
        print(f"Log file:  {log_file}")
        print("=" * 60)

        if passed:
            print()
            print(f"{'Ticker':<8} {'Chg%':>7} {'RVOL':>6} {'Score':>6}")
            print("-" * 30)
            for r in passed:
                print(f"{r.symbol:<8} {r.pct_change:>+6.2f}% {r.relative_volume:>5.2f}x {r.score:>5}")
        else:
            print("\nNo tickers passed the momentum filters.")

    except KeyboardInterrupt:
        logger.info("Scanner interrupted by user")
    except Exception:
        logger.exception("Scanner failed with unexpected error")
        sys.exit(1)
    finally:
        logger.info("Disconnecting from IBKR...")
        connector.disconnect()
        logger.info("Done.")


if __name__ == "__main__":
    main()
