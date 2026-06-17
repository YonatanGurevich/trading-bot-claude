"""
main.py — Trading Bot Backtester entry point.

╔══════════════════════════════════════════════════════════════════════════╗
║                       SETUP INSTRUCTIONS                                 ║
╠══════════════════════════════════════════════════════════════════════════╣
║                                                                          ║
║  1. Install TWS (Trader Workstation) or IB Gateway                       ║
║     Download: https://www.interactivebrokers.com/en/trading/tws.php      ║
║                                                                          ║
║  2. Log into your PAPER trading account in TWS                           ║
║     (NEVER point this at a live account until fully tested)              ║
║                                                                          ║
║  3. Enable the API in TWS:                                               ║
║       Edit → Global Configuration → API → Settings                      ║
║       ✓ Enable ActiveX and Socket Clients                                ║
║       ✓ Socket port: 4002  (paper)  /  4001  (live)                     ║
║       ✓ Allow connections from localhost only                            ║
║       ✓ Optionally uncheck "Read-Only API" for order submission later    ║
║                                                                          ║
║  4. Create the virtual environment and install dependencies:             ║
║       chmod +x setup.sh && ./setup.sh                                   ║
║                                                                          ║
║     Then activate it each new terminal session:                          ║
║       source .venv/bin/activate                                          ║
║                                                                          ║
║     Note: if ibapi fails to install via pip, download it manually:       ║
║       https://www.interactivebrokers.com/en/trading/tws.php              ║
║       cd <tws_api_dir>/source/pythonclient                               ║
║       python setup.py install                                            ║
║                                                                          ║
║  5. Edit config.yaml — set your account number and verify the port       ║
║                                                                          ║
║  6. Run examples:                                                        ║
║                                                                          ║
║     # Backtest last 30 days, scanner picks tickers automatically         ║
║     python main.py                                                       ║
║                                                                          ║
║     # Custom date range                                                  ║
║     python main.py --start-date 20250101 --end-date 20250315             ║
║                                                                          ║
║     # Specific symbols (skip scanner — much faster for quick tests)      ║
║     python main.py --start-date 20250101 --end-date 20250315 \           ║
║                    --symbols AAPL MSFT NVDA                              ║
║                                                                          ║
║     # Limit scanner output to 5 tickers (fast smoke-test)               ║
║     python main.py --start-date 20250301 --end-date 20250310 \           ║
║                    --max-tickers 5                                        ║
║                                                                          ║
╚══════════════════════════════════════════════════════════════════════════╝
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import yaml

from src.backtester import Backtester
from src.ibkr_connector import IBKRConnector
from src.trade_logger import TradeLogger

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Configuration loading
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    """
    Load and return the YAML configuration file as a plain dict.

    Exits with a clear message if the file is missing, so users aren't
    confused by a raw FileNotFoundError.
    """
    p = Path(path)
    if not p.exists():
        print(
            f"\n[ERROR] Config file not found: {path}\n"
            "  Copy config.yaml and fill in your IBKR connection details.\n"
            "  Then re-run: python main.py\n"
        )
        sys.exit(1)

    with open(p, "r") as fh:
        return yaml.safe_load(fh)


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    """Construct and return the CLI argument parser."""

    parser = argparse.ArgumentParser(
        prog        = "trading-bot",
        description = "IBKR Trading Bot — 5-min Bullish Reversal Backtester",
        formatter_class = argparse.RawDescriptionHelpFormatter,
        epilog = """
examples:
  python main.py
  python main.py --start-date 20250101 --end-date 20250315
  python main.py --start-date 20250101 --end-date 20250315 --symbols AAPL MSFT NVDA
  python main.py --start-date 20250301 --end-date 20250310 --max-tickers 5
  python main.py --log-level DEBUG --request-delay 20
        """,
    )

    # ── Date range ────────────────────────────────────────────────────────────
    parser.add_argument(
        "--start-date",
        metavar = "YYYYMMDD",
        default = None,
        help    = "Backtest start date (default: 30 days before end-date)",
    )
    parser.add_argument(
        "--end-date",
        metavar = "YYYYMMDD",
        default = None,
        help    = "Backtest end date (default: today)",
    )
    parser.add_argument(
        "--scan-date",
        metavar = "YYYYMMDD",
        default = None,
        help    = (
            "Date to run the market scanner on (default: same as start-date). "
            "Must be a trading day with available daily IBKR history."
        ),
    )

    # ── Universe control ──────────────────────────────────────────────────────
    parser.add_argument(
        "--symbols",
        metavar = "TICKER",
        nargs   = "+",
        default = None,
        help    = (
            "One or more ticker symbols to backtest.  "
            "Bypasses the market scanner entirely — much faster for quick tests."
        ),
    )
    parser.add_argument(
        "--max-tickers",
        metavar = "N",
        type    = int,
        default = 30,
        help    = "Maximum tickers returned by the scanner (default: 30)",
    )

    # ── Runtime options ───────────────────────────────────────────────────────
    parser.add_argument(
        "--config",
        metavar = "PATH",
        default = "config.yaml",
        help    = "Path to the YAML config file (default: config.yaml)",
    )
    parser.add_argument(
        "--log-level",
        choices = ["DEBUG", "INFO", "WARNING", "ERROR"],
        default = "INFO",
        help    = "Console log verbosity (default: INFO)",
    )
    parser.add_argument(
        "--request-delay",
        metavar = "SECONDS",
        type    = float,
        default = None,
        help    = (
            "Seconds to wait between IBKR data requests "
            "(overrides config.yaml; default: 15)"
        ),
    )

    return parser


# ─────────────────────────────────────────────────────────────────────────────
# Date helpers
# ─────────────────────────────────────────────────────────────────────────────

def _resolve_dates(args: argparse.Namespace):
    """
    Fill in default values for start_date, end_date, and scan_date
    if they were not supplied on the command line.
    """
    today = datetime.now()

    end_date   = args.end_date   or today.strftime("%Y%m%d")
    start_date = args.start_date or (today - timedelta(days=30)).strftime("%Y%m%d")
    scan_date  = args.scan_date  or start_date

    return start_date, end_date, scan_date


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """Parse arguments, connect to IBKR, run the backtest, print the summary."""

    args   = build_parser().parse_args()
    config = load_config(args.config)

    # ── Pull config sections (with sensible defaults) ─────────────────────────
    ibkr_cfg     = config.get("ibkr",     {})
    backtest_cfg = config.get("backtest", {})
    scanner_cfg  = config.get("scanner",  {})
    logging_cfg  = config.get("logging",  {})

    # ── Initialise logging FIRST (before any logger.* calls) ─────────────────
    log_level    = getattr(logging, args.log_level)
    trade_logger = TradeLogger(
        log_dir   = logging_cfg.get("log_dir", "logs"),
        log_level = log_level,
    )
    trade_logger.setup()

    # ── Resolve dates ─────────────────────────────────────────────────────────
    start_date, end_date, scan_date = _resolve_dates(args)

    logger.info(f"Scan date  : {scan_date}")
    logger.info(f"Backtest   : {start_date} → {end_date}")
    if args.symbols:
        logger.info(f"Symbols    : {', '.join(args.symbols)}")
    else:
        logger.info(f"Max tickers: {args.max_tickers}")

    # ── Connect to IBKR ───────────────────────────────────────────────────────
    connector = IBKRConnector(
        host      = ibkr_cfg.get("host",      "127.0.0.1"),
        port      = ibkr_cfg.get("port",      4002),
        client_id = ibkr_cfg.get("client_id", 1),
    )

    logger.info(
        f"Connecting to IBKR  {ibkr_cfg.get('host', '127.0.0.1')}:"
        f"{ibkr_cfg.get('port', 4002)} …"
    )
    connected = connector.connect_and_run(timeout=30)

    if not connected:
        logger.error(
            "\n"
            "  Could not connect to IBKR.  Please verify:\n"
            "    1. TWS / IB Gateway is running\n"
            "    2. API is enabled:  Edit → Global Configuration → API → Settings\n"
            f"   3. Port {ibkr_cfg.get('port', 4002)} matches the TWS API port\n"
            "    4. No firewall blocking 127.0.0.1 on that port\n"
        )
        trade_logger.close()
        sys.exit(1)

    # Give TWS a moment to finish its internal setup before we start sending requests
    time.sleep(2)

    # ── Determine request delay ───────────────────────────────────────────────
    request_delay = (
        args.request_delay
        if args.request_delay is not None
        else backtest_cfg.get("request_delay_seconds", 15.0)
    )

    # ── Run the backtest ──────────────────────────────────────────────────────
    try:
        backtester = Backtester(
            connector      = connector,
            trade_logger   = trade_logger,
            scan_date      = scan_date,
            start_date     = start_date,
            end_date       = end_date,
            max_tickers    = args.max_tickers,
            request_delay  = request_delay,
            manual_symbols = args.symbols,
        )

        result = backtester.run()

        # ── Print final summary to stdout (also in the log) ───────────────────
        print()
        print("=" * 52)
        print("  BACKTEST COMPLETE")
        print("=" * 52)
        print(f"  Period        : {result.start_date} → {result.end_date}")
        print(f"  Tickers       : {result.tickers_scanned} scanned"
              f"  /  {result.tickers_traded} traded")
        print(f"  Total trades  : {result.total_trades}")
        print(f"  Win rate      : {result.win_rate:.1f} %")
        print(f"  Net P&L       : ${result.total_pnl:.2f}")
        print(f"  Profit factor : {result.profit_factor:.2f}")
        print("=" * 52)
        print(f"  Full log → logs/")
        print()

    except KeyboardInterrupt:
        logger.info("Backtest interrupted by user (Ctrl-C)")

    except Exception as exc:
        logger.exception(f"Backtest aborted with unhandled error: {exc}")
        raise

    finally:
        connector.safe_disconnect()
        trade_logger.close()
        logger.info("Shutdown complete")


if __name__ == "__main__":
    main()
