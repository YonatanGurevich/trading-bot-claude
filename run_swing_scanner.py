"""
run_swing_scanner.py — Entry point for the standalone swing-trade scanner.

Scans a list of tickers on daily bars for swing-trade chart patterns
(starting with cup-and-handle).  The scanner is read-only: it reports
candidate setups with proposed entry / stop / target levels.  It does
NOT place any orders.

Data source is the on-disk :class:`BarCache`; only missing periods are
fetched from IBKR (which requires TWS / IB Gateway running).

Usage examples
--------------
Scan a single ticker universe as of today:

    python run_swing_scanner.py --tickers AAPL,MSFT,NVDA,TSLA \\
        --as-of-date 2026-04-23

Scan a date range (one pass per trading day):

    python run_swing_scanner.py --tickers AAPL,MSFT \\
        --start-date 2026-01-01 --end-date 2026-04-23

Options
-------
  --tickers        Comma- or space-separated list (required).
  --as-of-date     Single date (YYYY-MM-DD) for a one-shot scan.
  --start-date     Start of date range (YYYY-MM-DD; implies range mode).
  --end-date       End of date range (YYYY-MM-DD; implies range mode).
  --config         Path to config.yaml (default: ./config.yaml).
  --progress-file  Path to progress JSON for UI polling.
  --output-dir     Override output directory for the TSV results file.
  --port           TWS API port override.
  --client-id      Client ID override.
  --log-level      Console/file log level: DEBUG, INFO, WARNING, ERROR (default INFO).
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import date, datetime
from pathlib import Path
from typing import List, Optional

import yaml

from src.backtest.progress_reporter import ProgressReporter
from src.core.bar_cache import BarCache
from src.execution.ibkr_connector import IBKRConnector
from src.patterns import CupHandleDetector
from src.scanner.swing_scanner import SwingScanner


# Map short CLI aliases → canonical IBKR bar-size strings used by BarCache.
_BAR_TIMEFRAME_ALIASES: dict = {
    "1d":  "1 day",
    "1h":  "1 hour",
    "15m": "15 mins",
    "5m":  "5 mins",
    # Also accept the canonical strings unchanged so a user can pass either.
    "1 day":   "1 day",
    "1 hour":  "1 hour",
    "15 mins": "15 mins",
    "5 mins":  "5 mins",
}


# ─────────────────────────────────────────────────────────────────────────────
# Logging setup (mirrors run_scanner.py so SimulationRunner can capture output)
# ─────────────────────────────────────────────────────────────────────────────

def _configure_logging(log_file: Path, level: str = "INFO") -> None:
    """
    Configure console + file logging at the requested level.

    Args:
        log_file: File path for the per-run log.
        level:    One of DEBUG / INFO / WARNING / ERROR.
    """
    log_file.parent.mkdir(parents=True, exist_ok=True)

    level_int = getattr(logging, level.upper(), logging.INFO)

    fmt       = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s"
    datefmt   = "%H:%M:%S"
    formatter = logging.Formatter(fmt, datefmt=datefmt)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    # Console stays at INFO or coarser so DEBUG spam doesn't flood the UI
    # console widget — but still honours WARNING / ERROR if explicitly set.
    console_handler.setLevel(max(level_int, logging.INFO))

    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setFormatter(formatter)
    file_handler.setLevel(level_int)

    root = logging.getLogger()
    root.setLevel(level_int)
    root.addHandler(console_handler)
    root.addHandler(file_handler)

    # Silence noisy ibapi internals unless DEBUG is explicitly requested.
    ibapi_level = logging.DEBUG if level_int == logging.DEBUG else logging.WARNING
    for name in (
        "ibapi.client", "ibapi.wrapper", "ibapi.decoder",
        "ibapi.connection", "ibapi.reader", "ibapi.comm", "ibapi.utils",
    ):
        logging.getLogger(name).setLevel(ibapi_level)


# ─────────────────────────────────────────────────────────────────────────────
# CLI helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_tickers(raw: str) -> List[str]:
    return [t.strip().upper() for t in raw.replace(",", " ").split() if t.strip()]


def _parse_date(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="IBKR Swing-Trade Scanner (daily bars)")
    parser.add_argument("--tickers", type=str, required=True,
                        help="Comma- or space-separated tickers")
    parser.add_argument("--as-of-date", type=str, default=None,
                        help="Single scan date (YYYY-MM-DD). Mutually exclusive with --start-date/--end-date.")
    parser.add_argument("--start-date", type=str, default=None,
                        help="Start date for range scan (YYYY-MM-DD)")
    parser.add_argument("--end-date", type=str, default=None,
                        help="End date for range scan (YYYY-MM-DD)")
    parser.add_argument("--config", type=str, default="config.yaml",
                        help="Config file path")
    parser.add_argument("--progress-file", type=str, default=None,
                        help="Path to progress JSON for UI polling (default: from config)")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for the results TSV (default: from config)")
    parser.add_argument("--port", type=int, default=None, help="TWS API port override")
    parser.add_argument("--client-id", type=int, default=None, help="Client ID override")
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Console / file log level (default: INFO). DEBUG also unmutes ibapi internals.",
    )
    parser.add_argument(
        "--bar-timeframe",
        type=str,
        default=None,
        choices=sorted(set(_BAR_TIMEFRAME_ALIASES)),
        help=(
            "Bar timeframe to scan on.  Accepts short aliases (1d, 1h, 15m, 5m) "
            "or canonical IBKR strings.  Default: from config.yaml "
            "(swing_scanner.cup_handle.bar_timeframe), falling back to '1 day'."
        ),
    )
    args = parser.parse_args()

    # Validate date arguments.
    if args.as_of_date and (args.start_date or args.end_date):
        parser.error("--as-of-date cannot be combined with --start-date/--end-date")
    if bool(args.start_date) != bool(args.end_date):
        parser.error("--start-date and --end-date must be used together")
    if not (args.as_of_date or args.start_date):
        # Default to scanning today.
        args.as_of_date = date.today().strftime("%Y-%m-%d")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # Load config FIRST so we can resolve output_dir before configuring logging.
    # The log file lives alongside the TSV results so a single per-run folder
    # captures everything produced by that scan.
    config_path = Path(args.config)
    if not config_path.exists():
        sys.stderr.write(f"Config file not found: {config_path}\n")
        sys.exit(1)
    with open(config_path) as f:
        config = yaml.safe_load(f) or {}

    ibkr_cfg     = config.get("ibkr", {})
    backtest_cfg = config.get("backtest", {})
    swing_cfg    = config.get("swing_scanner", {}) or {}
    cup_handle_yaml = swing_cfg.get("cup_handle") or {}

    # Resolve bar timeframe: CLI > config > "1 day" default.
    yaml_tf  = cup_handle_yaml.get("bar_timeframe", "1 day")
    chosen_alias = args.bar_timeframe or yaml_tf
    bar_timeframe = _BAR_TIMEFRAME_ALIASES.get(chosen_alias, chosen_alias)

    # Strip transport-only keys (bar_timeframe lives on the detector instance,
    # not in CupHandleConfig) so CupHandleConfig.from_dict() doesn't see it.
    cup_cfg_dict = {k: v for k, v in cup_handle_yaml.items() if k != "bar_timeframe"}

    host      = ibkr_cfg.get("host", "127.0.0.1")
    port      = args.port or ibkr_cfg.get("port", 4002)
    client_id = args.client_id or (ibkr_cfg.get("client_id", 1) + 20)

    output_dir    = Path(args.output_dir or swing_cfg.get("output_dir",
                                                          "data/schemes/swing_scanner/results"))
    progress_path = Path(args.progress_file or swing_cfg.get("progress_file",
                                                             "logs/swing_scanner_progress.json"))

    # Logs land inside output_dir so each scan's TSV + log are co-located.
    log_file = output_dir / f"{timestamp}_swing.log"
    _configure_logging(log_file, level=args.log_level)
    logger = logging.getLogger("run_swing_scanner")

    logger.info("=" * 60)
    logger.info("IBKR Swing-Trade Scanner — daily bars, read-only")
    logger.info("=" * 60)
    logger.info("Output directory: %s", output_dir)

    cache_dir = backtest_cfg.get("bar_cache_dir", "data/bar_cache")
    request_delay = float(backtest_cfg.get("request_delay_seconds", 15.0))

    tickers = _parse_tickers(args.tickers)
    if not tickers:
        logger.error("No tickers provided")
        sys.exit(1)

    logger.info("Tickers (%d): %s", len(tickers), ", ".join(tickers))

    # Resolve date range.
    if args.as_of_date:
        as_of = _parse_date(args.as_of_date)
        logger.info("Mode: single as-of date %s", as_of)
        date_start = date_end = as_of
        range_mode = False
    else:
        date_start = _parse_date(args.start_date)
        date_end   = _parse_date(args.end_date)
        logger.info("Mode: date range %s → %s", date_start, date_end)
        range_mode = True

    # Progress reporter.
    progress = ProgressReporter(progress_path)
    progress.clear()

    # Connect to IBKR.
    logger.info("Connecting to IBKR at %s:%s (client_id=%s)...", host, port, client_id)
    connector = IBKRConnector(host=host, port=port, client_id=client_id)
    if not connector.connect_and_run(timeout=30):
        logger.error("Could not connect to IBKR — is TWS / Gateway running?")
        sys.exit(1)
    logger.info("Connected to IBKR successfully")

    try:
        bar_cache = BarCache(
            cache_dir=cache_dir,
            connector=connector,
            request_delay=request_delay,
        )
        # Build the detector list.  v1 is one detector (cup-and-handle on the
        # chosen timeframe); the SwingScanner API is already wired for
        # multi-detector / multi-timeframe so adding more later is mechanical.
        detectors = [
            CupHandleDetector(config=cup_cfg_dict, bar_timeframe=bar_timeframe),
        ]
        logger.info(
            "Detectors: %s",
            ", ".join(f"{d.name}@{d.bar_timeframe}" for d in detectors),
        )

        scanner = SwingScanner(
            bar_cache=bar_cache,
            detectors=detectors,
            progress_reporter=progress,
        )

        if range_mode:
            setups = scanner.scan_date_range(tickers, date_start, date_end)
        else:
            setups = scanner.scan(tickers, date_start)

        # Write results.
        out_name = f"setups_{date_end.strftime('%Y-%m-%d')}_{timestamp}.tsv"
        out_path = output_dir / out_name
        scanner.write_tsv(setups, out_path)

        # Summary
        print()
        print("=" * 60)
        print(f"SCAN COMPLETE: {len(setups)} setups across {len(tickers)} tickers")
        print(f"Results:   {out_path}")
        print(f"Log file:  {log_file}")
        print("=" * 60)
        if setups:
            print()
            print(f"{'Ticker':<8} {'AsOf':<12} {'Close':>8} {'RR→TP2':>7} {'Conf':>6}  Reason")
            print("-" * 90)
            for s in setups[:20]:  # Cap console print at 20 lines
                print(f"{s.ticker:<8} {str(s.as_of_date):<12} "
                      f"{s.current_close:>8.2f} {s.rr_to_tp2:>6.1f} "
                      f"{s.confidence:>5.1f}  {s.reason}")
        else:
            print("\nNo setups found.")

    except KeyboardInterrupt:
        logger.info("Scanner interrupted by user")
    except Exception:
        logger.exception("Scanner failed with unexpected error")
        sys.exit(1)
    finally:
        logger.info("Disconnecting from IBKR...")
        connector.safe_disconnect()
        logger.info("Done.")


if __name__ == "__main__":
    main()
