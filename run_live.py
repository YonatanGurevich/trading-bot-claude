"""
run_live.py — Entry point for the live / paper-trading session.

Connects to IB Gateway (paper account by default), warms up strategy engines
from the disk cache, then runs the real-time trading loop until 15:45 ET
(EOD auto-flatten) or Ctrl-C.

Usage examples
--------------
# All strategies, all 12 default symbols, 0.5% risk:
python run_live.py

# Bullish confluence only, custom symbol list:
python run_live.py --strategy confluence --symbols TSLA NVDA AAPL MSFT

# Bearish strategy only, dry-run (signals logged, no real orders):
python run_live.py --strategy bearish --dry-run

# Override port / client-id without editing config.yaml:
python run_live.py --port 4001 --client-id 2

Options
-------
  --symbols           Tickers to monitor (default: 12-stock MAG-7+ list)
  --strategy          confluence | bearish | all (default: all)
  --max-positions     Maximum concurrent open positions (default: 4)
  --risk              Fixed dollar risk per trade, e.g. 500 (mutually exclusive with --risk-pct)
  --risk-pct          Percent of account to risk per trade, e.g. 0.5 (default: 0.5)
                      When --risk-pct is used, position sizing uses the live IBKR
                      NetLiquidation value (refreshed every 30 s).
  --account-size      Paper account size in USD for position sizing (default: 100000)
  --max-position-usd  Hard notional cap per position (default: 100000)
  --dry-run           Log signals but do NOT send orders to IBKR
  --port              TWS API port override (default: from config.yaml)
  --client-id         Client ID override (default: from config.yaml)
  --cache-dir         Path to the bar-cache directory (default: bar_cache)
  --no-warmup         Skip historical warmup — useful for fast debugging
                      (indicators will be cold; signals may be unreliable)
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import yaml

from src.execution.ibkr_connector import IBKRConnector
from src.execution.live_trader import LiveTrader

# ─────────────────────────────────────────────────────────────────────────────
# Strategy engine thresholds — must mirror run_backtest.py STEP4_* dicts so
# that live and backtest evaluate signals under identical scoring rules.
# ─────────────────────────────────────────────────────────────────────────────

# Thresholds for StrategyEngine (confluence / 15m trigger).
STEP4_ENGINE_KWARGS = dict(
    min_daily_score = 4,   # 4 of 5 daily conditions
    min_1h_score    = 4,   # 4 of 6 hourly conditions
    min_15m_score   = 4,   # 4 of 7 trigger conditions
    min_spy_score   = 3,   # all 3 SPY conditions
)

# Thresholds for StrategyEngine5Min (confluence_5m / 5m trigger).
# Identical scoring philosophy — only the trigger timeframe differs.
STEP4_5M_ENGINE_KWARGS = dict(
    min_daily_score = 4,
    min_1h_score    = 4,
    min_5m_score    = 4,
    min_spy_score   = 3,
)

# ─────────────────────────────────────────────────────────────────────────────
# Default symbol universe
# ─────────────────────────────────────────────────────────────────────────────

_DEFAULT_SYMBOLS = [
    "COIN", "TSLA", "SHOP", "MSFT", "AFRM",
    "NVDA", "AAPL", "AMZN", "NOW",  "CRWD",
    "HOOD", "GOOG",
]

# ─────────────────────────────────────────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────────────────────────────────────────

def _configure_logging(log_level: str = "INFO", ibkr_log_level: str = "WARNING") -> Path:
    """
    Configure root logger to write to both stdout and a log file.

    Non-DEBUG mode (default):
        A single timestamped file ``logs/live_YYYYMMDD_HHMMSS.log`` is
        created and never rotated.  This keeps the normal run log compact
        and easy to locate after a session.

    DEBUG mode:
        A ``TimedRotatingFileHandler`` is used instead so the log is split
        into 30-minute chunks before it grows unwieldy.  The currently-active
        file is always ``logs/live-debug.log``.  When rotation fires, the
        completed chunk is renamed to ``logs/live-debug-YYYY-MM-DD_HH-MM.log``
        where the timestamp marks the start of that chunk.

    Returns:
        Path to the active log file (rotating base file for DEBUG, otherwise
        the session-stamped file).
    """
    from datetime import datetime
    from logging.handlers import TimedRotatingFileHandler

    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    level     = getattr(logging, log_level.upper(), logging.INFO)
    fmt       = "%(asctime)s  %(levelname)-8s  %(name)s — %(message)s"
    datefmt   = "%H:%M:%S"
    formatter = logging.Formatter(fmt, datefmt=datefmt)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    if level == logging.DEBUG:
        # ── Rotating file handler (DEBUG only) ────────────────────────────────
        # Active file : logs/live-debug.log
        # Archived    : logs/live-debug-YYYY-MM-DD_HH-MM.log  (30-min chunks)
        log_path     = log_dir / "live-debug.log"
        rot_handler  = TimedRotatingFileHandler(
            filename = log_path,
            when     = "m",      # minute-granularity intervals
            interval = 30,       # rotate every 30 minutes
            encoding = "utf-8",
            utc      = False,    # local time so timestamps match log lines
        )
        # Suffix appended by the handler to build the default rotation filename.
        rot_handler.suffix = "%Y-%m-%d_%H-%M"

        # Custom namer converts the handler's default rotation filename
        #   "logs/live-debug.log.2026-04-06_22-30"
        # into the cleaner archive name
        #   "logs/live-debug-2026-04-06_22-30.log"
        def _debug_namer(default_name: str) -> str:
            stem, _, timestamp = default_name.partition(".log.")
            parent = Path(stem).parent
            base   = Path(stem).name   # "live-debug"
            return str(parent / f"{base}-{timestamp}.log")

        rot_handler.namer = _debug_namer
        file_handler: logging.Handler = rot_handler
    else:
        # ── Single timestamped file (INFO / WARNING / ERROR) ──────────────────
        session_ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_path     = log_dir / f"live_{session_ts}.log"
        file_handler = logging.FileHandler(log_path, encoding="utf-8")

    file_handler.setFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(level)
    root.addHandler(console_handler)
    root.addHandler(file_handler)

    if level == logging.DEBUG:
        # Emit after handlers are attached so the message lands in the file too.
        logging.getLogger("run_live").info(
            "DEBUG mode: log rotates every 30 minutes → "
            "logs/live-debug-YYYY-MM-DD_HH-MM.log"
        )

    # Set ibapi internal loggers to the requested level (default WARNING).
    # ibapi.connection / reader / comm emit raw socket bytes at DEBUG.
    # ibapi.client / wrapper / decoder emit every send/receive at INFO.
    # ibapi.utils emits every field decode at DEBUG.
    # Raise to INFO or DEBUG via --ibkr-log-level when diagnosing connectivity issues.
    _ibkr_level = getattr(logging, ibkr_log_level.upper(), logging.WARNING)
    for _name in (
        "ibapi.client", "ibapi.wrapper", "ibapi.decoder",
        "ibapi.connection", "ibapi.reader", "ibapi.comm", "ibapi.utils",
    ):
        logging.getLogger(_name).setLevel(_ibkr_level)

    return log_path


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description = "Live / paper-trading session — streams 5s bars, builds "
                      "15m candles, runs strategy engines, places bracket orders.",
        formatter_class = argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--symbols",
        nargs  = "+",
        default = _DEFAULT_SYMBOLS,
        metavar = "TICKER",
        help    = f"Tickers to monitor (default: {' '.join(_DEFAULT_SYMBOLS)})",
    )
    parser.add_argument(
        "--strategy",
        nargs   = "+",
        default = ["all"],
        metavar = "STRAT",
        help    = "Strategy(ies) to run (space-separated). Valid values: "
                  "confluence, confluence_5m, bearish, all (=confluence+bearish), dummy. "
                  "Examples: --strategy confluence_5m bearish, --strategy all.",
    )
    parser.add_argument(
        "--max-positions",
        type    = int,
        default = 4,
        metavar = "N",
        help    = "Maximum concurrent open positions (default: 4)",
    )
    _risk_group = parser.add_mutually_exclusive_group()
    _risk_group.add_argument(
        "--risk",
        type    = float,
        default = None,
        metavar = "USD",
        help    = "Fixed dollar risk per trade, e.g. 500.  "
                  "Mutually exclusive with --risk-pct.",
    )
    _risk_group.add_argument(
        "--risk-pct",
        type    = float,
        default = 0.5,
        metavar = "PCT",
        help    = "Percent of live account NetLiquidation to risk per trade, "
                  "e.g. 0.5 means 0.5%%.  Risk is recomputed every 30 s from "
                  "the IBKR account summary.  (default: 0.5)",
    )
    parser.add_argument(
        "--account-size",
        type    = float,
        default = 100_000.0,
        metavar = "USD",
        help    = "Paper account size for position-sizing calculations (default: 100000)",
    )
    parser.add_argument(
        "--max-position-usd",
        type    = float,
        default = 100_000.0,
        metavar = "USD",
        help    = "Hard notional cap per single position (default: 100000)",
    )
    parser.add_argument(
        "--dry-run",
        action  = "store_true",
        help    = "Log signals but do NOT send any orders to IBKR",
    )
    parser.add_argument(
        "--port",
        type    = int,
        default = None,
        help    = "IB Gateway API port override (default: from config.yaml, typically 4002 paper)",
    )
    parser.add_argument(
        "--client-id",
        type    = int,
        default = None,
        dest    = "client_id",
        help    = "IBKR client ID override (default: from config.yaml)",
    )
    parser.add_argument(
        "--cache-dir",
        type    = str,
        default = "data/bar_cache",
        metavar = "PATH",
        help    = "Path to the bar-cache directory (default: data/bar_cache)",
    )
    parser.add_argument(
        "--no-warmup",
        action  = "store_true",
        help    = "Skip historical warmup — indicators will be cold (debug only)",
    )
    parser.add_argument(
        "--log-level",
        choices = ["DEBUG", "INFO", "WARNING"],
        default = "INFO",
        help    = "Logging verbosity for application code (default: INFO)",
    )
    parser.add_argument(
        "--ibkr-log-level",
        choices = ["DEBUG", "INFO", "WARNING"],
        default = "WARNING",
        dest    = "ibkr_log_level",
        help    = (
            "Logging verbosity for ibapi internals (default: WARNING).  "
            "Set to INFO or DEBUG to diagnose IBKR connectivity issues."
        ),
    )
    parser.add_argument(
        "--log-trading-decisions",
        action  = "store_true",
        default = False,
        dest    = "log_trading_decisions",
        help    = (
            "Write a separate trading-decisions log with per-layer indicator "
            "values and condition results for every bar evaluation.  Works at "
            "any --log-level.  Output: logs/trading_decisions_YYYYMMDD_HHMMSS.log"
        ),
    )
    parser.add_argument(
        "--confluence-step5",
        action  = "store_true",
        default = False,
        dest    = "confluence_step5",
        help    = (
            "Enable Step 5 high-conviction sizing. Confluence signals that also "
            "meet Step 5 thresholds (daily≥5, 1h≥5, 15m≥5) are sized at 1.5× "
            "normal risk (0.75%% instead of 0.50%%)."
        ),
    )
    parser.add_argument(
        "--entry-timeout",
        type    = int,
        default = 60,
        metavar = "SECS",
        dest    = "entry_timeout",
        help    = (
            "Seconds to wait for a bracket-order entry leg to fill before "
            "cancelling the order and releasing the position slot (default: 60). "
            "Increase near the open when fills may be slower."
        ),
    )
    parser.add_argument(
        "--entry-delay-minutes",
        type    = int,
        default = 60,
        metavar = "MINS",
        dest    = "entry_delay_minutes",
        help    = (
            "Minimum minutes after 09:30 ET market open before any signal is "
            "acted on (default: 60 → no entries before 10:30 ET).  Mirrors the "
            "backtest 'Entry delay after market open' setting.  Set to 0 to allow "
            "entries from the very first bar."
        ),
    )

    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args     = _parse_args()
    log_path = _configure_logging(args.log_level, args.ibkr_log_level)

    logger = logging.getLogger("run_live")
    logger.info(f"Log file: {log_path}")

    # ── Trading-decisions log (separate file, independent of --log-level) ────
    if args.log_trading_decisions:
        from src.core.trading_decisions_logger import configure as _td_configure
        _session_ts = log_path.stem.replace("live_", "").replace("live-debug", "debug")
        _td_path = log_path.parent / f"trading_decisions_{_session_ts}.log"
        _td_configure(_td_path)
        logger.info(f"Trading decisions log: {_td_path}")

    # ── Load config.yaml ──────────────────────────────────────────────────────
    config_path = Path("config.yaml")
    if not config_path.exists():
        logger.error("config.yaml not found in the current directory.")
        sys.exit(1)

    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)

    ibkr_cfg  = cfg.get("ibkr", {})
    host      = ibkr_cfg.get("host",      "127.0.0.1")
    port      = args.port      or ibkr_cfg.get("port",      4002)
    client_id = args.client_id or ibkr_cfg.get("client_id", 1)

    # ── Risk management config ──────────────────────────────────────────────
    risk_cfg             = cfg.get("risk", {})
    daily_loss_limit_pct = float(risk_cfg.get("daily_loss_limit_pct", 3.0))

    # ── Resolve strategy list ─────────────────────────────────────────────────
    _VALID_STRATEGIES = {"confluence", "confluence_5m", "bearish", "all", "dummy"}
    _raw = args.strategy if isinstance(args.strategy, list) else [args.strategy]
    for _s in _raw:
        if _s not in _VALID_STRATEGIES:
            logger.error("Unknown strategy: %s  (valid: %s)", _s, ", ".join(sorted(_VALID_STRATEGIES)))
            sys.exit(1)
    # Expand "all" → confluence + bearish; deduplicate while preserving order.
    strategies: list[str] = []
    for _s in _raw:
        if _s == "all":
            for _expanded in ("confluence", "bearish"):
                if _expanded not in strategies:
                    strategies.append(_expanded)
        else:
            if _s not in strategies:
                strategies.append(_s)

    # ── Resolve risk mode ─────────────────────────────────────────────────────
    # --risk (fixed $) takes priority; --risk-pct is percentage of live account.
    # LiveTrader handles both: fixed mode uses the value directly; pct mode
    # recomputes risk_dollars from IBKR NetLiquidation every 30 s.
    risk_usd          = args.risk                       # None when --risk-pct used
    risk_pct_fraction = (args.risk_pct or 0.5) / 100.0  # fraction; ignored when risk_usd set

    # ── Safety banner ─────────────────────────────────────────────────────────
    if port == 4001:
        logger.warning("=" * 60)
        logger.warning("  WARNING: LIVE TRADING PORT (4001) DETECTED!")
        logger.warning("  Real money is at risk. Proceed only if intentional.")
        logger.warning("=" * 60)
    else:
        logger.info(f"Paper trading port: {port}  (safe)")

    if args.dry_run:
        logger.info("DRY RUN mode — no orders will be sent to IBKR")

    # ── Connect to IBKR ───────────────────────────────────────────────────────
    logger.info(f"Connecting to IBKR @ {host}:{port}  (client_id={client_id})")
    connector = IBKRConnector(host=host, port=port, client_id=client_id)

    if not connector.connect_and_run(timeout=30):
        logger.error(
            "Connection failed. Is TWS / IB Gateway running with API enabled?"
        )
        sys.exit(1)

    logger.info("Connected.")

    # ── Build and run the LiveTrader ──────────────────────────────────────────
    trader = LiveTrader(
        connector            = connector,
        symbols              = args.symbols,
        strategies           = strategies,
        cache_dir            = args.cache_dir,
        max_positions        = args.max_positions,
        risk_pct             = risk_pct_fraction,
        risk_usd             = risk_usd,
        max_position_usd     = args.max_position_usd,
        dry_run              = args.dry_run,
        port                 = port,
        confluence_step5     = args.confluence_step5,
        entry_timeout_secs   = args.entry_timeout,
        entry_delay_minutes  = args.entry_delay_minutes,
        engine_kwargs        = STEP4_ENGINE_KWARGS,
        m5_kwargs            = STEP4_5M_ENGINE_KWARGS,
        daily_loss_limit_pct = daily_loss_limit_pct,
    )

    try:
        if not args.no_warmup:
            trader.warmup()
        else:
            logger.warning(
                "--no-warmup: skipping historical bar replay. "
                "Indicators will be cold — signals may be unreliable."
            )
            trader._bar_orchestrator.warmed_up = True   # Bypass the guard so run() proceeds

        trader.run()  # Blocks until EOD or Ctrl-C

    except KeyboardInterrupt:
        logger.info("Interrupted — shutting down …")
        trader.stop()

    finally:
        connector.safe_disconnect()
        logger.info("Session ended.")


if __name__ == "__main__":
    main()
