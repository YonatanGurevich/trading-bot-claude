"""
run_backtest.py — Standalone backtest for the Step 4 "Extreme Bullish Confluence"
strategy configuration, which produced the best profit factor in the parameter sweep.

Strategy parameters (Step 4):
  Daily bias      : ≥ 4 of 5 conditions  (close>SMA200, EMA50 rising, RSI>50, MACDh>0, OBV rising)
  1H confirmation : ≥ 4 of 6 conditions  (above EMA50, RSI zone, MACDh>0, EMA align, bullish bar, vol)
  15m trigger     : ≥ 4 of 7 conditions  (EMA10/21, RSI zone, MACDh>0, vol, bullish bar, breakout)
  SPY filter      : ≥ 3 of 3 conditions  (above EMA50, RSI>50, MACDh>0)

Output files (written to data/simulation-results/ by default):
  backtest_YYYY-MM-DD_HH-MM.log   — full Python logging output
  trades_YYYY-MM-DD_HH-MM.tsv    — tab-separated trade journal (opens in Excel)

Usage:
    python run_backtest.py --start-date 20250101 --end-date 20250228
    python run_backtest.py --start-date 20250101 --end-date 20250228 --symbols AAPL NVDA
    python run_backtest.py --start-date 20240301 --end-date 20250228 --log-level WARNING
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime, time as dtime, timedelta
from pathlib import Path
from typing import List, Optional

import yaml

from analyze_trades import parse_tsv, print_report, write_tsv_report
from run_sweep import load_all_data          # reuse the data-loading helper
from src.backtest.backtester import Backtester, _5M_WARMUP_DAYS
from src.execution.ibkr_connector import IBKRConnector
from src.data.market_scanner import VOLATILE_MEGACAP_20
from src.core.models import BacktestResult, Trade, TradeAction
from src.backtest.progress_reporter import ProgressReporter
from src.core.trade_logger import TradeLogger
from src.core.indicator_precomputer import (
    IndicatorPrecomputer,
    PrecomputedIndicatorStore,
    scan_ccs_configs,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 engine parameters  (best sweep config)
# ─────────────────────────────────────────────────────────────────────────────

STEP4_ENGINE_KWARGS = dict(
    min_daily_score = 4,   # 4 of 5 daily conditions
    min_1h_score    = 4,   # 4 of 6 hourly conditions
    min_15m_score   = 4,   # 4 of 7 trigger conditions
    min_spy_score   = 3,   # all 3 SPY conditions
)

# Step 4 parameters for the 5-minute confluence trigger engine.
# Identical thresholds — the same scoring layers apply whether the trigger
# fires on a 5m or 15m bar.
STEP4_5M_ENGINE_KWARGS = dict(
    min_daily_score = 4,
    min_1h_score    = 4,
    min_5m_score    = 4,
    min_spy_score   = 3,
)


# ─────────────────────────────────────────────────────────────────────────────
# Offline-mode coverage check
# ─────────────────────────────────────────────────────────────────────────────

def _backtest_data_fully_cached(
    cache_dir:  str,
    tickers:    List[str],
    start_date: str,
    end_date:   str,
    needs_5m:   bool,
) -> bool:
    """
    Return True iff every (ticker × timeframe × period) the backtest needs
    is already on disk in BarCache and fully complete.

    Mirrors the warmup-extended start dates used by ``load_all_data`` (in
    run_sweep.py) and the 5m loader below — must stay in sync if either set
    of warmup constants changes.  When True, the IBKR connection can be
    skipped entirely.
    """
    from src.core.bar_cache import BarCache
    from src.backtest.backtester import (
        _DAILY_WARMUP_DAYS, _1H_WARMUP_DAYS,
        _15M_WARMUP_DAYS, _5M_WARMUP_DAYS, _SPY_TICKER,
    )
    start_dt    = datetime.strptime(start_date, "%Y%m%d")
    daily_start = (start_dt - timedelta(days=_DAILY_WARMUP_DAYS)).strftime("%Y%m%d")
    h1_start    = (start_dt - timedelta(days=_1H_WARMUP_DAYS)).strftime("%Y%m%d")
    m15_start   = (start_dt - timedelta(days=_15M_WARMUP_DAYS)).strftime("%Y%m%d")
    m5_start    = (start_dt - timedelta(days=_5M_WARMUP_DAYS)).strftime("%Y%m%d")

    cache = BarCache(cache_dir=cache_dir, connector=None)
    if not cache.has_complete_coverage(_SPY_TICKER, "1 day", daily_start, end_date):
        return False
    for tk in tickers:
        if not cache.has_complete_coverage(tk, "1 day",   daily_start, end_date):
            return False
        if not cache.has_complete_coverage(tk, "1 hour",  h1_start,    end_date):
            return False
        if not cache.has_complete_coverage(tk, "15 mins", m15_start,   end_date):
            return False
        if needs_5m and not cache.has_complete_coverage(tk, "5 mins", m5_start, end_date):
            return False
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Results
# ─────────────────────────────────────────────────────────────────────────────

def _build_result(
    trades:     List[Trade],
    start_date: str,
    end_date:   str,
    n_tickers:  int,
) -> BacktestResult:
    """Compute aggregate statistics from all trades."""
    closed       = [t for t in trades if t.action != TradeAction.EXPIRED]
    winners      = [t for t in closed if t.pnl is not None and t.pnl > 0]
    losers       = [t for t in closed if t.pnl is not None and t.pnl <= 0]
    gross_profit = sum(t.pnl for t in winners if t.pnl is not None)
    gross_loss   = sum(t.pnl for t in losers  if t.pnl is not None)

    tickers_traded = len({t.ticker for t in closed})

    return BacktestResult(
        start_date      = start_date,
        end_date        = end_date,
        tickers_scanned = n_tickers,
        tickers_traded  = tickers_traded,
        total_trades    = len(closed),
        winning_trades  = len(winners),
        losing_trades   = len(losers),
        total_pnl       = gross_profit + gross_loss,
        gross_profit    = gross_profit,
        gross_loss      = gross_loss,
    )


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog        = "run_backtest",
        description = (
            "Backtest the Step 4 Extreme Bullish Confluence strategy "
            "(Daily≥4, 1H≥4, 15m≥4, SPY≥3)"
        ),
    )
    parser.add_argument(
        "--start-date", metavar="YYYYMMDD", default=None,
        help="Backtest start date (default: 30 days ago)",
    )
    parser.add_argument(
        "--end-date", metavar="YYYYMMDD", default=None,
        help="Backtest end date (default: today)",
    )
    parser.add_argument(
        "--symbols", metavar="TICKER", nargs="+", default=None,
        help="Tickers to backtest (default: full VOLATILE_MEGACAP universe)",
    )
    parser.add_argument(
        "--max-tickers", metavar="N", type=int, default=None,
        help="Cap on number of tickers (default: no limit)",
    )
    parser.add_argument(
        "--config", metavar="PATH", default="config.yaml",
        help="Path to config.yaml (default: config.yaml)",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="WARNING",
        help="Console log verbosity for application code (default: WARNING — quiet except errors)",
    )
    parser.add_argument(
        "--ibkr-log-level",
        choices=["DEBUG", "INFO", "WARNING"],
        default="WARNING",
        dest="ibkr_log_level",
        help=(
            "Logging verbosity for ibapi internals (default: WARNING).  "
            "Set to INFO or DEBUG to diagnose IBKR connectivity issues."
        ),
    )
    parser.add_argument(
        "--request-delay", metavar="SECONDS", type=float, default=None,
        help="Seconds between IBKR requests (default: from config.yaml)",
    )
    parser.add_argument(
        "--psize", metavar="DOLLARS", type=float, default=100_000.0,
        help="Portfolio starting value for simulation (default: 100000)",
    )
    parser.add_argument(
        "--risk", metavar="DOLLARS", type=float, default=None,
        help="Fixed dollar risk per trade (default: 100, or derived from --risk-pct)",
    )
    parser.add_argument(
        "--risk-pct", metavar="PCT", type=float, default=None,
        help="Risk per trade as %% of portfolio (e.g. 0.5 means 0.5%%). "
             "Overrides --risk when provided.",
    )
    parser.add_argument(
        "--max-positions", metavar="N", type=int, default=4,
        dest="max_positions",
        help="Maximum number of simultaneously open positions across all tickers "
             "and strategies combined (default: 4).",
    )
    parser.add_argument(
        "--max-position-usd", metavar="DOLLARS", type=float, default=None,
        dest="max_position_usd",
        help="Hard cap on the notional value of any single position in dollars. "
             "When omitted, the cap is dynamic: 80%% of the current portfolio "
             "(= 20%% of 4× buying power).",
    )
    parser.add_argument(
        "--delay", metavar="MINUTES", type=int, default=60,
        help="Minutes after market open (9:30 ET) before entries are allowed. "
             "Default: 60 (entries from 10:30 ET). Use 0 for entries from market open.",
    )
    parser.add_argument(
        "--log-dir", metavar="PATH", default="data/simulation-results",
        help="Directory for log files and trade journal (default: data/simulation-results/)",
    )
    parser.add_argument(
        "--yearly", action="store_true", default=False,
        help=(
            "Split the date range into individual calendar years and run each as "
            "a separate backtest.  Output files are saved to "
            "<log-dir>/<year>/ for each year.  Useful for comparing performance "
            "across years without mixing results."
        ),
    )
    parser.add_argument(
        "--strategy",
        nargs="+",
        choices=[
            "confluence", "confluence_5m", "bearish",
            "bullish_consolidation", "bearish_consolidation", "CCS",
            "pattern_engine",
        ],
        default=None,
        metavar="STRATEGY",
        help=(
            "One or more strategies to run (space-separated). Choices: "
            "confluence, confluence_5m, bearish, bullish_consolidation, "
            "bearish_consolidation, CCS, pattern_engine. "
            "Example: --strategy confluence confluence_5m. "
            "Default: run all four hard-coded strategies (no CCS / confluence_5m / "
            "pattern_engine unless specified)."
        ),
    )
    parser.add_argument(
        "--ccs-conf",
        nargs="+",
        default=None,
        metavar="PATH",
        dest="ccs_conf",
        help=(
            "Path(s) to CCS configuration JSON file(s). Required when --strategy includes CCS. "
            "Each file creates a separate CCSEngine instance competing in the strategy pool. "
            "Example: --strategy CCS --ccs-conf data/schemes/CCS-configurations/ccs_baseline_config.json"
        ),
    )
    parser.add_argument(
        "--pattern-conf",
        nargs="+",
        default=None,
        metavar="PATH",
        dest="pattern_conf",
        help=(
            "Path(s) to PatternEngine configuration JSON file(s). Required when "
            "--strategy includes pattern_engine. Each file creates a separate "
            "PatternEngine instance competing in the strategy pool. "
            "Example: --strategy pattern_engine --pattern-conf "
            "data/schemes/pattern-configurations/example_cup_and_handle.json"
        ),
    )
    parser.add_argument(
        "--confluence-step5",
        action  = "store_true",
        default = False,
        dest    = "confluence_step5",
        help    = (
            "Enable Step 5 high-conviction sizing for confluence strategies. "
            "When a signal also satisfies Step 5 thresholds (daily≥5, 1h≥5, "
            "15m≥5), the position size is scaled by 1.5× (equivalent to "
            "0.75%% risk instead of the usual 0.50%%)."
        ),
    )
    parser.add_argument(
        "--vix-high-multiplier",
        action  = "store_true",
        default = False,
        dest    = "vix_high_multiplier",
        help    = (
            "When VIX daily close > 25 at signal entry time, scale the position "
            "size by an additional 2×.  Stacks with Step-5: if both flags are set "
            "and conditions are met, the combined multiplier is 1.5 × 2.0 = 3.0×."
        ),
    )
    parser.add_argument(
        "--progress-file", metavar="PATH", default=None,
        help=(
            "Path to a JSON file where live progress is written (for web-UI polling). "
            "Writes phase/step/current/total/pct on every major step. "
            "Not needed for console use — progress prints to stdout."
        ),
    )
    parser.add_argument(
        "--months-offset", metavar="N", type=int, default=0,
        help=(
            "Months already completed before this subprocess (used internally by "
            "--yearly mode so the overall progress bar doesn't reset each year). "
            "Default: 0."
        ),
    )
    parser.add_argument(
        "--global-total-months", metavar="N", type=int, default=0,
        help=(
            "Total months across all years in the full simulation range (used with "
            "--months-offset to power the 'total simulation lifespan' progress bar "
            "in the web UI).  Default: 0 (disabled — only per-year totals shown)."
        ),
    )
    parser.add_argument(
        "--run-label", metavar="LABEL", default=None, dest="run_label",
        help=(
            "Optional prefix for output filenames.  For example, --run-label ccs_baseline "
            "produces backtest_ccs_baseline_YYYY-MM-DD_HH-MM.log and "
            "trades_ccs_baseline_YYYY-MM-DD_HH-MM.tsv.  "
            "Default: no prefix (standard backtest_<datetime> naming)."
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
            "any --log-level.  Forces full layer evaluation (track_scores=True) "
            "so all layers are logged even when an earlier layer fails."
        ),
    )
    return parser


def _run_yearly(original_argv: List[str], start_date: str, end_date: str, log_dir: str) -> None:
    """
    Split *start_date*–*end_date* into calendar years and run a separate
    backtest subprocess for each year.

    For each year the output files land in ``<log_dir>/<year>/`` so results
    never mix across years.  All other CLI flags from the original invocation
    are forwarded unchanged; only ``--start-date``, ``--end-date``,
    ``--log-dir``, and ``--yearly`` are replaced / removed.

    Args:
        original_argv: ``sys.argv`` from the outer invocation (used to forward
                       all other flags verbatim).
        start_date:    Resolved start date as YYYYMMDD string.
        end_date:      Resolved end date as YYYYMMDD string.
        log_dir:       Base output directory; year subdirs are created inside it.
    """
    start_year = int(start_date[:4])
    end_year   = int(end_date[:4])

    sep = "=" * 64
    print(f"\n{sep}")
    print(f"  Yearly backtest mode  ({start_year} → {end_year})")
    print(f"  Output base: {log_dir}/")
    print(f"{sep}")

    # Build the "base" command by stripping flags we will override per year.
    # Also strip --months-offset / --global-total-months so they don't leak
    # from the outer invocation into the inner subprocesses.
    _strip = {
        "--start-date", "--end-date", "--log-dir", "--yearly",
        "--months-offset", "--global-total-months",
    }
    base_cmd: List[str] = [sys.executable, "run_backtest.py"]
    skip_next = False
    for tok in original_argv[1:]:   # argv[0] is the script name
        if skip_next:
            skip_next = False
            continue
        if tok in _strip:
            skip_next = True          # also drop the following value token
            continue
        if any(tok.startswith(f"{f}=") for f in _strip):
            continue
        if tok == "--yearly":
            continue
        base_cmd.append(tok)

    # Pre-compute the calendar months in each year's clamped range so we can
    # pass months_offset and global_total_months to each subprocess.  The counts
    # are approximations (calendar months, not trading months) but close enough
    # for the progress bar — the subprocess re-derives the exact count from its
    # events when reporting to the UI.
    def _months_in_range(s: str, e: str) -> int:
        """Calendar months between two YYYYMMDD strings (inclusive)."""
        sy, sm = int(s[:4]), int(s[4:6])
        ey, em = int(e[:4]), int(e[4:6])
        return (ey * 12 + em) - (sy * 12 + sm) + 1

    year_ranges = []
    for year in range(start_year, end_year + 1):
        yr_start = max(start_date, f"{year}0101")
        yr_end   = min(end_date,   f"{year}1231")
        year_ranges.append((year, yr_start, yr_end, _months_in_range(yr_start, yr_end)))

    global_total_months = sum(m for _, _, _, m in year_ranges)
    months_offset       = 0   # running total of months completed before current year

    for year, yr_start, yr_end, yr_months in year_ranges:
        yr_log_dir = Path(log_dir) / str(year)
        yr_log_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n{sep}")
        print(f"  Year {year}  ({yr_start} → {yr_end})")
        print(f"  Output → {yr_log_dir}")
        print(f"{sep}\n")

        cmd = base_cmd + [
            "--start-date",          yr_start,
            "--end-date",            yr_end,
            "--log-dir",             str(yr_log_dir),
            "--months-offset",       str(months_offset),
            "--global-total-months", str(global_total_months),
        ]
        result = subprocess.run(cmd)

        months_offset += yr_months   # advance offset for the next year

        if result.returncode != 0:
            print(
                f"\n  [WARNING] Backtest for {year} exited with code "
                f"{result.returncode} — continuing to next year."
            )

    print(f"\n{sep}")
    print(f"  All yearly backtests complete.")
    print(f"  Results saved under {log_dir}/")
    print(f"{sep}\n")


def main() -> None:
    args = _build_parser().parse_args()

    # ── Config file ───────────────────────────────────────────────────────────
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"[ERROR] Config not found: {args.config}")
        sys.exit(1)
    with open(config_path) as fh:
        config = yaml.safe_load(fh)

    ibkr_cfg     = config.get("ibkr",     {})
    backtest_cfg = config.get("backtest", {})

    # ── Dates ─────────────────────────────────────────────────────────────────
    today      = datetime.now()
    end_date   = args.end_date   or today.strftime("%Y%m%d")
    start_date = args.start_date or (today - timedelta(days=30)).strftime("%Y%m%d")

    if start_date > end_date:
        print(
            f"[ERROR] start-date ({start_date}) must be before end-date ({end_date}).\n"
            f"        Did you swap the dates?"
        )
        sys.exit(1)

    # ── Yearly mode ───────────────────────────────────────────────────────────
    # When --yearly is set we split the date range into individual calendar
    # years, run run_backtest.py once per year (without --yearly to avoid
    # recursion), and save each year's output files into <log-dir>/<year>/.
    if args.yearly:
        _run_yearly(sys.argv, start_date, end_date, args.log_dir)
        return

    # ── Tickers ───────────────────────────────────────────────────────────────
    # Strip commas/whitespace so both "AAPL NVDA" and "AAPL, NVDA," work.
    _raw_tickers = (
        list(dict.fromkeys(s.strip(",").strip().upper() for s in args.symbols
                           if s.strip(",").strip()))
        if args.symbols
        else list(VOLATILE_MEGACAP_20)
    )
    tickers: List[str] = (
        _raw_tickers[:args.max_tickers] if args.max_tickers is not None else _raw_tickers
    )

    request_delay: float = (
        args.request_delay
        if args.request_delay is not None
        else backtest_cfg.get("request_delay_seconds", 15.0)
    )

    portfolio_value = args.psize

    # --delay N  → no entries until N minutes after 9:30 ET market open.
    # delay=0  → entries allowed from 9:30 ET (first bar)
    # delay=60 → entries allowed from 10:30 ET (default, skips first hour)
    _open_minutes   = 9 * 60 + 30          # 9:30 ET in minutes-since-midnight
    _total_minutes  = _open_minutes + args.delay
    no_entry_before = dtime(_total_minutes // 60, _total_minutes % 60)

    # Resolve which strategies to run.
    # --strategy confluence → long-only Extreme Bullish Confluence
    # --strategy bearish    → short-only Extreme Bearish Confluence
    # (omitted)            → all four hard-coded strategies
    strategies: list[str] = (
        args.strategy
        if args.strategy is not None
        else ["confluence", "bearish", "bullish_consolidation", "bearish_consolidation"]
    )

    # Load CCS configuration files when the CCS strategy is requested.
    ccs_configs: list[dict] = []
    if "CCS" in strategies:
        if not args.ccs_conf:
            print("[ERROR] --strategy CCS requires at least one --ccs-conf path.")
            sys.exit(1)
        for conf_path in args.ccs_conf:
            p = Path(conf_path)
            if not p.exists():
                print(f"[ERROR] CCS config not found: {conf_path}")
                sys.exit(1)
            with open(p) as fh:
                ccs_configs.append(json.load(fh))
            print(f"  CCS config loaded: {conf_path}")

    # Load PatternEngine configuration files when the pattern_engine strategy is requested.
    pattern_configs: list[dict] = []
    if "pattern_engine" in strategies:
        if not args.pattern_conf:
            print("[ERROR] --strategy pattern_engine requires at least one --pattern-conf path.")
            sys.exit(1)
        for conf_path in args.pattern_conf:
            p = Path(conf_path)
            if not p.exists():
                print(f"[ERROR] pattern_engine config not found: {conf_path}")
                sys.exit(1)
            with open(p) as fh:
                pattern_configs.append(json.load(fh))
            print(f"  PatternEngine config loaded: {conf_path}")

    # ── TradeLogger (sets up log file + TSV journal) ──────────────────────────
    trade_logger = TradeLogger(
        log_dir                 = args.log_dir,
        log_level               = getattr(logging, args.log_level),
        initial_portfolio_value = portfolio_value,
        run_label               = args.run_label,
    )
    trade_logger.setup()

    # ── Trading-decisions log (separate file, independent of --log-level) ────
    if args.log_trading_decisions:
        from src.core.trading_decisions_logger import configure as _td_configure
        _label = f"{args.run_label}_" if args.run_label else ""
        _td_path = Path(args.log_dir) / f"trading_decisions_{_label}{trade_logger.session_ts}.log"
        _td_configure(_td_path)
        print(f"  Trading decisions log: {_td_path}")

    # Apply ibapi log suppression after TradeLogger.setup() has called basicConfig.
    _ibkr_level = getattr(logging, args.ibkr_log_level.upper(), logging.WARNING)
    for _ibapi_name in (
        "ibapi.client", "ibapi.wrapper", "ibapi.decoder",
        "ibapi.connection", "ibapi.reader", "ibapi.comm", "ibapi.utils",
    ):
        logging.getLogger(_ibapi_name).setLevel(_ibkr_level)

    # Resolve risk mode.
    # --risk-pct: dynamic — each trade risks risk_pct% of the portfolio value
    #             at the moment the trade opens (compounding / drawdown aware).
    # --risk:     fixed dollar amount for every trade regardless of P&L.
    # Neither:    default $100 fixed.
    risk_pct: Optional[float] = args.risk_pct   # None when not supplied
    if risk_pct is not None:
        # Compute starting risk only for display purposes; the backtester will
        # recompute it dynamically at each trade entry using current_portfolio.
        risk_per_trade = portfolio_value * (risk_pct / 100.0)
    else:
        risk_per_trade = args.risk if args.risk is not None else 100.0

    buying_power    = 4.0 * portfolio_value

    # ── Header ────────────────────────────────────────────────────────────────
    sep = "=" * 60
    _strat_label = ", ".join(strategies) if strategies else "all"
    print(sep)
    print(f"  Backtest — {_strat_label}")
    print(sep)
    print(f"  Period      : {start_date} → {end_date}")
    print(f"  Tickers     : {', '.join(tickers)}")
    print(f"  Strategies  : {', '.join(strategies)}")
    print(f"  Parameters  : Daily≥4  1H≥4  15m≥4  SPY≥3  (per-strategy defaults)")
    print(f"  Entry window: {no_entry_before.strftime('%H:%M')} – 15:30 ET  (--delay {args.delay}m after open)")
    print(f"  Req delay   : {request_delay}s between IBKR requests")
    print(sep)
    risk_label = (
        f"${risk_per_trade:,.2f}  ({args.risk_pct}% of portfolio, dynamic)"
        if args.risk_pct is not None
        else f"${risk_per_trade:,.2f}"
    )
    print(f"  Portfolio   : ${portfolio_value:,.0f}  (4× margin = ${buying_power:,.0f} buying power)")
    print(f"  Risk/trade  : {risk_label}")
    print(f"  Max notional: ${0.8 * portfolio_value:,.0f} per position at start  (80% of portfolio, dynamic)")
    print(f"  Max concurrent positions: 4")
    print(f"  Min SL distance: $0.20 per share")
    print(sep)

    # ── Decide whether 5m bars are needed for this run ────────────────────────
    # Hoisted above the connect block so the offline-cache check can include
    # 5m coverage when relevant.  confluence_5m and CCS always need 5m;
    # pattern_engine needs it only when an enabled detector targets "5 mins".
    _pattern_engine_needs_5m = (
        "pattern_engine" in strategies
        and any(
            spec.get("enabled", True) and spec.get("timeframe") == "5 mins"
            for cfg in (pattern_configs or [])
            for spec in cfg.get("patterns", [])
        )
    )
    _load_5m = (
        "confluence_5m" in strategies
        or "CCS" in strategies
        or _pattern_engine_needs_5m
    )

    # ── Connect to IBKR (skipped when BarCache fully covers the request) ──────
    cache_dir: Optional[str] = backtest_cfg.get("bar_cache_dir", None)
    offline_ok = bool(cache_dir) and _backtest_data_fully_cached(
        cache_dir, tickers, start_date, end_date, needs_5m=_load_5m,
    )

    connector: Optional[IBKRConnector] = None
    if offline_ok:
        print(
            "\n  Cache HIT for every requested ticker/timeframe — "
            "skipping IBKR connection."
        )
    else:
        connector = IBKRConnector(
            host      = ibkr_cfg.get("host",      "127.0.0.1"),
            port      = ibkr_cfg.get("port",      4002),
            client_id = ibkr_cfg.get("client_id", 1),
        )
        print(f"\n  Connecting to IBKR {ibkr_cfg.get('host','127.0.0.1')}:{ibkr_cfg.get('port',4002)} …")
        if not connector.connect_and_run(timeout=30):
            print(
                "\n  [ERROR] Could not connect to IBKR.\n"
                "  Verify TWS/Gateway is running with API enabled.\n"
            )
            sys.exit(1)

        time.sleep(2)

    # ── Progress reporter (web-UI polling, optional) ──────────────────────────
    # When --progress-file is set, a ProgressReporter writes JSON to that path
    # so the Streamlit UI can display native st.progress() bars.
    # When not set (console use), reporter is None and nothing extra happens.
    reporter: Optional[ProgressReporter] = (
        ProgressReporter(
            args.progress_file,
            months_offset       = args.months_offset,
            global_total_months = args.global_total_months,
        )
        if args.progress_file
        else None
    )

    try:
        # ── Load all bar data once ────────────────────────────────────────────
        ticker_bars, spy_bars = load_all_data(
            connector          = connector,
            tickers            = tickers,
            start_date         = start_date,
            end_date           = end_date,
            request_delay      = request_delay,
            cache_dir          = cache_dir,
            progress_reporter  = reporter,
        )

        # ── Load VIX daily bars for entry context analytics ─────────────────
        # VIX is fetched directly from IBKR (not BarCache) so it is unavailable
        # in offline mode — VIX_LEVEL will be empty for this run, which the
        # downstream analytics already tolerates.
        if connector is None:
            vix_bars = []
            print("  VIX: skipped (offline mode — VIX_LEVEL will be empty)")
        else:
            print("  Loading VIX daily bars for entry context…")
            try:
                _daily_start = (
                    datetime.strptime(start_date, "%Y%m%d") - timedelta(days=310)
                ).strftime("%Y%m%d")
                _end_dt_str = datetime.strptime(end_date, "%Y%m%d").strftime("%Y%m%d %H:%M:%S")
                _total_days = (
                    datetime.strptime(end_date, "%Y%m%d")
                    - datetime.strptime(_daily_start, "%Y%m%d")
                ).days + 10
                _vix_duration = (
                    f"{-(-_total_days // 365)} Y" if _total_days > 365
                    else f"{_total_days} D"
                )
                vix_bars = connector.fetch_index_bars(
                    symbol       = "VIX",
                    end_datetime = _end_dt_str,
                    duration     = _vix_duration,
                    bar_size     = "1 day",
                )
                print(f"  VIX: {len(vix_bars)} daily bars loaded")
            except Exception as exc:
                logger.warning(f"Could not load VIX data — VIX_LEVEL will be empty: {exc}")
                vix_bars = []
                print(f"  VIX: unavailable ({exc})")

        # ── Load 5m bars when the strategy stack needs them ───────────────────
        # 5m bars are not included in load_all_data() (which is shared with
        # run_sweep.py).  We load them here separately and inject them into
        # the ticker_bars dict under the "5m" key.
        # The 5m start is extended back by _5M_WARMUP_DAYS so that MACD and
        # other indicators have enough history to be non-NaN from the very
        # first bar of the simulation period.
        if _load_5m:
            from src.core.bar_cache import BarCache as _BarCache
            from src.data.historical_bar_feed import HistoricalBarFeed as _HBF
            _5m_warmup_start = (
                datetime.strptime(start_date, "%Y%m%d") - timedelta(days=_5M_WARMUP_DAYS)
            ).strftime("%Y%m%d")
            _cache_5m: Optional[_BarCache] = (
                _BarCache(cache_dir=cache_dir, connector=connector,
                          request_delay=request_delay)
                if cache_dir else None
            )
            print()
            print("=" * 60)
            print("  Loading 5m bar data…")
            print("=" * 60)
            _5m_total = len(tickers)
            _5m_done  = 0
            if reporter is not None:
                reporter.update("loading", "5m bars", _5m_done, _5m_total)
            for _tk in tickers:
                print(f"  [{_5m_done + 1}/{_5m_total}] {_tk} 5m")
                if reporter is not None:
                    reporter.update("loading", f"{_tk} 5m", _5m_done, _5m_total)
                if _cache_5m is not None:
                    _bars_5m = _cache_5m.load(_tk, "5 mins", _5m_warmup_start, end_date)
                else:
                    import time as _time
                    _time.sleep(request_delay)
                    _feed = _HBF(
                        connector  = connector,
                        symbol     = _tk,
                        start_date = _5m_warmup_start,
                        end_date   = end_date,
                        bar_size   = "5 mins",
                    )
                    _feed.load()
                    _bars_5m = list(_feed)
                ticker_bars[_tk]["5m"] = _bars_5m
                logger.info("%s: %d 5m bars", _tk, len(_bars_5m))
                _5m_done += 1
                if reporter is not None:
                    reporter.update("loading", f"{_tk} 5m ✓", _5m_done, _5m_total)

        # ── Run unified multi-ticker simulation ───────────────────────────────
        # Filters any tickers with missing 15m bars before passing to sim.
        print()
        print(sep)
        print("  Running simulation…")
        print(sep)

        # A ticker is valid when it has at least one trigger-layer feed:
        # 15m for all strategies except confluence_5m, or 5m for confluence_5m.
        # pattern_engine needs 5m only when its config requested it
        # (`_pattern_engine_needs_5m` derived from the pattern specs above).
        _needs_15m = any(s != "confluence_5m" for s in strategies)
        _needs_5m  = (
            "confluence_5m" in strategies
            or "CCS" in strategies
            or _pattern_engine_needs_5m
        )
        valid_bars = {
            ticker: ticker_bars[ticker]
            for ticker in tickers
            if (
                (not _needs_15m or ticker_bars.get(ticker, {}).get("15m"))
                and
                (not _needs_5m  or ticker_bars.get(ticker, {}).get("5m"))
            )
        }
        skipped = [t for t in tickers if t not in valid_bars]
        for t in skipped:
            _missing = []
            if _needs_15m and not ticker_bars.get(t, {}).get("15m"):
                _missing.append("15m")
            if _needs_5m and not ticker_bars.get(t, {}).get("5m"):
                _missing.append("5m")
            _reason = " + ".join(_missing) if _missing else "bars"
            logger.warning(f"{t}: no {_reason} bars — skipping")
            print(f"  {t:<8}  no {_reason} bars — skipped")

        # ── Precompute indicators for all tickers (one-shot vectorised pass) ──
        _t0_ind = time.perf_counter()
        indicator_store = PrecomputedIndicatorStore()
        indicator_store.set_spy_daily(
            IndicatorPrecomputer.precompute_spy_daily(spy_bars))
        for _tk, _bd in valid_bars.items():
            if _bd.get("daily"):
                indicator_store.add(_tk, "daily",
                    IndicatorPrecomputer.precompute_daily(_bd["daily"]))
            if _bd.get("1h"):
                indicator_store.add(_tk, "1h",
                    IndicatorPrecomputer.precompute_1h(_bd["1h"]))
            if _bd.get("15m"):
                indicator_store.add(_tk, "15m",
                    IndicatorPrecomputer.precompute_15m(_bd["15m"]))
            if _bd.get("5m"):
                indicator_store.add(_tk, "5m",
                    IndicatorPrecomputer.precompute_5m(_bd["5m"]))
        # ── CCS precomputation (config-driven indicators + session VWAP) ────
        if "CCS" in strategies and ccs_configs:
            ccs_specs = scan_ccs_configs(ccs_configs)
            for _tk, _bd in valid_bars.items():
                for tf_key in ["daily", "1h", "15m", "5m"]:
                    if _bd.get(tf_key) and tf_key in ccs_specs:
                        ccs_df = IndicatorPrecomputer.precompute_ccs(
                            _bd[tf_key], ccs_specs[tf_key])
                        # Merge CCS columns into existing store DataFrame.
                        existing = indicator_store._data.get(_tk, {}).get(tf_key)
                        if existing is not None:
                            for col in ccs_df.columns:
                                if col not in existing.columns:
                                    existing[col] = ccs_df[col].values
                        else:
                            indicator_store.add(_tk, tf_key, ccs_df)
                # Precompute session VWAP for 5m bars.
                if _bd.get("5m"):
                    vwap_series = IndicatorPrecomputer.precompute_session_vwap(
                        _bd["5m"])
                    tf_df = indicator_store._data.get(_tk, {}).get("5m")
                    if tf_df is not None:
                        tf_df["vwap"] = vwap_series.values
            logger.info("CCS indicators precomputed for %d timeframes", len(ccs_specs))

        _dt_ind = time.perf_counter() - _t0_ind
        print(f"  Indicators precomputed in {_dt_ind:.1f}s")
        logger.info("Indicator precomputation: %.1fs\n%s", _dt_ind, indicator_store.summary())

        _engine_kwargs  = {**STEP4_ENGINE_KWARGS, "confluence_step5": args.confluence_step5}
        _bearish_kwargs = {"confluence_step5": args.confluence_step5}
        _m5_kwargs      = {**STEP4_5M_ENGINE_KWARGS, "confluence_step5": args.confluence_step5}

        all_trades: List[Trade] = Backtester.simulate_multi_ticker(
            ticker_bars        = valid_bars,
            spy_bars           = spy_bars,
            strategies         = strategies,
            engine_kwargs      = _engine_kwargs,
            m5_kwargs          = _m5_kwargs,
            bearish_kwargs     = _bearish_kwargs,
            ccs_configs        = ccs_configs or None,
            pattern_configs    = pattern_configs or None,
            portfolio_value    = portfolio_value,
            risk_per_trade     = risk_per_trade,
            risk_pct           = risk_pct,
            max_concurrent     = args.max_positions,
            max_notional_usd   = args.max_position_usd,
            min_risk_per_share = 0.20,
            trade_logger       = trade_logger,
            no_entry_before       = no_entry_before,
            simulation_start_date = datetime.strptime(start_date, "%Y%m%d").date(),
            progress_reporter     = reporter,
            indicator_store       = indicator_store,
            vix_bars            = vix_bars,
            vix_high_multiplier = args.vix_high_multiplier,
            track_scores        = args.log_trading_decisions,
        )

        # ── Per-ticker trade count summary ────────────────────────────────────
        ticker_counts = Counter(
            t.ticker for t in all_trades if t.action != TradeAction.EXPIRED
        )
        for ticker in tickers:
            count = ticker_counts.get(ticker, 0)
            print(f"  {ticker:<8}  {count} trade(s)" if count else f"  {ticker:<8}  no trades")

        # ── Daily P&L breakdown ───────────────────────────────────────────────
        trade_logger.log_daily_pnl(all_trades)

        # ── Final summary ─────────────────────────────────────────────────────
        result = _build_result(all_trades, start_date, end_date, len(tickers))
        trade_logger.log_backtest_summary(result, all_trades)

        # ── Console summary (always shown regardless of log level) ────────────
        closed  = [t for t in all_trades if t.action != TradeAction.EXPIRED]
        winners = [t for t in closed if t.pnl is not None and t.pnl > 0]
        losers  = [t for t in closed if t.pnl is not None and t.pnl <= 0]
        gross_p = sum(t.pnl for t in winners if t.pnl is not None)
        gross_l = sum(t.pnl for t in losers  if t.pnl is not None)
        net_pnl = gross_p + gross_l
        win_pct = (len(winners) / len(closed) * 100) if closed else 0.0
        pf      = abs(gross_p / gross_l) if gross_l else (float("inf") if gross_p else 0.0)
        pf_str  = f"{pf:.2f}" if pf != float("inf") else "∞"

        print()
        print(sep)
        print("  RESULTS")
        print(sep)
        print(f"  Total trades    : {len(closed)}")
        print(f"  Winning trades  : {len(winners)}  ({win_pct:.1f}%)")
        print(f"  Losing trades   : {len(losers)}")
        print(f"  Gross profit    : ${gross_p:>+10.2f}")
        print(f"  Gross loss      : ${gross_l:>+10.2f}")
        print(f"  Net P&L         : ${net_pnl:>+10.2f}")
        print(f"  Profit factor   : {pf_str}")
        print(sep)
        if trade_logger._trade_path:
            print(f"  Trade log       : {trade_logger._trade_path}")

        # ── Auto-generate analytics TSV ───────────────────────────────────────
        if trade_logger._trade_path and Path(trade_logger._trade_path).exists():
            analytics_stats = parse_tsv(Path(trade_logger._trade_path))
            print_report(analytics_stats, sort_by="pnl")
            analytics_path = Path(trade_logger._trade_path).with_name(
                Path(trade_logger._trade_path).stem + "_analytics.tsv"
            )
            write_tsv_report(analytics_stats, sort_by="pnl", out_path=analytics_path)
            print(f"  Analytics TSV   : {analytics_path}")

        print()

    except KeyboardInterrupt:
        print("\n  Interrupted by user (Ctrl-C)")

    except Exception as exc:
        logger.exception(f"Backtest aborted: {exc}")
        raise

    finally:
        trade_logger.close()
        if connector is not None:
            connector.safe_disconnect()
            print("  IBKR disconnected.")


if __name__ == "__main__":
    main()
