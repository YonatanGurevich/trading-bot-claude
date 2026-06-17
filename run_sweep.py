"""
run_sweep.py — Parameter sweep over the Extreme Bullish Confluence strategy.

Runs 7 progressively stricter configurations of the strategy by varying
the minimum number of conditions required in each of the four layers:

  Step 1 — minimal : Daily≥1  1H≥1  15m≥1  SPY≥1
  Step 2            : Daily≥2  1H≥2  15m≥2  SPY≥2
  Step 3            : Daily≥3  1H≥3  15m≥3  SPY≥3
  Step 4            : Daily≥4  1H≥4  15m≥4  SPY≥3  (SPY maxes at 3)
  Step 5            : Daily≥5  1H≥5  15m≥5  SPY≥3
  Step 6            : Daily≥5  1H≥6  15m≥6  SPY≥3  (Daily maxes at 5)
  Step 7 — full     : Daily≥5  1H≥6  15m≥7  SPY≥3  (all conditions required)

Bar data is fetched from IBKR only once, then reused across all 7 runs —
this avoids repeated IBKR pacing delays and keeps total run time reasonable.

Usage:
    python run_sweep.py --start-date 20250101 --end-date 20250228
    python run_sweep.py --start-date 20250101 --end-date 20250228 --symbols AAPL NVDA
    python run_sweep.py --start-date 20250101 --end-date 20250228 --log-level DEBUG
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type
from zoneinfo import ZoneInfo

_UTC_ZI = ZoneInfo("UTC")

import yaml
from src.backtest.backtester import (
    Backtester, _DAILY_WARMUP_DAYS, _1H_WARMUP_DAYS, _15M_WARMUP_DAYS, _SPY_TICKER,
)
from src.core.bar_cache import BarCache
from src.data.bar_builder import aggregate_session_1h_from_15m
from src.strategy.bearish_confluence_engine import BearishConfluenceEngine
from src.strategy.higher_lows_consolidation_breakout import HigherLowsConsolidationBreakout
from src.data.historical_bar_feed import HistoricalBarFeed
from src.execution.ibkr_connector import IBKRConnector
from src.strategy.lower_highs_consolidation_breakdown import LowerHighsConsolidationBreakdown
from src.data.market_scanner import MarketScanner, VOLATILE_MEGACAP_20
from src.core.models import Bar, Trade, TradeAction
from src.backtest.progress_reporter import ProgressReporter
from src.strategy.base import StrategyBase
from src.strategy.strategy_engine import StrategyEngine
from src.core.indicator_precomputer import IndicatorPrecomputer, PrecomputedIndicatorStore
from src.core.trade_logger import TradeLogger

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Cost simulation constants  (must match dashboard.py defaults)
# ─────────────────────────────────────────────────────────────────────────────

# Flat round-trip commission: $5 buy + $5 sell = $10 per trade.
_COMMISSION_PER_TRADE: float = 10.0

# Short-term capital gains tax rate.
# Day trading profits are always short-term (held < 1 year) and taxed as
# ordinary income.  25% is a representative middle-bracket US federal rate.
# Tax is applied per calendar month: only months with a net gain are taxed;
# losing months contribute $0 (conservative, matching dashboard.py behaviour).
_TAX_RATE: float = 0.25


# ─────────────────────────────────────────────────────────────────────────────
# Strategy → engine class mapping
#
# All four strategies share the same layer structure (Daily=5, 1H=6, 15m=7,
# SPY=3) so the same 7-step sweep config applies to each one.  The only
# difference is which engine class is instantiated per ticker.
# ─────────────────────────────────────────────────────────────────────────────

STRATEGY_ENGINE_MAP: Dict[str, Type[StrategyBase]] = {
    "confluence":           StrategyEngine,
    "bearish":              BearishConfluenceEngine,
    "bullish_consolidation": HigherLowsConsolidationBreakout,
    "bearish_consolidation": LowerHighsConsolidationBreakdown,
}


# ─────────────────────────────────────────────────────────────────────────────
# Sweep configurations
# Each step increments the minimum required conditions per layer.
# Layer maxima: daily=5, 1h=6, 15m=7, spy=3
# ─────────────────────────────────────────────────────────────────────────────

SWEEP_CONFIGS: List[dict] = [
    dict(step=1, label="Step 1 — minimal",
         min_daily=1, min_1h=1, min_15m=1, min_spy=1),
    dict(step=2, label="Step 2",
         min_daily=2, min_1h=2, min_15m=2, min_spy=2),
    dict(step=3, label="Step 3",
         min_daily=3, min_1h=3, min_15m=3, min_spy=3),
    dict(step=4, label="Step 4",
         min_daily=4, min_1h=4, min_15m=4, min_spy=3),
    dict(step=5, label="Step 5",
         min_daily=5, min_1h=5, min_15m=5, min_spy=3),
    dict(step=6, label="Step 6",
         min_daily=5, min_1h=6, min_15m=6, min_spy=3),
    dict(step=7, label="Step 7 — full",
         min_daily=5, min_1h=6, min_15m=7, min_spy=3),
]


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def _load_bars(
    connector:     IBKRConnector,
    symbol:        str,
    start_date:    str,
    end_date:      str,
    bar_size:      str,
    request_delay: float,
) -> List[Bar]:
    """Load historical bars from IBKR and return them as a list."""
    time.sleep(request_delay)
    feed = HistoricalBarFeed(
        connector  = connector,
        symbol     = symbol,
        start_date = start_date,
        end_date   = end_date,
        bar_size   = bar_size,
    )
    feed.load()
    return list(feed)


def load_all_data(
    connector:         IBKRConnector,
    tickers:           List[str],
    start_date:        str,
    end_date:          str,
    request_delay:     float,
    cache_dir:         Optional[str]         = None,
    progress_reporter: Optional[ProgressReporter] = None,
) -> Tuple[Dict[str, Dict[str, List[Bar]]], List[Bar]]:
    """
    Load all required bar data for every ticker plus SPY.

    For each ticker, three timeframe feeds are loaded:
      • daily  — extended start (SMA200 warmup)
      • 1hour  — extended start (EMA50 warmup)
      • 15mins — extended start (MACD/indicator warmup, _15M_WARMUP_DAYS before start_date)

    When *cache_dir* is provided, bars are served from a Parquet disk cache
    (see :class:`~src.bar_cache.BarCache`).  Only periods missing from the
    cache trigger an IBKR request; everything else loads from disk instantly.
    This makes multi-year backtests practical: the first run is slow, every
    subsequent run is near-instant for already-cached periods.

    When *cache_dir* is ``None``, all data is fetched live from IBKR (original
    behaviour, useful for testing or when caching is explicitly disabled).

    When *progress_reporter* is provided, each feed-load step also writes a
    JSON progress record to disk so a web UI can poll and display native
    progress bars alongside the plain-text console output.

    Returns:
        (ticker_bars, spy_bars) where:
          ticker_bars  — dict keyed by ticker → {"daily", "1h", "15m"}: List[Bar]
          spy_bars     — list of SPY daily bars
    """
    start_dt     = datetime.strptime(start_date, "%Y%m%d")
    daily_start  = (start_dt - timedelta(days=_DAILY_WARMUP_DAYS)).strftime("%Y%m%d")
    h1_start     = (start_dt - timedelta(days=_1H_WARMUP_DAYS)).strftime("%Y%m%d")
    m15_start    = (start_dt - timedelta(days=_15M_WARMUP_DAYS)).strftime("%Y%m%d")

    # Build a BarCache when a cache directory is configured.
    cache: Optional[BarCache] = (
        BarCache(cache_dir=cache_dir, connector=connector,
                 request_delay=request_delay)
        if cache_dir
        else None
    )

    def _fetch(symbol: str, bar_size: str, s_date: str, e_date: str) -> List[Bar]:
        """Route a single request through the cache (or direct IBKR if no cache)."""
        if cache is not None:
            return cache.load(symbol, bar_size, s_date, e_date)
        return _load_bars(connector, symbol, s_date, e_date, bar_size, request_delay)

    ticker_bars: Dict[str, Dict[str, List[Bar]]] = {}
    total_steps  = len(tickers) * 3 + 1   # 3 feeds per ticker + SPY
    _done        = 0                       # steps completed so far (for reporter)

    cache_label = f"cache: {cache_dir}" if cache else "IBKR (no cache)"
    print()
    print("=" * 60)
    print(f"  Loading bar data  [{cache_label}]")
    print("=" * 60)

    if progress_reporter is not None:
        progress_reporter.clear()

    # ── SPY daily (market bias filter) ────────────────────────────────────────
    print(f"  [{_done + 1}/{total_steps}] SPY daily")
    if progress_reporter is not None:
        progress_reporter.update("loading", "SPY daily", _done, total_steps)
    spy_bars = _fetch(_SPY_TICKER, "1 day", daily_start, end_date)
    _done += 1
    if progress_reporter is not None:
        progress_reporter.update("loading", "SPY daily ✓", _done, total_steps)
    logger.info(f"SPY: {len(spy_bars)} daily bars")

    # ── Per-ticker feeds ──────────────────────────────────────────────────────
    for ticker in tickers:
        ticker_bars[ticker] = {}

        print(f"  [{_done + 1}/{total_steps}] {ticker} daily")
        if progress_reporter is not None:
            progress_reporter.update("loading", f"{ticker} daily", _done, total_steps)
        bars_d = _fetch(ticker, "1 day",    daily_start, end_date)
        ticker_bars[ticker]["daily"] = bars_d
        _done += 1

        print(f"  [{_done + 1}/{total_steps}] {ticker} 1H")
        if progress_reporter is not None:
            progress_reporter.update("loading", f"{ticker} 1H", _done, total_steps)
        # IBKR clock-aligned 1H bars (partial 09:30, then 10:00, 11:00, …).
        # Used only as pre-simulation warmup — same source live warmup uses.
        bars_h_clock = _fetch(ticker, "1 hour",   h1_start,    end_date)
        _done += 1

        print(f"  [{_done + 1}/{total_steps}] {ticker} 15m")
        if progress_reporter is not None:
            progress_reporter.update("loading", f"{ticker} 15m", _done, total_steps)
        bars_m = _fetch(ticker, "15 mins",  m15_start,   end_date)
        ticker_bars[ticker]["15m"] = bars_m
        _done += 1

        # ── Hybrid 1H series: clock-aligned warmup + session-aligned sim ──
        # Mirrors live behaviour (warmup_manager loads clock-aligned cache bars
        # up to yesterday, then H1Accumulator builds session-aligned bars at
        # 10:30/11:30/… during the live session).
        # For every simulation day we discard IBKR 1H bars and rebuild from
        # 15m using the same alignment as H1Accumulator, so backtest and live
        # evaluate identical 1H bars on the simulation day.
        sim_start_ts = start_dt.replace(tzinfo=_UTC_ZI)  # midnight UTC on start_date
        bars_h_warmup = [b for b in bars_h_clock
                         if b.timestamp.replace(tzinfo=_UTC_ZI) < sim_start_ts]
        bars_m_sim = [b for b in bars_m
                      if b.timestamp.replace(tzinfo=_UTC_ZI) >= sim_start_ts]
        bars_h_session = aggregate_session_1h_from_15m(bars_m_sim)
        ticker_bars[ticker]["1h"] = bars_h_warmup + bars_h_session

        logger.info(
            f"{ticker}: "
            f"{len(bars_d)} daily / {len(ticker_bars[ticker]['1h'])} 1H "
            f"({len(bars_h_warmup)} clock warmup + {len(bars_h_session)} session sim) "
            f"/ {len(bars_m)} 15m bars"
        )

    if progress_reporter is not None:
        progress_reporter.update("loading", "Done", total_steps, total_steps)

    return ticker_bars, spy_bars


# ─────────────────────────────────────────────────────────────────────────────
# Sweep runner
# ─────────────────────────────────────────────────────────────────────────────

def _round_trip_commission(_: Trade) -> float:
    """Flat round-trip commission per trade: $5 buy + $5 sell = $10."""
    return _COMMISSION_PER_TRADE


def _trades_summary(trades: List[Trade]) -> dict:
    """Compute aggregate statistics from a list of trades, including after-cost figures."""
    closed = [t for t in trades if t.action != TradeAction.EXPIRED]
    wins   = [t for t in closed if t.pnl is not None and t.pnl > 0]
    losses = [t for t in closed if t.pnl is not None and t.pnl <= 0]

    gross_profit = sum(t.pnl for t in wins   if t.pnl is not None)
    gross_loss   = sum(t.pnl for t in losses if t.pnl is not None)
    net_pnl      = gross_profit + gross_loss

    win_rate = (len(wins) / len(closed) * 100) if closed else 0.0

    if gross_loss == 0:
        profit_factor = float("inf") if gross_profit > 0 else 0.0
    else:
        profit_factor = abs(gross_profit / gross_loss)

    # ── After-cost calculations ────────────────────────────────────────────────
    # Commission: flat $10 per trade, deducted from every closed trade.
    total_commission   = sum(_round_trip_commission(t) for t in closed)
    net_pnl_after_comm = net_pnl - total_commission

    # Tax: group after-commission P&L by calendar month; tax only on months
    # with a net gain (losing months = $0 tax, matching dashboard.py logic).
    # Trade.entry_time is a naive UTC datetime — month grouping is still valid
    # for tax purposes since all trades are same-day (intraday).
    from collections import defaultdict
    _monthly: dict = defaultdict(float)
    for t in closed:
        if t.pnl is not None:
            month_key = (t.entry_time.year, t.entry_time.month)
            _monthly[month_key] += t.pnl - _round_trip_commission(t)
    tax_owed          = sum(v * _TAX_RATE for v in _monthly.values() if v > 0)
    net_pnl_after_tax = net_pnl_after_comm - tax_owed

    # Effective profit factor after commission (recalculate with adjusted P&Ls).
    # Spread the total commission proportionally: each trade absorbs its share.
    adj_gross_profit = sum(
        t.pnl - _round_trip_commission(t)
        for t in wins if t.pnl is not None
    )
    adj_gross_loss = sum(
        t.pnl - _round_trip_commission(t)
        for t in losses if t.pnl is not None
    )
    if adj_gross_loss >= 0:
        eff_pf = float("inf") if adj_gross_profit > 0 else 0.0
    else:
        eff_pf = abs(adj_gross_profit / adj_gross_loss) if adj_gross_profit > 0 else 0.0

    return dict(
        total            = len(closed),
        wins             = len(wins),
        losses           = len(losses),
        win_pct          = win_rate,
        net_pnl          = net_pnl,
        pf               = profit_factor,
        commission       = total_commission,
        net_after_comm   = net_pnl_after_comm,
        tax              = tax_owed,
        net_after_tax    = net_pnl_after_tax,
        eff_pf           = eff_pf,
    )


def run_sweep(
    tickers:           List[str],
    ticker_bars:       Dict[str, Dict[str, List[Bar]]],
    spy_bars:          List[Bar],
    portfolio_value:   float                  = 100_000.0,
    risk_per_trade:    float                  = 100.0,
    engine_class:      type                   = StrategyEngine,
    strategy_name:     str                    = "confluence",
    out_dir:           Optional[Path]         = None,
    run_ts:            Optional[str]          = None,
    progress_reporter: Optional[ProgressReporter] = None,
    indicator_store:   Optional[Any]          = None,
) -> List[Tuple[dict, dict]]:
    """
    Iterate over all sweep configurations and simulate each one.

    No IBKR calls are made here — all data comes from the pre-loaded cache.

    Args:
        portfolio_value: Used to compute max_notional_per_trade = 0.8 × portfolio.
        risk_per_trade:  Dollar amount risked per trade for position sizing.
        engine_class:    Strategy engine class to use for every ticker simulation.
        strategy_name:   Short name used in output filenames (e.g. "confluence").
        out_dir:         Directory to write per-config trades TSV files.  When
                         None, TSV files are not written.
        run_ts:          Timestamp string for output filenames (shared with the
                         sweep summary .txt so all files sort together).

    Returns:
        List of (config_dict, summary_dict) pairs, one per configuration.
    """
    max_notional  = 0.8 * portfolio_value
    results:       List[Tuple[dict, dict]] = []
    total_configs  = len(SWEEP_CONFIGS)

    print()
    print("=" * 60)
    print(f"  Running parameter sweep — {strategy_name}  ({total_configs} configurations)")
    print("=" * 60)

    for cfg_idx, cfg in enumerate(SWEEP_CONFIGS):
        if progress_reporter is not None:
            progress_reporter.update(
                "simulating", cfg["label"], cfg_idx, total_configs
            )

        engine_kwargs = dict(
            min_daily_score = cfg["min_daily"],
            min_1h_score    = cfg["min_1h"],
            min_15m_score   = cfg["min_15m"],
            min_spy_score   = cfg["min_spy"],
        )

        all_trades: List[Trade] = []
        for ticker in tickers:
            bars = ticker_bars.get(ticker, {})
            if not bars.get("15m"):
                logger.warning(f"[SWEEP] {ticker}: no 15m bars in cache — skipping")
                continue
            try:
                trades = Backtester.simulate_from_bars(
                    ticker              = ticker,
                    bars_daily          = bars.get("daily", []),
                    bars_1h             = bars.get("1h",    []),
                    bars_15m            = bars["15m"],
                    spy_bars            = spy_bars,
                    engine_kwargs       = engine_kwargs,
                    risk_per_trade      = risk_per_trade,
                    max_notional        = max_notional,
                    min_risk_per_share  = 0.20,
                    engine_class        = engine_class,
                    indicator_store     = indicator_store,
                )
                all_trades.extend(trades)
            except Exception as exc:
                logger.error(
                    f"[SWEEP] {ticker}: simulation error — {exc}", exc_info=True
                )

        summary = _trades_summary(all_trades)
        results.append((cfg, summary))

        # Write per-config trades TSV to the output directory.
        if out_dir is not None and all_trades:
            step_label = f"step{cfg['step']}"
            ts_part    = f"_{run_ts}" if run_ts else ""
            tsv_name   = f"trades_sweep_{strategy_name}_{step_label}{ts_part}.tsv"
            tsv_path   = out_dir / tsv_name
            try:
                TradeLogger.write_trades_tsv(all_trades, tsv_path)
                print(f"  Trades TSV → {tsv_path}")
            except Exception as exc:
                logger.warning(f"[SWEEP] Could not write trades TSV for {cfg['label']}: {exc}")

        if progress_reporter is not None:
            progress_reporter.update(
                "simulating", cfg["label"], cfg_idx + 1, total_configs
            )

        # Live progress line
        pf_str = f"{summary['pf']:.2f}" if summary['pf'] != float("inf") else "∞"
        print(
            f"  {cfg['label']:<22} "
            f"trades={summary['total']:>4}  "
            f"wins={summary['wins']:>3}  "
            f"losses={summary['losses']:>3}  "
            f"win%={summary['win_pct']:>5.1f}%  "
            f"net=${summary['net_pnl']:>+9.2f}  "
            f"PF={pf_str}"
        )

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Summary output
# ─────────────────────────────────────────────────────────────────────────────

def _write_summary(
    results:       List[Tuple[dict, dict]],
    tickers:       List[str],
    start_date:    str,
    end_date:      str,
    log_path:      Path,
    strategy_name: str = "confluence",
) -> None:
    """
    Write the full sweep summary to both stdout and a log file.

    The summary table shows each configuration with its threshold requirements
    and resulting performance statistics.
    """
    lines: List[str] = []

    header = (
        f"PARAMETER SWEEP SUMMARY\n"
        f"Strategy: {strategy_name}\n"
        f"Period  : {start_date} → {end_date}\n"
        f"Tickers : {len(tickers)}  ({', '.join(tickers)})\n"
        f"\n"
        f"Layer condition counts: Daily(max=5)  1H(max=6)  15m(max=7)  SPY(max=3)\n"
    )
    lines.append(header)

    # Column widths
    sep = (
        f"{'─'*24}┼{'─'*7}┼{'─'*6}┼{'─'*6}┼{'─'*5}┼"
        f"{'─'*8}┼{'─'*6}┼{'─'*7}┼{'─'*8}┼{'─'*10}┼{'─'*8}"
    )
    col_header = (
        f"{'Configuration':<24}│"
        f"{'Daily':^7}│"
        f"{'1H':^6}│"
        f"{'15m':^6}│"
        f"{'SPY':^5}│"
        f"{'Trades':^8}│"
        f"{'Wins':^6}│"
        f"{'Losses':^7}│"
        f"{'Win %':^8}│"
        f"{'Net P&L':^10}│"
        f"{'Prof.Fac':^8}"
    )

    lines.append(sep)
    lines.append(col_header)
    lines.append(sep)

    for cfg, s in results:
        pf_str = f"{s['pf']:.2f}" if s["pf"] != float("inf") else "∞"
        row = (
            f"{cfg['label']:<24}│"
            f"{'≥' + str(cfg['min_daily']):^7}│"
            f"{'≥' + str(cfg['min_1h']):^6}│"
            f"{'≥' + str(cfg['min_15m']):^6}│"
            f"{'≥' + str(cfg['min_spy']):^5}│"
            f"{s['total']:^8}│"
            f"{s['wins']:^6}│"
            f"{s['losses']:^7}│"
            f"{s['win_pct']:^7.1f}% │"
            f"${s['net_pnl']:>+8.2f} │"
            f"{pf_str:^8}"
        )
        lines.append(row)

    lines.append(sep)

    # ── After-cost section ─────────────────────────────────────────────────────
    lines.append("")
    lines.append(
        f"After-cost analysis\n"
        f"  Commission : ${_COMMISSION_PER_TRADE:.2f} flat per round-trip ($5 buy + $5 sell)\n"
        f"  Tax rate   : {_TAX_RATE*100:.0f}% on net gains per calendar month (short-term capital gains)"
    )
    lines.append("")

    sep2 = (
        f"{'─'*24}┼{'─'*8}┼{'─'*10}┼{'─'*12}┼{'─'*13}┼{'─'*9}┼{'─'*13}┼{'─'*9}"
    )
    col_header2 = (
        f"{'Configuration':<24}│"
        f"{'Trades':^8}│"
        f"{'Gross P&L':^10}│"
        f"{'Commission':^12}│"
        f"{'After Comm.':^13}│"
        f"{'Tax (25%)':^9}│"
        f"{'After Tax':^13}│"
        f"{'Eff. PF':^9}"
    )
    lines.append(sep2)
    lines.append(col_header2)
    lines.append(sep2)

    for cfg, s in results:
        eff_pf_str = f"{s['eff_pf']:.2f}" if s["eff_pf"] != float("inf") else "∞"
        row2 = (
            f"{cfg['label']:<24}│"
            f"{s['total']:^8}│"
            f"${s['net_pnl']:>+8.2f} │"
            f"${s['commission']:>9.2f}  │"
            f"${s['net_after_comm']:>+10.2f}  │"
            f"${s['tax']:>7.2f} │"
            f"${s['net_after_tax']:>+10.2f}  │"
            f"{eff_pf_str:^9}"
        )
        lines.append(row2)

    lines.append(sep2)

    full_text = "\n".join(lines)

    # Print to stdout
    print()
    print("=" * 60)
    print("  SWEEP COMPLETE — FULL SUMMARY")
    print("=" * 60)
    print()
    print(full_text)
    print()

    # Write to log file
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as fh:
        fh.write(full_text + "\n")
    print(f"  Summary saved → {log_path}")
    print()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog        = "run_sweep",
        description = "Parameter sweep over any of the four trading strategies",
    )
    parser.add_argument("--start-date", metavar="YYYYMMDD", default=None)
    parser.add_argument("--end-date",   metavar="YYYYMMDD", default=None)
    parser.add_argument("--symbols",    metavar="TICKER", nargs="+", default=None,
                        help="Tickers to backtest (default: all 20 from universe)")
    parser.add_argument("--max-tickers", metavar="N", type=int, default=20)
    parser.add_argument("--strategy",
                        choices = list(STRATEGY_ENGINE_MAP.keys()),
                        default = "confluence",
                        help    = "Strategy to sweep (default: confluence). "
                                  "Choices: " + ", ".join(STRATEGY_ENGINE_MAP.keys()))
    parser.add_argument("--config",     metavar="PATH", default="config.yaml")
    parser.add_argument("--log-level",  choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                        default="INFO",
                        help="Log verbosity for application code (default: INFO — shows per-ticker diagnostics)")
    parser.add_argument("--ibkr-log-level", choices=["DEBUG", "INFO", "WARNING"],
                        default="WARNING", dest="ibkr_log_level",
                        help="Log verbosity for ibapi internals (default: WARNING)")
    parser.add_argument("--request-delay", metavar="SECONDS", type=float, default=None)
    parser.add_argument("--psize", metavar="DOLLARS", type=float, default=100_000.0,
                        help="Portfolio starting value for position sizing (default: 100000)")
    parser.add_argument("--risk",  metavar="DOLLARS", type=float, default=None,
                        help="Fixed dollar risk per trade (default: 100, or derived from --risk-pct)")
    parser.add_argument("--risk-pct", metavar="PCT", type=float, default=None,
                        help="Risk per trade as %% of portfolio (e.g. 0.5 = 0.5%%). Overrides --risk.")
    parser.add_argument("--progress-file", metavar="PATH", default=None,
                        help="Path to write live progress JSON (for web UI polling).")
    parser.add_argument("--log-dir", metavar="PATH", default="data/simulation-results",
                        help="Directory for the sweep summary .txt and trades TSV files "
                             "(default: data/simulation-results/)")
    return parser


def main() -> None:
    args   = _build_parser().parse_args()

    # ── Logging setup ─────────────────────────────────────────────────────────
    logging.basicConfig(
        level   = getattr(logging, args.log_level),
        format  = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt = "%H:%M:%S",
    )
    _ibkr_level = getattr(logging, args.ibkr_log_level.upper(), logging.WARNING)
    for _ibapi_name in (
        "ibapi.client", "ibapi.wrapper", "ibapi.decoder",
        "ibapi.connection", "ibapi.reader", "ibapi.comm", "ibapi.utils",
    ):
        logging.getLogger(_ibapi_name).setLevel(_ibkr_level)

    # ── Config ────────────────────────────────────────────────────────────────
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

    # ── Tickers ───────────────────────────────────────────────────────────────
    # Strip commas/whitespace so both "AAPL NVDA" and "AAPL, NVDA," work.
    tickers: List[str] = (
        list(dict.fromkeys(s.strip(",").strip().upper() for s in args.symbols
                           if s.strip(",").strip()))[:args.max_tickers]
        if args.symbols
        else VOLATILE_MEGACAP_20[:args.max_tickers]
    )

    request_delay: float = (
        args.request_delay
        if args.request_delay is not None
        else backtest_cfg.get("request_delay_seconds", 15.0)
    )

    print()
    print("=" * 60)
    print("  IBKR Trading Bot — Parameter Sweep")
    print("=" * 60)
    print(f"  Period    : {start_date} → {end_date}")
    print(f"  Tickers   : {', '.join(tickers)}")
    print(f"  Configs   : {len(SWEEP_CONFIGS)}")
    print(f"  Req delay : {request_delay}s between IBKR requests")
    print("=" * 60)

    # ── Connect to IBKR ───────────────────────────────────────────────────────
    connector = IBKRConnector(
        host      = ibkr_cfg.get("host",      "127.0.0.1"),
        port      = ibkr_cfg.get("port",      4002),
        client_id = ibkr_cfg.get("client_id", 1),
    )
    print(f"\n  Connecting to IBKR {ibkr_cfg.get('host','127.0.0.1')}:{ibkr_cfg.get('port',4002)} …")
    connected = connector.connect_and_run(timeout=30)

    if not connected:
        print(
            "\n  [ERROR] Could not connect to IBKR.\n"
            "  Verify TWS/Gateway is running with API enabled.\n"
        )
        sys.exit(1)

    time.sleep(2)   # Let TWS finish internal setup

    # ── Progress reporter (optional — used by web UI) ─────────────────────────
    reporter: Optional[ProgressReporter] = (
        ProgressReporter(args.progress_file)
        if args.progress_file
        else None
    )

    try:
        # ── Load all data once ────────────────────────────────────────────────
        cache_dir: Optional[str] = backtest_cfg.get("bar_cache_dir", None)
        ticker_bars, spy_bars = load_all_data(
            connector          = connector,
            tickers            = tickers,
            start_date         = start_date,
            end_date           = end_date,
            request_delay      = request_delay,
            cache_dir          = cache_dir,
            progress_reporter  = reporter,
        )

        # ── Resolve strategy engine ───────────────────────────────────────────
        strategy_name = args.strategy
        engine_class  = STRATEGY_ENGINE_MAP[strategy_name]

        # ── Run the sweep (no IBKR calls from here on) ────────────────────────
        if args.risk_pct is not None:
            risk_per_trade = args.psize * (args.risk_pct / 100.0)
        else:
            risk_per_trade = args.risk if args.risk is not None else 100.0

        # ── Precompute indicators for all tickers (one-shot vectorised pass) ──
        _t0_ind = time.perf_counter()
        indicator_store = PrecomputedIndicatorStore()
        indicator_store.set_spy_daily(
            IndicatorPrecomputer.precompute_spy_daily(spy_bars))
        for _tk, _bd in ticker_bars.items():
            if _bd.get("daily"):
                indicator_store.add(_tk, "daily",
                    IndicatorPrecomputer.precompute_daily(_bd["daily"]))
            if _bd.get("1h"):
                indicator_store.add(_tk, "1h",
                    IndicatorPrecomputer.precompute_1h(_bd["1h"]))
            if _bd.get("15m"):
                indicator_store.add(_tk, "15m",
                    IndicatorPrecomputer.precompute_15m(_bd["15m"]))
        _dt_ind = time.perf_counter() - _t0_ind
        print(f"  Indicators precomputed in {_dt_ind:.1f}s")
        logger.info("Indicator precomputation: %.1fs", _dt_ind)

        # Shared timestamp so all output files (summary + TSVs) sort together.
        ts_str  = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(args.log_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        results = run_sweep(
            tickers,
            ticker_bars,
            spy_bars,
            portfolio_value    = args.psize,
            risk_per_trade     = risk_per_trade,
            engine_class       = engine_class,
            strategy_name      = strategy_name,
            out_dir            = out_dir,
            run_ts             = ts_str,
            progress_reporter  = reporter,
            indicator_store    = indicator_store,
        )

        # ── Write summary ─────────────────────────────────────────────────────
        log_path = out_dir / f"sweep_{strategy_name}_{start_date}_{end_date}_{ts_str}.txt"
        _write_summary(results, tickers, start_date, end_date, log_path, strategy_name)
        if reporter is not None:
            reporter.clear()

    except KeyboardInterrupt:
        print("\n  Sweep interrupted by user (Ctrl-C)")

    except Exception as exc:
        logger.exception(f"Sweep aborted: {exc}")
        raise

    finally:
        connector.safe_disconnect()
        print("  IBKR disconnected.")


if __name__ == "__main__":
    main()
