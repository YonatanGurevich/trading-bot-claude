"""
trade_logger.py — Structured logging for backtest runs.

Two parallel output streams:

  1. Python logging (stdout + .log file)
     General run information, scan results, progress, errors.
     Formatted with timestamps and module names for easy grep-ing.

  2. Tab-separated trade journal (.tsv file)
     One row per trade event (ENTRY, TP_HIT, SL_HIT, EXPIRED).
     Designed to open directly in Excel / Google Sheets for analysis.

     Column layout:
       TIMESTAMP  TICKER  ACTION  PRICE  SL  TP  PNL  NOTES

     Example rows:
       2025-03-15 09:35:00  AAPL  ENTRY    172.45  169.92  176.73  -       Hammer
       2025-03-15 10:20:00  AAPL  TP_HIT   176.73  -       -       +4.28 (+2.48%)
       2025-03-15 11:05:00  MSFT  SL_HIT   289.10  -       -       -1.57 (-0.54%)

Output files (both written to logs/):
  backtest_YYYY-MM-DD_HH-MM.log   ← Python logging output
  trades_YYYY-MM-DD_HH-MM.tsv     ← Tab-separated trade journal
  filtered_tickers_YYYY-MM-DD.txt ← Scanner results for the scan date
"""

from __future__ import annotations

import logging
from collections import defaultdict
from datetime import datetime, date
from pathlib import Path
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

# IBKR intraday bar timestamps are naive UTC. Convert to US/Eastern for human-readable logs.
_UTC = ZoneInfo("UTC")
_ET  = ZoneInfo("America/New_York")

from src.core.models import BacktestResult, DailyPnL, ScanResult, Trade, TradeAction

logger = logging.getLogger(__name__)

# Column headers for the TSV trade journal.
# The last 10 columns are analytics context written on EXIT rows only
# (computed at entry time, carried on the Trade object until exit).
# See Backtester._compute_entry_context().
_CONTEXT_COLS = [
    "SPX_GAP_PCT", "TICKER_GAP_PCT",
    "SPX_5D_PCT", "SPX_20D_PCT",
    "TICKER_5D_PCT", "TICKER_20D_PCT",
    "SPX_ABOVE_200MA", "ENTRY_HOUR",
    "VIX_LEVEL", "SECTOR",
]
_TSV_HEADER = (
    "TIMESTAMP\tTICKER\tACTION\tPRICE\tSL\tTP\tSHARES\tPNL\tPORTFOLIO\tNOTES\t"
    + "\t".join(_CONTEXT_COLS)
)


class TradeLogger:
    """
    Manages all logging for a single backtest run.

    Call setup() once at the start; close() once at the end.

    Args:
        log_dir:   Directory for output files (created if it doesn't exist).
        log_level: Python logging level for console and .log file.
        run_label: Optional prefix added to output filenames before the
                   datetime stamp, e.g. ``"ccs_baseline"`` produces
                   ``backtest_ccs_baseline_2025-03-15_10-30.log``.
                   When ``None`` (default) the existing format is used:
                   ``backtest_2025-03-15_10-30.log``.
    """

    def __init__(
        self,
        log_dir:                 str            = "logs",
        log_level:               int            = logging.INFO,
        initial_portfolio_value: float          = 0.0,
        run_label:               Optional[str]  = None,
    ) -> None:
        self.log_dir        = Path(log_dir)
        self.log_level      = log_level
        self._run_ts        = datetime.now()
        self.session_ts     = self._run_ts.strftime("%Y-%m-%d_%H-%M")
        self._run_label     = run_label   # Optional prefix for output filenames
        self._trade_file    = None
        self._trade_path:   Optional[Path] = None

        # Running portfolio value. Updated on every exit row.
        # 0.0 means "not set" — the PORTFOLIO column will show "-" for all rows.
        self._portfolio: float = initial_portfolio_value

        # Ensure the logs directory exists before anything else
        self.log_dir.mkdir(parents=True, exist_ok=True)

    # ─────────────────────────────────────────────────────────────────────────
    # Setup / Teardown
    # ─────────────────────────────────────────────────────────────────────────

    def setup(self) -> None:
        """
        Configure the Python logger and open the TSV trade journal.
        Must be called before any logging takes place.
        """
        self._configure_python_logging()
        self._open_trade_journal()

    def close(self) -> None:
        """Flush and close the trade journal file."""
        if self._trade_file and not self._trade_file.closed:
            self._trade_file.flush()
            self._trade_file.close()

    # ─────────────────────────────────────────────────────────────────────────
    # Logging setup helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _configure_python_logging(self) -> None:
        """Attach console and file handlers to the root logger."""
        _ts_str  = self._run_ts.strftime("%Y-%m-%d_%H-%M")
        _prefix  = f"{self._run_label}_" if self._run_label else ""
        log_file = self.log_dir / f"backtest_{_prefix}{_ts_str}.log"

        fmt = logging.Formatter(
            fmt     = "%(asctime)s | %(levelname)-8s | %(name)-22s | %(message)s",
            datefmt = "%Y-%m-%d %H:%M:%S",
        )

        root = logging.getLogger()
        root.setLevel(logging.DEBUG)   # Let handlers filter by level

        # ── Silence ibapi internal loggers ────────────────────────────────────
        # The ibapi package emits raw wire-protocol bytes (hex, field-by-field
        # decoding, lock acquire/release, etc.) at DEBUG and INFO level.
        # These are useless for backtest analysis and inflate log files massively.
        # Setting the parent "ibapi" logger to WARNING suppresses all submodules:
        # ibapi.client, ibapi.connection, ibapi.decoder, ibapi.reader, ibapi.comm,
        # ibapi.wrapper — while preserving WARNING/ERROR messages from them.
        logging.getLogger("ibapi").setLevel(logging.WARNING)

        # ── Console handler ───────────────────────────────────────────────────
        # Use sys.stdout explicitly (not the default sys.stderr) so that log
        # messages flow through the same stream as print() calls.  This
        # ensures they are captured correctly when the process is launched as
        # a subprocess (Popen stdout=PIPE) by the Streamlit web UI.
        import sys as _sys
        console = logging.StreamHandler(_sys.stdout)
        console.setLevel(self.log_level)
        console.setFormatter(fmt)

        # ── File handler ──────────────────────────────────────────────────────
        file_h = logging.FileHandler(log_file, encoding="utf-8")
        file_h.setLevel(self.log_level)
        file_h.setFormatter(fmt)

        root.addHandler(console)
        root.addHandler(file_h)

        logger.info(f"Log file   : {log_file.resolve()}")

    def _open_trade_journal(self) -> None:
        """Open the TSV file and write the column header row."""
        _ts_str          = self._run_ts.strftime("%Y-%m-%d_%H-%M")
        _prefix          = f"{self._run_label}_" if self._run_label else ""
        self._trade_path = self.log_dir / f"trades_{_prefix}{_ts_str}.tsv"
        self._trade_file = open(self._trade_path, "w", encoding="utf-8", buffering=1)
        self._trade_file.write(_TSV_HEADER + "\n")
        logger.info(f"Trade journal: {self._trade_path.resolve()}")

    # ─────────────────────────────────────────────────────────────────────────
    # Scanner results
    # ─────────────────────────────────────────────────────────────────────────

    def log_scan_results(self, results: List[ScanResult], scan_date: str) -> None:
        """
        Write the scanner output to the Python log and to a dedicated
        filtered_tickers_YYYY-MM-DD.txt file.

        Args:
            results:   List of qualifying ScanResult objects (already sorted).
            scan_date: The date the scan was evaluated on, "YYYY-MM-DD".
        """
        # ── Dedicated tickers file ────────────────────────────────────────────
        ticker_file = self.log_dir / f"filtered_tickers_{scan_date}.txt"
        with open(ticker_file, "w", encoding="utf-8") as f:
            f.write(f"# Market universe for {scan_date}\n")
            f.write(f"# Tickers: {len(results)}\n")
            f.write(f"# Generated: {datetime.now():%Y-%m-%d %H:%M:%S}\n\n")
            for r in results:
                f.write(f"{r.ticker:<10}  {r.reason}\n")

        # ── Python log summary ────────────────────────────────────────────────
        sep = "=" * 70
        logger.info(sep)
        logger.info(f"UNIVERSE — {scan_date}  ({len(results)} tickers)")
        logger.info(sep)
        tickers_line = "  " + "  ".join(r.ticker for r in results)
        logger.info(tickers_line)
        logger.info(f"Ticker list saved → {ticker_file.resolve()}")
        logger.info(sep)

    # ────────────────────────────────────────────────────────────────────��────
    # Trade events
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _to_et(ts: datetime) -> datetime:
        """Convert a naive UTC intraday timestamp to ET (naive, for display)."""
        if ts.hour == 0 and ts.minute == 0:
            return ts   # daily bar — date is already correct, no shift needed
        return ts.replace(tzinfo=_UTC).astimezone(_ET).replace(tzinfo=None)

    def _portfolio_str(self) -> str:
        """Current portfolio value as a formatted string, or '-' if not tracking."""
        return f"{self._portfolio:,.2f}" if self._portfolio else "-"

    def log_entry(self, trade: Trade) -> None:
        """Log a trade entry to both the Python log and the TSV journal."""
        position_value = trade.entry_price * trade.shares
        entry_et = self._to_et(trade.entry_time)
        self._tsv_row(
            timestamp     = trade.entry_time,   # _tsv_row converts internally
            ticker        = trade.ticker,
            action        = "ENTRY",
            price         = trade.entry_price,
            sl            = trade.stop_loss,
            tp            = trade.take_profit,
            shares        = trade.shares,
            pnl           = "-",
            portfolio     = self._portfolio_str(),  # pre-trade portfolio value
            notes         = trade.pattern,
        )
        logger.info(
            f"ENTRY    {trade.ticker:<8} @ ${trade.entry_price:.2f}  "
            f"SL=${trade.stop_loss:.2f}  TP=${trade.take_profit:.2f}  "
            f"shares={trade.shares}  pos=${position_value:,.0f}  "
            f"time={entry_et:%Y-%m-%d %H:%M ET}  [{trade.pattern}]"
        )

    def log_exit(self, trade: Trade) -> None:
        """Log a trade exit to both the Python log and the TSV journal."""
        pnl_str = (
            f"{trade.pnl:+.2f} ({trade.pnl_pct:+.2f}%)"
            if trade.pnl is not None
            else "-"
        )
        # Update running portfolio value before writing the row so the TSV
        # shows the portfolio state *after* this trade's P&L is realised.
        if trade.pnl is not None and self._portfolio:
            self._portfolio += trade.pnl
        exit_et = self._to_et(trade.exit_time)
        self._tsv_row(
            timestamp     = trade.exit_time,    # _tsv_row converts internally
            ticker        = trade.ticker,
            action        = trade.action.value,
            price         = trade.exit_price,
            sl            = "-",
            tp            = "-",
            shares        = trade.shares,
            pnl           = pnl_str,
            portfolio     = self._portfolio_str(),  # post-trade portfolio value
            notes         = trade.pattern,   # carry pattern forward for per-strategy analytics
            entry_context = trade.entry_context or None,
        )
        logger.info(
            f"{trade.action.value:<8} {trade.ticker:<8} @ ${trade.exit_price:.2f}  "
            f"shares={trade.shares}  P&L={pnl_str}  "
            f"time={exit_et:%Y-%m-%d %H:%M ET}"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Daily P&L breakdown
    # ─────────────────────────────────────────────────────────────────────────

    def log_daily_pnl(self, trades: List[Trade]) -> None:
        """
        Group all closed trades by calendar day and write a day-by-day P&L table.

        EXPIRED trades (open at period end) are excluded because they have no
        real exit price.  EOD, TP_HIT, SL_HIT, and EMERGENCY are all included.

        Output:
          - Logged to the Python logger (INFO level)
          - Written to the TSV as DAY_PNL rows (one per trading day)
        """
        # Only real closed trades
        closed = [
            t for t in trades
            if t.action not in (TradeAction.EXPIRED,)
            and t.exit_time is not None
            and t.pnl is not None
        ]

        if not closed:
            logger.info("No closed trades — daily P&L breakdown skipped.")
            return

        # Group by exit date
        daily_map: Dict[date, List[Trade]] = defaultdict(list)
        for t in closed:
            daily_map[t.exit_time.date()].append(t)

        sep = "=" * 70
        logger.info(sep)
        logger.info("DAILY P&L BREAKDOWN")
        logger.info(sep)
        logger.info(
            f"  {'DATE':<12} {'TRADES':>6}  {'WIN':>4}  {'LOSS':>4}  {'DAILY P&L':>12}"
        )
        logger.info("  " + "-" * 44)

        for day in sorted(daily_map.keys()):
            day_trades  = daily_map[day]
            winners     = sum(1 for t in day_trades if t.pnl > 0)
            losers      = len(day_trades) - winners
            day_pnl     = sum(t.pnl for t in day_trades)
            day_str     = day.strftime("%Y-%m-%d")

            logger.info(
                f"  {day_str:<12} {len(day_trades):>6}  {winners:>4}  {losers:>4}  "
                f"${day_pnl:>+10.2f}"
            )

            # Write DAY_PNL row to TSV for easy filtering in Excel
            self._tsv_row(
                timestamp = day_str,
                ticker    = "ALL",
                action    = "DAY_PNL",
                price     = "-",
                sl        = "-",
                tp        = "-",
                shares    = "-",
                pnl       = f"{day_pnl:+.2f}",
                portfolio = self._portfolio_str(),
                notes     = f"{len(day_trades)} trades ({winners}W / {losers}L)",
            )

        logger.info(sep)

    # ─────────────────────────────────────────────────────────────────────────
    # Backtest summary
    # ─────────────────────────────────────────────────────────────────────────

    def log_backtest_summary(
        self,
        result: BacktestResult,
        trades: List[Trade],
    ) -> None:
        """
        Print a formatted performance summary to the Python log.
        Also writes a per-trade breakdown table at the end.
        """
        sep = "=" * 70

        logger.info(sep)
        logger.info("BACKTEST SUMMARY")
        logger.info(sep)
        logger.info(f"  Period          : {result.start_date} → {result.end_date}")
        logger.info(f"  Tickers scanned : {result.tickers_scanned}")
        logger.info(f"  Tickers traded  : {result.tickers_traded}")
        logger.info(sep)
        logger.info(f"  Total trades    : {result.total_trades}")
        logger.info(f"  Winning trades  : {result.winning_trades}")
        logger.info(f"  Losing trades   : {result.losing_trades}")
        logger.info(f"  Win rate        : {result.win_rate:.1f} %")
        logger.info(sep)
        logger.info(f"  Gross profit    : ${result.gross_profit:>10.2f}")
        logger.info(f"  Gross loss      : ${result.gross_loss:>10.2f}")
        logger.info(f"  Net P&L         : ${result.total_pnl:>10.2f}")
        logger.info(f"  Profit factor   : {result.profit_factor:.2f}")
        logger.info(sep)

        # ── Per-trade table ───────────────────────────────────────────────────
        closed_trades = [t for t in trades if t.exit_time is not None]
        if closed_trades:
            logger.info("  TRADE BREAKDOWN:")
            hdr = (
                f"  {'TICKER':<8} {'ENTRY TIME':<20} "
                f"{'ENTRY':>8} {'EXIT':>8} {'SHARES':>6} {'P&L':>10}  ACTION"
            )
            logger.info(hdr)
            logger.info("  " + "-" * 76)
            for t in sorted(closed_trades, key=lambda x: x.entry_time):
                pnl_disp = f"{t.pnl:>+10.2f}" if t.pnl is not None else "         -"
                entry_et = self._to_et(t.entry_time)
                logger.info(
                    f"  {t.ticker:<8} {str(entry_et):<20} "
                    f"${t.entry_price:>7.2f} ${t.exit_price:>7.2f} "
                    f"{t.shares:>6}  {pnl_disp}   {t.action.value}"
                )
        logger.info(sep)

        # ── TOTAL P&L row at the bottom of the TSV ────────────────────────────
        self._tsv_row(
            timestamp = datetime.now(),
            ticker    = "ALL",
            action    = "TOTAL_PNL",
            price     = "-",
            sl        = "-",
            tp        = "-",
            shares    = "-",
            pnl       = f"{result.total_pnl:+.2f}",
            portfolio = self._portfolio_str(),
            notes     = (
                f"{result.total_trades} trades  "
                f"W={result.winning_trades}  L={result.losing_trades}  "
                f"WR={result.win_rate:.1f}%  PF={result.profit_factor:.2f}"
            ),
        )

    # ─────────────────────────────────────────────────────────────────────────
    # TSV writer
    # ─────────────────────────────────────────────────────────────────────────

    def _tsv_row(
        self,
        timestamp,
        ticker: str,
        action: str,
        price,
        sl,
        tp,
        shares,
        pnl:           str,
        portfolio:     str  = "-",
        notes:         str  = "",
        entry_context: Optional[Dict[str, str]] = None,
    ) -> None:
        """Write one tab-separated row to the trade journal file.

        Args:
            entry_context: Optional dict of analytics columns (written on EXIT rows).
                           Keys must match _CONTEXT_COLS.  Missing keys → "".
        """
        if self._trade_file is None or self._trade_file.closed:
            return

        # Convert naive UTC intraday timestamps to Eastern Time for display.
        # Daily bar timestamps are midnight UTC (00:00), which we leave as-is
        # since they represent a date only (the date value is already correct).
        if hasattr(timestamp, "strftime"):
            ts = timestamp
            if ts.hour != 0 or ts.minute != 0:   # intraday → convert UTC → ET
                ts = ts.replace(tzinfo=_UTC).astimezone(_ET).replace(tzinfo=None)
            ts_str = ts.strftime("%Y-%m-%d %H:%M:%S")
        else:
            ts_str = str(timestamp)
        price_str  = f"{price:.2f}" if isinstance(price, float) else str(price)
        sl_str     = f"{sl:.2f}"    if isinstance(sl,    float) else str(sl)
        tp_str     = f"{tp:.2f}"    if isinstance(tp,    float) else str(tp)
        shares_str = str(shares)

        # Build the analytics context suffix (10 tab-separated fields).
        ctx = entry_context or {}
        ctx_str = "\t".join(ctx.get(col, "") for col in _CONTEXT_COLS)

        row = (
            f"{ts_str}\t{ticker}\t{action}\t"
            f"{price_str}\t{sl_str}\t{tp_str}\t"
            f"{shares_str}\t{pnl}\t{portfolio}\t{notes}\t"
            f"{ctx_str}\n"
        )
        self._trade_file.write(row)

    # ─────────────────────────────────────────────────────────────────────────
    # Static helpers
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def write_trades_tsv(trades: List[Trade], out_path: Path) -> None:
        """
        Write a list of Trade objects to a TSV file in the standard journal
        format (same columns as the live backtest journal).

        Intended for use by ``run_sweep.py`` to persist per-config trade journals
        alongside the sweep summary without running a full TradeLogger session.

        ENTRY and EXIT rows are written for every non-EXPIRED trade.
        EXPIRED trades write only an ENTRY row (no exit occurred).

        Args:
            trades:   Trades to serialise (mixed entry/exit state is fine).
            out_path: Destination file path; parent directory must exist.
        """
        def _fmt_ts(ts: datetime) -> str:
            """Convert naive UTC intraday timestamp to ET; leave daily bars as-is."""
            if ts.hour != 0 or ts.minute != 0:
                ts = ts.replace(tzinfo=_UTC).astimezone(_ET).replace(tzinfo=None)
            return ts.strftime("%Y-%m-%d %H:%M:%S")

        def _row(*cols) -> str:
            return "\t".join(str(c) for c in cols) + "\n"

        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(_TSV_HEADER + "\n")
            for t in trades:
                # ── ENTRY row (context columns left empty) ────────────────────
                empty_ctx = [""] * len(_CONTEXT_COLS)
                fh.write(_row(
                    _fmt_ts(t.entry_time),
                    t.ticker,
                    "ENTRY",
                    f"{t.entry_price:.2f}",
                    f"{t.stop_loss:.2f}",
                    f"{t.take_profit:.2f}",
                    t.shares,
                    "-",
                    "-",
                    t.pattern,
                    *empty_ctx,
                ))
                # ── EXIT row (skip for EXPIRED — no exit price recorded) ──────
                if t.action != TradeAction.EXPIRED and t.exit_time is not None:
                    pnl_str = (
                        f"{t.pnl:+.2f} ({t.pnl_pct:+.2f}%)"
                        if t.pnl is not None
                        else "-"
                    )
                    # Context columns are written on EXIT rows
                    ctx = t.entry_context or {}
                    ctx_fields = [ctx.get(col, "") for col in _CONTEXT_COLS]
                    fh.write(_row(
                        _fmt_ts(t.exit_time),
                        t.ticker,
                        t.action.value,
                        f"{t.exit_price:.2f}",
                        "-",
                        "-",
                        t.shares,
                        pnl_str,
                        "-",
                        t.pattern,
                        *ctx_fields,
                    ))
