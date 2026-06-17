"""
analyze_trades.py — Per-ticker and aggregate analytics for a trades.tsv file.

Reads the tab-separated trade journal produced by TradeLogger and prints:
  • Per-ticker breakdown: trades, win/loss, P&L, profit factor, avg/max position size
  • Aggregate summary across all tickers

Also writes a clean TSV analytics file (no ANSI codes) next to the input file,
ready to import directly into Google Sheets.

Usage:
    python analyze_trades.py logs/trades_2026-03-20_23-20.tsv
    python analyze_trades.py logs/trades_2026-03-20_23-20.tsv --sort pnl
    python analyze_trades.py logs/trades_2026-03-20_23-20.tsv --sort ticker
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TickerStats:
    ticker: str
    trades:         int   = 0
    wins:           int   = 0
    losses:         int   = 0
    gross_profit:   float = 0.0
    gross_loss:     float = 0.0
    position_sizes: List[float] = field(default_factory=list)
    # Ordered sequence of True (win) / False (loss) per closed trade, in
    # chronological order — used for per-ticker streak calculation.
    outcomes:       List[bool]  = field(default_factory=list)
    # (timestamp_str, is_win) for every exit row — used to compute
    # chronologically-correct streaks in the TOTAL aggregate row.
    timed_outcomes: List[tuple] = field(default_factory=list)
    # Date of the first ENTRY and the last exit for this ticker ("YYYY-MM-DD").
    first_date:     Optional[str] = None
    last_date:      Optional[str] = None
    # Net P&L per calendar month, keyed by "YYYY-MM". Populated from exit rows.
    monthly_pnl:    Dict[str, float] = field(default_factory=dict)

    @property
    def net_pnl(self) -> float:
        return self.gross_profit + self.gross_loss   # gross_loss is negative

    @property
    def profit_factor(self) -> float:
        if self.gross_loss == 0.0:
            return float("inf") if self.gross_profit > 0 else 0.0
        return self.gross_profit / abs(self.gross_loss)

    @property
    def win_rate(self) -> float:
        return (self.wins / self.trades * 100) if self.trades else 0.0

    @property
    def avg_position(self) -> float:
        return (sum(self.position_sizes) / len(self.position_sizes)
                if self.position_sizes else 0.0)

    @property
    def max_position(self) -> float:
        return max(self.position_sizes) if self.position_sizes else 0.0

    @property
    def net_pnl_after_commission(self) -> float:
        """Net P&L minus $10 per trade (entry + exit counted as one round-trip)."""
        return self.net_pnl - 10.0 * self.trades

    @property
    def date_range(self) -> str:
        """Human-readable trading period, e.g. '2025-01-02 → 2025-03-20'."""
        if self.first_date and self.last_date:
            return f"{self.first_date} → {self.last_date}"
        return "-"

    @property
    def max_win_streak(self) -> int:
        """Longest consecutive winning streak (per-ticker: uses chronological outcomes)."""
        return _max_streak(self.outcomes, target=True)

    @property
    def max_loss_streak(self) -> int:
        """Longest consecutive losing streak (per-ticker: uses chronological outcomes)."""
        return _max_streak(self.outcomes, target=False)


# ─────────────────────────────────────────────────────────────────────────────
# Streak helper
# ─────────────────────────────────────────────────────────────────────────────

def _max_streak(outcomes: List[bool], target: bool) -> int:
    """Return the longest run of `target` values in `outcomes`."""
    best = current = 0
    for v in outcomes:
        if v == target:
            current += 1
            best = max(best, current)
        else:
            current = 0
    return best


# ─────────────────────────────────────────────────────────────────────────────
# Parsing helpers
# ─────────────────────────────────────────────────────────────────────────────

_EXIT_ACTIONS = {"TP_HIT", "SL_HIT", "EOD", "EXPIRED"}
_SKIP_ACTIONS = {"DAY_PNL", "TOTAL_PNL"}


def _parse_pnl(pnl_str: str) -> Optional[float]:
    """
    Extract the dollar amount from a PNL cell such as '+413.70 (+2.72%)'.
    Returns None if the cell is '-' or unparseable.
    """
    s = pnl_str.strip()
    if not s or s == "-":
        return None
    # Take only the first token (dollar amount before the space)
    dollar_part = s.split()[0].replace(",", "")
    try:
        return float(dollar_part)
    except ValueError:
        return None


def parse_tsv(path: Path) -> Dict[str, TickerStats]:
    """
    Read the TSV and build per-ticker stats.

    Two-pass logic (single pass, two row types):
      • ENTRY rows  → record position size (shares × price)
      • Exit rows   → record P&L, increment win/loss counts
    """
    stats: Dict[str, TickerStats] = {}

    # pending_entry maps ticker → list of position sizes not yet matched to exits.
    # We use a queue: FIFO matches first entry to first exit for the same ticker.
    pending_positions: Dict[str, List[float]] = defaultdict(list)

    with open(path, encoding="utf-8") as fh:
        header = fh.readline().strip().split("\t")

        # Build column-index map from the header so we're robust to column order
        col = {name: i for i, name in enumerate(header)}

        # Validate that this is a trades journal, not an analytics output file.
        _REQUIRED = {"TIMESTAMP", "TICKER", "ACTION", "PRICE", "SHARES", "PNL"}
        missing = _REQUIRED - col.keys()
        if missing:
            print(
                f"Error: '{path.name}' is missing required columns: {', '.join(sorted(missing))}\n"
                f"       This tool expects a trades journal (trades_*.tsv), not an analytics file.\n"
                f"       Did you mean to pass the original trades file instead of the _analytics.tsv?",
                file=sys.stderr,
            )
            sys.exit(1)

        for lineno, line in enumerate(fh, start=2):
            line = line.rstrip("\n")
            if not line:
                continue

            parts = line.split("\t")
            if len(parts) < len(header):
                # Pad short rows (trailing empty fields sometimes stripped)
                parts += [""] * (len(header) - len(parts))

            action = parts[col["ACTION"]].strip()
            ticker = parts[col["TICKER"]].strip()

            if action in _SKIP_ACTIONS or not ticker:
                continue

            if action == "ENTRY":
                try:
                    price  = float(parts[col["PRICE"]].strip())
                    shares = float(parts[col["SHARES"]].strip())
                    pending_positions[ticker].append(price * shares)
                except (ValueError, KeyError):
                    pass
                # Track first ENTRY date for this ticker ("YYYY-MM-DD" = first 10 chars)
                ts_str = parts[col["TIMESTAMP"]].strip()
                date_str = ts_str[:10]
                if ticker not in stats:
                    stats[ticker] = TickerStats(ticker=ticker)
                s = stats[ticker]
                if s.first_date is None or date_str < s.first_date:
                    s.first_date = date_str
                continue

            if action in _EXIT_ACTIONS:
                pnl = _parse_pnl(parts[col["PNL"]])
                if pnl is None:
                    continue   # EXPIRED with no real exit — skip

                if ticker not in stats:
                    stats[ticker] = TickerStats(ticker=ticker)

                s = stats[ticker]
                s.trades += 1

                ts_str = parts[col["TIMESTAMP"]].strip()
                date_str = ts_str[:10]

                is_win = pnl >= 0
                s.outcomes.append(is_win)
                s.timed_outcomes.append((ts_str, is_win))

                # Track last exit date and monthly P&L bucket
                if s.last_date is None or date_str > s.last_date:
                    s.last_date = date_str
                month_key = ts_str[:7]   # "YYYY-MM"
                s.monthly_pnl[month_key] = s.monthly_pnl.get(month_key, 0.0) + pnl

                if is_win:
                    s.wins         += 1
                    s.gross_profit += pnl
                else:
                    s.losses    += 1
                    s.gross_loss += pnl

                # Match with the earliest pending entry for this ticker
                queue = pending_positions.get(ticker, [])
                if queue:
                    s.position_sizes.append(queue.pop(0))

    return stats


# ─────────────────────────────────────────────────────────────────────────────
# Formatting helpers
# ─────────────────────────────────────────────────────────────────────────────

def _pf_str(pf: float) -> str:
    return "∞" if pf == float("inf") else f"{pf:.2f}"


def _color(value: float, text: str) -> str:
    """ANSI green for positive, red for negative, plain for zero."""
    if value > 0:
        return f"\033[32m{text}\033[0m"
    if value < 0:
        return f"\033[31m{text}\033[0m"
    return text


def _pnl_str(value: float, width: int = 10) -> str:
    raw = f"{value:>+{width}.2f}"
    return _color(value, raw)


# ─────────────────────────────────────────────────────────────────────────────
# Report printer
# ─────────────────────────────────────────────────────────────────────────────

def _aggregate(rows: List[TickerStats]) -> TickerStats:
    """
    Compute aggregate totals across all tickers as a single TickerStats.

    For the TOTAL row streaks, all exit events are merged and sorted
    chronologically before computing the streak — so it correctly represents
    the longest run of consecutive wins/losses across the whole portfolio,
    in the order they actually happened.
    """
    agg = TickerStats(ticker="TOTAL")
    all_timed: List[tuple] = []   # (timestamp_str, is_win) from every ticker

    for s in rows:
        agg.trades       += s.trades
        agg.wins         += s.wins
        agg.losses       += s.losses
        agg.gross_profit += s.gross_profit
        agg.gross_loss   += s.gross_loss
        agg.position_sizes.extend(s.position_sizes)
        all_timed.extend(s.timed_outcomes)
        if s.first_date:
            if agg.first_date is None or s.first_date < agg.first_date:
                agg.first_date = s.first_date
        if s.last_date:
            if agg.last_date is None or s.last_date > agg.last_date:
                agg.last_date = s.last_date
        for month, pnl in s.monthly_pnl.items():
            agg.monthly_pnl[month] = agg.monthly_pnl.get(month, 0.0) + pnl

    # Sort all exit events chronologically then extract the ordered outcome sequence.
    # This gives the true cross-ticker consecutive streak (as seen in the trade journal).
    all_timed.sort(key=lambda t: t[0])
    agg.outcomes = [is_win for _, is_win in all_timed]
    return agg


def print_report(stats: Dict[str, TickerStats], sort_by: str) -> None:
    if not stats:
        print("No trade data found in file.")
        return

    # Sort ticker rows
    sort_key = {
        "ticker": lambda s: s.ticker,
        "pnl":    lambda s: -s.net_pnl,
        "trades": lambda s: -s.trades,
        "pf":     lambda s: -(s.profit_factor if s.profit_factor != float("inf") else 1e9),
    }.get(sort_by, lambda s: s.ticker)

    rows = sorted(stats.values(), key=sort_key)
    agg  = _aggregate(rows)

    sep  = "=" * 175
    thin = "-" * 175

    print()
    print(sep)
    print("  TRADE ANALYTICS — PER TICKER")
    print(sep)
    print(
        f"  {'TICKER':<8}  {'DATE RANGE':<23}  {'TRADES':>6}  {'WIN':>4}  {'LOSS':>4}  {'WIN%':>6}  "
        f"{'GROSS PROFIT':>13}  {'GROSS LOSS':>11}  {'NET P&L':>10}  "
        f"{'AFTER COMM':>11}  {'PF':>5}  {'AVG POS':>9}  {'MAX POS':>9}  "
        f"{'W-STREAK':>8}  {'L-STREAK':>8}"
    )
    print("  " + thin)

    def _print_row(s: TickerStats) -> None:
        net_colored  = _color(s.net_pnl, f"{s.net_pnl:>+10.2f}")
        comm_colored = _color(s.net_pnl_after_commission, f"{s.net_pnl_after_commission:>+11.2f}")
        pf_colored   = _color(
            s.profit_factor - 1.0 if s.profit_factor != float("inf") else 1.0,
            f"{_pf_str(s.profit_factor):>5}"
        )
        print(
            f"  {s.ticker:<8}  {s.date_range:<23}  {s.trades:>6}  {s.wins:>4}  {s.losses:>4}  "
            f"{s.win_rate:>5.1f}%  "
            f"\033[32m{s.gross_profit:>+13.2f}\033[0m  "
            f"\033[31m{s.gross_loss:>+11.2f}\033[0m  "
            f"{net_colored}  {comm_colored}  {pf_colored}  "
            f"${s.avg_position:>8,.0f}  ${s.max_position:>8,.0f}  "
            f"\033[32m{s.max_win_streak:>8}\033[0m  \033[31m{s.max_loss_streak:>8}\033[0m"
        )

    for s in rows:
        _print_row(s)

    print("  " + thin)
    _print_row(agg)
    print(sep)
    print()

    # ── Monthly P&L breakdown ─────────────────────────────────────────────────
    all_months = sorted({m for s in rows for m in s.monthly_pnl} | agg.monthly_pnl.keys())
    if all_months:
        col_w  = 11   # width per month column (e.g. "+12,345.67")
        lbl_w  = 8    # ticker label width
        msep   = "=" * (lbl_w + 4 + len(all_months) * (col_w + 2))
        mthin  = "-" * (lbl_w + 4 + len(all_months) * (col_w + 2))
        print(msep)
        print("  MONTHLY NET P&L")
        print(msep)
        # Header row
        hdr = f"  {'TICKER':<{lbl_w}}  " + "  ".join(f"{m:>{col_w}}" for m in all_months)
        print(hdr)
        print("  " + mthin)
        for s in rows:
            cells = []
            for m in all_months:
                v = s.monthly_pnl.get(m)
                if v is None:
                    cells.append(" " * col_w)
                else:
                    cells.append(_color(v, f"{v:>+{col_w}.2f}"))
            print(f"  {s.ticker:<{lbl_w}}  " + "  ".join(cells))
        print("  " + mthin)
        # TOTAL row
        total_cells = []
        for m in all_months:
            v = agg.monthly_pnl.get(m)
            if v is None:
                total_cells.append(" " * col_w)
            else:
                total_cells.append(_color(v, f"{v:>+{col_w}.2f}"))
        print(f"  {'TOTAL':<{lbl_w}}  " + "  ".join(total_cells))
        print(msep)
        print()


def write_tsv_report(
    stats:   Dict[str, TickerStats],
    sort_by: str,
    out_path: Path,
) -> None:
    """
    Write the analytics table to a plain TSV file (no ANSI codes) suitable
    for direct import into Google Sheets.
    """
    sort_key = {
        "ticker": lambda s: s.ticker,
        "pnl":    lambda s: -s.net_pnl,
        "trades": lambda s: -s.trades,
        "pf":     lambda s: -(s.profit_factor if s.profit_factor != float("inf") else 1e9),
    }.get(sort_by, lambda s: s.ticker)

    rows = sorted(stats.values(), key=sort_key)
    agg  = _aggregate(rows)

    # Collect all months that appear across any ticker, sorted chronologically.
    all_months = sorted({m for s in rows for m in s.monthly_pnl} | agg.monthly_pnl.keys())

    header = [
        "TICKER", "DATE_FROM", "DATE_TO", "TRADES", "WIN", "LOSS", "WIN%",
        "GROSS_PROFIT", "GROSS_LOSS", "NET_PNL", "NET_AFTER_COMM",
        "PROFIT_FACTOR", "AVG_POSITION", "MAX_POSITION",
        "MAX_WIN_STREAK", "MAX_LOSS_STREAK",
    ] + all_months

    def _row(s: TickerStats) -> List[str]:
        pf = _pf_str(s.profit_factor)
        base = [
            s.ticker,
            s.first_date or "-",
            s.last_date  or "-",
            str(s.trades),
            str(s.wins),
            str(s.losses),
            f"{s.win_rate:.1f}%",
            f"{s.gross_profit:.2f}",
            f"{s.gross_loss:.2f}",
            f"{s.net_pnl:.2f}",
            f"{s.net_pnl_after_commission:.2f}",
            pf,
            f"{s.avg_position:.0f}",
            f"{s.max_position:.0f}",
            str(s.max_win_streak),
            str(s.max_loss_streak),
        ]
        monthly = [
            f"{s.monthly_pnl[m]:.2f}" if m in s.monthly_pnl else "-"
            for m in all_months
        ]
        return base + monthly

    with open(out_path, "w", encoding="utf-8", newline="") as fh:
        fh.write("\t".join(header) + "\n")
        for s in rows:
            fh.write("\t".join(_row(s)) + "\n")
        # Blank separator row then totals
        fh.write("\t".join([""] * len(header)) + "\n")
        fh.write("\t".join(_row(agg)) + "\n")


# ─────────────────────────────────────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze a trades.tsv file produced by the trading bot backtest."
    )
    parser.add_argument(
        "tsv_file",
        help="Path to the trades TSV file (e.g. logs/trades_2026-03-20_23-20.tsv)",
    )
    parser.add_argument(
        "--sort",
        choices=["ticker", "pnl", "trades", "pf"],
        default="ticker",
        help="Sort rows by: ticker (default), pnl, trades, or profit factor",
    )
    args = parser.parse_args()

    path = Path(args.tsv_file)
    if not path.exists():
        print(f"Error: file not found: {path}", file=sys.stderr)
        sys.exit(1)

    stats    = parse_tsv(path)
    print_report(stats, sort_by=args.sort)

    out_path = path.with_name(path.stem + "_analytics.tsv")
    write_tsv_report(stats, sort_by=args.sort, out_path=out_path)
    print(f"  Analytics TSV → {out_path.resolve()}")


if __name__ == "__main__":
    main()
