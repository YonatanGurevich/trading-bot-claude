"""
test_mag7_2023_confluence_regression.py — CLI regression test for the
confluence strategy on the full 2023 calendar year across 12 symbols.

What it does
------------
1. Skips automatically if the bar cache directory is absent (CI without cache).
2. Runs ``python run_backtest.py`` as a subprocess with the exact CLI flags used
   to generate the reference TSV stored in fixtures/.
3. Locates the newly-generated trades TSV (by diffing logs/ before/after the run).
4. Compares the following metrics against the reference:
     - Total closed-trade count   (exact match)
     - Net P&L                    (±$1.00 floating-point tolerance)
     - Per-ticker closed-trade count (exact match for every ticker that had trades)
5. Deletes the generated TSV after the test so logs/ stays clean.

Reference data
--------------
The fixture was produced on 2026-08-09 with:
    python run_backtest.py --start-date 20230101 --end-date 20240101
        --symbols COIN TSLA SHOP MSFT AFRM NVDA AAPL AMZN NOW CRWD HOOD GOOG
        --risk-pct 0.5 --strategy confluence

Local cache caveat (2026-11-27):
    The reference was produced while every CRWD cache file was on IBKR's
    unadjusted price scale.  CRWD's daily bars were later re-fetched after
    IBKR began returning CRWD history adjusted by a factor of 4, but its 15m
    bars were not, so a cache in that state has daily and 15m prices on
    different scales and a x4 drop at the 2022/2023 daily seam.  On such a
    cache this test fails: CRWD 59 -> 48 trades, and the 4-position cap shifts
    the other tickers' counts.  Do not regenerate the fixture from an
    inconsistent cache; re-fetch every CRWD timeframe together first.

Changes since 2026-04-21 fixture:
  - ⚠ Daily-bar look-ahead removed from the backtest harness (2026-08-09).
    Daily and SPY-daily bars are date-stamped at UTC midnight, which converts
    to 19:00 ET on the PREVIOUS calendar day.  The flush gate compared that
    ET timestamp against the current intraday bar, so session D's daily bar —
    close, high and low included — reached the engines BEFORE session D's
    first intraday bar.  The confluence daily-bias layer (close > SMA200,
    EMA50 rising, RSI > 50, MACDh > 0, OBV rising) and the SPY market gate
    both read that bar via ``df.iloc[-1]``, i.e. they were scoring the
    session using the session's own outcome.  Live cannot do this — the daily
    bar does not exist until 16:00 ET.  Flushing is now gated on the session
    date: an engine trading session D sees daily bars for sessions ≤ D-1 only.
    Effect: trade count 727 → 696 and net P&L **+$46,959.32 → -$10,337.60**.
    The entire reported 2023 profit was an artifact of the look-ahead.  This
    baseline moved because the old numbers were wrong; the fix was not tuned
    to preserve them.

Changes since 2026-04-20 fixture:
  - TWS 1H alignment adopted in backtest and live (2026-04-21).  1H bars are
    now built with IBKR's RTH convention: the first bar of the day is 30m
    (09:30–10:00), and subsequent bars are top-of-hour (10:00, 11:00, ...,
    15:00).  Backtest previously used clock-aligned 1H cache bars (10:00,
    11:00, ...) and live used session-aligned H1Accumulator (10:30, 11:30,
    ...).  Both paths now aggregate 1H from 15m with TWS alignment and flush
    1H AFTER 15m evaluation (mirroring the live bar_orchestrator queue order,
    eliminating look-ahead bias).  Effect: different bar boundaries produce
    different signal times; trade count shifts from 722 → 727 and net P&L
    from +$98,837.96 → +$46,959.32.

Changes since previous fixture (2026-04-11):
  - Post-close cooldown-reset removed from backtester (2026-04-20).  The
    backtester used to call engine.reset() on SL/TP/EOD exits, clearing the
    5-bar cooldown and enabling same-bar re-entries that live would never
    take.  Fix aligns backtest with live: cooldown elapses naturally after
    every signal regardless of exit reason.

Changes since 2026-04-04 fixture:
  - Bar preload warmup fix: indicators now require sufficient bars to converge
    before day 1 signals are evaluated.  This correctly suppressed 3 spurious
    signals on 2023-01-04 12:45 ET (COIN, NOW, SHOP — all hit SL) that fired
    before EMA/RSI/ADX were fully warmed up.

Changes since original fixture (2026-03-23):
  - SPY _buf_spy warmup extended from maxlen=120 to maxlen=250 so that
    EMA(50) converges correctly before the SPY gate is evaluated.
  - 15m threshold aligned to 4/7 across all contexts (was incorrectly 7/7
    for bullish confluence in live mode; backtest was already 4/7).

Expected results (from fixtures/mag7_2023_confluence_reference.tsv):
    Total exit trades : 696
    Net P&L           : -$10,337.60
    Per-ticker trades : AAPL=84 AFRM=72 AMZN=62 COIN=73 CRWD=59 GOOG=54
                        MSFT=73 NOW=74 NVDA=34 SHOP=58 TSLA=53
                        (HOOD=0 — no signals fired for this ticker in 2023)

Mark
----
``@pytest.mark.slow`` — a full-year 12-symbol backtest typically takes several
minutes.  Excluded from the default test run; invoke explicitly with:
    pytest -m slow
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

import pytest

# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_FIXTURES_DIR = Path(__file__).parent / "fixtures"
_LOGS_DIR     = _PROJECT_ROOT / "data" / "simulation-results"
_BAR_CACHE    = _PROJECT_ROOT / "data" / "bar_cache"

_REFERENCE_TSV  = _FIXTURES_DIR / "mag7_2023_confluence_reference.tsv"

# CLI invocation that must reproduce the reference results
_CMD_SYMBOLS = [
    "COIN", "TSLA", "SHOP", "MSFT", "AFRM", "NVDA",
    "AAPL", "AMZN", "NOW",  "CRWD", "HOOD", "GOOG",
]
_CMD = [
    sys.executable, str(_PROJECT_ROOT / "run_backtest.py"),
    "--start-date", "20230101",
    "--end-date",   "20240101",
    "--symbols",    *_CMD_SYMBOLS,
    "--risk-pct",   "0.5",
    "--strategy",   "confluence",
]

# Closed-trade exit actions
_EXIT_ACTIONS = {"TP_HIT", "SL_HIT", "EOD"}

# Net P&L tolerance: $1.00 covers any floating-point rounding across 781 trades
_NET_PNL_TOLERANCE = 1.00

# ─────────────────────────────────────────────────────────────────────────────
# Reference expectations (derived from fixtures/mag7_2023_confluence_reference.tsv)
# Updated 2026-08-09: daily-bar look-ahead removed from the backtest harness.
# Daily / SPY-daily bars are stamped at UTC midnight → 19:00 ET the previous
# calendar day, so the old flush gate delivered session D's daily bar before
# session D's intraday bars and the daily-bias + SPY layers scored the session
# using its own close.  Flushing is now gated on the session date (sessions
# ≤ D-1 only), matching what live can see.  Effect: trade count 727 → 696 and
# net P&L +$46,959.32 → -$10,337.60 — the 2023 "profit" was the look-ahead.
#
# Prior update 2026-04-21: TWS 1H alignment adopted in backtest + live.  1H bars
# are now aggregated from 15m with IBKR's RTH convention (first bar 09:30–10:00
# is 30m, subsequent top-of-hour: 10:00, 11:00, ..., 15:00) and flushed AFTER
# 15m evaluation to mirror the live bar_orchestrator queue order (no look-ahead).
# Backtest previously used clock-aligned 1H cache bars flushed before 15m;
# live previously used session-aligned H1Accumulator (10:30, 11:30, ...).
# Effect: different 1H boundaries produce different signals; trade count
# shifted from 722 → 727 and net P&L from +$98,837.96 → +$46,959.32.
#
# Prior update 2026-04-20: post-close cooldown-reset removed from backtester
# — same-bar re-entries eliminated; trade count was 781 → 722 at that time.
# ─────────────────────────────────────────────────────────────────────────────

_EXPECTED_TOTAL_EXITS = 696
_EXPECTED_NET_PNL     = -10_337.60

# Per-ticker exit counts (HOOD omitted — 0 signals fired in 2023)
_EXPECTED_TICKER_COUNTS: dict[str, int] = {
    "AAPL": 84,
    "AFRM": 72,
    "AMZN": 62,
    "COIN": 73,
    "CRWD": 59,
    "GOOG": 54,
    "MSFT": 73,
    "NOW":  74,
    "NVDA": 34,
    "SHOP": 58,
    "TSLA": 53,
}


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

class _Metrics(NamedTuple):
    """Summary metrics parsed from a trades TSV."""
    total_exits:    int
    net_pnl:        float
    ticker_counts:  dict[str, int]


def _parse_pnl(cell: str) -> float | None:
    """
    Extract the dollar amount from a PNL cell such as '+413.70 (+2.72%)'.
    Returns None for ENTRY rows whose PNL column is '-'.
    """
    if not isinstance(cell, str) or cell.strip() in ("-", ""):
        return None
    m = re.match(r"([+-]?\d[\d,]*\.?\d*)", cell.strip())
    return float(m.group(1).replace(",", "")) if m else None


def _parse_tsv(path: Path) -> _Metrics:
    """
    Parse a trades TSV and return summary metrics.

    Rows are filtered to the three closed-trade actions (TP_HIT, SL_HIT, EOD);
    rows whose PNL cell is unparseable are dropped (should not happen in
    well-formed output).
    """
    rows: list[dict[str, str]] = []
    with open(path, encoding="utf-8") as fh:
        header = [col.strip() for col in fh.readline().split("\t")]
        for line in fh:
            cells = line.rstrip("\n").split("\t")
            rows.append(dict(zip(header, cells)))

    exits = [r for r in rows if r.get("ACTION", "").strip() in _EXIT_ACTIONS]
    ticker_counts: dict[str, int] = {}
    total_pnl = 0.0

    for row in exits:
        pnl = _parse_pnl(row.get("PNL", ""))
        if pnl is None:
            continue
        total_pnl += pnl
        ticker = row.get("TICKER", "").strip()
        ticker_counts[ticker] = ticker_counts.get(ticker, 0) + 1

    return _Metrics(
        total_exits   = len(exits),
        net_pnl       = round(total_pnl, 2),
        ticker_counts = ticker_counts,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Session-scoped fixture
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def run_result(request: pytest.FixtureRequest) -> _Metrics:
    """
    Module-scoped fixture:

    1. Skips if the bar cache is absent (no data available without IBKR).
    2. Runs run_backtest.py via subprocess.
    3. Locates the generated TSV by diffing logs/ before and after.
    4. Parses and returns the metrics.
    5. Cleans up the generated TSV so logs/ stays tidy.

    The subprocess is invoked once per module; all tests share the result.
    """
    # ── prerequisite: bar cache must exist ────────────────────────────────────
    cache_probe = _BAR_CACHE / "COIN" / "15m"
    if not cache_probe.exists():
        pytest.skip(
            "Bar cache missing — run a backtest with all 12 symbols first "
            f"(expected: {cache_probe})"
        )

    if not _REFERENCE_TSV.exists():
        pytest.skip(f"Reference fixture missing: {_REFERENCE_TSV}")

    # ── snapshot logs/ before run ─────────────────────────────────────────────
    _LOGS_DIR.mkdir(parents=True, exist_ok=True)
    before: set[Path] = {p for p in _LOGS_DIR.iterdir() if p.is_file()}

    # ── execute the CLI, streaming output live to stderr ──────────────────────
    # Writing to sys.stderr bypasses pytest's default stdout capture so progress
    # is visible in real time.  Run with -s / --capture=no to see tqdm bars too.
    # Open /dev/tty directly — the physical terminal — so output bypasses
    # pytest's fd-level capture entirely and appears in real time.
    import sys as _sys
    _sep = "─" * 60
    try:
        _tty = open("/dev/tty", "w")
        _close_tty = True
    except OSError:
        _tty = _sys.stderr
        _close_tty = False
    print(f"\n{_sep}", file=_tty)
    print(
        "[slow-regression] 2023 confluence backtest — 12 symbols, full year",
        file=_tty,
    )
    print(f"{_sep}", file=_tty, flush=True)

    t0 = time.monotonic()
    proc = subprocess.Popen(
        _CMD,
        cwd    = str(_PROJECT_ROOT),
        stdout = subprocess.PIPE,
        stderr = subprocess.STDOUT,   # merge so we capture tqdm bars too
        text   = True,
        bufsize = 1,
    )

    output_lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", file=_tty, flush=True)
        output_lines.append(line)

    proc.wait()
    elapsed = time.monotonic() - t0
    print(
        f"\n{_sep}\n"
        f"[slow-regression] finished in {elapsed:.1f}s  "
        f"(exit code {proc.returncode})\n"
        f"{_sep}",
        file=_tty, flush=True,
    )
    if _close_tty:
        _tty.close()

    # Reconstruct a result-like object for failure messages
    combined_output = "".join(output_lines)

    # ── locate new TSV ────────────────────────────────────────────────────────
    after: set[Path] = {p for p in _LOGS_DIR.iterdir() if p.is_file()}
    new_files = sorted(after - before)
    new_tsvs  = [
        p for p in new_files
        if p.name.startswith("trades_") and p.suffix == ".tsv"
        and not p.name.endswith("_analytics.tsv")
    ]

    if not new_tsvs:
        pytest.fail(
            f"run_backtest.py exited with code {proc.returncode} "
            f"and produced no trades_*.tsv file.\n\n"
            f"--- output (last 3000 chars) ---\n{combined_output[-3000:]}"
        )

    generated_tsv = new_tsvs[0]

    save = request.config.getoption("--save", default=False)

    try:
        metrics = _parse_tsv(generated_tsv)
    finally:
        if save:
            # Print saved paths so the user knows where to look
            import sys as _sys2
            try:
                _tty2 = open("/dev/tty", "w")
                _close2 = True
            except OSError:
                _tty2 = _sys2.stderr
                _close2 = False
            print("\n[slow-regression] --save: keeping generated files:", file=_tty2)
            for p in sorted(new_files):
                print(f"  {p}", file=_tty2)
            if _close2:
                _tty2.close()
        else:
            # Delete all files created by this run so logs/ stays clean
            for p in new_files:
                try:
                    p.unlink()
                except OSError:
                    pass

    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Regression tests
# ─────────────────────────────────────────────────────────────────────────────

@pytest.mark.slow
class TestMag7_2023_ConfluenceRegression:
    """
    Regression suite for the confluence strategy — full year 2023, 12 symbols.

    All tests share the module-scoped ``run_result`` fixture so the backtest
    subprocess is invoked only once per ``pytest -m slow`` run.
    """

    def test_total_exit_count(self, run_result: _Metrics) -> None:
        """Total number of closed trades must exactly match the reference."""
        assert run_result.total_exits == _EXPECTED_TOTAL_EXITS, (
            f"Expected {_EXPECTED_TOTAL_EXITS} closed trades, "
            f"got {run_result.total_exits}"
        )

    def test_net_pnl(self, run_result: _Metrics) -> None:
        """Net P&L must be within ±$1.00 of the reference value."""
        diff = abs(run_result.net_pnl - _EXPECTED_NET_PNL)
        assert diff <= _NET_PNL_TOLERANCE, (
            f"Net P&L ${run_result.net_pnl:+,.2f} differs from "
            f"reference ${_EXPECTED_NET_PNL:+,.2f} by ${diff:.2f} "
            f"(tolerance ±${_NET_PNL_TOLERANCE:.2f})"
        )

    @pytest.mark.parametrize("ticker,expected", _EXPECTED_TICKER_COUNTS.items())
    def test_per_ticker_exit_count(
        self, run_result: _Metrics, ticker: str, expected: int
    ) -> None:
        """Each ticker's closed-trade count must exactly match the reference."""
        actual = run_result.ticker_counts.get(ticker, 0)
        assert actual == expected, (
            f"{ticker}: expected {expected} closed trades, got {actual}"
        )
