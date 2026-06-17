"""
generate_fixtures.py — One-time fixture generator for regression tests.

Run this script ONCE (while TWS / IB Gateway is running in paper-trading mode)
to download AAPL and SPY historical bars and execute a reference backtest.
The resulting JSON files are then committed to the repository and used by
tests/regression/test_backtest_regression.py for deterministic replay.

Usage:
    cd <project_root>
    python tests/regression/fixtures/generate_fixtures.py

Output (all written to this script's directory):
    aapl_daily.json          — AAPL daily bars  (warmup + backtest period)
    aapl_1h.json             — AAPL 1H bars     (warmup + backtest period)
    aapl_15m.json            — AAPL 15-minute bars (backtest period only)
    spy_daily.json           — SPY daily bars   (warmup + backtest period)
    expected_results.json    — Reference backtest metrics

Do NOT import this file from tests — it is a standalone script that requires
a live IBKR connection.  Pytest will not discover it (no test_ prefix).
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path

import yaml

# ── Adjust sys.path so src.* imports work when run from the project root ──────
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_PROJECT_ROOT))

from src.backtest.backtester import Backtester, _DAILY_WARMUP_DAYS, _1H_WARMUP_DAYS
from src.data.historical_bar_feed import HistoricalBarFeed
from src.execution.ibkr_connector import IBKRConnector
from src.core.models import Bar

# ── Logging setup ──────────────────────────────────────────────────────────────
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s | %(levelname)-8s | %(message)s",
)
logger = logging.getLogger(__name__)

# ── Constants ─────────────────────────────────────────────────────────────────
_FIXTURES_DIR = Path(__file__).parent

# Backtest window: January 2025
_BACKTEST_START = "20250102"   # First trading day of January 2025
_BACKTEST_END   = "20250131"

# STEP4 engine parameters (tuned parameter set used by run_sweep.py)
_ENGINE_KWARGS = {
    "min_daily_score": 4,
    "min_1h_score":    4,
    "min_15m_score":   4,
    "min_spy_score":   3,
}

_PORTFOLIO_VALUE    = 100_000.0
_RISK_PER_TRADE     = 100.0
_MIN_RISK_PER_SHARE = 0.20
_MAX_CONCURRENT     = 4


# ─────────────────────────────────────────────────────────────────────────────
# Serialisation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _bar_to_dict(bar: Bar) -> dict:
    """Serialise a Bar to a plain dict (timestamp as ISO string)."""
    return {
        "timestamp": bar.timestamp.isoformat(),
        "open":      bar.open,
        "high":      bar.high,
        "low":       bar.low,
        "close":     bar.close,
        "volume":    bar.volume,
    }


def _load_bars(
    connector:  IBKRConnector,
    symbol:     str,
    start_date: str,
    end_date:   str,
    bar_size:   str,
    delay:      float = 15.0,
) -> list[Bar]:
    """Fetch bars via a HistoricalBarFeed and return as a list."""
    import time
    feed = HistoricalBarFeed(
        connector     = connector,
        symbol        = symbol,
        start_date    = start_date,
        end_date      = end_date,
        bar_size      = bar_size,
        request_delay = 0.0,   # We manage pacing ourselves
    )
    n = feed.load()
    logger.info(f"  {symbol} {bar_size}: {n} bars loaded")
    time.sleep(delay)   # Pace between IBKR requests
    return list(feed)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    # ── 1. Load config ────────────────────────────────────────────────────────
    config_path = _PROJECT_ROOT / "config.yaml"
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    ibkr_cfg = cfg["ibkr"]

    # ── 2. Connect to IBKR ────────────────────────────────────────────────────
    logger.info("Connecting to IBKR…")
    connector = IBKRConnector(
        host      = ibkr_cfg["host"],
        port      = ibkr_cfg["port"],
        client_id = ibkr_cfg["client_id"] + 10,   # Avoid conflicts with main bot
    )
    if not connector.connect_and_run():
        logger.error("Failed to connect to IBKR — is TWS / IB Gateway running?")
        sys.exit(1)
    logger.info("Connected.")

    try:
        # Compute extended warmup start dates (match Backtester's logic)
        start_dt      = datetime.strptime(_BACKTEST_START, "%Y%m%d")
        daily_start   = (start_dt - timedelta(days=_DAILY_WARMUP_DAYS)).strftime("%Y%m%d")
        h1_start      = (start_dt - timedelta(days=_1H_WARMUP_DAYS)).strftime("%Y%m%d")

        # ── 3. Download AAPL bars ─────────────────────────────────────────────
        logger.info("Downloading AAPL bars…")

        aapl_daily = _load_bars(connector, "AAPL", daily_start, _BACKTEST_END, "1 day")
        aapl_1h    = _load_bars(connector, "AAPL", h1_start,    _BACKTEST_END, "1 hour")
        aapl_15m   = _load_bars(connector, "AAPL", _BACKTEST_START, _BACKTEST_END, "15 mins")

        # ── 4. Download SPY daily bars ────────────────────────────────────────
        logger.info("Downloading SPY daily bars…")
        spy_daily = _load_bars(connector, "SPY", daily_start, _BACKTEST_END, "1 day")

    finally:
        connector.safe_disconnect()
        logger.info("Disconnected from IBKR.")

    # ── 5. Run reference backtest ─────────────────────────────────────────────
    logger.info("Running reference backtest…")

    ticker_bars = {
        "AAPL": {
            "daily": aapl_daily,
            "1h":    aapl_1h,
            "15m":   aapl_15m,
        }
    }

    trades = Backtester.simulate_multi_ticker(
        ticker_bars        = ticker_bars,
        spy_bars           = spy_daily,
        engine_kwargs      = _ENGINE_KWARGS,
        portfolio_value    = _PORTFOLIO_VALUE,
        risk_per_trade     = _RISK_PER_TRADE,
        max_concurrent     = _MAX_CONCURRENT,
        min_risk_per_share = _MIN_RISK_PER_SHARE,
    )

    # Exclude EXPIRED trades from the winning/losing/net counts
    # (consistent with how the regression test validates results)
    from src.core.models import TradeAction
    closed = [t for t in trades if t.action != TradeAction.EXPIRED]

    total_trades   = len(closed)
    winning_trades = sum(1 for t in closed if t.pnl is not None and t.pnl > 0)
    losing_trades  = sum(1 for t in closed if t.pnl is not None and t.pnl <= 0)
    net_pnl        = round(sum(t.pnl for t in closed if t.pnl is not None), 2)

    logger.info(
        f"Reference backtest: {total_trades} trades, "
        f"{winning_trades}W / {losing_trades}L, net P&L=${net_pnl:+.2f}"
    )

    # ── 6. Serialise bars to JSON ─────────────────────────────────────────────
    fixture_files = {
        "aapl_daily.json": aapl_daily,
        "aapl_1h.json":    aapl_1h,
        "aapl_15m.json":   aapl_15m,
        "spy_daily.json":  spy_daily,
    }

    for fname, bars in fixture_files.items():
        path = _FIXTURES_DIR / fname
        with open(path, "w") as f:
            json.dump([_bar_to_dict(b) for b in bars], f, indent=2)
        logger.info(f"  Saved {len(bars)} bars → {path}")

    # ── 7. Save expected results ──────────────────────────────────────────────
    expected = {
        "total_trades":   total_trades,
        "winning_trades": winning_trades,
        "losing_trades":  losing_trades,
        "net_pnl":        net_pnl,
    }
    results_path = _FIXTURES_DIR / "expected_results.json"
    with open(results_path, "w") as f:
        json.dump(expected, f, indent=2)
    logger.info(f"  Saved expected results → {results_path}")

    # ── 8. Summary ────────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("FIXTURE GENERATION COMPLETE")
    print("=" * 60)
    print(f"  AAPL daily bars : {len(aapl_daily)}")
    print(f"  AAPL 1H bars    : {len(aapl_1h)}")
    print(f"  AAPL 15m bars   : {len(aapl_15m)}")
    print(f"  SPY daily bars  : {len(spy_daily)}")
    print(f"  Total trades    : {total_trades}")
    print(f"  Winning trades  : {winning_trades}")
    print(f"  Losing trades   : {losing_trades}")
    print(f"  Net P&L         : ${net_pnl:+.2f}")
    print(f"\nFixtures written to: {_FIXTURES_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
