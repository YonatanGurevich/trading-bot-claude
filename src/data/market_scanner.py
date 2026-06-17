"""
market_scanner.py — Market universe selection.

Returns a fixed list of the 20 most volatile mega- and large-cap US stocks.
No filtering is applied; all tickers are passed directly to the backtester.

The list was chosen for high average true range (ATR), heavy options activity,
and consistent intraday momentum — the conditions where the 5-minute reversal
strategy works best.

To customise the universe, edit VOLATILE_MEGACAP_20 below.
"""

from __future__ import annotations

import logging
from typing import List, Optional

from src.core.models import ScanResult

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Universe — 20 most volatile mega/large-cap US stocks
# ─────────────────────────────────────────────────────────────────────────────

VOLATILE_MEGACAP_20: List[str] = [
    "NVDA",   # ~$3T   — highest-ATR mega-cap; AI/GPU demand swings
    "TSLA",   # ~$900B — volatile EV/tech hybrid
    "AAPL",   # ~$3T   — highest absolute liquidity
    "AMD",    # ~$200B — leveraged to NVDA sector moves
    "META",   # ~$1.4T — large daily ranges; ad-cycle sensitivity
    "AMZN",   # ~$2T   — broad macro sensitivity
    "SMCI",   # ~$25B  — AI server play; extreme volatility
    "ARM",    # ~$160B — chip designer; tight float
    "AVGO",   # ~$800B — AI networking play; large gap risk
    "COIN",   # ~$60B  — crypto proxy; extreme beta
    "HOOD",   # ~$15B  — retail brokerage; high short interest
    "MSFT",   # ~$3T   — cloud earnings driven moves
    "GOOGL",  # ~$2T   — ad-revenue + AI news driven
    "NFLX",   # ~$400B — earnings momentum stock
    "ADBE",   # ~$250B — SaaS/creative; earnings gap risk
    "CRM",    # ~$250B — SaaS momentum; conference move risk
    "NOW",    # ~$200B — enterprise software; high growth
    "LLY",    # ~$800B — pharma momentum; weight-loss drug cycle
    "V",      # ~$600B — payments network; macro-correlated
    "MA",     # ~$500B — payments network; macro-correlated
]


# ─────────────────────────────────────────────────────────────────────────────
# MarketScanner
# ─────────────────────────────────────────────────────────────────────────────

class MarketScanner:
    """
    Returns a fixed universe of the 20 most volatile mega- and large-cap
    US stocks.  No daily bar fetching or filter evaluation is performed —
    all tickers in the universe pass through immediately.

    The IBKR connector is accepted but not used, keeping the interface
    compatible with callers that always supply one.

    Args:
        connector:  An active IBKRConnector instance (unused; kept for
                    interface compatibility with live-mode future expansion).
    """

    def __init__(self, connector) -> None:
        self.connector = connector

    # ─────────────────────────────────────────────────────────────────────────
    # Public interface
    # ─────────────────────────────────────────────────────────────────────────

    def scan(
        self,
        scan_date:   Optional[str]       = None,
        universe:    Optional[List[str]] = None,
        max_tickers: int                 = 20,
        **_kwargs,                        # absorb legacy keyword args silently
    ) -> List[ScanResult]:
        """
        Return qualifying tickers as ScanResult objects.

        Args:
            scan_date:   Ignored — no daily data is fetched.
            universe:    Override the default VOLATILE_MEGACAP_20 list.
                         Pass ``--symbols`` from the CLI to use this path.
            max_tickers: Cap on the number of results returned (default 20).
            **_kwargs:   Ignored (absorbs use_ibkr_scanner, etc.).

        Returns:
            List of ScanResult objects; one per ticker, unsorted.
        """
        tickers = list(dict.fromkeys(universe or VOLATILE_MEGACAP_20))  # dedup, preserve order
        tickers = tickers[:max_tickers]

        logger.info(
            f"Universe: {len(tickers)} tickers "
            f"({'custom' if universe else 'volatile mega-cap default'})"
        )

        results = [
            ScanResult(
                ticker           = t,
                last_close       = 0.0,   # not fetched in this mode
                avg_volume_20d   = 0.0,
                sma50_today      = 0.0,
                sma50_yesterday  = 0.0,
                sma200_today     = 0.0,
                sma200_yesterday = 0.0,
                reason           = "volatile mega-cap (no filter)",
            )
            for t in tickers
        ]

        logger.info(f"Scan complete: {len(results)} tickers selected")
        return results
