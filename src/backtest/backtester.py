"""
backtester.py — Orchestrates the full backtest pipeline.

Workflow
────────
  1. Run MarketScanner  →  list of qualifying tickers
  2. Load SPY daily bars once (market bias filter used by the strategy)
  3. Log scanner results
  4. For each ticker:
       a. Load three timeframe feeds:
            • Daily bars (extended history for SMA200 warmup)
            • 1-Hour bars (intermediate confirmation)
            • 15-Minute bars (entry trigger — primary simulation feed)
       b. Align the three feeds: for each 15m bar, first flush any daily/1H
          bars whose timestamp is ≤ the 15m bar's timestamp to the engine.
       c. Feed the 15m bar to the engine via process_15m().
       d. On entry signal: open a Position, log ENTRY.
       e. On each subsequent 15m bar: check SL/TP; close and log if hit.
       f. Safety net: EXPIRED if position survives to end of data.
  5. Compile BacktestResult from all completed trades.
  6. Write daily P&L breakdown (grouped by exit date).
  7. Write total P&L summary.

Timeframe alignment note:
  IBKR returns intraday bar timestamps as naive UTC datetimes (formatDate=1).
  Daily bar timestamps carry just the date portion as a naive datetime at
  midnight UTC.  We convert all timestamps to Eastern time before any
  chronological comparison.

Daily-bar look-ahead defence (see ``_daily_sessions``):
  A daily bar's naive-UTC midnight stamp converts to 19:00 ET on the PREVIOUS
  calendar day, so a naive ``daily_et <= intraday_et`` flush gate hands the
  engines session D's daily bar — including its close, high and low — before
  session D's first intraday bar.  Live trading cannot see that bar until
  16:00 ET, so the backtest would be trading on information that does not
  exist yet.  Every daily / SPY-daily / VIX flush loop below therefore gates
  on the *session date* instead:

      flush daily bar for session S  ⟺  S < session date of the current bar

  i.e. an engine deciding a trade during session D can only ever see daily
  bars for sessions ≤ D-1.  Intraday (15m / 5m / 1H) flushing is unchanged —
  those timestamps are already true bar-close-ordered.

Position resolution rules (when both SL and TP fall within one bar's range):
  • Bar opens at or below SL              → gap-down SL hit at open
  • Bar opens at or above TP              → gap-up  TP hit at open
  • Both SL and TP within the bar's range → SL hit (conservative)
  • Only TP within the bar's range        → TP hit at TP price
  • Only SL within the bar's range        → SL hit at SL price

Day-trading session rules (US Eastern time):
  • No new entries at 15:30 ET or later   → last valid trigger bar opens at 15:15 ET
  • Force-close any open position at the 15:45 ET bar open (EOD action)
    — one 15m candle before the 16:00 market close

Timestamp convention (ENTRY and EXIT logs):
  Bars carry bar-OPEN timestamps (IBKR convention), but all trade events —
  ENTRY, SL_HIT, TP_HIT, EOD, EMERGENCY — are stamped at bar CLOSE
  (bar.timestamp + bar_duration).  This matches the industry norm of using
  a single, consistent timestamp convention across both sides of a trade
  (Backtrader/LEAN/Nautilus style) so the trades log never shows an entry
  and exit colliding at the same second when they occur on consecutive bars.
"""

from __future__ import annotations

import calendar
import logging
import math
import time
from dataclasses import dataclass
from datetime import date, datetime, time as dtime, timedelta
from typing import Any, Dict, List, Optional, Set
from zoneinfo import ZoneInfo

from src.data.bar_builder import aggregate_session_1h_from_15m, bar_1h_duration
from src.data.historical_bar_feed import HistoricalBarFeed
from src.execution.ibkr_connector import IBKRConnector
from src.data.market_scanner import MarketScanner
from src.core.models import (
    Bar, BacktestResult, EntrySignal,
    ScanResult, Trade, TradeAction,
)
from src.strategy.base import StrategyBase
from src.strategy.strategy_engine import StrategyEngine
from src.strategy.strategy_engine_5m import StrategyEngine5Min
from src.strategy.bearish_confluence_engine import BearishConfluenceEngine
from src.strategy.higher_lows_consolidation_breakout import HigherLowsConsolidationBreakout
from src.strategy.lower_highs_consolidation_breakdown import LowerHighsConsolidationBreakdown
from src.strategy.ccs_engine import CCSEngine
from src.core.trade_logger import TradeLogger
from src.core.trading_decisions_logger import log_bar as _td_log_bar
from src.backtest.progress_reporter import ProgressReporter

logger = logging.getLogger(__name__)

# IBKR returns intraday bar timestamps as naive UTC datetimes (formatDate=1).
# We must convert to Eastern time for any time-of-day comparisons.
_UTC = ZoneInfo("UTC")
_ET  = ZoneInfo("America/New_York")

# Extra calendar days of daily/1H history to load before start_date.
# Needed so SMA(200) and EMA(50) have a full warm-up period before the
# first 15m bar is processed.
_DAILY_WARMUP_DAYS: int = 310   # ~200 trading days + buffer
_1H_WARMUP_DAYS:    int = 90    # ~60 trading days + buffer (for EMA50)
_15M_WARMUP_DAYS:   int = 14    # calendar days; ≥ 40 15m bars needed (MACD warmup)
_5M_WARMUP_DAYS:    int = 7     # calendar days; ≥ 40 5m bars needed (MACD warmup)

# SPY ticker used for the market-wide bias filter
_SPY_TICKER: str = "SPY"


# VIX index — loaded alongside SPY for volatility-regime analytics
_VIX_SYMBOL: str = "VIX"

# Hard-coded sector mapping for the VOLATILE_MEGACAP_20 + MAG-7+ universe.
# Used to populate the SECTOR column in the entry context analytics.
_SECTOR_MAP: Dict[str, str] = {
    "NVDA":  "Semiconductors",
    "TSLA":  "Consumer Discretionary",
    "AAPL":  "Tech",
    "AMD":   "Semiconductors",
    "META":  "Tech",
    "AMZN":  "Consumer Discretionary",
    "SMCI":  "Tech",
    "ARM":   "Semiconductors",
    "AVGO":  "Semiconductors",
    "COIN":  "Financials",
    "HOOD":  "Financials",
    "MSFT":  "Tech",
    "GOOGL": "Tech",
    "GOOG":  "Tech",
    "NFLX":  "Communication Services",
    "ADBE":  "Tech",
    "CRM":   "Tech",
    "NOW":   "Tech",
    "LLY":   "Healthcare",
    "V":     "Financials",
    "MA":    "Financials",
    "SHOP":  "Tech",
    "AFRM":  "Financials",
    "CRWD":  "Tech",
}

# Day-trading session rules (all times in US/Eastern):
#   • No new entries before 10:30 ET — first hour of trading is excluded due to
#     outsized strategy losses caused by erratic open-range price action
#   • No new entries at or after 15:30 ET (30 min before close)
#   • Any open position is force-closed at the 15:45 ET bar open (one candle before close)
_NO_ENTRY_BEFORE      = dtime(10, 30)   # 10:30 ET — first valid entry bar opens at 10:30
_NO_ENTRY_AT_OR_AFTER = dtime(15, 30)   # 15:30 ET — last bar that may trigger entry is 15:15
_FORCE_CLOSE_AT       = dtime(15, 45)   # 15:45 ET — force EOD close at this bar's open


# ─────────────────────────────────────────────────────────────────────────────
# Session-date helpers — the daily-bar look-ahead defence
# ─────────────────────────────────────────────────────────────────────────────

def _daily_sessions(bars: List[Bar]) -> List[date]:
    """
    Return the session date of each *daily* bar, in the same order.

    Daily bars are date-stamped at naive-UTC midnight, so the date part of
    the timestamp already IS the session — it must NOT be converted to ET
    (that would shift it back to the previous calendar day, which is exactly
    the bug this helper exists to prevent).

    Args:
        bars: Daily bars in chronological order.

    Returns:
        One :class:`datetime.date` per input bar.
    """
    return [b.timestamp.date() for b in bars]


def _session_gap_pct(bars: List[Bar], flushed: int, session: date) -> str:
    """
    Percent gap between *session*'s open and the prior session's close.

    The entry-context analytics used to read this off the most recently
    flushed daily bar.  Now that flushing stops at session D-1, the current
    session's daily bar is the first UNflushed one — ``bars[flushed]``.  Only
    its ``open`` is read, which is public information at 09:30 ET, so this
    stays free of look-ahead while preserving the field's meaning.

    Args:
        bars:    Full daily bar list for the symbol, chronological.
        flushed: Number of daily bars already flushed to the engines, i.e.
                 the index of the current session's bar (if it exists).
        session: The ET session the entry occurred in.

    Returns:
        Formatted percentage (e.g. ``"-1.23"``), or ``""`` when the gap
        cannot be computed (no prior bar, or no daily bar for *session*).
    """
    if flushed < 1 or flushed >= len(bars):
        return ""
    today = bars[flushed]
    if today.timestamp.date() != session:
        return ""
    prev_close = bars[flushed - 1].close
    if prev_close == 0:
        return ""
    return f"{((today.open - prev_close) / prev_close) * 100:.2f}"


# ─────────────────────────────────────────────────────────────────────────────
# Internal representation of an open position
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class _Position:
    """
    Tracks a single open trade while the Backtester monitors it for SL/TP.

    Separated from Trade to keep position-management state out of the model.

    The ``engine`` field stores a reference to the strategy engine instance
    that generated the signal for this position.  It is used for
    engine-specific checks on the owning engine (e.g. emergency-exit polling)
    without affecting sibling engines running on the same ticker.
    Cooldown is NOT cleared on close — the 5-bar post-signal cooldown must
    elapse naturally, matching live behavior.
    """
    trade:       Trade
    stop_loss:   float
    take_profit: float
    engine:      Optional[StrategyBase] = None   # Engine that opened this position
    direction:   str = "long" # "long" or "short"


# ─────────────────────────────────────────────────────────────────────────────
# Backtester
# ─────────────────────────────────────────────────────────────────────────────

class Backtester:
    """
    Runs a complete multi-timeframe backtest: scanner → data loading →
    bar simulation → results.

    Args:
        connector:      Active IBKRConnector (must be connected).
        trade_logger:   Initialised TradeLogger (setup() already called).
        scan_date:      Date for the market scanner, "YYYYMMDD".
        start_date:     First date of the 15m bar backtest, "YYYYMMDD".
        end_date:       Last  date of the 15m bar backtest, "YYYYMMDD".
        max_tickers:    Cap on the number of tickers to process (default 20).
        request_delay:  Seconds between IBKR data requests (pacing guard).
        manual_symbols: When provided, bypass the default universe.
    """

    def __init__(
        self,
        connector:      IBKRConnector,
        trade_logger:   TradeLogger,
        scan_date:      str,
        start_date:     str,
        end_date:       str,
        max_tickers:    int   = 20,
        request_delay:  float = 15.0,
        manual_symbols: Optional[List[str]] = None,
    ) -> None:
        self.connector      = connector
        self.trade_logger   = trade_logger
        self.scan_date      = scan_date
        self.start_date     = start_date
        self.end_date       = end_date
        self.max_tickers    = max_tickers
        self.request_delay  = request_delay
        self.manual_symbols = manual_symbols

        # Computed extended start dates for warmup feeds
        start_dt = datetime.strptime(start_date, "%Y%m%d")
        self._daily_start = (
            start_dt - timedelta(days=_DAILY_WARMUP_DAYS)
        ).strftime("%Y%m%d")
        self._1h_start = (
            start_dt - timedelta(days=_1H_WARMUP_DAYS)
        ).strftime("%Y%m%d")

        # Populated during run()
        self._all_trades:   List[Trade]      = []
        self._scan_results: List[ScanResult] = []
        self._spy_daily:    List[Bar]        = []  # Shared across all tickers
        self._vix_daily:    List[Bar]        = []  # VIX index for volatility regime

    # ─────────────────────────────────────────────────────────────────────────
    # Public interface
    # ─────────────────────────────────────────────────────────────────────────

    def run(self) -> BacktestResult:
        """
        Execute the full backtest pipeline.

        Returns:
            BacktestResult containing aggregate performance statistics.
        """
        sep = "=" * 70
        logger.info(sep)
        logger.info(
            f"BACKTEST START  "
            f"scan={self.scan_date}  "
            f"period={self.start_date}→{self.end_date}"
        )
        logger.info(sep)

        # ── Step 1: Market scanner ────────────────────────────────────────────
        self._scan_results = self._run_scanner()

        if not self._scan_results:
            logger.warning("No tickers passed the scanner — nothing to backtest.")
            return self._build_result(tickers_scanned=0)

        scan_date_fmt = datetime.strptime(self.scan_date, "%Y%m%d").strftime("%Y-%m-%d")
        self.trade_logger.log_scan_results(self._scan_results, scan_date_fmt)

        # ── Step 2: Load SPY daily bars (market bias filter) ─────────────────
        logger.info("Loading SPY daily bars for market bias filter…")
        self._spy_daily = self._load_daily_bars(_SPY_TICKER)
        logger.info(f"  SPY: {len(self._spy_daily)} daily bars loaded")
        time.sleep(self.request_delay)  # Pace after SPY request

        # ── Step 2b: Load VIX daily bars (volatility regime context) ────────
        logger.info("Loading VIX daily bars for entry context analytics…")
        self._vix_daily = self._load_vix_daily()
        logger.info(f"  VIX: {len(self._vix_daily)} daily bars loaded")
        time.sleep(self.request_delay)

        # ── Step 3: Per-ticker backtest ───────────────────────────────────────
        tickers:        List[str] = [r.ticker for r in self._scan_results]
        tickers_traded: Set[str]  = set()

        for idx, ticker in enumerate(tickers):
            logger.info(f"\n[{idx + 1}/{len(tickers)}] {ticker}")

            # Pace between tickers (3 IBKR requests each → significant pacing)
            if idx > 0:
                time.sleep(self.request_delay)

            try:
                trades = self._backtest_ticker(ticker)
            except Exception as exc:
                logger.error(f"  {ticker}: unexpected error — {exc}", exc_info=True)
                continue

            if trades:
                tickers_traded.add(ticker)
                self._all_trades.extend(trades)
                logger.info(f"  → {len(trades)} trade(s) generated")
            else:
                logger.info(f"  → no trades generated")

        # ── Step 4: Daily P&L breakdown (grouped by exit date) ───────────────
        self.trade_logger.log_daily_pnl(self._all_trades)

        # ── Step 5: Overall summary + TOTAL P&L ──────────────────────────────
        result = self._build_result(
            tickers_scanned = len(self._scan_results),
            tickers_traded  = len(tickers_traded),
        )
        self.trade_logger.log_backtest_summary(result, self._all_trades)
        return result

    # ─────────────────────────────────────────────────────────────────────────
    # Scanner step
    # ─────────────────────────────────────────────────────────────────────────

    def _run_scanner(self) -> List[ScanResult]:
        """Delegate to MarketScanner and return the ticker universe."""
        logger.info("Running market scanner…")
        scanner = MarketScanner(connector=self.connector)
        return scanner.scan(
            scan_date   = self.scan_date,
            universe    = self.manual_symbols,
            max_tickers = self.max_tickers,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Data loading helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _load_bars(
        self,
        symbol:     str,
        start_date: str,
        bar_size:   str,
    ) -> List[Bar]:
        """
        Load historical bars from IBKR for one symbol and timeframe.

        Applies IBKR pacing (request_delay) between successive calls within
        the same ticker via the caller (_backtest_ticker) rather than here,
        so this method is purely a thin wrapper.

        Args:
            symbol:     Ticker symbol.
            start_date: Earliest bar date (may be before backtest start_date
                        to provide indicator warm-up history).
            bar_size:   IBKR bar size string, e.g. "15 mins", "1 hour", "1 day".

        Returns:
            List of Bar objects in chronological order.
        """
        feed = HistoricalBarFeed(
            connector  = self.connector,
            symbol     = symbol,
            start_date = start_date,
            end_date   = self.end_date,
            bar_size   = bar_size,
        )
        feed.load()
        return list(feed)

    def _load_daily_bars(self, symbol: str) -> List[Bar]:
        """Load daily bars from _daily_start to end_date for one symbol."""
        return self._load_bars(symbol, self._daily_start, "1 day")

    # ─────────────────────────────────────────────────────────────────────────
    # Per-ticker backtest
    # ─────────────────────────────────────────────────────────────────────────

    def _backtest_ticker(self, ticker: str) -> List[Trade]:
        """
        Run the full bar simulation for one ticker and return its trades.

        Data loading (three IBKR requests):
          1. Daily bars (extended start for SMA200 warmup)
          2. 1-Hour bars (extended start for EMA50 warmup)
          3. 15-Minute bars (primary simulation feed, from backtest start_date)

        Alignment:
          The 15m bars drive the simulation clock.  Before each 15m bar is
          processed, any 1H bars that have already closed are flushed into
          the engine, maintaining chronological order across timeframes.
          Daily bars are flushed on a *session* gate rather than a timestamp
          gate — only sessions strictly before the current bar's session are
          visible (see the module docstring's look-ahead note).

        Returns:
            List of Trade objects (both closed and EXPIRED).
        """
        # ── Load all three timeframes ─────────────────────────────────────────
        logger.info(f"  {ticker}: loading daily bars…")
        bars_daily = self._load_bars(ticker, self._daily_start, "1 day")
        logger.info(f"  {ticker}: {len(bars_daily)} daily bars")

        if not bars_daily:
            logger.warning(f"  {ticker}: no daily bars — skipping")
            return []

        time.sleep(self.request_delay)   # Pace between requests

        logger.info(f"  {ticker}: loading 1H bars (warmup only)…")
        # IBKR's cached 1H bars are TWS-aligned (first bar 09:30–10:00 is 30m,
        # subsequent bars 10:00–11:00, 11:00–12:00, …).  Used only for the
        # pre-simulation warmup portion of the buffer; simulation-period 1H
        # bars are rebuilt from 15m bars below so they're bit-identical to
        # what live's H1Accumulator emits from 15m ticks.
        bars_1h_cache = self._load_bars(ticker, self._1h_start, "1 hour")
        logger.info(f"  {ticker}: {len(bars_1h_cache)} 1H cache bars")

        time.sleep(self.request_delay)   # Pace between requests

        logger.info(f"  {ticker}: loading 15m bars…")
        bars_15m = self._load_bars(ticker, self.start_date, "15 mins")
        logger.info(f"  {ticker}: {len(bars_15m)} 15m bars")

        if not bars_15m:
            logger.warning(f"  {ticker}: no 15m bars — skipping")
            return []

        # ── Hybrid 1H series (cache warmup + aggregated simulation) ──────────
        sim_start_ts = datetime.strptime(self.start_date, "%Y%m%d") \
            .replace(tzinfo=_UTC)
        bars_1h_warmup = [b for b in bars_1h_cache
                          if b.timestamp.replace(tzinfo=_UTC) < sim_start_ts]
        bars_1h_session = aggregate_session_1h_from_15m(bars_15m)
        bars_1h = bars_1h_warmup + bars_1h_session
        logger.info(
            f"  {ticker}: 1H series = {len(bars_1h_warmup)} cache warmup + "
            f"{len(bars_1h_session)} sim-aggregate = {len(bars_1h)} total"
        )

        # ── Initialise engine and inject SPY data ─────────────────────────────
        engine:   StrategyEngine      = StrategyEngine(ticker=ticker, track_scores=False)
        position: Optional[_Position] = None
        trades:   List[Trade]         = []

        # ── Pointers for lazy daily/1H/SPY flushing ──────────────────────────
        # We advance these indices as we iterate 15m bars so each timeframe
        # only sees bars that have closed at or before the current 15m bar.
        # SPY is flushed lazily (not pre-loaded) so the filter always uses
        # the contemporaneous SPY bar rather than the final bar.
        daily_idx: int = 0
        h1_idx:    int = 0
        spy_idx:   int = 0
        vix_idx:   int = 0

        # ── Convert daily/1H/SPY/VIX bars to ET-aware for comparison ────────
        # IBKR daily bars: timestamp is midnight UTC on the bar date.
        # Intraday bars: naive UTC.  We attach UTC tz then convert to ET.
        def _to_et(ts: datetime) -> datetime:
            return ts.replace(tzinfo=_UTC).astimezone(_ET)

        bars_1h_et    = [_to_et(b.timestamp) for b in bars_1h]

        # Daily / SPY / VIX flushing is gated on the SESSION date, never on the
        # UTC-midnight timestamp (which converts to 19:00 ET the day BEFORE the
        # session and would leak the session's own close).  See module docstring.
        daily_sessions = _daily_sessions(bars_daily)
        spy_sessions   = _daily_sessions(self._spy_daily)
        vix_sessions   = _daily_sessions(self._vix_daily)

        # ── Main bar loop (15m is the simulation clock) ───────────────────────
        for bar_15m in bars_15m:
            bar_15m_et = _to_et(bar_15m.timestamp)
            cur_session = bar_15m_et.date()
            _td_log_bar(ticker, "15m", bar_15m)

            # Flush daily bars for sessions STRICTLY BEFORE this bar's session.
            # Session D's own daily bar only becomes visible on session D+1 —
            # exactly what live sees, where it does not exist until 16:00 ET.
            while daily_idx < len(bars_daily) and daily_sessions[daily_idx] < cur_session:
                _td_log_bar(ticker, "daily", bars_daily[daily_idx])
                engine.update_daily(bars_daily[daily_idx])
                daily_idx += 1

            # NOTE: 1H bars are flushed AFTER process_15m to match live order —
            # the live bar scheduler enqueues the 15m bar before the 1H bar,
            # so process_15m evaluates against the PREVIOUS 1H bar and the
            # newly-closed 1H bar only reaches the buffer for the next cycle.

            # Flush SPY daily bars (lazy, same session gate as the ticker's) —
            # the market gate must not see today's SPY close either.
            while spy_idx < len(self._spy_daily) and spy_sessions[spy_idx] < cur_session:
                _td_log_bar("SPY", "spy_daily", self._spy_daily[spy_idx])
                engine.update_spy_daily(self._spy_daily[spy_idx])
                spy_idx += 1

            # Advance VIX flush pointer (no engine consumption — analytics only)
            while vix_idx < len(self._vix_daily) and vix_sessions[vix_idx] < cur_session:
                vix_idx += 1

            bar_et_time = bar_15m_et.time()

            # ── Day-trading EOD close: force-close at 15:45 ET bar open ──────
            # One candle before the 16:00 close; exit at the bar's open price.
            # Timestamp stamped at bar close (16:00 ET) to match entry convention.
            if position is not None and bar_et_time >= _FORCE_CLOSE_AT:
                closed = self._close(
                    position.trade,
                    bar_15m.timestamp + timedelta(minutes=15),
                    bar_15m.open,
                    TradeAction.EOD,
                )
                trades.append(closed)
                self.trade_logger.log_exit(closed)
                position = None

            # ── SL / TP check (priority: always before new entries) ───────────
            if position is not None:
                closed = self._check_exit(position, bar_15m, bar_dur_min=15)
                if closed is not None:
                    trades.append(closed)
                    self.trade_logger.log_exit(closed)
                    position = None

            # ── Feed 15m bar to engine (always — keeps indicators current) ────
            signal = engine.process_15m(bar_15m)

            # Flush 1H bars whose CLOSE time is at or before this 15m bar's
            # close.  Runs AFTER process_15m so the live ordering is preserved:
            # the just-completed 1H bar reaches the engine on the NEXT 15m.
            # TWS-aligned 1H bars have variable duration — the session-opener
            # (09:30 ET) is 30 minutes; all other bars are 60 minutes.
            bar_15m_close_et = bar_15m_et + timedelta(minutes=15)
            while (h1_idx < len(bars_1h) and
                   bars_1h_et[h1_idx] + bar_1h_duration(bars_1h_et[h1_idx])
                   <= bar_15m_close_et):
                _td_log_bar(ticker, "1h", bars_1h[h1_idx])
                engine.update_1h(bars_1h[h1_idx])
                h1_idx += 1

            # ── Entry-delay cooldown reset ────────────────────────────────
            if signal is not None and bar_et_time < _NO_ENTRY_BEFORE:
                engine.reset()

            # ── New entry: only when flat AND before the no-entry cutoff ─────
            # No new entries before 10:30 ET or at/after 15:30 ET.
            if position is None and signal is not None and _NO_ENTRY_BEFORE <= bar_et_time < _NO_ENTRY_AT_OR_AFTER:
                trade = self._signal_to_trade(signal)
                if trade.shares == 0:
                    logger.warning(
                        f"  {ticker}: signal skipped — 0 shares "
                        f"(entry=${signal.entry_price:.2f}, "
                        f"risk/share=${signal.entry_price - signal.stop_loss:.4f})"
                    )
                else:
                    # Compute analytics context for this entry
                    trade.entry_context = self._compute_entry_context(
                        ticker           = ticker,
                        entry_time       = trade.entry_time,
                        ticker_daily     = bars_daily,
                        ticker_daily_idx = daily_idx,
                        spy_daily        = self._spy_daily,
                        spy_idx          = spy_idx,
                        vix_daily        = self._vix_daily,
                        vix_idx          = vix_idx,
                    )
                    position = _Position(
                        trade       = trade,
                        stop_loss   = trade.stop_loss,
                        take_profit = trade.take_profit,
                    )
                    self.trade_logger.log_entry(trade)

        # NOTE: a vestigial tqdm progress-bar teardown block used to sit here
        # referencing _cur_sim_month / _cur_sim_year / _month_pbar / _year_pbar.
        # None of those names has ever been assigned in this file (dead since
        # the initial commit), so every call raised NameError on the way out.
        # Progress reporting now lives in simulate_multi_ticker via
        # ProgressReporter; the block was removed rather than reconstructed.

        # ── Safety net: position still open at end of all bars ────────────────
        if position is not None:
            self._expire_position(position, trades)

        return trades

    # ─────────────────────────────────────────────────────────────────────────
    # Position management helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _check_exit(self, pos: _Position, bar: Bar, bar_dur_min: int = 15) -> Optional[Trade]:
        """
        Determine whether the current bar triggers an SL or TP exit.

        Priority rules (handles gaps and same-bar SL+TP overlap):
          1. Open at or below SL  →  SL hit at open (gap down)
          2. Open at or above TP  →  TP hit at open (gap up)
          3. Both SL and TP within bar range  →  SL hit (conservative)
          4. Only TP within range  →  TP hit at TP price
          5. Only SL within range  →  SL hit at SL price

        Exit timestamps are stamped at bar CLOSE (bar.timestamp + bar_dur_min),
        matching the bar-close convention used for ENTRY events so entries and
        exits share a single timestamp convention across the trades log.

        Returns:
            The closed Trade, or None if position remains open.
        """
        sl = pos.stop_loss
        tp = pos.take_profit
        t  = pos.trade
        ts = bar.timestamp + timedelta(minutes=bar_dur_min)

        if pos.direction == "short":
            # Short: SL is above entry, TP is below entry.
            if bar.open >= sl:
                return self._close(t, ts, bar.open, TradeAction.SL_HIT)
            if bar.open <= tp:
                return self._close(t, ts, bar.open, TradeAction.TP_HIT)
            if bar.high >= sl and bar.low <= tp:
                return self._close(t, ts, sl, TradeAction.SL_HIT)
            if bar.high >= sl:
                return self._close(t, ts, sl, TradeAction.SL_HIT)
            if bar.low <= tp:
                return self._close(t, ts, tp, TradeAction.TP_HIT)
            return None
        else:
            # Long: SL is below entry, TP is above entry.
            if bar.open <= sl:
                return self._close(t, ts, bar.open, TradeAction.SL_HIT)
            if bar.open >= tp:
                return self._close(t, ts, bar.open, TradeAction.TP_HIT)
            if bar.low <= sl and bar.high >= tp:
                return self._close(t, ts, sl, TradeAction.SL_HIT)
            if bar.high >= tp:
                return self._close(t, ts, tp, TradeAction.TP_HIT)
            if bar.low <= sl:
                return self._close(t, ts, sl, TradeAction.SL_HIT)
            return None

    @staticmethod
    def _close(
        trade:      Trade,
        exit_time:  datetime,
        exit_price: float,
        action:     TradeAction,
    ) -> Trade:
        """
        Fill in exit fields on a Trade and compute P&L.

        pnl     = total dollar P&L = (exit − entry) × shares
        pnl_pct = percentage move on the entry price (per share)
        """
        trade.exit_time  = exit_time
        trade.exit_price = exit_price
        trade.action     = action
        # Short positions profit when price falls: infer direction from SL placement.
        # Short: stop_loss > entry_price (SL is above entry).
        is_short  = trade.stop_loss > trade.entry_price
        per_share = (trade.entry_price - exit_price) if is_short else (exit_price - trade.entry_price)
        trade.pnl     = per_share * trade.shares
        trade.pnl_pct = (per_share / trade.entry_price) * 100
        return trade

    def _expire_position(self, pos: _Position, trades: List[Trade]) -> None:
        """
        Mark a trade still open when the backtest period ends.

        Records it as EXPIRED with the entry price as exit price (zero P&L)
        so it appears clearly in the trade log rather than being silently lost.
        """
        trade            = pos.trade
        trade.exit_time  = datetime.strptime(self.end_date, "%Y%m%d")
        trade.exit_price = trade.entry_price   # Neutral placeholder
        trade.action     = TradeAction.EXPIRED
        trade.pnl        = 0.0
        trade.pnl_pct    = 0.0
        trades.append(trade)
        self.trade_logger.log_exit(trade)
        logger.info(
            f"  {trade.ticker} trade still open at backtest end — marked EXPIRED"
        )

    @staticmethod
    def _signal_to_trade(
        signal:          EntrySignal,
        risk_per_trade:  float = 100.0,
        max_notional:    float = 100_000.0,
    ) -> Trade:
        """
        Convert an EntrySignal into a Trade object with position sizing applied.

        Sizing rules:
          1. shares = floor(risk_per_trade / risk_per_share)
             where risk_per_share = entry_price − stop_loss
          2. Hard cap: shares × entry_price ≤ max_notional
          3. No fractional shares; minimum is 0 (signal skipped by caller).

        Args:
            signal:         The entry signal from the strategy engine.
            risk_per_trade: Dollar amount risked per trade (default $100).
            max_notional:   Maximum position size in dollars (default $100k).
        """
        risk_per_share = signal.entry_price - signal.stop_loss

        if risk_per_share <= 0:
            shares = 0
        else:
            effective_risk    = risk_per_trade * signal.risk_multiplier
            shares            = math.floor(effective_risk / risk_per_share)
            max_shares_by_cap = math.floor(max_notional / signal.entry_price)
            shares            = min(shares, max_shares_by_cap)

        return Trade(
            ticker      = signal.ticker,
            # Bar timestamps are bar-OPEN time (IBKR convention).  The signal
            # fires at bar CLOSE (+15 min), which is when the entry order is
            # placed.  Use close time so trades.tsv aligns with decisions log.
            entry_time  = signal.bar.timestamp + timedelta(minutes=15),
            entry_price = signal.entry_price,
            stop_loss   = signal.stop_loss,
            take_profit = signal.take_profit,
            pattern     = signal.pattern.value,
            shares      = shares,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # VIX index loading
    # ─────────────────────────────────────────────────────────────────────────

    def _load_vix_daily(self) -> List[Bar]:
        """
        Load daily VIX bars from IBKR using the index contract.

        Falls back gracefully to an empty list if VIX data is unavailable
        (e.g. IBKR doesn't support IND contracts on this account).
        """
        try:
            from src.data.historical_bar_feed import HistoricalBarFeed
            # VIX is an index — use the connector's index method directly.
            # We need bars from _daily_start to end_date (same range as SPY).
            end_dt_str = datetime.strptime(self.end_date, "%Y%m%d").strftime("%Y%m%d %H:%M:%S")
            start_dt   = datetime.strptime(self._daily_start, "%Y%m%d")
            end_dt     = datetime.strptime(self.end_date, "%Y%m%d")
            total_days = (end_dt - start_dt).days + 10
            duration   = f"{math.ceil(total_days / 365)} Y" if total_days > 365 else f"{total_days} D"
            return self.connector.fetch_index_bars(
                symbol       = _VIX_SYMBOL,
                end_datetime = end_dt_str,
                duration     = duration,
                bar_size     = "1 day",
                what_to_show = "TRADES",
            )
        except Exception as exc:
            logger.warning(f"Could not load VIX data — VIX_LEVEL will be empty: {exc}")
            return []

    # ─────────────────────────────────────────────────────────────────────────
    # Entry context computation
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _compute_entry_context(
        ticker:          str,
        entry_time:      datetime,
        ticker_daily:    List[Bar],
        ticker_daily_idx: int,
        spy_daily:       List[Bar],
        spy_idx:         int,
        vix_daily:       List[Bar],
        vix_idx:         int,
    ) -> Dict[str, str]:
        """
        Compute the 10 analytics columns captured at ENTRY time.

        All values are stringified for direct TSV output.  Returns a dict
        keyed by column name (matching _CONTEXT_COLS in trade_logger).

        Uses bars that have already been flushed up to the current 15m bar,
        so indices point one past the most recently consumed bar.  Because
        daily flushing stops at the previous session (look-ahead defence),
        ``bars[idx - 1]`` is the PRIOR session's bar and ``bars[idx]`` is the
        entry session's.  Return/trend fields are therefore measured as of
        the prior close — the information set a live decision actually has —
        while the two GAP fields read only the entry session's *open*, which
        is public at 09:30 ET (see :func:`_session_gap_pct`).

        Args:
            ticker:           Ticker symbol (for sector lookup).
            entry_time:       Naive UTC timestamp of the 15m trigger bar.
            ticker_daily:     Full list of ticker daily bars.
            ticker_daily_idx: Index of next un-flushed ticker daily bar
                              (i.e. bars[:idx] have been consumed).
            spy_daily:        Full list of SPY daily bars.
            spy_idx:          Index of next un-flushed SPY daily bar.
            vix_daily:        Full list of VIX daily bars.
            vix_idx:          Index of next un-flushed VIX daily bar.
        """
        ctx: Dict[str, str] = {}

        # Helper: percentage return between two prices
        def _pct(current: float, previous: float) -> str:
            if previous == 0:
                return ""
            return f"{((current - previous) / previous) * 100:.2f}"

        # ── ENTRY_HOUR ───────────────────────────────────────────────────────
        entry_et = entry_time.replace(tzinfo=_UTC).astimezone(_ET)
        ctx["ENTRY_HOUR"] = str(entry_et.hour)

        # ── SECTOR ───────────────────────────────────────────────────────────
        ctx["SECTOR"] = _SECTOR_MAP.get(ticker, "")

        # ── SPX (SPY proxy) analytics ────────────────────────────────────────
        # spy_daily[:spy_idx] are the SPY bars flushed so far (through the
        # PRIOR session); spy_daily[spy_idx] is the entry session's own bar.
        spy_flushed = spy_idx  # number of SPY daily bars consumed
        _gap = _session_gap_pct(spy_daily, spy_flushed, entry_et.date())
        if _gap:
            ctx["SPX_GAP_PCT"] = _gap
        if spy_flushed >= 6:
            ctx["SPX_5D_PCT"] = _pct(
                spy_daily[spy_flushed - 1].close,
                spy_daily[spy_flushed - 6].close,
            )
        if spy_flushed >= 21:
            ctx["SPX_20D_PCT"] = _pct(
                spy_daily[spy_flushed - 1].close,
                spy_daily[spy_flushed - 21].close,
            )
        # SPX_ABOVE_200MA: simple average of last 200 daily closes
        if spy_flushed >= 200:
            sma200 = sum(
                spy_daily[i].close for i in range(spy_flushed - 200, spy_flushed)
            ) / 200.0
            ctx["SPX_ABOVE_200MA"] = str(spy_daily[spy_flushed - 1].close > sma200)

        # ── Ticker analytics ─────────────────────────────────────────────────
        td_flushed = ticker_daily_idx
        _tgap = _session_gap_pct(ticker_daily, td_flushed, entry_et.date())
        if _tgap:
            ctx["TICKER_GAP_PCT"] = _tgap
        if td_flushed >= 6:
            ctx["TICKER_5D_PCT"] = _pct(
                ticker_daily[td_flushed - 1].close,
                ticker_daily[td_flushed - 6].close,
            )
        if td_flushed >= 21:
            ctx["TICKER_20D_PCT"] = _pct(
                ticker_daily[td_flushed - 1].close,
                ticker_daily[td_flushed - 21].close,
            )

        # ── VIX_LEVEL ────────────────────────────────────────────────────────
        vix_flushed = vix_idx
        if vix_flushed >= 1:
            ctx["VIX_LEVEL"] = f"{vix_daily[vix_flushed - 1].close:.2f}"

        return ctx

    # ─────────────────────────────────────────────────────────────────────────
    # Pre-loaded data simulation (used by run_sweep.py)
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def simulate_from_bars(
        ticker:             str,
        bars_daily:         List[Bar],
        bars_1h:            List[Bar],
        bars_15m:           List[Bar],
        spy_bars:           List[Bar],
        engine_kwargs:      dict,
        risk_per_trade:     float = 100.0,
        max_notional:       float = 100_000.0,
        min_risk_per_share: float = 0.20,
        engine_class:       type  = StrategyEngine,
        indicator_store:    Optional[Any] = None,
    ) -> List[Trade]:
        """
        Run the full bar simulation for one ticker using pre-loaded data.

        This is identical in logic to _backtest_ticker() but accepts bars
        directly instead of fetching them from IBKR.  Used by run_sweep.py
        so data is loaded once and reused across all parameter configurations.

        Args:
            ticker:             Ticker symbol.
            bars_daily:         Daily bars (extended history for SMA200 warmup).
            bars_1h:            1-Hour bars (extended history for EMA50 warmup).
            bars_15m:           15-Minute bars (primary simulation feed).
            spy_bars:           SPY daily bars for the market bias filter.
            engine_kwargs:      Keyword arguments forwarded to engine_class().
            risk_per_trade:     Dollar amount risked per trade (default $100).
            max_notional:       Maximum position size in dollars (default $100k).
            min_risk_per_share: Skip signals where SL is less than this many
                                dollars below entry (default $0.20).
            engine_class:       Strategy engine class to instantiate.  Defaults
                                to StrategyEngine (bullish confluence).  Pass any
                                of the four engine classes to sweep a different
                                strategy.

        Returns:
            List of Trade objects (both closed and EXPIRED).
        """
        # ── Diagnostic: report bar counts for every ticker ────────────────────
        logger.info(
            f"[SWEEP] {ticker}: "
            f"daily={len(bars_daily)} 1h={len(bars_1h)} "
            f"15m={len(bars_15m)} spy={len(spy_bars)}"
        )

        if not bars_15m:
            logger.warning(f"[SWEEP] {ticker}: no 15m bars — skipping")
            return []
        if not bars_daily:
            logger.warning(f"[SWEEP] {ticker}: no daily bars — daily warmup will fail")
        if not bars_1h:
            logger.warning(f"[SWEEP] {ticker}: no 1H bars — 1H warmup will fail")

        # Log sample timestamps to verify timezone handling
        if bars_daily:
            logger.info(
                f"[SWEEP] {ticker}: first daily ts={bars_daily[0].timestamp!r}  "
                f"last daily ts={bars_daily[-1].timestamp!r}"
            )
        if bars_15m:
            logger.info(
                f"[SWEEP] {ticker}: first 15m ts={bars_15m[0].timestamp!r}  "
                f"last 15m ts={bars_15m[-1].timestamp!r}"
            )

        _ekw = dict(engine_kwargs)
        if indicator_store is not None:
            _ekw["indicator_store"] = indicator_store
        engine = engine_class(ticker=ticker, track_scores=False, **_ekw)
        position: Optional[_Position] = None
        trades:   List[Trade]         = []

        # Build ET-converted timestamp lists for chronological alignment.
        # SPY is flushed lazily (not pre-loaded) so the filter always uses
        # the contemporaneous SPY bar rather than the final bar in the dataset.
        def _to_et(ts: datetime) -> datetime:
            return ts.replace(tzinfo=_UTC).astimezone(_ET)

        bars_1h_et    = [_to_et(b.timestamp) for b in bars_1h]

        # Daily / SPY flushing is gated on the SESSION date — see the module
        # docstring's look-ahead note.
        daily_sessions = _daily_sessions(bars_daily)
        spy_sessions   = _daily_sessions(spy_bars)

        daily_idx: int = 0
        h1_idx:    int = 0
        spy_idx:   int = 0

        # Diagnostic counters (log once per ticker, not per bar)
        _logged_warmup_ok   = False   # Logged when all warmup gates first open
        _logged_first_layer = False   # Logged on the first full layer evaluation

        for bar_15m in bars_15m:
            bar_15m_et  = _to_et(bar_15m.timestamp)
            cur_session = bar_15m_et.date()

            # Flush daily bars for sessions strictly before this bar's session
            while (daily_idx < len(bars_daily) and
                   daily_sessions[daily_idx] < cur_session):
                engine.update_daily(bars_daily[daily_idx])
                daily_idx += 1

            # NOTE: 1H bars are flushed AFTER process_15m (see below) to
            # mirror live queue ordering — 15m is enqueued before the
            # newly-closed 1H bar, so the 1H bar only reaches the engine
            # for the next 15m cycle.

            # Flush SPY daily bars (lazy, same session gate as daily)
            while (spy_idx < len(spy_bars) and
                   spy_sessions[spy_idx] < cur_session):
                engine.update_spy_daily(spy_bars[spy_idx])
                spy_idx += 1

            # Log once when all warmup conditions are first satisfied
            if not _logged_warmup_ok:
                d = len(engine._buf_daily)
                h = len(engine._buf_1h)
                m = len(engine._buf_15m)
                if d >= 210 and h >= 55 and m >= 40:
                    logger.info(
                        f"[SWEEP] {ticker}: warmup COMPLETE at 15m bar {bar_15m.timestamp!r}  "
                        f"(daily={d} 1h={h} 15m={m} spy={len(engine._buf_spy)})"
                    )
                    _logged_warmup_ok = True
                elif m <= 2 or m == 10 or m == 40:
                    logger.info(
                        f"[SWEEP] {ticker}: buf_15m={m} buf_daily={d} buf_1h={h} — "
                        f"{'daily too low' if d < 210 else '1H too low' if h < 55 else '15m too low'}"
                    )

            bar_et_time = bar_15m_et.time()

            # Day-trading EOD close: force-close at 15:45 ET bar open
            # Timestamp stamped at bar close to match entry convention.
            if position is not None and bar_et_time >= _FORCE_CLOSE_AT:
                closed = Backtester._close(
                    position.trade,
                    bar_15m.timestamp + timedelta(minutes=15),
                    bar_15m.open,
                    TradeAction.EOD,
                )
                trades.append(closed)
                position = None

            # SL / TP check
            if position is not None:
                closed = Backtester._check_exit_static(position, bar_15m, bar_dur_min=15)
                if closed is not None:
                    trades.append(closed)
                    position = None

            # Feed bar to engine
            signal = engine.process_15m(bar_15m)

            # Flush 1H bars whose CLOSE is at or before this 15m bar's close —
            # AFTER process_15m so the newly-closed 1H bar only reaches the
            # engine for the next cycle (mirrors live queue ordering).
            # TWS-aligned 1H bars have variable duration — the session-opener
            # (09:30 ET) is 30 minutes; all other bars are 60 minutes.
            bar_15m_close_et = bar_15m_et + timedelta(minutes=15)
            while (h1_idx < len(bars_1h) and
                   bars_1h_et[h1_idx] + bar_1h_duration(bars_1h_et[h1_idx])
                   <= bar_15m_close_et):
                engine.update_1h(bars_1h[h1_idx])
                h1_idx += 1

            # Log the first signal (or first miss after warmup) for diagnosis
            if not _logged_first_layer and _logged_warmup_ok:
                if signal is not None:
                    logger.info(
                        f"[SWEEP] {ticker}: FIRST SIGNAL at {bar_15m.timestamp!r}  "
                        f"entry={signal.entry_price:.2f} SL={signal.stop_loss:.2f}"
                    )
                else:
                    logger.info(
                        f"[SWEEP] {ticker}: first eligible bar returned NO signal — "
                        f"check DEBUG logs for layer scores"
                    )
                _logged_first_layer = True

            # ── Entry-delay cooldown reset ────────────────────────────────
            if signal is not None and bar_et_time < _NO_ENTRY_BEFORE:
                engine.reset()

            # No new entries before 10:30 ET or at/after 15:30 ET.
            if position is None and signal is not None and _NO_ENTRY_BEFORE <= bar_et_time < _NO_ENTRY_AT_OR_AFTER:
                rps = abs(signal.entry_price - signal.stop_loss)  # abs() handles both long and short
                if rps < min_risk_per_share:
                    logger.debug(
                        f"[SWEEP] {ticker}: signal skipped — "
                        f"risk/share ${rps:.4f} < min ${min_risk_per_share:.2f}"
                    )
                else:
                    trade = Backtester._signal_to_trade(
                        signal, risk_per_trade=risk_per_trade, max_notional=max_notional
                    )
                    if trade.shares > 0:
                        position = _Position(
                            trade       = trade,
                            stop_loss   = trade.stop_loss,
                            take_profit = trade.take_profit,
                        )

        # Safety net: expire any open position at period end
        if position is not None:
            trade            = position.trade
            trade.exit_time  = bars_15m[-1].timestamp
            trade.exit_price = trade.entry_price
            trade.action     = TradeAction.EXPIRED
            trade.pnl        = 0.0
            trade.pnl_pct    = 0.0
            trades.append(trade)

        return trades

    @staticmethod
    def simulate_multi_ticker(
        ticker_bars:        Dict[str, Dict[str, List[Bar]]],
        spy_bars:           List[Bar],
        strategies:         Optional[List[str]]      = None,
        engine_kwargs:      Optional[dict]            = None,
        m5_kwargs:          Optional[dict]            = None,
        bearish_kwargs:     Optional[dict]            = None,
        ccs_configs:        Optional[List[dict]]      = None,
        pattern_configs:    Optional[List[dict]]      = None,
        portfolio_value:    float                     = 100_000.0,
        risk_per_trade:     float                     = 100.0,
        risk_pct:           Optional[float]           = None,
        max_concurrent:     int                       = 4,
        max_notional_usd:   Optional[float]           = None,
        min_risk_per_share: float                     = 0.20,
        trade_logger:       Optional[TradeLogger]     = None,
        no_entry_before:    dtime                     = _NO_ENTRY_BEFORE,
        simulation_start_date: Optional[date]         = None,
        progress_reporter:  Optional[Any]             = None,
        indicator_store:    Optional[Any]             = None,
        vix_bars:           Optional[List[Bar]]       = None,
        vix_high_multiplier: bool                     = False,
        track_scores:       bool                      = False,
    ) -> List[Trade]:
        """
        Unified multi-ticker simulation with a shared portfolio and multiple strategies.

        Processes all tickers' 15m and 5m bars as a single chronological event stream
        so portfolio-level rules are enforced correctly across tickers and strategies:

          • max_concurrent positions at any time (shared across ALL strategies)
          • max_notional_per_trade = max_notional_usd if set, else 0.8 × current_portfolio
          • min_risk_per_share guard (skip if SL < $0.20 below entry)
          • Day-trading EOD close and no-entry cutoff

        Per-ticker, each active strategy runs its own engine instance.  On every
        trigger bar ALL engines are updated (to keep indicator history continuous),
        and signals are collected from every engine.  The first signal in
        strategy-list order is acted upon if entry conditions allow; subsequent
        signals are discarded (the ticker's position slot is already taken or the
        portfolio is full).  A position tracks which engine opened it so that only
        that engine's cooldown is reset on close.

        Each event in the stream carries a timeframe tag ("15m" or "5m") and is
        dispatched to the matching method: ``process_15m()`` for 15m events and
        ``process_5m()`` for 5m events.  Engines that don't implement the called
        method are silently skipped (``hasattr`` check).

        SPY daily bars are flushed to every engine simultaneously.

        Args:
            ticker_bars:        Mapping of ticker → {"daily", "1h", "15m"[, "5m"]}
                                bar lists.
            spy_bars:           SPY daily bars for the market-wide bias filter.
            strategies:         Strategy names to run: any combination of
                                "confluence", "confluence_5m", "bearish",
                                "bullish_consolidation", "bearish_consolidation",
                                "CCS".  Order determines priority when multiple
                                signals fire on the same bar for the same ticker.
                                Default: ["confluence"].
            engine_kwargs:      Keyword arguments forwarded to StrategyEngine
                                (confluence).  None → use class defaults.
            m5_kwargs:          Keyword arguments forwarded to StrategyEngine5Min
                                (confluence_5m).  None → use class defaults.
            bearish_kwargs:     Keyword arguments forwarded to BearishConfluenceEngine.
                                None → use class defaults.
            portfolio_value:    Starting portfolio value in dollars.
            risk_per_trade:     Fixed dollar risk per trade (used when risk_pct is None).
            risk_pct:           Risk as % of current portfolio (e.g. 0.5 = 0.5%).
                                Overrides risk_per_trade when set; compounds with
                                portfolio growth/drawdown dynamically.
            max_concurrent:     Maximum simultaneously open positions (across all
                                tickers and strategies combined).
            max_notional_usd:   Hard cap on the notional value of any single
                                position in dollars.  When None (default), the
                                cap is dynamic: 80% of the current portfolio
                                value (i.e. 20% of 4× buying power).
            min_risk_per_share: Minimum distance (dollars) between entry and SL.
            trade_logger:       Optional TradeLogger for real-time TSV output.
            no_entry_before:    Earliest ET time for new entries (default 10:30 ET).
            simulation_start_date: When provided, no new entries are allowed before
                                this calendar date (ET).  Use this to gate out
                                pre-loaded warmup bars from generating trades.
                                If None (default), entries are allowed on any date.
            vix_bars:           Optional VIX daily bars for entry context analytics.
            vix_high_multiplier: When True, any entry where VIX daily close > 25.0 at
                                signal time has its effective risk scaled by an additional
                                2×.  Stacks with signal.risk_multiplier (e.g. Step-5
                                1.5× + VIX-high 2× = 3.0× total).

        Returns:
            List of all Trade objects (closed + EXPIRED), sorted by entry time.
        """
        if strategies is None:
            strategies = ["confluence"]

        current_portfolio = portfolio_value

        def _to_et(ts: datetime) -> datetime:
            return ts.replace(tzinfo=_UTC).astimezone(_ET)

        # ── Build one engine per active strategy per ticker ───────────────────
        # _strategy_factories is an ordered list of (class, kwargs) pairs.
        # Priority when multiple signals fire on the same bar: list order.
        _strategy_factories: List[tuple] = []
        _ind_kw = {"indicator_store": indicator_store} if indicator_store else {}
        if "confluence" in strategies:
            _strategy_factories.append(
                (StrategyEngine, {**(engine_kwargs or {}), "track_scores": track_scores, **_ind_kw})
            )
        if "bearish" in strategies:
            _strategy_factories.append(
                (BearishConfluenceEngine, {**(bearish_kwargs or {}), "track_scores": track_scores, **_ind_kw})
            )
        if "bullish_consolidation" in strategies:
            _strategy_factories.append(
                (HigherLowsConsolidationBreakout, {"track_scores": track_scores, **_ind_kw})
            )
        if "bearish_consolidation" in strategies:
            _strategy_factories.append(
                (LowerHighsConsolidationBreakdown, {"track_scores": track_scores, **_ind_kw})
            )
        if "confluence_5m" in strategies:
            _strategy_factories.append(
                (StrategyEngine5Min, {**(m5_kwargs or {}), "track_scores": track_scores, **_ind_kw})
            )
        if "CCS" in strategies:
            # One CCSEngine factory per supplied config dict.
            # CCS indicators are precomputed via scan_ccs_configs() + precompute_ccs().
            _ccs_ind_kw = {"indicator_store": indicator_store} if indicator_store else {}
            for ccs_cfg in (ccs_configs or []):
                _strategy_factories.append(
                    (CCSEngine, {"config": ccs_cfg, **_ccs_ind_kw})
                )
        if "pattern_engine" in strategies:
            # One PatternEngine factory per supplied JSON config.  Each config
            # describes its own list of pattern detectors + (future) filters.
            from src.strategy.pattern_engine import PatternEngine
            _pe_ind_kw = {"indicator_store": indicator_store} if indicator_store else {}
            for pat_cfg in (pattern_configs or []):
                _strategy_factories.append(
                    (PatternEngine, {"config": pat_cfg, **_pe_ind_kw})
                )

        # ticker → [engine_for_strategy_0, engine_for_strategy_1, ...]
        ticker_engines: Dict[str, List[Any]] = {
            ticker: [cls(ticker=ticker, **kw) for cls, kw in _strategy_factories]
            for ticker in ticker_bars
        }

        # ── Per-ticker flush indices for daily / 1H bars ──────────────────────
        # Daily bars are gated on their SESSION date, not on an ET-converted
        # timestamp: a naive `daily_et <= bar_et` gate delivers session D's
        # daily bar (close included) before session D's first intraday bar.
        # See the module docstring's look-ahead note.
        daily_idx: Dict[str, int]        = {t: 0 for t in ticker_bars}
        h1_idx:    Dict[str, int]        = {t: 0 for t in ticker_bars}
        daily_sessions: Dict[str, List[date]] = {
            t: _daily_sessions(ticker_bars[t].get("daily", []))
            for t in ticker_bars
        }
        h1_et: Dict[str, List[datetime]] = {
            t: [_to_et(b.timestamp) for b in ticker_bars[t].get("1h", [])]
            for t in ticker_bars
        }

        # ── Shared SPY / VIX flush state ─────────────────────────────────────
        spy_sessions = _daily_sessions(spy_bars)
        spy_idx = 0
        _vix_bars = vix_bars or []
        vix_sessions = _daily_sessions(_vix_bars)
        vix_idx = 0

        # ── Shared portfolio state ─────────────────────────────────────────────
        positions:  Dict[str, _Position] = {}   # ticker → open position
        all_trades: List[Trade]          = []

        # ── Build merged chronological event stream ───────────────────────────
        # Each event = (et_timestamp, ticker, bar, timeframe).
        # Ties broken by ticker name then timeframe ("15m" sorts before "5m"
        # alphabetically but in practice same-timestamp 5m/15m bars are rare).
        events: List[tuple] = []
        for ticker, bars in ticker_bars.items():
            for bar in bars.get("15m", []):
                events.append((_to_et(bar.timestamp), ticker, bar, "15m"))
            for bar in bars.get("5m", []):
                events.append((_to_et(bar.timestamp), ticker, bar, "5m"))
        events.sort(key=lambda e: (e[0], e[1]))

        # ── Simulation progress tracking ──────────────────────────────────────
        _month_keys    = sorted({(e[0].year, e[0].month) for e in events})
        _total_months  = len(_month_keys)
        _months_done   = 0
        _cur_month_key:     Optional[tuple] = None
        _cur_day:           Optional[int]   = None   # day-of-month currently simulating
        _cur_days_in_month: int             = 31     # calendar days in current month

        if progress_reporter is not None:
            progress_reporter.update("simulating", "starting…", 0, _total_months)

        # ── Main simulation loop ──────────────────────────────────────────────
        for bar_et, ticker, bar_15m, timeframe in events:
            _td_log_bar(ticker, timeframe, bar_15m)
            cur_session = bar_et.date()   # ET trading session of this bar
            _mk = (bar_et.year, bar_et.month)
            if _mk != _cur_month_key:
                _cur_month_key     = _mk
                _months_done      += 1
                _cur_day           = bar_et.day
                _cur_days_in_month = calendar.monthrange(bar_et.year, bar_et.month)[1]
                if progress_reporter is not None:
                    progress_reporter.update(
                        "simulating",
                        f"{bar_et.year}-{bar_et.month:02d}",
                        _months_done,
                        _total_months,
                        day_current = _cur_day,
                        day_total   = _cur_days_in_month,
                    )
            elif progress_reporter is not None and bar_et.day != _cur_day:
                # Day advanced within the same month — update day bar only.
                _cur_day = bar_et.day
                progress_reporter.update(
                    "simulating",
                    f"{bar_et.year}-{bar_et.month:02d}",
                    _months_done,
                    _total_months,
                    day_current = _cur_day,
                    day_total   = _cur_days_in_month,
                )

            engs       = ticker_engines[ticker]
            daily_bars = ticker_bars[ticker].get("daily", [])
            h1_bars    = ticker_bars[ticker].get("1h",    [])

            # Flush daily bars for this ticker to ALL engines — only sessions
            # STRICTLY BEFORE the current bar's session, so an engine deciding
            # a trade during session D never sees session D's own daily bar.
            while (daily_idx[ticker] < len(daily_bars) and
                   daily_sessions[ticker][daily_idx[ticker]] < cur_session):
                _td_log_bar(ticker, "daily", daily_bars[daily_idx[ticker]])
                for eng in engs:
                    eng.update_daily(daily_bars[daily_idx[ticker]])
                daily_idx[ticker] += 1

            # NOTE: 1H bars are flushed AFTER process_15m / process_5m (see
            # below).  Live's bar_orchestrator enqueues the 15m bar before the
            # newly-closed 1H bar, so the engine evaluates layer=1h against the
            # PREVIOUS 1H bar; the new 1H bar only reaches the buffer on the
            # next cycle.  Mirroring that ordering here keeps backtest and
            # live layer=1h values identical.

            # Flush SPY daily bars to ALL engines across ALL tickers
            # (market-wide).  Same session gate — the market bias layer must
            # not read today's SPY close while today is still trading.
            while spy_idx < len(spy_bars) and spy_sessions[spy_idx] < cur_session:
                _td_log_bar("SPY", "spy_daily", spy_bars[spy_idx])
                for eng_list in ticker_engines.values():
                    for eng in eng_list:
                        eng.update_spy_daily(spy_bars[spy_idx])
                spy_idx += 1

            # Advance VIX flush pointer (analytics only — no engine consumption)
            while vix_idx < len(_vix_bars) and vix_sessions[vix_idx] < cur_session:
                vix_idx += 1

            bar_et_time = bar_et.time()
            _bar_dur    = 5 if timeframe == "5m" else 15

            # ── Day-trading EOD close: force-close at 15:45 ET bar open ──────
            # Timestamp stamped at bar close to match entry convention.
            if ticker in positions and bar_et_time >= _FORCE_CLOSE_AT:
                pos    = positions.pop(ticker)
                closed = Backtester._close(
                    pos.trade,
                    bar_15m.timestamp + timedelta(minutes=_bar_dur),
                    bar_15m.open,
                    TradeAction.EOD,
                )
                all_trades.append(closed)
                current_portfolio += closed.pnl or 0.0
                if trade_logger:
                    trade_logger.log_exit(closed)

            # ── SL / TP check for open position on this ticker ────────────────
            if ticker in positions:
                closed = Backtester._check_exit_static(
                    positions[ticker], bar_15m, bar_dur_min=_bar_dur
                )
                if closed is not None:
                    all_trades.append(closed)
                    current_portfolio += closed.pnl or 0.0
                    if trade_logger:
                        trade_logger.log_exit(closed)
                    positions.pop(ticker)

            # ── CCS emergency exit check ─────────────────────────────────────
            # If the engine that opened the current position has raised its
            # emergency exit flag (e.g. 1H close breached key EMA), flatten
            # the position immediately at the current bar's open price.
            # Timestamp stamped at bar close to match entry convention.
            if ticker in positions:
                pos = positions[ticker]
                if (pos.engine is not None
                        and pos.engine.is_emergency_exit()):
                    closed = Backtester._close(
                        pos.trade,
                        bar_15m.timestamp + timedelta(minutes=_bar_dur),
                        bar_15m.open,
                        TradeAction.EMERGENCY,
                    )
                    all_trades.append(closed)
                    current_portfolio += closed.pnl or 0.0
                    if trade_logger:
                        trade_logger.log_exit(closed)
                    positions.pop(ticker)

            # ── Feed bar to ALL engines; collect first valid signal ───────────
            # All engines must process every bar regardless of position state so
            # their rolling indicator windows stay continuous.
            # Dispatch is gated by timeframe tag: 5m bars go to process_5m(),
            # 15m bars go to process_15m().  All engines implement both methods
            # via StrategyBase; engines that don't use a given timeframe return
            # None from the inherited no-op.
            signal:     Optional[EntrySignal]     = None
            sig_engine: Optional[StrategyBase]    = None
            for eng in engs:
                if timeframe == "5m":
                    s = eng.process_5m(bar_15m)
                elif timeframe == "15m":
                    s = eng.process_15m(bar_15m)
                else:
                    continue
                if s is not None and signal is None:
                    # First signal in strategy-priority order wins
                    signal     = s
                    sig_engine = eng

            # ── Flush 1H bars whose CLOSE ≤ current bar close ────────────────
            # AFTER process_15m/5m so the newly-closed 1H bar reaches the
            # engine only on the NEXT cycle — mirrors live queue ordering
            # where bar_orchestrator enqueues the 15m bar before the
            # freshly finalized TWS-aligned 1H bar.  The session-opener bar
            # (09:30 ET) is 30m; all other bars are 60m.
            bar_close_et = bar_et + timedelta(minutes=_bar_dur)
            while (h1_idx[ticker] < len(h1_bars) and
                   h1_et[ticker][h1_idx[ticker]]
                   + bar_1h_duration(h1_et[ticker][h1_idx[ticker]])
                   <= bar_close_et):
                _td_log_bar(ticker, "1h", h1_bars[h1_idx[ticker]])
                for eng in engs:
                    eng.update_1h(h1_bars[h1_idx[ticker]])
                h1_idx[ticker] += 1

            # ── Entry-delay cooldown reset ────────────────────────────────────
            # If an engine fired a signal but the bar is still inside the
            # entry-delay window, the signal won't be acted on.  Reset the
            # engine's cooldown so it can evaluate again on the next bar
            # instead of being blocked for 5 bars by a suppressed signal.
            if (signal is not None
                    and sig_engine is not None
                    and bar_et_time < no_entry_before):
                sig_engine.reset()

            # ── Entry checks ──────────────────────────────────────────────────
            if (signal is not None
                    and sig_engine is not None
                    and ticker not in positions
                    and no_entry_before <= bar_et_time < _NO_ENTRY_AT_OR_AFTER
                    and (simulation_start_date is None
                         or bar_et.date() >= simulation_start_date)
                    and len(positions) < max_concurrent):

                # rps = absolute distance between entry and SL.
                # Works for both long (SL < entry) and short (SL > entry).
                rps = abs(signal.entry_price - signal.stop_loss)
                if rps < min_risk_per_share:
                    logger.debug(
                        f"{ticker}: signal skipped — risk/share ${rps:.4f} "
                        f"< min ${min_risk_per_share:.2f}"
                    )
                else:
                    effective_risk     = (current_portfolio * risk_pct / 100.0
                                          if risk_pct is not None
                                          else risk_per_trade)
                    effective_risk    *= signal.risk_multiplier
                    # ── VIX high-conviction multiplier (opt-in) ───────────────────
                    # When vix_high_multiplier is enabled and VIX daily close > 25,
                    # scale position risk by an additional 2×.  Stacks with the
                    # Step-5 multiplier already baked into signal.risk_multiplier.
                    if vix_high_multiplier and vix_idx >= 1:
                        _vix_close = _vix_bars[vix_idx - 1].close
                        if _vix_close > 25.0:
                            effective_risk *= 2.0
                            logger.debug(
                                "%s | VIX=%.2f > 25 — 2× VIX high-conviction "
                                "multiplier applied", ticker, _vix_close
                            )
                    # Use the caller-supplied hard cap when set; otherwise
                    # default to 80% of current portfolio (= 20% of 4× buying
                    # power), which keeps exposure bounded as the portfolio grows.
                    effective_notional = (
                        max_notional_usd
                        if max_notional_usd is not None
                        else 0.8 * current_portfolio
                    )
                    shares = min(
                        math.floor(effective_risk     / rps),
                        math.floor(effective_notional / signal.entry_price),
                    )
                    if shares > 0:
                        trade = Trade(
                            ticker      = signal.ticker,
                            # Bar timestamps are bar-OPEN time (IBKR convention).
                            # Signal fires at bar CLOSE (+bar_dur min); use close
                            # time so trades.tsv aligns with the decisions log.
                            entry_time  = signal.bar.timestamp + timedelta(minutes=_bar_dur),
                            entry_price = signal.entry_price,
                            stop_loss   = signal.stop_loss,
                            take_profit = signal.take_profit,
                            pattern     = signal.pattern.value,
                            shares      = shares,
                        )
                        # Compute analytics context for this entry
                        trade.entry_context = Backtester._compute_entry_context(
                            ticker           = ticker,
                            entry_time       = trade.entry_time,
                            ticker_daily     = ticker_bars[ticker].get("daily", []),
                            ticker_daily_idx = daily_idx[ticker],
                            spy_daily        = spy_bars,
                            spy_idx          = spy_idx,
                            vix_daily        = _vix_bars,
                            vix_idx          = vix_idx,
                        )
                        positions[ticker] = _Position(
                            trade       = trade,
                            stop_loss   = trade.stop_loss,
                            take_profit = trade.take_profit,
                            engine      = sig_engine,
                            direction   = signal.direction,
                        )
                        if trade_logger:
                            trade_logger.log_entry(trade)


        # Expire any positions still open when all bars are exhausted
        for ticker, pos in positions.items():
            trade            = pos.trade
            trade.exit_time  = trade.entry_time
            trade.exit_price = trade.entry_price
            trade.action     = TradeAction.EXPIRED
            trade.pnl        = 0.0
            trade.pnl_pct    = 0.0
            all_trades.append(trade)
            if trade_logger:
                trade_logger.log_exit(trade)

        all_trades.sort(key=lambda t: t.entry_time)
        return all_trades

    @staticmethod
    def _fill_signal(signal: "EntrySignal", fill_bar: Bar) -> Optional[Trade]:
        """
        Attempt to fill a pending entry signal at the open of fill_bar.

        In live trading an order is submitted after the trigger bar closes and
        executes at the OPEN of the following bar.  We use that open as the
        actual fill price, then recalculate TP to preserve the 1:3 R:R ratio
        from the new entry.  The stop-loss remains the original technical level.

        Returns None (order cancelled) if:
          • fill_bar.open is at or below the stop-loss (gap-down through SL)
          • risk per share is zero or negative
          • position sizing rounds down to 0 shares

        Args:
            signal:   EntrySignal returned by the trigger bar.
            fill_bar: The bar immediately following the trigger bar.

        Returns:
            A Trade object with entry at fill_bar.open, or None.
        """
        fill_price = fill_bar.open
        sl         = signal.stop_loss

        if fill_price <= sl:
            logger.debug(
                f"{signal.ticker} | order cancelled — fill {fill_price:.2f} "
                f"≤ SL {sl:.2f} (gap-down through stop)"
            )
            return None

        new_tp         = fill_price + 3.0 * (fill_price - sl)
        risk_per_share = fill_price - sl
        shares         = min(
            math.floor(100.0    / risk_per_share),
            math.floor(100_000  / fill_price),
        )

        if shares == 0:
            return None

        return Trade(
            ticker      = signal.ticker,
            entry_time  = fill_bar.timestamp,
            entry_price = fill_price,
            stop_loss   = sl,
            take_profit = new_tp,
            pattern     = signal.pattern.value,
            shares      = shares,
        )

    @staticmethod
    def _check_exit_static(pos: "_Position", bar: Bar, bar_dur_min: int = 15) -> Optional[Trade]:
        """
        Static version of _check_exit() used by simulate_from_bars() and
        simulate_multi_ticker().

        Applies the same SL/TP resolution rules as the instance method,
        handling both long and short positions.  Exit timestamps are stamped
        at bar CLOSE (bar.timestamp + bar_dur_min) to match the bar-close
        convention used for ENTRY events.
        """
        sl = pos.stop_loss
        tp = pos.take_profit
        t  = pos.trade
        ts = bar.timestamp + timedelta(minutes=bar_dur_min)

        if pos.direction == "short":
            if bar.open >= sl:
                return Backtester._close(t, ts, bar.open, TradeAction.SL_HIT)
            if bar.open <= tp:
                return Backtester._close(t, ts, bar.open, TradeAction.TP_HIT)
            if bar.high >= sl and bar.low <= tp:
                return Backtester._close(t, ts, sl, TradeAction.SL_HIT)
            if bar.high >= sl:
                return Backtester._close(t, ts, sl, TradeAction.SL_HIT)
            if bar.low <= tp:
                return Backtester._close(t, ts, tp, TradeAction.TP_HIT)
            return None
        else:
            if bar.open <= sl:
                return Backtester._close(t, ts, bar.open, TradeAction.SL_HIT)
            if bar.open >= tp:
                return Backtester._close(t, ts, bar.open, TradeAction.TP_HIT)
            if bar.low <= sl and bar.high >= tp:
                return Backtester._close(t, ts, sl, TradeAction.SL_HIT)
            if bar.high >= tp:
                return Backtester._close(t, ts, tp, TradeAction.TP_HIT)
            if bar.low <= sl:
                return Backtester._close(t, ts, sl, TradeAction.SL_HIT)
            return None

    # ─────────────────────────────────────────────────────────────────────────
    # Results compilation
    # ─────────────────────────────────────────────────────────────────────────

    def _build_result(
        self,
        tickers_scanned: int = 0,
        tickers_traded:  int = 0,
    ) -> BacktestResult:
        """
        Aggregate all completed (non-EXPIRED) trades into a BacktestResult.

        EXPIRED trades are excluded from win/loss statistics (no clean exit
        price), but remain visible in the TSV log.
        """
        closed = [t for t in self._all_trades if t.action != TradeAction.EXPIRED]

        winners      = [t for t in closed if t.pnl is not None and t.pnl > 0]
        losers       = [t for t in closed if t.pnl is not None and t.pnl <= 0]
        gross_profit = sum(t.pnl for t in winners if t.pnl is not None)
        gross_loss   = sum(t.pnl for t in losers  if t.pnl is not None)

        return BacktestResult(
            start_date      = self.start_date,
            end_date        = self.end_date,
            tickers_scanned = tickers_scanned,
            tickers_traded  = tickers_traded,
            total_trades    = len(closed),
            winning_trades  = len(winners),
            losing_trades   = len(losers),
            total_pnl       = gross_profit + gross_loss,
            gross_profit    = gross_profit,
            gross_loss      = gross_loss,
        )
