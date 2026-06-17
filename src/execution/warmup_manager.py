"""
warmup_manager.py — Historical warmup orchestrator for the live trading session.

Extracted from LiveTrader to give warmup a clean, focused home.

Responsibilities
----------------
  • Cache loading        — reads historical daily / 1H / 15m / 5m bars from
                           BarCache (disk-backed Parquet files) for every symbol.
  • SPY daily seeding    — feeds SPY daily bars to every ticker engine's
                           update_spy_daily() so the SPY market-bias filter has
                           data before the first live bar arrives.
  • Engine priming       — uses prime_15m_buffer() / prime_5m_buffer() for fast
                           pre-today bar ingestion, then processes today's
                           completed bars one-by-one through process_15m() /
                           process_5m() so indicators are evaluated correctly.
  • Partial-bar seeding  — queries IBKRConnector.fetch_current_partial_bar() for
                           each symbol and calls BarOrchestrator.seed_ticker() to
                           populate the in-progress bar's TickBarBuilder with
                           trades that already occurred before the subscription
                           started.
  • Progress reporting   — calls StateWriter.write_warmup_state() at key
                           milestones so the live dashboard shows warmup progress
                           (which ticker is loading, SPY bar count, etc.).
  • Engine reset         — calls engine.reset() on every engine after warmup
                           replay so cooldown counters set by discarded warmup
                           signals do not block the first real live bar.

Usage
-----
  Instantiate once in LiveTrader.__init__() after BarOrchestrator is created,
  then call run_warmup() before LiveTrader.run():

      warmup_manager = WarmupManager(
          cache            = self._cache,
          bar_orchestrator = self._bar_orchestrator,
          state_writer     = self._state_writer,
          connector        = connector,
          symbols          = symbols,
          strategies       = strategies,
      )
      warmup_manager.run_warmup()
      live_trader.run()
"""

from __future__ import annotations

import logging
import time as _time
from datetime import datetime, timedelta
from typing import List, Optional

from zoneinfo import ZoneInfo

from src.core.bar_cache import BarCache
from src.core.models import Bar
from src.core.trading_decisions_logger import log_bar as _td_log_bar
from src.data.bar_builder import (
    aggregate_session_1h_from_15m,
    is_1h_boundary,
    prior_15m_close_et,
)
from src.execution.bar_orchestrator import BarOrchestrator
from src.execution.ibkr_connector import IBKRConnector
from src.execution.state_writer import StateWriter

logger = logging.getLogger(__name__)

_ET  = ZoneInfo("America/New_York")
_UTC = ZoneInfo("UTC")


# ─────────────────────────────────────────────────────────────────────────────
# WarmupManager
# ─────────────────────────────────────────────────────────────────────────────

class WarmupManager:
    """
    Orchestrates the historical warmup phase of a live trading session.

    LiveTrader creates one WarmupManager in ``__init__()`` (after BarOrchestrator)
    and delegates its entire ``warmup()`` call to ``run_warmup()``.  This keeps
    LiveTrader focused on session lifecycle while WarmupManager owns all
    cache-loading, engine-feeding, partial-bar-seeding, and progress-reporting
    logic.

    Design principles:
      - Dependency injection: all heavy collaborators (BarCache, BarOrchestrator,
        StateWriter, IBKRConnector) are passed in rather than looked up, keeping
        WarmupManager independently understandable and testable.
      - Fail-safe loading: every BarCache.load() call is wrapped in try/except;
        a failed timeframe yields an empty list rather than halting the session.
      - Exact equivalence: the body of run_warmup() is a verbatim extraction of
        the original LiveTrader.warmup() — no behaviour changed.

    Args:
        cache:            BarCache instance used to load historical bars from disk
                          (or IBKR for missing ranges).
        bar_orchestrator: BarOrchestrator that owns all strategy engines.
                          WarmupManager feeds bars through these engines and sets
                          ``warmed_up = True`` when done.
        state_writer:     StateWriter used to write warmup-progress updates to the
                          live dashboard JSON state file.
        connector:        IBKRConnector used to fetch the currently-forming partial
                          bar for each symbol (partial-bar seeding step).
        symbols:          Ordered list of ticker symbols to warm up.  The order
                          determines which ticker is processed first.
        strategies:       Active strategy names — included in the warmup log header
                          for operator visibility.  Not used for any logic.
    """

    def __init__(
        self,
        cache:            BarCache,
        bar_orchestrator: BarOrchestrator,
        state_writer:     StateWriter,
        connector:        IBKRConnector,
        symbols:          List[str],
        strategies:       List[str],
    ) -> None:
        self._cache            = cache
        self._bar_orchestrator = bar_orchestrator
        self._state_writer     = state_writer
        self._connector        = connector
        self._symbols          = symbols
        self._strategies       = strategies

    # ─────────────────────────────────────────────────────────────────────────
    # Public interface
    # ─────────────────────────────────────────────────────────────────────────

    def run_warmup(self) -> None:
        """
        Load historical bars from the disk cache and feed them to every engine.

        This fills each engine's internal rolling windows so that indicators
        (SMA200, EMA50, RSI, MACD, ATR, etc.) are fully computed before the
        first live bar arrives.

        Warmup date ranges (1 year back from today):
          Daily / 1H / 15m — 365 calendar days; covers all minimum requirements:
            • Daily SMA200  → needs ~210 bars (~10 months)
            • 1H EMA50      → needs ~55 bars  (~11 trading days)
            • 15m MACD(26)  → needs ~40 bars  (~10 hours)

        SPY daily bars are fed to ALL ticker engines (update_spy_daily) since
        the SPY market-bias filter uses daily SPY data.

        Signals generated during warmup replay are discarded.
        """
        now_et       = datetime.now(_ET)
        today        = now_et.strftime("%Y%m%d")
        one_year_ago = (now_et - timedelta(days=365)).strftime("%Y%m%d")

        # ── Freeze the completeness cutoff once, at warmup start ───────────
        # All tickers filter today's 15m bars against the SAME cutoff so the
        # sequential per-ticker loop doesn't see a drifting ``now_utc`` that
        # produces different m15_today sets for early vs. late tickers (which
        # is how the 2026-04-21 SHOP-vs-backtest divergence arose).
        # ``target_close_et`` is the close of the most recent fully-closed RTH
        # 15m bar; None means nothing has closed today yet (pre-market, weekend,
        # or before 09:45 ET).
        target_close_et = prior_15m_close_et(now_et)
        if target_close_et is not None:
            target_close_utc: Optional[datetime] = (
                target_close_et.astimezone(_UTC).replace(tzinfo=None)
            )
        else:
            target_close_utc = None

        logger.info("=" * 60)
        logger.info(f"WARMUP — loading historical bars ({one_year_ago} → {today})")
        logger.info(f"  Tickers    : {self._symbols}")
        logger.info(f"  Strategies : {self._strategies}")
        if target_close_utc is not None:
            logger.info(
                f"  Today cutoff: bars with close <= "
                f"{target_close_et.strftime('%H:%M')} ET "
                f"({target_close_utc.strftime('%H:%M')} UTC) are expected"
            )
        else:
            logger.info("  Today cutoff: pre-market / weekend — no today bars expected")
        logger.info("=" * 60)

        total_tickers      = len(self._symbols)
        completed_tickers: List[str] = []

        # Write the initial warmup state so the dashboard shows progress
        # immediately — before any bars are loaded.
        self._state_writer.write_warmup_state(
            total     = total_tickers,
            completed = 0,
            current   = "SPY",
            done      = [],
            spy_bars  = 0,
        )

        # ── Step 1: Load SPY daily bars → feed to all ticker engines ───────
        logger.info("Loading SPY daily bars …")
        try:
            spy_daily = self._cache.load("SPY", "1 day", one_year_ago, today)
        except Exception as exc:
            logger.warning(f"SPY daily warmup failed: {exc} — SPY filter will be inactive")
            spy_daily = []

        for bar in spy_daily:
            _td_log_bar("SPY", "spy_daily", bar)
        for ticker in self._symbols:
            for engine in self._bar_orchestrator.engines[ticker]:
                for bar in spy_daily:
                    engine.update_spy_daily(bar)

        logger.info(
            f"  SPY: {len(spy_daily)} daily bars → fed to {len(self._symbols)} ticker engines"
        )

        # Update state: SPY done, about to start first ticker.
        self._state_writer.write_warmup_state(
            total     = total_tickers,
            completed = 0,
            current   = self._symbols[0] if self._symbols else "",
            done      = [],
            spy_bars  = len(spy_daily),
        )

        # ── Step 2: Load per-ticker bars and feed to engines ───────────────
        for ticker in self._symbols:
            logger.info(f"  Warming up {ticker} …")

            # Write progress before starting this ticker so the dashboard
            # shows which ticker is currently being loaded.
            self._state_writer.write_warmup_state(
                total     = total_tickers,
                completed = len(completed_tickers),
                current   = ticker,
                done      = completed_tickers,
                spy_bars  = len(spy_daily),
            )

            try:
                daily_bars = self._cache.load(ticker, "1 day", one_year_ago, today)
            except Exception as exc:
                logger.warning(f"  {ticker} daily warmup failed: {exc}")
                daily_bars = []

            try:
                h1_bars_raw = self._cache.load(ticker, "1 hour", one_year_ago, today)
            except Exception as exc:
                logger.warning(f"  {ticker} 1H warmup failed: {exc}")
                h1_bars_raw = []

            try:
                m15_bars = self._cache.load(ticker, "15 mins", one_year_ago, today)
            except Exception as exc:
                logger.warning(f"  {ticker} 15m warmup failed: {exc}")
                m15_bars = []

            # ── Hybrid 1H construction ────────────────────────────────────
            # Cached 1H bars use TWS alignment (first bar 09:30–10:00 is 30m,
            # subsequent bars are top-of-hour: 10:00, 11:00, 12:00, …).  The
            # same alignment is produced by bar_orchestrator's H1Accumulator
            # during live operation, so cache and live agree on bar boundaries.
            # However, for TODAY we still rebuild from 15m bars instead of
            # trusting the cache: this guarantees bit-identical OHLCV with
            # what live's H1Accumulator will produce for the in-flight
            # session, so layer=1h values are reproducible across runs.
            _today_utc_midnight = (
                datetime.now(_ET)
                .replace(hour=0, minute=0, second=0, microsecond=0)
                .astimezone(_UTC)
                .replace(tzinfo=None)
            )
            h1_bars_prior = [b for b in h1_bars_raw
                             if b.timestamp < _today_utc_midnight]

            # ── Load 5m bars when 5m-scheduler mode is active ─────────────
            # 5m indicators need at most a few days of warmup, and IBKR limits
            # 5m data to 30 days per request anyway — no point requesting a year.
            m5_bars  = []
            m5_start = (datetime.now(_ET) - timedelta(days=30)).strftime("%Y%m%d")
            if self._bar_orchestrator._use_5m_scheduler:
                try:
                    m5_bars = self._cache.load(ticker, "5 mins", m5_start, today)
                except Exception as exc:
                    logger.warning(f"  {ticker} 5m warmup failed: {exc}")
                    m5_bars = []

            # ── Split today's 15m bars once (used by both 1H and 15m paths) ─
            # Bar timestamps are stored as UTC-naive datetimes.  Today's ET
            # midnight in UTC is used as the split boundary.
            # Example: April 8 00:00 ET = April 8 04:00 UTC, so all April 8
            # trading bars (≥13:30 UTC = 09:30 ET) are included in m15_today.
            #
            # Filter uses ``target_close_utc`` (frozen at warmup start, see
            # top of run_warmup) rather than a live ``now_utc`` so every
            # ticker gets the same set of today bars regardless of where it
            # falls in the sequential loop.
            m15_hist:  List = []
            m15_today: List = []
            if m15_bars:
                m15_hist  = [b for b in m15_bars if b.timestamp < _today_utc_midnight]
                m15_today = self._filter_today_bars(m15_bars, _today_utc_midnight, target_close_utc)

            # ── IBKR publication-lag retry ────────────────────────────────
            # If the cutoff expects a bar whose close is target_close_utc and
            # our m15_today doesn't reach that close, the cache/IBKR hasn't
            # published it yet (typical 10–30s lag after a boundary).  Re-
            # fetch this ticker directly from IBKR with retries so we don't
            # silently miss the most recent closed bar.
            if target_close_utc is not None:
                m15_today = self._retry_until_complete(
                    ticker          = ticker,
                    existing_today  = m15_today,
                    today_midnight  = _today_utc_midnight,
                    target_close_utc = target_close_utc,
                )

            # ── Build today's TWS-aligned 1H bars from today's 15m bars ──
            # Replaces the dropped today-slice of the 1H cache.  Aggregating
            # from 15m (rather than trusting the cache) ensures the engine's
            # 1H buffer ends in bars bit-identical to what the live
            # H1Accumulator will emit from 15m ticks a few seconds later.
            h1_today_session = aggregate_session_1h_from_15m(m15_today)
            h1_bars          = h1_bars_prior + h1_today_session

            # Log every daily & 1H bar to the trading-decisions log so they
            # can be diff'd against the backtest to catch data discrepancies.
            for bar in daily_bars:
                _td_log_bar(ticker, "daily", bar)
            for bar in h1_bars:
                _td_log_bar(ticker, "1h", bar)

            for engine in self._bar_orchestrator.engines[ticker]:
                for bar in daily_bars:
                    engine.update_daily(bar)
                for bar in h1_bars:
                    engine.update_1h(bar)

                # Prime the 15m buffer cheaply: push historical (pre-today) bars
                # directly into the deque without evaluating them, then call
                # process_15m() once for each of today's intraday bars so that
                # any already-completed bars from today's session are properly
                # evaluated (and not silently absorbed into the prime buffer).
                if m15_bars:
                    # Log today's 15m warmup bars so they can be compared with
                    # the backtest.  Historical bars are too numerous to log.
                    for bar in m15_today:
                        _td_log_bar(ticker, "15m", bar)

                    # Prime with all pre-today bars (fast, no evaluation).
                    engine.prime_15m_buffer(m15_hist)

                    # Evaluate today's bars one-by-one so they are properly scored.
                    # If the bot started pre-market (no today bars), fall back to
                    # calling process_15m on the last historical bar to init state.
                    for bar in (m15_today if m15_today else m15_hist[-1:]):
                        engine.process_15m(bar)

                # Prime the 5m buffer for engines that support it, using the
                # same split: prime historical bars, evaluate today's individually.
                if m5_bars:
                    _now_utc_5m = datetime.now(_UTC).replace(tzinfo=None)
                    m5_hist  = [b for b in m5_bars if b.timestamp < _today_utc_midnight]
                    m5_today = [
                        b for b in m5_bars
                        if b.timestamp >= _today_utc_midnight
                        and b.timestamp + timedelta(minutes=5) <= _now_utc_5m
                    ]

                    for bar in m5_today:
                        _td_log_bar(ticker, "5m", bar)

                    engine.prime_5m_buffer(m5_hist)
                    for bar in (m5_today if m5_today else m5_hist[-1:]):
                        engine.process_5m(bar)

            # ── Seed bar_orchestrator's H1Accumulator with the partial hour ─
            # After today's TWS-aligned 1H bars are emitted, any leftover
            # 15m bars (those after the last 1H boundary) are still
            # "pending" — they belong to the next hour that hasn't closed
            # yet.  During live, the scheduler will add each new 15m bar
            # to the H1Accumulator and finalize at the next 1H boundary.
            # Without seeding, that finalize would use only the
            # post-startup bars, producing a 1H bar with incorrect OHLCV.
            # Add today's pending 15m bars directly so it's hot-started.
            if m15_today:
                h1_acc = self._bar_orchestrator._h1_accumulators[ticker]
                h1_acc._bars.clear()
                for bar in m15_today:
                    close_et = (bar.timestamp + timedelta(minutes=15)) \
                        .replace(tzinfo=_UTC).astimezone(_ET)
                    if is_1h_boundary(close_et):
                        # This 15m bar closed a 1H bar — accumulator has
                        # already been "drained" by aggregate_session_1h_from_15m
                        # conceptually; clear and continue so only bars AFTER
                        # the last boundary remain seeded.
                        h1_acc._bars.clear()
                    else:
                        h1_acc.add(bar)
                if h1_acc._bars:
                    logger.debug(
                        f"  {ticker}: seeded H1Accumulator with "
                        f"{len(h1_acc._bars)} partial-hour 15m bar(s) "
                        f"(last open={h1_acc._bars[-1].timestamp:%H:%M}UTC)"
                    )

            # Seed the countdown timer.  We store the bar's CLOSE time
            # (open + 15 min) so the dashboard measures elapsed time from the
            # start of the current in-progress period, not from bar open.
            # Use m15_today (completed bars only) so an in-progress bar
            # at startup doesn't cause the real bar to be treated as a replay.
            _seed_bars = m15_today if m15_bars else []
            if _seed_bars:
                last_close = _seed_bars[-1].timestamp + timedelta(minutes=15)
                if (
                    self._bar_orchestrator.last_15m_bar_time is None
                    or last_close > self._bar_orchestrator.last_15m_bar_time
                ):
                    self._bar_orchestrator.last_15m_bar_time = last_close
                    logger.debug(
                        f"[countdown] seed from warmup: {ticker}  "
                        f"bar_open={_seed_bars[-1].timestamp:%H:%M} UTC  "
                        f"bar_close(=period_start)={last_close:%H:%M} UTC"
                    )

            completed_tickers.append(ticker)
            _m5_label = f"  {len(m5_bars)}×5m" if self._bar_orchestrator._use_5m_scheduler else ""
            logger.info(
                f"  {ticker}: {len(daily_bars)}d  "
                f"{len(h1_bars_prior)}h_prior+{len(h1_today_session)}h_today  "
                f"{len(m15_bars)}×15m{_m5_label} bars ingested"
            )

        # Clear any residual cooldown left over from warmup replay.
        # process_15m() / process_5m() set _cooldown on every signal; those
        # signals are discarded during warmup but the counter is not, which
        # would otherwise block the first real live bars.
        for ticker in self._symbols:
            for engine in self._bar_orchestrator.engines[ticker]:
                engine.reset()

        self._bar_orchestrator.warmed_up = True
        logger.info("Warmup complete — strategy engines are hot.")

        # Write a final warmup-complete state; the background state writer
        # will overwrite this with phase="live" once run() starts.
        # Partial-bar seeding is intentionally NOT done here — LiveTrader
        # invokes seed_partial_bars() separately, after market-open gate and
        # market-data subscription, so the seed reflects the freshest OHLCV.
        self._state_writer.write_warmup_state(
            total     = total_tickers,
            completed = total_tickers,
            current   = "",
            done      = completed_tickers,
            spy_bars  = len(spy_daily),
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Partial-bar seeding (invoked by LiveTrader right before start_scheduler)
    # ─────────────────────────────────────────────────────────────────────────

    def seed_partial_bars(self) -> None:
        """
        Fetch the currently-forming 15m bar for each ticker and pre-populate
        its TickBarBuilder so the first boundary emits a correct bar instead
        of discarding an incomplete one.

        This matters most when the bot is started mid-session: without seeding
        the first bar would be missing all trades from the bar's open to the
        subscription start time.

        Called by LiveTrader.run() AFTER ``subscribe_market_data()`` but BEFORE
        ``start_scheduler()`` so the snapshot is as close to the first boundary
        as possible.
        """
        logger.info("Seeding TickBarBuilders with in-progress partial bars …")
        seeded_count = 0
        for ticker in self._symbols:
            try:
                partial = self._connector.fetch_current_partial_bar(ticker)
            except Exception as exc:
                logger.warning(f"  {ticker}: partial-bar fetch error — {exc}")
                partial = None

            if partial is not None:
                self._bar_orchestrator.seed_ticker(ticker, partial)
                seeded_count += 1
                logger.info(
                    f"  {ticker}: seeded  C={partial.close:.2f}  "
                    f"V={partial.volume:,}  "
                    f"({int((datetime.now(_ET) - partial.timestamp.replace(tzinfo=_UTC).astimezone(_ET)).total_seconds())}s into bar)"
                )
            else:
                logger.debug(
                    f"  {ticker}: no partial bar available "
                    "(pre-market / market closed / seeding skipped)"
                )

        logger.info(
            f"Partial-bar seeding complete — "
            f"{seeded_count}/{len(self._symbols)} tickers seeded"
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Internal helpers — today-bar filter & IBKR publication-lag retry
    # ─────────────────────────────────────────────────────────────────────────

    def _filter_today_bars(
        self,
        m15_bars:         List[Bar],
        today_midnight:   datetime,
        target_close_utc: Optional[datetime],
    ) -> List[Bar]:
        """
        Return today's 15m bars whose close is at or before the frozen cutoff.

        A bar with ``timestamp = open``, in naive UTC, is a completed today bar
        iff:

          • ``timestamp >= today_midnight``               (belongs to today)
          • ``timestamp + 15m <= target_close_utc``       (fully closed by cutoff)

        When ``target_close_utc`` is None (pre-market / weekend / before the
        first RTH close at 09:45 ET), the second clause reduces to "no bars
        are complete yet" — return an empty list.

        Args:
            m15_bars:         All 15m bars returned by the loader.
            today_midnight:   Naive UTC datetime of today's 00:00 ET.
            target_close_utc: Naive UTC datetime of the most recently-closed
                              RTH 15m boundary, or None for pre-market.

        Returns:
            Chronologically-ordered list of bars belonging to today and closed
            by the cutoff.
        """
        if target_close_utc is None:
            return []

        fifteen = timedelta(minutes=15)
        return [
            b for b in m15_bars
            if b.timestamp >= today_midnight
            and b.timestamp + fifteen <= target_close_utc
        ]

    def _retry_until_complete(
        self,
        ticker:           str,
        existing_today:   List[Bar],
        today_midnight:   datetime,
        target_close_utc: datetime,
        max_retries:      int = 2,
        sleep_s:          float = 3.0,
    ) -> List[Bar]:
        """
        Re-fetch ticker history from IBKR until today's 15m bars reach the cutoff.

        IBKR's historical endpoint publishes a just-closed 15m bar 10–30 seconds
        after the boundary.  During the sequential warmup loop this causes an
        ordering race: tickers loaded before the publish see the bar missing,
        tickers loaded later see it present.  This retry closes that gap.

        A bar set is "complete" when its last bar's close equals
        ``target_close_utc``.  If it doesn't, we call
        ``IBKRConnector.fetch_historical_bars`` (bypassing the BarCache, which
        is read-through for today anyway) up to ``max_retries`` times with
        ``sleep_s`` seconds between attempts.

        If every attempt still leaves the set short, we log a WARNING naming
        the missing bar(s) and return whatever was most-complete.  The live
        scheduler will emit all boundaries from the next one onward — so a
        still-missed 09:30 bar is recorded in operator logs rather than being
        silently dropped.

        Args:
            ticker:            Symbol being warmed up.
            existing_today:    Today's 15m bars already produced by
                               ``_filter_today_bars`` from the cache loader.
            today_midnight:    Naive UTC midnight-today-in-ET.
            target_close_utc:  Expected close of the most-recent closed bar.
            max_retries:       Number of additional IBKR fetches on top of the
                               initial cache load.
            sleep_s:           Delay between retry attempts.

        Returns:
            List of today's 15m bars as complete as we could get.  Never None.
        """
        fifteen = timedelta(minutes=15)

        def _is_complete(bars: List[Bar]) -> bool:
            return bool(bars) and (bars[-1].timestamp + fifteen) >= target_close_utc

        best = list(existing_today)

        if _is_complete(best):
            return best

        for attempt in range(1, max_retries + 1):
            logger.info(
                f"  {ticker}: today bars incomplete "
                f"(have {len(best)}, last_close="
                f"{(best[-1].timestamp + fifteen).strftime('%H:%M') if best else '—'} UTC, "
                f"target={target_close_utc.strftime('%H:%M')} UTC) "
                f"— IBKR retry {attempt}/{max_retries}"
            )
            _time.sleep(sleep_s)

            try:
                fetched = self._connector.fetch_historical_bars(
                    symbol       = ticker,
                    end_datetime = "",
                    duration     = "1 D",
                    bar_size     = "15 mins",
                    what_to_show = "TRADES",
                    use_rth      = 1,
                    timeout      = 15,
                )
            except Exception as exc:
                logger.warning(
                    f"  {ticker}: retry {attempt} fetch raised {type(exc).__name__}: {exc}"
                )
                continue

            candidate = self._filter_today_bars(fetched, today_midnight, target_close_utc)
            if len(candidate) > len(best):
                best = candidate

            if _is_complete(best):
                logger.info(
                    f"  {ticker}: retry succeeded — today bars now reach "
                    f"{(best[-1].timestamp + fifteen).strftime('%H:%M')} UTC"
                )
                return best

        if not _is_complete(best):
            last_close_str = (
                (best[-1].timestamp + fifteen).strftime('%H:%M')
                if best else "—"
            )
            logger.warning(
                f"  {ticker}: today bars remain incomplete after {max_retries} "
                f"IBKR retries — last close {last_close_str} UTC, "
                f"expected {target_close_utc.strftime('%H:%M')} UTC. "
                f"Engine state will be missing the bar(s) between these two times."
            )

        return best
