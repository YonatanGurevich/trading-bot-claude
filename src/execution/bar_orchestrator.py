"""
bar_orchestrator.py — Bar data production, scheduling, and routing.

Owns all bar-related infrastructure extracted from LiveTrader:

  1. TickBarBuilder instances  — one per ticker, thread-safe tick aggregation
  2. H1Accumulator             — derives 1H bars from completed 15m bars
  3. FifteenMinAccumulator     — derives 15m bars from 3× 5m bars (5m mode only)
  4. Bar queue                 — producer-consumer channel (scheduler → worker)
  5. Bar scheduler thread      — wakes at ET boundaries, finalises builders,
                                 enqueues completed bars for the worker thread
  6. Market data subscriptions — subscribe / unsubscribe / resubscribe reqMktData
  7. Tick routing              — forwards ibapi reader-thread ticks to TickBarBuilders
  8. Bar dispatch              — routes completed bars to strategy engines; calls
                                 signal_dispatch_fn on any non-None EntrySignal
  9. Dashboard state           — exposes last_prices, last_candles, last_15m_bar_time
                                 as read-only properties for StateWriter

Threading model
---------------
  ibapi reader thread
     → _on_tick() → TickBarBuilder.update()   (non-blocking, lock-protected)
          ↓
  bar scheduler thread
     → TickBarBuilder.finalize() + H1Accumulator  →  _bar_queue.put()
          ↓
      _bar_queue
          ↓
  worker thread (owned by LiveTrader)
     → get_bar() → dispatch_bar()
     → _on_15m_bar / _on_1h_bar / _on_5m_bar
     → signal_dispatch_fn(signal, cycle_id) on any non-None signal

The scheduler thread shares LiveTrader's stop_event so shutdown is immediate.
BarOrchestrator uses dependency injection (signal_dispatch_fn callable) to
avoid a circular reference back to LiveTrader or PositionManager.
"""

from __future__ import annotations

import logging
import queue
import threading
import time as _time
from datetime import datetime, time as dtime, timedelta
from typing import Callable, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from src.data.bar_builder import (
    FifteenMinAccumulator, H1Accumulator, TickBarBuilder,
    is_1h_boundary, is_15m_boundary, next_15m_boundary, next_5m_boundary,
)
from src.execution.ibkr_connector import IBKRConnector
from src.strategy.base import StrategyBase
from src.core.models import Bar, EntrySignal
from src.core.trading_decisions_logger import log_bar as _td_log_bar

logger = logging.getLogger(__name__)

_ET  = ZoneInfo("America/New_York")
_UTC = ZoneInfo("UTC")


# ─────────────────────────────────────────────────────────────────────────────
# BarOrchestrator
# ─────────────────────────────────────────────────────────────────────────────

class BarOrchestrator:
    """
    Owns all bar-data production, scheduling, and routing for the live trader.

    LiveTrader instantiates this once and delegates all bar-related concerns to
    it.  LiveTrader becomes a thin orchestrator that calls start/stop/reseed on
    this object and reads dashboard state via its read-only properties.

    Design principles:
      - Dependency injection: accepts ``connector``, ``engines``, and a
        ``signal_dispatch_fn`` callable so BarOrchestrator never directly
        references PositionManager or the order executor (no circular ownership).
      - ``warmed_up`` is a public attribute; LiveTrader sets it True at the end
        of warmup() to allow signal_dispatch_fn to fire.
      - ``server_time_offset`` is a settable property; LiveTrader updates it
        after startup and after each reconnect.
      - ``last_15m_bar_time`` is a settable property so warmup() can seed the
        countdown timer from historical data before live bars arrive.

    Args:
        connector:              Connected IBKRConnector — used for reqMktData.
        symbols:                Ordered list of ticker symbols to monitor.
        engines:                ``{ticker: [engine, ...]}`` — strategy engines
                                per ticker.  Bars are routed to these engines
                                via process_15m / process_5m / update_1h.
        use_5m_scheduler:       When True the scheduler wakes every 5 minutes
                                and derives 15m bars from 3 × 5m bars.
        tick_timeout_secs:      Seconds of silence before the staleness watchdog
                                emits a warning for a given ticker.
        stop_event:             Shared threading.Event set by LiveTrader.stop()
                                so the scheduler exits immediately on shutdown.
        signal_dispatch_fn:     Called when a strategy engine returns a non-None
                                EntrySignal.  Signature:
                                ``fn(signal: EntrySignal, cycle_id: str) → None``
                                LiveTrader passes a lambda that submits to the
                                order executor.
        entry_no_signal_before: Signals whose bar-close ET time falls before
                                this value are suppressed (entry-delay gate).
    """

    def __init__(
        self,
        connector:              IBKRConnector,
        symbols:                List[str],
        engines:                Dict[str, List[StrategyBase]],
        use_5m_scheduler:       bool,
        tick_timeout_secs:      int,
        stop_event:             threading.Event,
        signal_dispatch_fn:     Callable[[EntrySignal, str], None],
        entry_no_signal_before: dtime,
    ) -> None:
        self._connector              = connector
        self._symbols                = symbols
        self._engines                = engines
        self._use_5m_scheduler       = use_5m_scheduler
        self._tick_timeout_secs      = tick_timeout_secs
        self._stop_event             = stop_event
        self._signal_dispatch_fn     = signal_dispatch_fn
        self._entry_no_signal_before = entry_no_signal_before

        # ── Server time offset (seconds, ibkr − local) ─────────────────────
        # Set by LiveTrader after calling IBKRConnector.fetch_server_time_offset().
        # Updated after each reconnect.  The bar scheduler adds this to its
        # sleep duration so that it wakes from IBKR's clock perspective,
        # ensuring late ticks for the closing window have been delivered
        # before TickBarBuilder.finalize() is called.
        self._server_time_offset: float = 0.0

        # ── Warmup flag ─────────────────────────────────────────────────────
        # False during historical bar replay; LiveTrader.warmup() sets it True.
        # Bars are dispatched to engines at all times but signal_dispatch_fn is
        # NOT called until warmed_up is True (signals during replay are discarded).
        self.warmed_up: bool = False

        # ── Bar queue (scheduler thread → worker thread) ─────────────────
        # Tuples of (ticker, bar, timeframe, cycle_id) where timeframe is one
        # of "15m", "5m", or "1h".
        self._bar_queue: queue.Queue = queue.Queue()

        # ── Per-ticker tick aggregators ──────────────────────────────────
        # TickBarBuilder is thread-safe (updated by ibapi reader thread,
        # finalised by scheduler thread — swap-and-process pattern with lock).
        # H1Accumulator and FifteenMinAccumulator are scheduler-thread-only;
        # no locking required for those.
        self._tick_builders: Dict[str, TickBarBuilder] = {
            t: TickBarBuilder(t) for t in symbols
        }
        self._h1_accumulators: Dict[str, H1Accumulator] = {
            t: H1Accumulator(t) for t in symbols
        }
        # FifteenMinAccumulators: only created when 5m-scheduler mode is active.
        # Each collects three 5m bars to synthesise one derived 15m bar.
        self._15m_accumulators: Dict[str, FifteenMinAccumulator] = (
            {t: FifteenMinAccumulator(t) for t in symbols}
            if use_5m_scheduler else {}
        )

        # ── Tick staleness tracking ──────────────────────────────────────
        # _tick_last_seen  : monotonic() time of most recent LAST tick per ticker
        # _tick_warn_at    : monotonic() time of most recent staleness warning
        #                    per ticker (prevents repeated warnings per window)
        self._tick_last_seen: Dict[str, float] = {}
        self._tick_warn_at:   Dict[str, float] = {}

        # ── Streaming market data subscription req IDs ───────────────────
        # {ticker: reqId} — one persistent reqMktData subscription per ticker.
        # Populated by subscribe_market_data(); cleared on stop/resubscribe.
        self._mkt_data_req_ids: Dict[str, int] = {}

        # ── Scheduler thread handle ──────────────────────────────────────
        self._scheduler_thread: Optional[threading.Thread] = None

        # ── Dashboard state (read via properties by StateWriter) ─────────
        # _last_prices      : most recent LAST-trade price per ticker
        # _last_candles     : most recent completed 15m OHLCV dict per ticker
        # _last_15m_bar_time: naive UTC close time of last completed 15m bar
        #                     (set to None until first bar; writable so warmup
        #                     can seed the countdown timer from history)
        self._last_prices:       Dict[str, float]   = {}
        self._last_candles:      Dict[str, dict]    = {}
        self._last_15m_bar_time: Optional[datetime] = None

    # ─────────────────────────────────────────────────────────────────────────
    # Properties (read by StateWriter and LiveTrader)
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def engines(self) -> Dict[str, List[StrategyBase]]:
        """Per-ticker strategy engines dict.  Read by StateWriter for layer scores
        and by LiveTrader.warmup() to feed historical bars into each engine."""
        return self._engines

    @property
    def last_prices(self) -> Dict[str, float]:
        """Most recent LAST-trade price per ticker (updated on every LAST tick)."""
        return self._last_prices

    @property
    def last_candles(self) -> Dict[str, dict]:
        """
        Most recent completed 15m OHLCV candle per ticker.

        Updated in _on_15m_bar().  Each entry is a dict with keys
        ``time/open/high/low/close/volume`` used by the dashboard OHLCV panel.
        """
        return self._last_candles

    @property
    def last_15m_bar_time(self) -> Optional[datetime]:
        """
        Naive UTC close time of the most recently completed 15m bar.

        Monotonically non-decreasing — updated only when a strictly later bar
        arrives so keepUpToDate replay bars never reset the countdown.  Written
        to the state JSON so the dashboard can show a time-to-next-bar countdown.
        """
        return self._last_15m_bar_time

    @last_15m_bar_time.setter
    def last_15m_bar_time(self, value: Optional[datetime]) -> None:
        """
        Seed the countdown timer from warmup historical data.

        Called by LiveTrader.warmup() after processing each ticker so the
        dashboard shows a sensible countdown before the first live bar.
        """
        self._last_15m_bar_time = value

    @property
    def server_time_offset(self) -> float:
        """IBKR-clock minus local-clock offset in seconds (set by LiveTrader)."""
        return self._server_time_offset

    @server_time_offset.setter
    def server_time_offset(self, value: float) -> None:
        """Update the clock offset; called by LiveTrader after startup or reconnect."""
        self._server_time_offset = value

    # ─────────────────────────────────────────────────────────────────────────
    # Scheduler lifecycle
    # ─────────────────────────────────────────────────────────────────────────

    def start_scheduler(self) -> None:
        """
        Start the background bar-scheduler thread.

        Must be called after ``server_time_offset`` has been set and after
        market data subscriptions are active so the first boundary receives
        real ticks.  The thread exits when ``stop_event`` is set.
        """
        self._scheduler_thread = threading.Thread(
            target = self._bar_scheduler_loop,
            name   = "bar_scheduler",
            daemon = True,
        )
        self._scheduler_thread.start()
        logger.debug("BarOrchestrator: bar scheduler thread started")

    def stop(self) -> None:
        """
        Unsubscribe all market data and join the scheduler thread.

        Called from LiveTrader.stop() after the stop_event has been set.
        This method does NOT set the stop_event itself — LiveTrader owns that.
        """
        # Cancel all persistent reqMktData subscriptions
        for ticker, req_id in list(self._mkt_data_req_ids.items()):
            try:
                self._connector.unsubscribe_mkt_data(req_id)
                logger.info(f"mkt_data_unsubscribed  ticker={ticker}  req_id={req_id}")
            except Exception as exc:
                logger.warning(
                    f"mkt_data_unsub_failed  ticker={ticker}  req_id={req_id}  error={exc}"
                )
        self._mkt_data_req_ids.clear()

        # Wait for scheduler thread to exit (stop_event already set by LiveTrader)
        if self._scheduler_thread and self._scheduler_thread.is_alive():
            self._scheduler_thread.join(timeout=5.0)

    # ─────────────────────────────────────────────────────────────────────────
    # Market data subscription management
    # ─────────────────────────────────────────────────────────────────────────

    def subscribe_market_data(self) -> None:
        """
        Open one persistent reqMktData subscription per symbol.

        Called from LiveTrader.run() before the bar scheduler starts.  Each
        subscription delivers tickPrice (LAST/BID/ASK) and tickSize
        (LAST_SIZE/VOLUME_CUM) ticks; _on_tick() routes each to the correct
        TickBarBuilder.
        """
        for ticker in self._symbols:
            t = ticker   # explicit capture for lambda closure
            req_id = self._connector.subscribe_mkt_data(
                symbol        = ticker,
                tick_callback = lambda tt, p, s, t=t: self._on_tick(t, tt, p, s),
            )
            self._mkt_data_req_ids[ticker] = req_id
            logger.info(f"mkt_data_subscribed  ticker={ticker}  req_id={req_id}")

    def resubscribe_all(self) -> None:
        """
        Cancel stale subscriptions and open fresh ones for all tickers.

        Called when IBKR signals data loss (error code 1102) or after a full
        TWS reconnect.  In both cases all prior reqMktData subscriptions have
        been dropped by IBKR and must be re-opened with new req IDs.
        """
        for ticker in self._symbols:
            old_id = self._mkt_data_req_ids.pop(ticker, None)
            if old_id is not None:
                try:
                    self._connector.unsubscribe_mkt_data(old_id)
                except Exception:
                    pass

            t = ticker   # explicit capture for lambda closure
            new_id = self._connector.subscribe_mkt_data(
                symbol        = ticker,
                tick_callback = lambda tt, p, s, t=t: self._on_tick(t, tt, p, s),
            )
            self._mkt_data_req_ids[ticker] = new_id
            logger.info(f"  Resubscribed {ticker} → reqId={new_id}")

    # ─────────────────────────────────────────────────────────────────────────
    # Tick-builder seeding
    # ─────────────────────────────────────────────────────────────────────────

    def seed_ticker(self, ticker: str, partial_bar: Bar) -> None:
        """
        Pre-populate the TickBarBuilder for a ticker with an in-progress bar.

        Called from LiveTrader.warmup() after fetching the currently-forming
        partial bar.  The partial bar contains all trades from the bar's open
        to the fetch time; subsequent live ticks will extend the seeded OHLC
        rather than starting from zero.

        The caller (warmup) is responsible for progress/detail logging.

        Args:
            ticker:      Symbol to seed.
            partial_bar: In-progress partial bar returned by
                         IBKRConnector.fetch_current_partial_bar().
        """
        self._tick_builders[ticker].seed(partial_bar)

    def reseed_tickers(self) -> None:
        """
        Fetch current partial bars and reseed all TickBarBuilders.

        Called from the reconnect loop after a successful TWS reconnect.
        Without reseeding the first bar after reconnect would be a flat
        heartbeat because no ticks have been collected since the reconnect.
        With reseeding it correctly reflects all trades from the bar's open
        to the reconnect time.
        """
        logger.info("Reseeding TickBarBuilders after reconnect…")
        for ticker in self._symbols:
            try:
                partial_bar = self._connector.fetch_current_partial_bar(ticker)
                if partial_bar is not None:
                    self._tick_builders[ticker].seed(partial_bar)
                    logger.info(
                        f"  {ticker}: reseeded  C={partial_bar.close:.2f}  "
                        f"V={partial_bar.volume:,}"
                    )
                else:
                    logger.info(
                        f"  {ticker}: no partial bar available — "
                        "will emit heartbeat at next boundary"
                    )
            except Exception as exc:
                logger.warning(f"  {ticker}: reseed failed — {exc}")

    # ─────────────────────────────────────────────────────────────────────────
    # Worker-thread interface
    # ─────────────────────────────────────────────────────────────────────────

    def get_bar(self, timeout: float = 0.5) -> Tuple[str, Bar, str, str]:
        """
        Dequeue the next completed bar tuple from the bar queue.

        Returns:
            ``(ticker, bar, timeframe, cycle_id)`` where timeframe is
            ``"15m"``, ``"5m"``, or ``"1h"``.

        Raises:
            queue.Empty if no bar arrives within ``timeout`` seconds.
        """
        return self._bar_queue.get(timeout=timeout)

    def queue_depth(self) -> int:
        """
        Return the current number of bars waiting in the queue.

        Read immediately after a get_bar() call to detect scheduler backlog:
        a depth > 1 means the scheduler produced the next bar before this
        one finished processing (slow strategy evaluation).
        """
        return self._bar_queue.qsize()

    def dispatch_bar(self, ticker: str, bar: Bar, timeframe: str, cycle_id: str) -> None:
        """
        Route a completed bar to the appropriate strategy handler.

        Called by the LiveTrader worker thread for each bar dequeued from
        the bar queue.

        Args:
            ticker:    Symbol the bar belongs to.
            bar:       Completed OHLCV Bar.
            timeframe: One of ``"15m"``, ``"5m"``, or ``"1h"``.
            cycle_id:  Scheduler cycle identifier (e.g. ``"C1415"``).
        """
        if timeframe == "1h":
            self._on_1h_bar(ticker, bar, cycle_id)
        elif timeframe == "15m":
            self._on_15m_bar(ticker, bar, cycle_id)
        elif timeframe == "5m":
            self._on_5m_bar(ticker, bar, cycle_id)

    def check_tick_staleness(self) -> None:
        """
        Warn when a ticker has not received a LAST tick within tick_timeout_secs.

        Called once per worker-loop heartbeat (every 60 seconds when the bar
        queue is empty).  Emits a single WARNING per timeout window per ticker;
        subsequent windows each generate a new warning to stay visible in logs.
        """
        now = _time.monotonic()
        for t in self._symbols:
            last_seen   = self._tick_last_seen.get(t, 0.0)
            last_warned = self._tick_warn_at.get(t, 0.0)
            # Only warn if we have ever seen a tick (last_seen > 0), the gap
            # exceeds the threshold, and we haven't already warned in the
            # current timeout window.
            if (
                last_seen > 0.0
                and (now - last_seen) > self._tick_timeout_secs
                and (now - last_warned) > self._tick_timeout_secs
            ):
                logger.warning(
                    f"tick_timeout  ticker={t}  "
                    f"last_tick_ago={now - last_seen:.0f}s  "
                    f"threshold={self._tick_timeout_secs}s  "
                    "action=check_subscription"
                )
                self._tick_warn_at[t] = now

    # ─────────────────────────────────────────────────────────────────────────
    # Tick callback (ibapi reader thread)
    # ─────────────────────────────────────────────────────────────────────────

    def _on_tick(self, ticker: str, tick_type: str, price: float, size: int) -> None:
        """
        Called by the ibapi reader thread for each streaming market data tick.

        Routes the tick to the appropriate TickBarBuilder.  Also keeps
        ``_last_prices`` current for the dashboard ticker cards and tracks
        the last-seen LAST-tick time per ticker for the staleness watchdog.

        Must be non-blocking — delegates immediately and returns.

        Args:
            ticker:    Symbol this tick belongs to.
            tick_type: One of ``"last"``, ``"bid"``, ``"ask"``,
                       ``"last_size"``, ``"volume_cum"``.
            price:     Price value (0.0 for size-only ticks).
            size:      Size value (0 for price-only ticks).
        """
        if tick_type == "last" and price > 0:
            self._last_prices[ticker] = price
            self._tick_last_seen[ticker] = _time.monotonic()
            logger.debug(f"tick  ticker={ticker}  type=LAST  price={price:.4f}")
        elif tick_type == "bid" and price > 0:
            logger.debug(f"tick  ticker={ticker}  type=BID   price={price:.4f}")
        elif tick_type == "ask" and price > 0:
            logger.debug(f"tick  ticker={ticker}  type=ASK   price={price:.4f}")
        elif tick_type == "last_size" and size > 0:
            logger.debug(f"tick  ticker={ticker}  type=LAST_SIZE  size={size}")
        self._tick_builders[ticker].update(tick_type, price, size)

    # ─────────────────────────────────────────────────────────────────────────
    # Bar scheduler thread (fires at 15m / 5m ET boundaries)
    # ─────────────────────────────────────────────────────────────────────────

    def _bar_scheduler_loop(self) -> None:
        """
        Background thread that finalises bars at each bar-boundary ET time.

        In standard mode (``_use_5m_scheduler = False``) the scheduler wakes at
        every 15-minute boundary (09:45, 10:00, …, 15:45 ET) and emits 15m bars.
        1H bars are derived from four consecutive 15m bars at each 1H boundary.

        In 5m-scheduler mode (``_use_5m_scheduler = True``) the scheduler wakes
        at every 5-minute boundary instead.  On every wake:
          • Finalize TickBarBuilders → emit "5m" bars to the queue.
          • Feed each 5m bar into ``_15m_accumulators``.
          • At every 15m boundary (every 3rd 5m boundary): finalize
            ``_15m_accumulators`` → emit derived "15m" bars + feed
            ``_h1_accumulators``.
          • At every 1H boundary: finalize ``_h1_accumulators`` → emit "1h" bars.

        Algorithm:
          1. Pre-compute the next N-minute boundary (target_b) from the current
             time (N = 5 when _use_5m_scheduler, else 15).
          2. Sleep until target_b using the stop event so shutdown is immediate.
          3. On first wake: discard the partial first bar (ticks collected since
             subscription start < N min).  Start fresh from the next boundary.
          4. Market hours guard: skip emission before 09:30 and after 15:45 ET.

        Using target_b (pre-computed before sleep) as the authoritative boundary
        after wakeup handles Python sleep() imprecision (typically 1–500 ms late)
        without ever misidentifying or skipping a boundary.
        """
        logger.debug("Bar scheduler thread started")

        _SCHED_OPEN_H, _SCHED_OPEN_M   = 9,  30
        _SCHED_CLOSE_H, _SCHED_CLOSE_M = 15, 45

        # Extra seconds to wait past the boundary before calling finalize().
        # Combines two sources of drift:
        #   _server_time_offset : difference between IBKR's clock and local clock
        #                         (measured once at startup via reqCurrentTime)
        #   _LOOKAHEAD_SECS     : fixed 750 ms grace period so any ticks that
        #                         arrive at the very last moment of the closing
        #                         window have time to be delivered before
        #                         finalize() snapshots the builder state.
        _LOOKAHEAD_SECS = 0.75

        first_boundary = True   # first wake discards partial bar from startup

        # ── Track the last boundary we processed ──────────────────────────
        # IMPORTANT: always compute the NEXT target from max(now, last_processed)
        # rather than from datetime.now() alone.  Without this guard the scheduler
        # can wake up slightly *before* the boundary (because server_offset >
        # lookahead makes wait_secs briefly negative), process the boundary, loop
        # back, find now_et < target_b, compute the *same* target again, sleep 0
        # seconds, and produce thousands of synthetic flat bars flooding the queue.
        last_processed_boundary: Optional[datetime] = None

        # Select boundary-advance function based on mode.
        _next_boundary = next_5m_boundary if self._use_5m_scheduler else next_15m_boundary
        _bar_minutes   = 5               if self._use_5m_scheduler else 15

        while not self._stop_event.is_set():
            # ── Compute next boundary before sleeping ─────────────────────
            # Base from the last processed boundary (if any) to guarantee
            # forward progress even when now_et is a few ms behind target_b.
            now_et = datetime.now(_ET)
            if last_processed_boundary is not None:
                base_et = last_processed_boundary if last_processed_boundary > now_et else now_et
            else:
                base_et = now_et
            target_b = _next_boundary(base_et)
            # Add server-clock offset and lookahead so we wake *after* IBKR
            # has delivered the last tick of the closing N-min window.
            wait_secs = (
                (target_b - now_et).total_seconds()
                + self._server_time_offset
                + _LOOKAHEAD_SECS
            )

            # Sleep until the boundary (or stop event)
            self._stop_event.wait(timeout=max(0.0, wait_secs))
            if self._stop_event.is_set():
                break

            # ── First boundary: emit seeded, discard unseeded ─────────────
            # Seeded builders (seed() was called in warmup) have pre-subscription
            # OHLC data and produce a correct bar → enqueue normally.
            # Unseeded builders have only raw ticks from an unknown start time
            # → finalize to reset state but do not enqueue.
            if first_boundary:
                bar_start_et  = target_b - timedelta(minutes=_bar_minutes)
                bar_start_utc = bar_start_et.astimezone(_UTC).replace(tzinfo=None)
                # Cycle ID: "C{HHMM}" using the ET boundary close time.
                # All bars produced at this boundary share the same cycle_id so
                # strategy, signal, and order logs can be correlated.
                cycle_id = f"C{target_b.strftime('%H%M')}"
                emitted_first  = 0
                discarded_first = 0
                for ticker in self._symbols:
                    if self._tick_builders[ticker].is_seeded:
                        bar_n = self._tick_builders[ticker].finalize(bar_start_utc)
                        if bar_n is not None:
                            if self._use_5m_scheduler:
                                self._bar_queue.put((ticker, bar_n, "5m", cycle_id))
                                self._15m_accumulators[ticker].add(bar_n)
                            else:
                                self._bar_queue.put((ticker, bar_n, "15m", cycle_id))
                                self._h1_accumulators[ticker].add(bar_n)
                            emitted_first += 1
                    else:
                        # Unseeded: finalize to reset state, discard bar
                        _ = self._tick_builders[ticker].finalize(bar_start_utc)
                        discarded_first += 1
                first_boundary = False
                logger.debug(
                    f"cycle={cycle_id}  bar_scheduler  boundary={target_b.strftime('%H:%M')}ET  "
                    f"emitted={emitted_first} discarded={discarded_first}"
                )
                last_processed_boundary = target_b
                # In standard mode: handle 1H boundary inline for seeded first bars.
                # In 5m mode: also derive 15m at 15m boundaries from the accumulator.
                if emitted_first > 0:
                    if self._use_5m_scheduler and is_15m_boundary(target_b):
                        for ticker in self._symbols:
                            bar_15m = self._15m_accumulators[ticker].finalize()
                            if bar_15m is not None:
                                self._bar_queue.put((ticker, bar_15m, "15m", cycle_id))
                                self._h1_accumulators[ticker].add(bar_15m)
                    if is_1h_boundary(target_b):
                        for ticker in self._symbols:
                            bar_1h = self._h1_accumulators[ticker].finalize()
                            if bar_1h is not None:
                                self._bar_queue.put((ticker, bar_1h, "1h", cycle_id))
                        logger.debug(
                            f"cycle={cycle_id}  bar_scheduler  1h_boundary=True  "
                            f"tickers={len(self._symbols)}"
                        )
                continue  # Never fall through to the regular finalize section

            # ── Market hours guard ────────────────────────────────────────
            # Do not emit bars outside RTH (09:30–15:45 ET).
            now_et = datetime.now(_ET)
            mkt_open  = now_et.replace(hour=_SCHED_OPEN_H,  minute=_SCHED_OPEN_M,  second=0, microsecond=0)
            mkt_close = now_et.replace(hour=_SCHED_CLOSE_H, minute=_SCHED_CLOSE_M, second=0, microsecond=0)
            if now_et < mkt_open or now_et >= mkt_close:
                logger.debug(
                    f"bar_scheduler  boundary={target_b.strftime('%H:%M')}ET  "
                    "outside_market_hours=True  skipped=True"
                )
                last_processed_boundary = target_b
                continue

            # ── Convert bar start time to naive UTC ───────────────────────
            # target_b is the bar CLOSE (boundary); bar OPEN = boundary − N min.
            bar_start_et  = target_b - timedelta(minutes=_bar_minutes)
            bar_start_utc = bar_start_et.astimezone(_UTC).replace(tzinfo=None)

            # Generate cycle_id for this boundary — shared by all tickers.
            cycle_id = f"C{target_b.strftime('%H%M')}"
            logger.info(
                f"cycle={cycle_id}  bar_scheduler  boundary={target_b.strftime('%H:%M')}ET  "
                f"bar_open={bar_start_et.strftime('%H:%M')}ET"
            )

            try:
                # ── Finalise bars for every ticker ────────────────────────────
                bars_emitted = 0
                for ticker in self._symbols:
                    bar_n = self._tick_builders[ticker].finalize(bar_start_utc)
                    if bar_n is None:
                        logger.warning(
                            f"cycle={cycle_id}  bar_no_data  ticker={ticker}  "
                            f"boundary={target_b.strftime('%H:%M')}ET  "
                            "no_price_data=True  bar_skipped=True"
                        )
                        continue

                    if self._use_5m_scheduler:
                        # 5m-scheduler mode: emit 5m bar; also feed the 15m accumulator
                        self._bar_queue.put((ticker, bar_n, "5m", cycle_id))
                        self._15m_accumulators[ticker].add(bar_n)
                    else:
                        # Standard 15m mode
                        self._bar_queue.put((ticker, bar_n, "15m", cycle_id))
                        self._h1_accumulators[ticker].add(bar_n)
                    bars_emitted += 1

                # ── In 5m mode: derive 15m bars at every 15m boundary ─────────
                if self._use_5m_scheduler and is_15m_boundary(target_b):
                    for ticker in self._symbols:
                        bar_15m = self._15m_accumulators[ticker].finalize()
                        if bar_15m is not None:
                            self._bar_queue.put((ticker, bar_15m, "15m", cycle_id))
                            self._h1_accumulators[ticker].add(bar_15m)
                    logger.debug(
                        f"cycle={cycle_id}  bar_scheduler  15m_boundary=True  "
                        f"tickers={len(self._symbols)}"
                    )

                # ── Derive and enqueue 1H bars at 1H boundaries ───────────────
                if is_1h_boundary(target_b):
                    for ticker in self._symbols:
                        bar_1h = self._h1_accumulators[ticker].finalize()
                        if bar_1h is not None:
                            self._bar_queue.put((ticker, bar_1h, "1h", cycle_id))
                    logger.debug(
                        f"cycle={cycle_id}  bar_scheduler  1h_boundary=True  "
                        f"tickers={len(self._symbols)}"
                    )

                logger.debug(
                    f"cycle={cycle_id}  bar_scheduler  bars_emitted={bars_emitted}/{len(self._symbols)}"
                )
            except Exception:
                # Log and continue — a single boundary failure must not
                # kill the scheduler thread.
                logger.exception(
                    f"cycle={cycle_id}  scheduler_exception  "
                    f"boundary={target_b.strftime('%H:%M')}ET  — skipping this cycle"
                )

            # Record the boundary we just processed so the next iteration
            # advances forward regardless of now_et proximity to target_b.
            last_processed_boundary = target_b

        logger.debug("Bar scheduler thread exiting")

    # ─────────────────────────────────────────────────────────────────────────
    # Candle completion handlers (called via dispatch_bar from worker thread)
    # ─────────────────────────────────────────────────────────────────────────

    def _on_1h_bar(self, ticker: str, bar: Bar, cycle_id: str = "") -> None:
        """
        Called when a 1-hour candle is complete for a ticker.

        Feeds the bar to the 1H indicator buffers of all active engines for
        this ticker.  1H data provides context for the next 15m evaluation
        but does not trigger signals on its own.

        Args:
            ticker:   The symbol whose 1H bar just closed.
            bar:      The completed 1H Bar.
            cycle_id: Cycle identifier from the bar scheduler (e.g. "C1030").
        """
        _td_log_bar(ticker, "1h", bar)
        for engine in self._engines.get(ticker, []):
            engine.update_1h(bar)

        logger.debug(
            f"cycle={cycle_id}  bar1h  ticker={ticker}  "
            f"bar_open={bar.timestamp:%H:%M}UTC  C={bar.close:.2f}  V={bar.volume:,}"
        )

    def _on_15m_bar(self, ticker: str, bar: Bar, cycle_id: str = "") -> None:
        """
        Called when a 15-minute candle is complete for a ticker.

        Feeds the bar to each active engine's process_15m(), which runs all
        strategy layers and returns an EntrySignal if conditions are met.

        Also updates _last_15m_bar_time (countdown timer), _last_prices
        (dashboard ticker card), and _last_candles (OHLCV panel).  The
        countdown timer advances only when a strictly later bar arrives so
        keepUpToDate replay bars never reset it.

        Args:
            ticker:   The symbol whose 15m bar just closed.
            bar:      The completed 15m Bar.
            cycle_id: Cycle identifier from the bar scheduler (e.g. "C1415").
        """
        _td_log_bar(ticker, "15m", bar)
        # Always track the last known close price for the dashboard ticker cards.
        self._last_prices[ticker] = bar.close

        # Store the full OHLCV candle so the dashboard can display it.
        # bar.timestamp is naive UTC; convert close time to ET for display.
        bar_close_et = (
            bar.timestamp.replace(tzinfo=_UTC) + timedelta(minutes=15)
        ).astimezone(_ET)
        self._last_candles[ticker] = {
            "time":   bar_close_et.strftime("%H:%M ET"),
            "open":   bar.open,
            "high":   bar.high,
            "low":    bar.low,
            "close":  bar.close,
            "volume": bar.volume,
        }

        # We store the bar CLOSE time (open + 15 min) so the countdown measures
        # elapsed time from the start of the current period, not from bar open.
        # Only update when the new close is strictly later than what we have,
        # so keepUpToDate replay bars (older timestamps) never reset the timer.
        bar_close = bar.timestamp + timedelta(minutes=15)
        prev_period_start = self._last_15m_bar_time
        if prev_period_start is None or bar_close > prev_period_start:
            self._last_15m_bar_time = bar_close

        # Always log at INFO for every ticker so we can see all bars in the log.
        # Replay (stale) bars are flagged but still logged for visibility.
        if prev_period_start is not None and bar_close <= prev_period_start:
            logger.info(
                f"cycle={cycle_id}  bar15m_replay  ticker={ticker}  "
                f"bar_open={bar.timestamp:%H:%M}UTC  bar_close={bar_close:%H:%M}UTC  "
                f"O={bar.open:.2f}  H={bar.high:.2f}  L={bar.low:.2f}  "
                f"C={bar.close:.2f}  V={bar.volume:,}  "
                f"behind_s={int((prev_period_start - bar_close).total_seconds())}"
            )
        else:
            logger.info(
                f"cycle={cycle_id}  bar15m  ticker={ticker}  "
                f"bar_open={bar.timestamp:%H:%M}UTC  bar_close={bar_close:%H:%M}UTC  "
                f"O={bar.open:.2f}  H={bar.high:.2f}  L={bar.low:.2f}  "
                f"C={bar.close:.2f}  V={bar.volume:,}"
            )

        if not self.warmed_up:
            return  # Defensive guard — should not fire once run() is entered

        # ── Heartbeat bar detection ────────────────────────────────────────────
        # A heartbeat bar has no trades: OHLC all equal and volume zero.
        # TickBarBuilder emits these when no LAST ticks arrived in the period
        # (e.g. halted or illiquid symbol) using the last known price as a flat bar.
        # We still feed heartbeat bars to engines so indicator windows stay
        # contiguous — but never evaluate for signals.
        is_heartbeat = (
            bar.volume == 0
            and bar.open == bar.high == bar.low == bar.close
        )
        if is_heartbeat:
            logger.debug(
                f"cycle={cycle_id}  heartbeat_bar  ticker={ticker}  "
                f"bar_open={bar.timestamp:%H:%M}UTC  "
                "no_trades=True  eval_skipped=True"
            )
            for engine in self._engines.get(ticker, []):
                engine.process_15m(bar, cycle_id=cycle_id)
            return  # skip signal handling entirely

        for engine in self._engines.get(ticker, []):
            _t0 = _time.monotonic()
            signal = engine.process_15m(bar, cycle_id=cycle_id)
            _elapsed_ms = (_time.monotonic() - _t0) * 1000
            engine_name = engine.__class__.__name__
            logger.debug(
                f"cycle={cycle_id}  eval_done  ticker={ticker}  "
                f"engine={engine_name}  duration_ms={_elapsed_ms:.1f}  "
                f"signal={'YES' if signal is not None else 'no'}"
            )
            if signal is not None:
                # ── Entry-delay gate ───────────────────────────────────────
                # Mirrors the backtest _NO_ENTRY_BEFORE check: discard signals
                # whose bar close time (ET) falls before the configured cutoff
                # (default 10:30 ET = 60 min after the 09:30 open).
                if bar_close_et.time() < self._entry_no_signal_before:
                    logger.info(
                        f"cycle={cycle_id}  SIGNAL_SUPPRESSED  ticker={ticker}  "
                        f"engine={engine_name}  reason=entry_delay  "
                        f"bar_close_et={bar_close_et.strftime('%H:%M')}  "
                        f"no_entry_before={self._entry_no_signal_before.strftime('%H:%M')}"
                    )
                    # Reset cooldown — suppressed signals should not block
                    # future evaluations once the delay period ends.
                    engine.reset()
                    continue
                rr = abs(signal.take_profit - signal.entry_price) / max(
                    abs(signal.entry_price - signal.stop_loss), 0.0001
                )
                logger.info(
                    f"cycle={cycle_id}  SIGNAL  ticker={ticker}  "
                    f"dir={signal.direction.upper()}  pattern={signal.pattern.value}  "
                    f"entry={signal.entry_price:.2f}  SL={signal.stop_loss:.2f}  "
                    f"TP={signal.take_profit:.2f}  RR={rr:.2f}  "
                    f"risk_mult={signal.risk_multiplier:.1f}"
                )
                # Dispatch via injected callable so the worker thread can keep
                # draining the queue while the order executor handles this signal.
                self._signal_dispatch_fn(signal, cycle_id)

    def _on_5m_bar(self, ticker: str, bar: Bar, cycle_id: str = "") -> None:
        """
        Called when a 5-minute candle is complete for a ticker.

        Feeds the bar to each active engine's ``process_5m()``.  Engines that
        do not use 5m data (e.g. 15m-only confluence) return None from the
        inherited StrategyBase no-op.

        Unlike _on_15m_bar(), this method:
          • Updates ``_last_prices`` (dashboard ticker cards).
          • Does NOT update ``_last_15m_bar_time`` or ``_last_candles`` —
            those remain driven by true 15m bars so the countdown and OHLCV
            panel stay on the 15-minute timeframe.

        Args:
            ticker:   The symbol whose 5m bar just closed.
            bar:      The completed 5m Bar.
            cycle_id: Cycle identifier from the bar scheduler.
        """
        _td_log_bar(ticker, "5m", bar)
        # Track the latest close for dashboard ticker cards.
        self._last_prices[ticker] = bar.close

        bar_close_5m    = bar.timestamp + timedelta(minutes=5)
        bar_close_5m_et = bar.timestamp.replace(tzinfo=_UTC).astimezone(_ET) + timedelta(minutes=5)
        logger.info(
            f"cycle={cycle_id}  bar5m  ticker={ticker}  "
            f"bar_open={bar.timestamp:%H:%M}UTC  bar_close={bar_close_5m:%H:%M}UTC  "
            f"O={bar.open:.2f}  H={bar.high:.2f}  L={bar.low:.2f}  "
            f"C={bar.close:.2f}  V={bar.volume:,}"
        )

        if not self.warmed_up:
            return  # Defensive guard — should not fire once run() is entered

        # ── Heartbeat bar detection ────────────────────────────────────────────
        is_heartbeat = (
            bar.volume == 0
            and bar.open == bar.high == bar.low == bar.close
        )
        if is_heartbeat:
            logger.debug(
                f"cycle={cycle_id}  heartbeat_bar5m  ticker={ticker}  "
                f"bar_open={bar.timestamp:%H:%M}UTC  "
                "no_trades=True  eval_skipped=True"
            )
            for engine in self._engines.get(ticker, []):
                engine.process_5m(bar, cycle_id=cycle_id)
            return  # skip signal handling entirely

        for engine in self._engines.get(ticker, []):
            _t0 = _time.monotonic()
            signal = engine.process_5m(bar, cycle_id=cycle_id)
            _elapsed_ms = (_time.monotonic() - _t0) * 1000
            engine_name = engine.__class__.__name__
            logger.debug(
                f"cycle={cycle_id}  eval_done5m  ticker={ticker}  "
                f"engine={engine_name}  duration_ms={_elapsed_ms:.1f}  "
                f"signal={'YES' if signal is not None else 'no'}"
            )
            if signal is not None:
                # ── Entry-delay gate ───────────────────────────────────────
                if bar_close_5m_et.time() < self._entry_no_signal_before:
                    logger.info(
                        f"cycle={cycle_id}  SIGNAL_SUPPRESSED  ticker={ticker}  "
                        f"engine={engine_name}  reason=entry_delay  "
                        f"bar_close_et={bar_close_5m_et.strftime('%H:%M')}  "
                        f"no_entry_before={self._entry_no_signal_before.strftime('%H:%M')}"
                    )
                    # Reset cooldown — suppressed signals should not block
                    # future evaluations once the delay period ends.
                    engine.reset()
                    continue
                rr = abs(signal.take_profit - signal.entry_price) / max(
                    abs(signal.entry_price - signal.stop_loss), 0.0001
                )
                logger.info(
                    f"cycle={cycle_id}  SIGNAL  ticker={ticker}  "
                    f"dir={signal.direction.upper()}  pattern={signal.pattern.value}  "
                    f"entry={signal.entry_price:.2f}  SL={signal.stop_loss:.2f}  "
                    f"TP={signal.take_profit:.2f}  RR={rr:.2f}  "
                    f"risk_mult={signal.risk_multiplier:.1f}"
                )
                # Dispatch via injected callable.
                self._signal_dispatch_fn(signal, cycle_id)
