"""
live_trader.py — Real-time paper-trading orchestrator.

Drives the multi-strategy, multi-ticker live trading loop:

  1. Warmup    — delegates to WarmupManager.run_warmup() which loads historical
                 bars from BarCache, replays them through each strategy engine,
                 and seeds TickBarBuilders with the currently-forming partial bar.
  2. Subscribe — delegates to BarOrchestrator.subscribe_market_data() which
                 opens persistent reqMktData subscriptions per symbol.
  3. Scheduler — BarOrchestrator owns the background bar-scheduler thread that
                 wakes at each 15-minute boundary (09:45, 10:00, …, 15:45 ET),
                 finalises bars, and puts (ticker, bar, timeframe, cycle_id)
                 tuples onto the bar queue.
  4. Worker    — a single background thread drains the queue via
                 BarOrchestrator.get_bar() and calls dispatch_bar() to route
                 each completed candle to strategy engines.
  5. Trade     — on a signal: check position limits, place a bracket order
                 (marketable LMT + SL stop-market + TP limit), register fill
                 callbacks to track when positions close.  Delegated to
                 PositionManager.
  6. EOD       — at 15:45 ET a timer fires, all open brackets are cancelled and
                 positions are flattened with market orders.  Delegated to
                 PositionManager.
  7. Dashboard — StateWriter (src/execution/state_writer.py) runs a background
                 thread that writes a JSON state file every 3 s so the Streamlit
                 dashboard can display live status without polling IBKR.

Threading model
---------------
  ibapi reader thread
     → BarOrchestrator._on_tick() → TickBarBuilder.update()   (non-blocking)
          ↓
  bar scheduler thread  (owned by BarOrchestrator)
     → TickBarBuilder.finalize() + H1Accumulator  →  bar_queue.put()
          ↓
      bar_queue
          ↓
     worker thread  (owned by LiveTrader)
         → BarOrchestrator.get_bar() → BarOrchestrator.dispatch_bar()
         → strategy evaluation → signal_dispatch_fn → order executor thread

  state-writer thread  (owned by StateWriter; writes JSON every 3 s)

Ownership boundaries:
  LiveTrader       — thin orchestrator: startup/shutdown, worker thread
  WarmupManager    — historical warmup: cache loading, engine priming, partial-bar seeding
  BarOrchestrator  — bar infrastructure: builders, queue, scheduler, subscriptions
  PositionManager  — position lifecycle: bracket orders, fills, EOD flatten
  StateWriter      — dashboard JSON writer: background thread + ring log handler
  ReconnectHandler — IBKR reconnection: back-off loop, resubscription, reconciliation
  RiskManager      — risk sizing, daily P&L kill-switch, short-borrow filter
"""

from __future__ import annotations

import logging
import concurrent.futures
import queue
import threading
import time as _time
from datetime import datetime, time as dtime
from pathlib import Path
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

from src.core.bar_cache import BarCache
from src.strategy.base import StrategyBase
from src.strategy.bearish_confluence_engine import BearishConfluenceEngine
from src.strategy.higher_lows_consolidation_breakout import HigherLowsConsolidationBreakout
from src.execution.ibkr_connector import IBKRConnector
from src.execution.position_manager import PositionManager
from src.execution.bar_orchestrator import BarOrchestrator
from src.execution.reconnect_handler import ReconnectHandler
from src.execution.risk_manager import RiskManager
from src.execution.warmup_manager import WarmupManager
from src.strategy.lower_highs_consolidation_breakdown import LowerHighsConsolidationBreakdown
from src.strategy.dummy_strategy import DummyStrategy
from src.strategy.strategy_engine import StrategyEngine
from src.strategy.strategy_engine_5m import StrategyEngine5Min
from src.execution.state_writer import StateWriter
from src.notifications.discord_notifier import DiscordNotifier
logger = logging.getLogger(__name__)

_ET = ZoneInfo("America/New_York")

# ─────────────────────────────────────────────────────────────────────────────
# LiveTrader
# ─────────────────────────────────────────────────────────────────────────────

class LiveTrader:
    """
    Orchestrates real-time paper trading across multiple tickers and strategies.

    Acts as a thin orchestrator that delegates:
      • Bar infrastructure (tick builders, accumulators, queue, scheduler,
        market data subscriptions) → BarOrchestrator
      • Position lifecycle (bracket orders, fills, EOD flatten, reconciliation,
        trade log) → PositionManager
      • Dashboard JSON state file (background thread, ring log handler) → StateWriter
      • Risk sizing, daily P&L kill-switch, short-borrow filter → RiskManager

    This class retains:
      • Session startup / shutdown
      • Worker thread (drains bar queue, routes bars through BarOrchestrator)

    Everything else is fully delegated:
      • BarOrchestrator  — tick builders, bar queue, scheduler, market data subscriptions
      • PositionManager  — bracket orders, fills, trade log, EOD flatten, reconciliation
      • StateWriter      — dashboard JSON state file (background thread)
      • ReconnectHandler — connection-loss callbacks, back-off reconnect loop
      • RiskManager      — risk sizing, daily P&L kill-switch, short-borrow filter
      • WarmupManager    — cache loading, engine feeding, partial-bar seeding

    Args:
        connector:         Connected IBKRConnector.
        symbols:           List of tickers to monitor, e.g. ["TSLA", "AAPL"].
        strategies:        Strategy names to activate: "confluence", "bearish".
                           Pass ["confluence", "bearish"] for both.
        cache_dir:         Path to the bar-cache directory (default: "bar_cache").
        max_positions:     Maximum concurrent open positions (default: 4).
        risk_pct:          Fraction of account at risk per trade, e.g. 0.005 = 0.5%.
                           Ignored when risk_usd is provided.
        risk_usd:          Fixed dollar risk per trade, e.g. 500.0.  When set,
                           overrides risk_pct entirely and is never recomputed.
                           When None, risk_dollars is recomputed dynamically from
                           the IBKR-fetched NetLiquidation each time the account
                           summary refreshes (every 30 s).
        account_size:      Fallback account size used for the very first risk
                           computation before the IBKR account summary arrives.
                           Ignored when risk_usd is provided.
        max_position_usd:  Hard cap on single-position notional value (position size).
        dry_run:           If True, log signals but do NOT place real orders.
        entry_delay_minutes: Minimum minutes after 09:30 ET market open before any
                           signal is acted on.  Mirrors the backtest ``no_entry_before``
                           gate (default 10:30 ET = 60 min).  Set to 0 to allow entries
                           from the first bar.  Signals that arrive before the cutoff
                           are logged and silently discarded.
        engine_kwargs:     Extra keyword arguments forwarded to StrategyEngine
                           (confluence).  Pass the same STEP4_ENGINE_KWARGS dict
                           used in run_backtest.py to keep thresholds in sync.
        m5_kwargs:         Extra keyword arguments forwarded to StrategyEngine5Min
                           (confluence_5m).  Pass the same STEP4_5M_ENGINE_KWARGS
                           dict used in run_backtest.py to keep thresholds in sync.
    """

    def __init__(
        self,
        connector:          IBKRConnector,
        symbols:            List[str],
        strategies:         List[str],
        cache_dir:          str | Path = "bar_cache",
        max_positions:      int   = 4,
        risk_pct:           float = 0.005,
        risk_usd:           Optional[float] = None,
        account_size:       float = 100_000.0,
        max_position_usd:   float = 100_000.0,
        dry_run:            bool  = False,
        port:               int   = 4002,
        confluence_step5:    bool  = False,
        entry_timeout_secs:  int   = 60,
        tick_timeout_secs:   int   = 60,
        entry_delay_minutes: int   = 60,
        engine_kwargs:       Optional[dict] = None,
        m5_kwargs:           Optional[dict] = None,
        daily_loss_limit_pct: float = 3.0,
    ) -> None:
        # Threshold kwargs forwarded to StrategyEngine / StrategyEngine5Min.
        # Must match the values used in backtest (run_backtest.py STEP4_* dicts)
        # so that live and backtest evaluate signals under identical rules.
        _engine_kwargs = engine_kwargs or {}
        _m5_kwargs     = m5_kwargs or {}
        self._connector       = connector
        self._symbols         = symbols
        self._strategies      = strategies
        self._max_positions   = max_positions

        self._dry_run              = dry_run
        # Port 4001 = live real-money IB Gateway; 4002 = paper IB Gateway.
        # Exposed in the dashboard state so the UI can warn the operator.
        self._port                 = port
        self._confluence_step5     = confluence_step5
        # No-entry-before gate: mirrors the backtest _NO_ENTRY_BEFORE constant.
        # Signals whose bar close ET falls before this time are discarded.
        # Computed once from entry_delay_minutes so the hot path is a cheap compare.
        _cutoff_total_minutes = 9 * 60 + 30 + entry_delay_minutes
        self._entry_no_signal_before = dtime(_cutoff_total_minutes // 60, _cutoff_total_minutes % 60)
        self._cache           = BarCache(
            cache_dir     = cache_dir,
            connector     = connector,
            request_delay = 0.0,   # cache reads are instant
        )

        # ── Stop event (shared across all background threads) ──────────────
        self._stop_event = threading.Event()

        # ── State writer (JSON dashboard file, background thread) ─────────
        # Instantiated here but not started until run().  The state file path
        # and ring handler live inside StateWriter; LiveTrader never touches
        # the JSON file directly.
        log_dir = Path("logs")
        log_dir.mkdir(exist_ok=True)
        self._state_writer = StateWriter(
            trader     = self,
            state_file = log_dir / "live_state.json",
            stop_event = self._stop_event,
        )

        # ── Discord notifier ───────────────────────────────────────────────
        # Reads DISCORD_WEBHOOK_URL from .env / environment automatically.
        # When dry_run=True it logs messages without sending them to Discord.
        self._discord = DiscordNotifier(dry_run=dry_run)

        # ── Risk manager ───────────────────────────────────────────────────
        # Owns risk sizing (fixed-USD or pct-of-NetLiq), the daily P&L
        # kill-switch, and the short-borrow availability filter.
        # Instantiated before PositionManager so its callables and owned
        # DailyPnLTracker can be passed via dependency injection below.
        self._risk_manager = RiskManager(
            connector            = connector,
            discord              = self._discord,
            risk_pct             = risk_pct,
            risk_usd             = risk_usd,
            account_size         = account_size,
            daily_loss_limit_pct = daily_loss_limit_pct,
        )

        # ── Strategy engines per ticker ────────────────────────────────────
        # Build here; ownership passes to BarOrchestrator which routes bars to
        # them.  LiveTrader accesses them during warmup via
        # self._bar_orchestrator.engines[ticker].
        _engines: Dict[str, List[StrategyBase]] = {}
        for ticker in symbols:
            eng_list = []
            if "confluence" in strategies:
                eng_list.append(StrategyEngine(
                    ticker           = ticker,
                    confluence_step5 = self._confluence_step5,
                    **_engine_kwargs,
                ))
            if "bearish" in strategies:
                eng_list.append(BearishConfluenceEngine(
                    ticker           = ticker,
                    confluence_step5 = self._confluence_step5,
                ))
            if "bullish_consolidation" in strategies:
                eng_list.append(HigherLowsConsolidationBreakout(ticker=ticker))
            if "bearish_consolidation" in strategies:
                eng_list.append(LowerHighsConsolidationBreakdown(ticker=ticker))
            if "confluence_5m" in strategies:
                eng_list.append(StrategyEngine5Min(
                    ticker           = ticker,
                    confluence_step5 = self._confluence_step5,
                    **_m5_kwargs,
                ))
            if "dummy" in strategies:
                eng_list.append(DummyStrategy(ticker=ticker))
            _engines[ticker] = eng_list

        # ── 5m scheduler flag ──────────────────────────────────────────────
        # True when the confluence_5m strategy is active; passed to BarOrchestrator
        # so the scheduler wakes at 5-minute (instead of 15-minute) boundaries.
        _use_5m_scheduler: bool = "confluence_5m" in strategies

        # ── Control events ─────────────────────────────────────────────────
        self._worker_thread: Optional[threading.Thread] = None

        # ── Order submission executor ──────────────────────────────────────
        # Signals are handled off the bar worker so that blocking waits inside
        # place_bracket_order() (entry-fill timeout) never starve bar
        # evaluation for every other ticker in the same cycle.  Sized to
        # max_positions — enough concurrency to place every allowed open
        # position in parallel and no more.
        self._order_executor = concurrent.futures.ThreadPoolExecutor(
            max_workers        = max(1, self._max_positions),
            thread_name_prefix = "order_submit",
        )

        # Session start time — written to every state snapshot so the dashboard
        # can display how long the bot has been running.
        self._start_time: datetime = datetime.now(_ET)

        # ── Position manager ──────────────────────────────────────────────
        # Owns all position lifecycle: slot reservation, bracket orders, fill
        # callbacks, trade log, closed trades, EOD flatten, and reconciliation.
        # LiveTrader is a thin orchestrator that delegates via this object.
        session_ts = datetime.now(_ET).strftime("%Y%m%d_%H%M%S")
        self._position_manager = PositionManager(
            connector             = connector,
            discord               = self._discord,
            daily_pnl_tracker     = self._risk_manager.daily_pnl_tracker,
            max_positions         = max_positions,
            entry_timeout_secs    = entry_timeout_secs,
            dry_run               = dry_run,
            trade_log_path        = log_dir / f"live_{session_ts}.tsv",
            risk_dollars_fn       = lambda: self._risk_manager.get_current_risk_dollars(),
            max_pos_usd           = max_position_usd,
            check_short_borrow_fn = self._risk_manager.check_short_borrow,
        )

        # ── Bar orchestrator ──────────────────────────────────────────────
        # Owns all bar-data infrastructure: TickBarBuilders, H1/15m accumulators,
        # bar queue, bar scheduler thread, market data subscriptions, and
        # bar-to-strategy routing.  Receives the signal dispatch callback so it
        # never holds a direct reference to PositionManager or the executor.
        self._bar_orchestrator = BarOrchestrator(
            connector              = connector,
            symbols                = symbols,
            engines                = _engines,
            use_5m_scheduler       = _use_5m_scheduler,
            tick_timeout_secs      = tick_timeout_secs,
            stop_event             = self._stop_event,
            signal_dispatch_fn     = lambda sig, cid: self._order_executor.submit(
                self._position_manager.handle_signal_safe, sig, cid
            ),
            entry_no_signal_before = self._entry_no_signal_before,
        )

        # ── Warmup manager ────────────────────────────────────────────────
        # Owns all historical-warmup logic: cache loading, SPY seeding, engine
        # priming, partial-bar seeding, and warmup progress reporting.
        # Instantiated after BarOrchestrator because it needs access to
        # bar_orchestrator.engines and bar_orchestrator.seed_ticker().
        self._warmup_manager = WarmupManager(
            cache            = self._cache,
            bar_orchestrator = self._bar_orchestrator,
            state_writer     = self._state_writer,
            connector        = connector,
            symbols          = symbols,
            strategies       = strategies,
        )

        # ── Reconnect handler ─────────────────────────────────────────────
        # Owns connection-loss callbacks, the _reconnecting Event, and the
        # exponential back-off reconnect loop.  Callbacks are registered with
        # IBKRConnector in run() once subscriptions are active.
        self._reconnect_handler = ReconnectHandler(
            connector        = connector,
            bar_orchestrator = self._bar_orchestrator,
            position_manager = self._position_manager,
            discord          = self._discord,
            stop_event       = self._stop_event,
        )
        # Share the reconnecting event so PositionManager can skip blocking
        # IBKR calls (open-order reconciliation) while the socket is down.
        self._position_manager._reconnecting = self._reconnect_handler.reconnecting

    # ─────────────────────────────────────────────────────────────────────────
    # Warmup
    # ─────────────────────────────────────────────────────────────────────────

    def warmup(self) -> None:
        """
        Delegate historical warmup to WarmupManager.

        WarmupManager owns all cache loading, engine priming, partial-bar
        seeding, and progress reporting.  See
        ``src/execution/warmup_manager.py`` for full documentation.
        """
        self._warmup_manager.run_warmup()

    # ─────────────────────────────────────────────────────────────────────────
    # Market-open gate
    # ─────────────────────────────────────────────────────────────────────────

    def _wait_for_market_open(self) -> None:
        """
        Block until 09:30 ET when the bot was started pre-market.

        Running subscribe_market_data / seed_partial_bars / start_scheduler
        BEFORE 09:30 ET means the first live bar gets seeded from a stale
        pre-market tape (``reqHistoricalData`` replays the prior day's close,
        ``reqMktData`` delivers thin pre-market trades that aren't part of the
        09:30–09:45 RTH bar).  Parking here keeps those steps aligned with
        the regular-trading-hours session.

        Behaviour:
          • Weekend        → return immediately (after-hours banner handles it)
          • Before 09:30 ET → ``_stop_event.wait(seconds_until_0930)``
          • At / after open → return immediately

        The wait respects ``stop()``: Ctrl-C or a daily-loss kill-switch can
        unblock the gate by setting ``_stop_event``.
        """
        now_et = datetime.now(_ET)

        if now_et.weekday() >= 5:
            return  # Saturday / Sunday — after-hours banner will explain

        mkt_open = now_et.replace(hour=9, minute=30, second=0, microsecond=0)

        if now_et >= mkt_open:
            return

        wait_seconds = (mkt_open - now_et).total_seconds()
        logger.info(
            f"Pre-market startup detected — holding live-startup sequence "
            f"until market open (09:30 ET, in "
            f"{int(wait_seconds // 60)}m{int(wait_seconds % 60):02d}s). "
            "Tick subscription and partial-bar seeding are deferred so engine "
            "state stays aligned with the regular-session tape."
        )

        self._stop_event.wait(timeout=wait_seconds)

        if self._stop_event.is_set():
            logger.info("Market-open gate released by stop() — aborting startup.")
            return

        logger.info("Market-open gate released — resuming live-startup sequence.")

    # ─────────────────────────────────────────────────────────────────────────
    # Run / Stop
    # ─────────────────────────────────────────────────────────────────────────

    def run(self) -> None:
        """
        Start streaming market data subscriptions, bar scheduler, worker thread,
        state writer, and EOD timer.

        Delegates bar-infrastructure startup to BarOrchestrator:
          • subscribe_market_data()  — one reqMktData per symbol
          • server_time_offset       — clock-skew measurement
          • start_scheduler()        — bar scheduler thread

        Blocks the calling thread until stop() is called or Ctrl-C.
        """
        if not self._bar_orchestrator.warmed_up:
            raise RuntimeError("Call warmup() before run().")

        logger.info("=" * 60)
        logger.info("LIVE TRADER STARTING")
        logger.info(f"  Symbols    : {self._symbols}")
        logger.info(f"  Strategies : {self._strategies}")
        logger.info(f"  Max pos    : {self._max_positions}")
        if self._risk_manager.risk_mode == "fixed":
            logger.info(f"  Risk/trade : ${self._risk_manager.get_current_risk_dollars():,.2f}  (fixed)")
        else:
            logger.info(
                f"  Risk/trade : {self._risk_manager.risk_pct * 100:.2f}% of NetLiq  "
                f"(seed=${self._risk_manager.get_current_risk_dollars():,.2f}, updated from IBKR subscription)"
            )
        logger.info(f"  Dry run    : {self._dry_run}")
        logger.info(f"  Daily loss : -{self._risk_manager.daily_loss_limit_pct:.1f}% kill-switch")
        logger.info("=" * 60)

        # ── Subscribe to persistent account summary ────────────────────────
        # IBKR pushes the initial batch immediately, then re-pushes ~every 3 min.
        # StateWriter reads the cache; no polling required.
        self._connector.start_account_summary_subscription()

        # ── Register execDetails callback for all-fills logging + permId index ─
        # Fires for every fill (entry and exit), including bracket children that
        # are not tracked in _order_events.  Kept as a permanent subscription.
        self._connector.register_exec_details_callback(self._position_manager.on_exec_details)

        # ── Subscribe to live position updates ─────────────────────────────
        # Blocks briefly for the initial snapshot (positionEnd), then receives
        # live position() pushes on every fill.  Used for reconciliation on
        # reconnect and to detect ghost positions from prior sessions.
        ibkr_pos = self._connector.start_positions_subscription()
        # Filter to non-zero quantities only — IBKR sends qty=0 updates for
        # recently closed positions; those are not orphans.
        live_pos = {sym: (qty, avg) for sym, (qty, avg) in ibkr_pos.items() if qty != 0.0}
        if live_pos:
            logger.warning(
                f"Unexpected open positions at session start "
                f"(prior session orphan?): {list(live_pos.keys())}"
            )
        else:
            logger.info("Positions subscription started — no pre-existing positions.")

        # ── Fetch initial open-orders snapshot ─────────────────────────────
        # At session start there should be no open orders for active positions.
        # Exception: IBKR keeps a completed round-trip in positions with qty=0
        # for the remainder of the day.  Any open orders for flat (qty=0)
        # positions are stale bracket children from a finished trade — not
        # orphans — so they are logged at DEBUG and ignored.
        open_orders = self._connector.request_open_orders_refresh()
        if open_orders:
            true_orphans = []
            for order_id, info in open_orders.items():
                symbol   = info.get("symbol", "")
                ibkr_qty = ibkr_pos.get(symbol, (0.0, 0.0))[0]
                if abs(ibkr_qty) >= 1:
                    # Non-zero IBKR position — this is a genuine orphan.
                    true_orphans.append(f"{symbol} id={order_id}")
                else:
                    logger.debug(
                        f"Open order for flat position ignored at session start: "
                        f"{symbol} id={order_id} (qty={ibkr_qty})"
                    )
            if true_orphans:
                logger.warning(
                    f"Unexpected open orders at session start "
                    f"(prior session orphan?): {true_orphans}"
                )
        else:
            logger.info("Open orders check: no pre-existing orders found.")

        # ── Start worker thread ────────────────────────────────────────────
        self._worker_thread = threading.Thread(
            target = self._worker_loop,
            name   = "live_trader_worker",
            daemon = True,
        )
        self._worker_thread.start()

        # ── Start state writer thread ──────────────────────────────────────
        self._state_writer.register_pre_write_callback(self._state_writer_pre_write)
        self._state_writer.start()

        # ── Wait for market open (if started pre-market) ──────────────────
        # Parks the startup here until 09:30 ET so downstream steps (tick
        # subscription, partial-bar seeding, scheduler start) all operate on a
        # live session rather than a pre-market tape.  This keeps engine state
        # independent of how early the operator launched the bot.
        self._wait_for_market_open()

        # If stop() fired during the pre-market gate, skip the live wiring —
        # there's nothing to subscribe to or schedule.  The outer _stop_event
        # wait at the end of run() will return immediately.
        if self._stop_event.is_set():
            logger.info("Skipping live wiring — stop requested before market open.")
            return

        # ── Subscribe to streaming market data for each ticker ────────────
        # Delegates to BarOrchestrator which opens one persistent reqMktData
        # subscription per ticker and routes ticks to TickBarBuilders.
        self._bar_orchestrator.subscribe_market_data()

        # Register connection-loss and data-restored callbacks via ReconnectHandler.
        # These fire from the ibapi reader thread on data-loss (code 1102) and
        # socket close respectively; the handler owns the reconnect loop.
        self._reconnect_handler.register_callbacks()

        # ── Measure IBKR server time offset ───────────────────────────────
        # reqCurrentTime() asks IBKR for its current epoch time; the response
        # lets us compute (ibkr_clock − local_clock).  BarOrchestrator shifts
        # its sleep by this offset so boundaries align with IBKR time.
        self._bar_orchestrator.server_time_offset = self._connector.fetch_server_time_offset()

        # ── Seed TickBarBuilders with the in-progress partial bar ─────────
        # Done AFTER subscribe_market_data (so any ticks from the moment of
        # subscription are preserved) and BEFORE start_scheduler (so the first
        # boundary's finalize sees a primed builder).  The partial bar is
        # fetched here — as close to the first scheduler wake as possible —
        # rather than at the end of warmup so it reflects the freshest OHLCV.
        self._warmup_manager.seed_partial_bars()

        # ── Start bar scheduler thread ──────────────────────────────────────
        # Fires at each 15m ET boundary, finalises TickBarBuilders, enqueues
        # completed bars for the worker thread.
        self._bar_orchestrator.start_scheduler()

        # ── Schedule EOD flatten ───────────────────────────────────────────
        self._position_manager.schedule_eod_flatten(self.stop)

        # ── Market-hours status banner ─────────────────────────────────────
        now_et   = datetime.now(_ET)
        mkt_open = now_et.replace(hour=9,  minute=30, second=0, microsecond=0)
        mkt_close= now_et.replace(hour=16, minute=0,  second=0, microsecond=0)
        is_weekend = now_et.weekday() >= 5   # Saturday=5, Sunday=6

        if is_weekend:
            logger.info(
                "Market status: WEEKEND — no bars will arrive until Monday 09:30 ET. "
                "System is live and waiting."
            )
        elif now_et < mkt_open:
            mins_to_open = int((mkt_open - now_et).total_seconds() / 60)
            logger.info(
                f"Market status: PRE-MARKET — market opens in {mins_to_open} min "
                f"(09:30 ET).  No bars until then."
            )
        elif now_et >= mkt_close:
            logger.info(
                "Market status: AFTER-HOURS — market is closed for today. "
                "No bars until next session open (09:30 ET).  System is live and waiting."
            )
        else:
            logger.info(
                f"Market status: OPEN — bars should start arriving immediately "
                f"(market closes at 16:00 ET)."
            )

        logger.info("Live trader is running.  Press Ctrl-C to stop.")

        # Block until stop() is called
        try:
            self._stop_event.wait()
        except KeyboardInterrupt:
            logger.info("KeyboardInterrupt received — stopping …")
            self.stop()

    def stop(self) -> None:
        """
        Gracefully shut down: cancel EOD timer, stop bar orchestrator,
        stop worker and state-writer threads.

        Does NOT flatten open positions — call _eod_flatten() first if desired.
        """
        logger.info("LiveTrader.stop() called")
        self._stop_event.set()

        self._position_manager.cancel_eod_timer()

        # Unsubscribe all streaming market data and join bar scheduler thread.
        self._bar_orchestrator.stop()

        if self._worker_thread and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=5.0)

        # Drain any in-flight order submissions.  We do NOT cancel futures —
        # a bracket order that was already sent to IBKR must be allowed to
        # complete its entry-fill wait so the position slot is properly
        # released (or promoted to an OpenPosition).  The wait is bounded by
        # _entry_timeout_secs inside place_bracket_order().
        self._order_executor.shutdown(wait=True, cancel_futures=False)

        self._state_writer.join(timeout=5.0)
        self._state_writer.cleanup()

        # Flush any pending Discord messages before exiting
        self._discord.shutdown(timeout=10.0)

        logger.info("LiveTrader stopped.")

    # ─────────────────────────────────────────────────────────────────────────
    # Worker thread
    # ─────────────────────────────────────────────────────────────────────────

    def _worker_loop(self) -> None:
        """
        Main processing loop.  Drains the bar queue and routes each completed
        candle to BarOrchestrator for strategy evaluation.

        All strategy calls and signal dispatch happen here (single-threaded —
        no engine-level locking needed).

        Logs a heartbeat every 60 seconds when no bars arrive so the log file
        confirms the system is alive and waiting (e.g. outside market hours).
        """
        logger.debug("Worker thread started")
        last_heartbeat = _time.monotonic()
        bars_since_heartbeat = 0

        # Latency thresholds — warn if backlog or slow processing is detected.
        # A queue depth > 1 after a dequeue means the scheduler has already
        # produced the next bar before this one was finished.  A processing
        # time > 2 s means a single ticker took an unusually long time.
        _QUEUE_DEPTH_WARN  = 1    # bars already queued behind the one we just took
        _PROC_TIME_WARN_S  = 2.0  # seconds per bar before we log a warning

        while not self._stop_event.is_set():
            try:
                ticker, bar, timeframe, cycle_id = self._bar_orchestrator.get_bar(timeout=0.5)
                bars_since_heartbeat += 1
            except queue.Empty:
                # No bar arrived — check if it's time for a heartbeat or
                # whether any ticker has gone silent beyond the tick timeout.
                now = _time.monotonic()
                if now - last_heartbeat >= 60.0:
                    n_positions = self._position_manager.count()
                    logger.info(
                        f"heartbeat  worker=alive  queue=empty  "
                        f"open_positions={n_positions}"
                    )
                    # Tick-staleness watchdog: warn once per timeout window
                    # per ticker when no LAST tick has been received.
                    self._bar_orchestrator.check_tick_staleness()
                    last_heartbeat = now
                    bars_since_heartbeat = 0
                continue

            # ── Latency monitoring ────────────────────────────────────────────
            # Snapshot queue depth immediately after the dequeue so we can tell
            # whether the scheduler is producing bars faster than we consume them.
            _queue_depth = self._bar_orchestrator.queue_depth()
            _t0 = _time.monotonic()

            # Reset heartbeat timer whenever a bar arrives
            last_heartbeat = _t0

            try:
                self._bar_orchestrator.dispatch_bar(ticker, bar, timeframe, cycle_id)
            except Exception:
                # Log and continue — a single ticker/bar failure must not
                # kill the worker thread (and silently disable all trading
                # for the rest of the session).
                logger.exception(
                    f"cycle={cycle_id}  worker_exception  ticker={ticker}  "
                    f"timeframe={timeframe}  — skipping this bar"
                )

            _elapsed = _time.monotonic() - _t0

            if _queue_depth > _QUEUE_DEPTH_WARN:
                logger.warning(
                    f"cycle={cycle_id}  worker_backlog  ticker={ticker}  "
                    f"timeframe={timeframe}  queued_behind={_queue_depth}  "
                    f"elapsed_ms={_elapsed * 1000:.0f}  "
                    "action=consider_parallelism"
                )
            elif _elapsed > _PROC_TIME_WARN_S:
                logger.warning(
                    f"cycle={cycle_id}  slow_eval  ticker={ticker}  "
                    f"timeframe={timeframe}  elapsed_s={_elapsed:.2f}  "
                    f"threshold_s={_PROC_TIME_WARN_S}"
                )

        logger.debug("Worker thread exiting")

    # ─────────────────────────────────────────────────────────────────────────
    # State writer pre-write callback
    # ─────────────────────────────────────────────────────────────────────────

    def _state_writer_pre_write(self) -> None:
        """
        Periodic side-effects invoked by StateWriter before each JSON write.

        Fetches the latest account summary once and delegates:
          • Risk-dollar recalculation + daily P&L update → RiskManager.update()
          • Orphan position-slot watchdog + periodic order reconciliation
            → PositionManager.run_periodic_checks()
        """
        acct_summary = self._connector.get_cached_account_summary()
        self._risk_manager.update(acct_summary)
        self._position_manager.run_periodic_checks()
