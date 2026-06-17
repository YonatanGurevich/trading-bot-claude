# IBKR Trading Bot — Architecture & Code Walkthrough

> **Version**: 2026-04-12 | **Total LOC**: ~30,600 Python | **Runtime**: Python 3.12+

---

## Table of Contents

1. [Executive Summary](#1-executive-summary)
2. [Project Structure](#2-project-structure)
3. [Core Design Patterns & Architectural Decisions](#3-core-design-patterns--architectural-decisions)
4. [Data Flow & System Architecture](#4-data-flow--system-architecture)
5. [Concurrency Model — Threading & Async Analysis](#5-concurrency-model--threading--async-analysis)
6. [Detailed Code Walkthrough](#6-detailed-code-walkthrough)
7. [IBKR Integration Layer](#7-ibkr-integration-layer)
8. [Strategy & Signal Engine](#8-strategy--signal-engine)
9. [Risk Management & Safety Layer](#9-risk-management--safety-layer)
10. [Edge Cases & Error Handling](#10-edge-cases--error-handling)
11. [Production Readiness Assessment](#11-production-readiness-assessment)
12. [Recommendations for Future Refactoring](#12-recommendations-for-future-refactoring)

---

## 1. Executive Summary

This is a **modular, multi-strategy, multi-timeframe day-trading bot** built on the official IBKR `ibapi` library. It is designed for both backtesting (historical bar simulation) and live paper-trading (streaming tick data → aggregated bars → strategy evaluation → bracket order execution).

**Architecture style**: Event-driven producer/consumer with a thread-per-concern model. The system uses a central queue to decouple data production (tick aggregation on clock boundaries) from consumption (strategy evaluation and order placement).

**Core characteristics**:
- **7 registered strategies** operating across daily, 1H, 15m, and 5m timeframes
- **Bracket orders** (marketable limit entry + stop-market SL + limit TP)
- **Disk-cached bar data** (Parquet files, year-granularity) for instant multi-year backtests
- **Precomputed indicators** for O(1) backtesting lookups
- **Reconnect resilience** with exponential back-off and position reconciliation
- **Streamlit web UI** for backtest management and live monitoring
- **Discord notifications** for real-time trade alerts

---

## 2. Project Structure

```
trading-bot-claude/
├── CLAUDE.md                         # AI coding assistant instructions
├── README.md                         # User-facing documentation
├── config.yaml                       # IBKR connection + backtest + scanner config
├── run_backtest.py                   # CLI: standalone backtest runner
├── run_live.py                       # CLI: live/paper trading session
├── run_sweep.py                      # CLI: parameter sweep (grid search)
├── run_yearly_backtests.py           # CLI: per-year split backtest
├── run_scanner.py                    # CLI: market scanner (standalone)
├── analyze_trades.py                 # Post-hoc TSV trade analysis
├── main.py                           # Legacy entry point (unused)
│
├── src/
│   ├── core/
│   │   ├── models.py                 # Pure data classes (Bar, Trade, EntrySignal, etc.)
│   │   ├── bar_cache.py              # Parquet-based disk cache (year-granularity)
│   │   ├── indicator_precomputer.py  # Full-series indicator vectorization (backtest)
│   │   ├── trade_logger.py           # Structured TSV + .log output (backtest)
│   │   └── trading_decisions_logger.py # Per-bar layer-evaluation log
│   │
│   ├── data/
│   │   ├── historical_bar_feed.py    # IBKR → chunked fetch → sorted Bar list
│   │   ├── bar_builder.py            # TickBarBuilder + H1/15m accumulators (live)
│   │   ├── market_scanner.py         # VOLATILE_MEGACAP_20 universe definition
│   │   └── live_scanner.py           # Real-time streaming scanner (experimental)
│   │
│   ├── execution/
│   │   ├── ibkr_connector.py         # EWrapper+EClient wrapper (2,522 LOC)
│   │   ├── live_trader.py            # Live trading orchestrator (~620 LOC — thin wiring only)
│   │   ├── warmup_manager.py         # Historical warmup: cache loading, engine priming, partial-bar seeding
│   │   ├── bar_orchestrator.py       # Bar infrastructure: tick builders, accumulators, queue, scheduler, signal dispatch
│   │   ├── reconnect_handler.py      # IBKR reconnection: back-off loop, resubscription, position/order reconciliation
│   │   ├── position_manager.py       # Position lifecycle, bracket orders, fill callbacks, EOD flatten
│   │   ├── state_writer.py           # Atomic JSON dashboard state writer (background thread)
│   │   ├── daily_pnl_tracker.py      # Daily P&L tracker with loss-limit kill-switch
│   │   └── risk_manager.py           # Risk sizing, daily P&L kill-switch orchestration, short-borrow filter
│   │
│   ├── strategy/
│   │   ├── base.py                   # StrategyBase ABC — enforced interface for all engines
│   │   ├── strategy_engine.py        # Extreme Bullish Confluence (15m trigger)
│   │   ├── strategy_engine_5m.py     # Bullish Confluence (5m trigger variant)
│   │   ├── bearish_confluence_engine.py # Extreme Bearish Confluence (short)
│   │   ├── higher_lows_consolidation_breakout.py  # Ascending triangle long
│   │   ├── lower_highs_consolidation_breakdown.py # Descending triangle short
│   │   ├── ccs_engine.py             # Conviction Cascade Strategy (5m, 6-layer)
│   │   ├── ccs_conditions.py         # CCS condition evaluators
│   │   └── dummy_strategy.py         # Always-buy test strategy
│   │
│   ├── notifications/
│   │   └── discord_notifier.py       # Thread-safe Discord webhook (rate-limited)
│   │
│   └── state/
│       ├── runtime_state.py          # Stub
│       └── state_writer.py           # Deprecated stub (see execution/state_writer.py)
│
├── ui/
│   ├── control_panel.py              # Main Streamlit app (backtest/sweep/log/live tabs)
│   ├── backtest_dashboard.py         # Standalone backtest analytics dashboard
│   ├── live_dashboard.py             # Live session monitoring dashboard
│   └── components/                   # Streamlit widget components
│       ├── status_bar.py
│       ├── account_panel.py
│       ├── positions_panel.py
│       ├── trades_panel.py
│       └── ticker_table.py
│
├── tests/
│   ├── unit/                         # Unit tests (pytest)
│   └── regression/                   # Regression tests with fixtures
│
├── data/
│   ├── bar_cache/                    # Parquet bar cache (auto-populated)
│   └── schemes/                      # CCS JSON configurations
│
└── logs/                             # Runtime logs, TSVs, state JSON
```

---

## 3. Core Design Patterns & Architectural Decisions

### 3.1 Strategy Pattern

**Where**: `src/strategy/base.py` + 7 engine classes in `src/strategy/`.

All strategy engines inherit from `StrategyBase` (ABC) which enforces seven abstract methods and provides three optional hooks with default no-op implementations:

```python
# Abstract — every engine must implement:
engine.update_daily(bar)
engine.update_spy_daily(bar)
engine.update_1h(bar)
engine.prime_15m_buffer(bars)
engine.process_15m(bar) → Optional[EntrySignal]
engine.get_last_scores() → dict
engine.reset()

# Optional — base returns None / False:
engine.process_5m(bar) → Optional[EntrySignal]
engine.prime_5m_buffer(bars)
engine.is_emergency_exit() → bool
```

Each engine also sets a `name` class attribute (e.g. `"confluence"`, `"bearish"`) used for dashboard display and logging.

The Backtester and LiveTrader call these uniformly on every engine, making them fully interchangeable. A missing or misnamed method is caught at instantiation time rather than silently failing at runtime.

### 3.2 Repository / Cache Pattern

**Where**: `src/core/bar_cache.py`

BarCache transparently serves bars from Parquet files (year-granularity) or fetches from IBKR on a miss, then persists the result. The caller (`Backtester`, `LiveTrader.warmup()`) never knows whether data came from disk or network.

**Well-chosen** — turns a 2-hour multi-year backtest into a 5-second one after the first run. The "never cache the current period" rule is a crucial correctness guarantee.

### 3.3 Producer-Consumer with Queue

**Where**: `BarOrchestrator._bar_scheduler_loop` (producer) → `queue.Queue` → `LiveTrader._worker_loop` (consumer)

The scheduler thread (owned by `BarOrchestrator`) wakes on clock boundaries, finalizes `TickBarBuilder`s, and enqueues `(ticker, bar, timeframe, cycle_id)` tuples. `LiveTrader._worker_loop` drains the queue via `BarOrchestrator.get_bar()`, runs strategy evaluation, and places orders. This decoupling means slow strategy evaluation never delays the next bar finalization.

**Well-chosen** — simple, debuggable, and eliminates backpressure risk between the real-time clock and strategy computation.

### 3.4 Observer / Callback Pattern

**Where**: `IBKRConnector` — fill callbacks, exec-details callbacks, data-restored callbacks, connection-lost callbacks, streaming tick callbacks.

Bracket child orders (SL/TP) use registered one-shot callbacks (`register_fill_callback`) so exits are handled asynchronously without polling. Persistent callbacks (`register_exec_details_callback`) provide a cross-cutting concern hook.

**Well-chosen** — matches the ibapi's own callback model and avoids busy-waiting.

### 3.5 Synchronous Facade over Async I/O

**Where**: `IBKRConnector.fetch_historical_bars()`, `place_bracket_order()`, etc.

The ibapi callbacks execute on the reader thread; public methods use `threading.Event` and `queue.Queue` to present a synchronous API to callers. Each request gets its own queue/event so concurrent requests never interfere.

**Well-chosen** — hugely simplifies the calling code (Backtester can use a simple for-loop).

### 3.6 Precomputed Indicator Store (Memoization)

**Where**: `src/core/indicator_precomputer.py` + `PrecomputedIndicatorStore`

Instead of recomputing all indicators on every bar (O(N × W × I)), the entire series is computed once before simulation, and engines do O(1) index lookups.

**Well-chosen** — eliminated the primary performance bottleneck in backtesting. The 5× speedup makes multi-year sweeps practical.

### 3.7 Configuration-Driven Engine (Interpreter Pattern)

**Where**: `CCSEngine` + `ccs_conditions.py`

This engine evaluates arbitrary layer/condition trees defined in JSON config files. The `evaluate_ccs_condition()` function dispatches by `type` field to evaluator functions.

**Appropriate** — enables rapid strategy experimentation without code changes. However, the dynamic dispatch adds a layer of indirection that makes debugging harder than the hardcoded engines.

---

## 4. Data Flow & System Architecture

### 4.1 Live Mode Data Flow

```mermaid
flowchart TB
    subgraph IBKR ["IB Gateway / TWS"]
        MKT[reqMktData stream]
        ACCT[Account Summary]
        POS[Position Updates]
    end

    subgraph ReaderThread ["ibapi Reader Thread"]
        TP[tickPrice callback]
        TS[tickSize callback]
        OS[orderStatus callback]
        ED[execDetails callback]
    end

    subgraph BarScheduler ["Bar Scheduler Thread"]
        FIN[TickBarBuilder.finalize]
        H1A[H1Accumulator]
        F15[FifteenMinAccumulator]
    end

    subgraph Worker ["Worker Thread"]
        ENG[Strategy Engines]
        SIG[Signal Handler]
        ORD[place_bracket_order]
    end

    subgraph StateWriter ["StateWriter (state_writer.py)"]
        JSON[live_state.json]
    end

    subgraph Dashboard ["Streamlit Dashboard"]
        UI[Browser UI]
    end

    MKT --> TP & TS
    TP & TS --> |non-blocking| TBB[TickBarBuilder.update]
    TBB -.-> |state mutation| FIN
    FIN --> |bar| BQ[bar_queue]
    FIN --> H1A --> |1h bar| BQ
    FIN --> F15 --> |15m bar| BQ
    BQ --> ENG
    ENG --> |EntrySignal| SIG
    SIG --> |risk checks| ORD
    ORD --> |bracket| IBKR
    OS --> |fill| CB[Fill Callback]
    CB --> |close position| LOG[Trade Log + Discord]
    ED --> |all fills| EXEC_LOG[Fill Logging]
    ACCT --> |cached| StateWriter
    POS --> |cached| StateWriter
    JSON --> |file poll| UI
```

### 4.2 Backtest Mode Data Flow

```mermaid
flowchart LR
    subgraph DataLoad ["Data Loading"]
        BC[BarCache] --> |daily/1H/15m| BARS[Sorted Bar Lists]
        IPC[IndicatorPrecomputer] --> |vectorized| STORE[PrecomputedIndicatorStore]
    end

    subgraph Simulation ["Bar-by-Bar Simulation"]
        ALIGN[Timeframe Alignment] --> |flush daily/1H before 15m| ENGINE[Strategy Engine]
        ENGINE --> |EntrySignal| BKTST[Backtester Position Manager]
        BKTST --> |SL/TP/EOD check each bar| EXIT[Exit Resolution]
    end

    subgraph Output ["Output"]
        EXIT --> TSV[trades.tsv]
        EXIT --> LOG2[backtest.log]
        TSV --> REPORT[analyze_trades.py]
    end

    BARS --> ALIGN
    STORE --> ENGINE
```

### 4.3 Inter-Component Communication

| From | To | Mechanism |
|------|----|-----------|
| ibapi reader → TickBarBuilder | `TickBarBuilder.update()` | Direct method call (thread-safe via lock) |
| Bar scheduler → Worker | `queue.Queue` | Producer-consumer |
| Worker → IBKRConnector | `place_bracket_order()` | Synchronous (blocks until fill/timeout) |
| IBKRConnector → LiveTrader | Fill callbacks | One-shot callback registration |
| LiveTrader → Dashboard | `live_state.json` | Atomic file write (tmp → rename) |
| LiveTrader → Discord | `DiscordNotifier._queue` | Internal queue + background sender thread |

---

## 5. Concurrency Model — Threading & Async Analysis

### 5.1 Thread Inventory (Live Mode)

| Thread | Name | Lifetime | Purpose |
|--------|------|----------|---------|
| Main thread | — | Session | Blocks on `_stop_event.wait()` |
| ibapi reader | `ibkr_api_reader` | Session (daemon) | EWrapper callback dispatch |
| Bar scheduler | `bar_scheduler` | Session (daemon) | Clock-boundary bar finalization (owned by `BarOrchestrator`) |
| Worker | `live_trader_worker` | Session (daemon) | Strategy eval + order placement |
| State writer | `live_state_writer` | Session (daemon) | JSON state file every 3s (owned by `StateWriter`) |
| EOD timer | `Timer` | One-shot (daemon) | Fires at 15:45 ET |
| Reconnect | `reconnect` | Transient (daemon) | Spawned on connection loss (owned by `ReconnectHandler`) |
| Discord sender | `discord_sender` | Session (daemon) | Rate-limited HTTP POSTs |
| Entry timeout | per-order `Timer` | Transient | Cancels unfilled entries |

**Total long-lived threads**: 6 (main + 5 daemon)
**Transient threads**: EOD timer, reconnect loop, per-order timers

### 5.2 Shared State & Protection

| Shared Resource | Protected By | Writers | Readers |
|-----------------|-------------|---------|---------|
| `_positions` dict | `_positions_lock` (Lock) | Worker, fill callbacks, EOD flatten, reconnect | State writer, worker |
| `TickBarBuilder` internal state | Per-builder `_lock` (Lock) | ibapi reader (update) | Scheduler (finalize) |
| `_open_orders_cache` | `_open_orders_lock` (Lock) | ibapi reader (openOrder, orderStatus) | State writer, reconciliation |
| `_ibkr_positions` | `_ibkr_positions_lock` (Lock) | ibapi reader (position callback) | Reconciliation |
| `_live_acct_summary` | `_live_acct_summary_lock` (Lock) | ibapi reader (accountSummary) | State writer |
| `_trade_log_path` file | `_trade_log_lock` (Lock) | Worker, fill callbacks, EOD flatten | — |
| `_closed_trades` list | `_closed_trades_lock` (Lock) | Fill callbacks, EOD flatten | State writer |
| `_ring_handler._buf` | Per-handler `_lock` (Lock) | Any logger | State writer |

### 5.3 Potential Race Conditions & Risks

1. **Position slot reservation vs. fill callback**: A signal reserves `_positions[ticker] = None`, then `place_bracket_order` blocks. If TWS fills the entry *and* immediately fills SL/TP before `_handle_signal` populates the `OpenPosition`, the fill callback sees `_positions[ticker] = None` and does nothing. **Mitigated**: IBKR processes bracket children only after the parent fills; the parent fill returns to `_handle_signal` synchronously before children can fill.

2. **EOD flatten vs. fill callback race**: If SL/TP fills at the exact instant EOD flatten is iterating `_positions`, both paths attempt to pop the same ticker. **Mitigated**: Both paths use `_positions_lock` and `pop(ticker, None)` — the second pop returns None and exits cleanly.

3. **Reconnect thread vs. state writer**: The `StateWriter` pre-write callback calls `request_open_orders_refresh()` which blocks on the API. If the connection is dead, this would hang. **Mitigated**: `_reconnecting` flag is checked before issuing the request.

4. **No deadlock risk identified**: All locks are acquired independently (never nested), so no lock ordering violations are possible.

---

## 6. Detailed Code Walkthrough

### 6.1 Live Mode — Startup to Shutdown

```
Phase 1: Initialization (run_live.py)
├── Parse CLI args (--strategy, --symbols, --risk-pct, etc.)
├── Load config.yaml (IBKR host/port/client_id)
├── Port 4001 safety warning (if live money detected)
├── IBKRConnector(host, port, client_id)
├── connector.connect_and_run(timeout=30)
│   └── Spawns ibapi reader daemon thread
│   └── Blocks until nextValidId fires
└── LiveTrader.__init__()
    ├── Strategy engine instantiation (per ticker × per strategy)
    ├── BarOrchestrator instantiation (owns TickBarBuilders + accumulators + queue)
    ├── DiscordNotifier (background sender thread)
    └── Trade log file creation (TSV header)

Phase 2: Warmup (LiveTrader.warmup → WarmupManager.run_warmup)
├── Load SPY daily bars from BarCache → feed to all engines
├── Per ticker:
│   ├── Load daily/1H/15m bars from BarCache
│   ├── Feed to engines: update_daily(), update_1h()
│   ├── prime_15m_buffer() for historical; process_15m() for today's bars
│   └── (5m mode) prime_5m_buffer() + process_5m() for today's bars
├── engine.reset() on all engines (clear warmup-replay cooldowns)
├── Partial-bar seeding: fetch in-progress bars → seed TickBarBuilders
└── Set bar_orchestrator.warmed_up = True

Phase 3: Run (LiveTrader.run)
├── Start persistent account summary subscription
├── Register execDetails callback
├── Start positions subscription → reconcile orphans
├── Refresh open orders → detect orphans
├── Start worker thread
├── Start StateWriter (state_writer.py) with pre-write callback
├── bar_orchestrator.subscribe_market_data() (reqMktData per ticker)
├── Register data-restored + connection-lost callbacks
├── bar_orchestrator.server_time_offset = fetch_server_time_offset()
├── bar_orchestrator.start_scheduler() (spawns bar_scheduler thread)
├── Schedule EOD flatten timer (15:45 ET)
└── Block on _stop_event.wait()

Phase 4: Steady State (per 15m boundary)
├── Bar scheduler wakes → finalize all TickBarBuilders
├── Enqueue (ticker, bar, "15m/5m/1h", cycle_id) tuples
├── Worker dequeues → routes to _on_15m_bar / _on_1h_bar / _on_5m_bar
├── engine.process_15m(bar) → Optional[EntrySignal]
├── _handle_signal():
│   ├── Check: already_in_position, max_positions_reached
│   ├── Reserve slot: _positions[ticker] = None
│   ├── Calculate shares: floor(risk_dollars / risk_per_share)
│   ├── (Short only) Check borrow availability
│   ├── place_bracket_order() — blocks until entry fills
│   ├── Record OpenPosition + register SL/TP fill callbacks
│   └── Discord notification
└── Fill callback fires on SL/TP → log exit, pop position

Phase 5: Shutdown
├── EOD flatten at 15:45 ET:
│   ├── reqGlobalCancel (atomic all-order cancel)
│   ├── Verify order book empty (retry 3×)
│   ├── Place market orders to close each position
│   └── Log exits + Discord notifications
├── LiveTrader.stop():
│   ├── Set _stop_event → all daemon threads exit
│   ├── Cancel EOD timer
│   ├── Unsubscribe all streaming market data
│   ├── Join worker/scheduler/StateWriter (5s timeout)
│   ├── StateWriter.cleanup() (delete state file)
│   └── Discord shutdown (flush queue)
└── connector.safe_disconnect()
```

### 6.2 Backtest Mode — High-Level Flow

```
1. Parse CLI → IBKRConnector.connect_and_run()
2. Load universe (VOLATILE_MEGACAP_20 or --symbols)
3. Load all data via run_sweep.load_all_data():
   ├── BarCache.load() for daily/1H/15m/5m per ticker + SPY + VIX
   └── IndicatorPrecomputer.precompute_*() → PrecomputedIndicatorStore
4. Instantiate engines with indicator_store (precomputed mode)
5. Backtester.run_with_precomputed_data():
   ├── Timeframe alignment: flush daily/1H bars before each 15m bar
   ├── engine.process_15m(bar) → EntrySignal
   ├── Open position: Trade object with shares from risk calculation
   ├── Per subsequent bar: check SL/TP/EOD resolution
   ├── Close position: record exit_price, pnl, action
   └── Force close any remaining at end of data (EXPIRED)
6. TradeLogger.write_exit() for each trade
7. Print summary report + write analysis
```

---

## 7. IBKR Integration Layer

### 7.1 Architecture (`ibkr_connector.py` — 2,522 LOC)

`IBKRConnector` inherits from both `EWrapper` and `EClient`, combining the callback interface and the request interface into a single class. This is the standard ibapi pattern.

**Key design**: Every public method is synchronous from the caller's perspective. The ibapi reader thread delivers data via EWrapper callbacks, which push results into per-request `queue.Queue` or signal `threading.Event` objects.

### 7.2 Connection Management

- `connect_and_run()`: Opens TCP socket → spawns daemon reader thread → blocks until `nextValidId()` fires (connection-ready signal).
- `safe_disconnect()`: Graceful disconnect.
- **Request ID management**: Starts from `int(time.time()) % 100_000` to avoid reuse across Gateway restarts. Thread-safe via `_req_id_lock`.

### 7.3 Reconnection Logic

- `connectionClosed()` EWrapper callback fires when TCP drops.
- Unblocks all pending requests with error sentinels.
- Notifies LiveTrader via `_connection_lost_callbacks`.
- LiveTrader spawns `_reconnect_loop` thread:
  - Exponential back-off: 5s → 10s → 20s → 30s cap.
  - On success: re-fetches server time offset, reseeds TickBarBuilders, resubscribes account summary + positions + market data.
  - Runs position reconciliation and order reconciliation.
  - Sends Discord connection-restored notification.

### 7.4 Error Handling

- **2xxx codes**: Non-fatal TWS status — logged at DEBUG, never abort.
- **Code 162**: Differentiated by message text:
  - "pacing violation" → fatal for this request.
  - "different IP address" → fatal (session conflict).
  - "no data" → puts sentinel immediately (no hang).
  - Other → logged, request continues.
- **Code 1102**: Connectivity restored with data loss → triggers data-restored callbacks (resubscription).
- **Code 200**: No security definition → abort.
- **Code 354**: Market data not subscribed → abort.

### 7.5 Order Management

- `place_bracket_order()`: Constructs parent (LMT) + SL (STP) + TP (LMT) with `transmit=False/False/True` pattern. Blocks until entry fills via `_order_events[parent_id]`.
- `place_market_order()`: Simple MKT order for EOD flatten. Blocks until filled.
- `register_fill_callback(orderId, cb)`: One-shot callback for bracket children.
- `global_cancel()`: `reqGlobalCancel()` for atomic EOD cancellation.
- `request_open_orders_refresh()`: `reqAllOpenOrders()` + waits for `openOrderEnd()`.

---

## 8. Strategy & Signal Engine

### 8.1 Engine Interface

All strategy engines inherit from `StrategyBase` (ABC, defined in `src/strategy/base.py`).

**Abstract methods** (every engine implements):
```python
update_daily(bar: Bar) → None
update_spy_daily(bar: Bar) → None
update_1h(bar: Bar) → None
prime_15m_buffer(bars: List[Bar]) → None   # fast warmup
process_15m(bar: Bar) → Optional[EntrySignal]
get_last_scores() → dict                  # dashboard layer scores
reset() → None                            # clear cooldown post-trade
```

**Optional hooks** (base provides default no-ops):
```python
process_5m(bar: Bar) → Optional[EntrySignal]   # default: None
prime_5m_buffer(bars: List[Bar]) → None         # default: no-op
is_emergency_exit() → bool                      # default: False
```

**Class attribute**: `name: str` — human-readable strategy identifier (e.g. `"confluence"`, `"bearish"`).

### 8.2 Strategy Summary

| Engine | Direction | Trigger TF | Layers | Signal Type |
|--------|-----------|-----------|--------|-------------|
| `StrategyEngine` | Long | 15m | Daily(5) + SPY(3) + 1H(6) + 15m(7) | Confluence scoring |
| `StrategyEngine5Min` | Long | 5m | Same as above but 5m trigger | Confluence scoring |
| `BearishConfluenceEngine` | Short | 15m | Mirror of bullish confluence | Confluence scoring |
| `HigherLowsConsolidationBreakout` | Long | 15m | Higher-lows pattern + BBands | Pattern recognition |
| `LowerHighsConsolidationBreakdown` | Short | 15m | Lower-highs pattern + BBands | Pattern recognition |
| `CCSEngine` | Long (config) | 5m | 6-layer cascade + session VWAP | Config-driven |

### 8.3 Indicator Pipeline

**Live mode**: Each engine maintains internal `deque` buffers (maxlen 120–250). On each new bar, the buffer is converted to a DataFrame, indicators are computed via `pandas_ta`, and conditions are evaluated from the latest row.

**Backtest mode (optimized)**: `IndicatorPrecomputer` computes all indicators once over the entire series. Engines receive a `PrecomputedIndicatorStore` and do O(1) index lookups using `_bar_idx_*` counters.

### 8.4 Signal Generation Flow (Confluence Example)

```
process_15m(bar):
  1. Append bar to _buf_15m
  2. Check minimum bar count (≥40 for MACD warmup)
  3. Evaluate SPY filter (3 conditions → score ≥ min_spy_score)
  4. Evaluate daily layer (5 conditions → score ≥ min_daily_score)
  5. Evaluate 1H layer (6 conditions → score ≥ min_1h_score)
  6. Evaluate 15m layer (7 conditions → score ≥ min_15m_score)
  7. If all pass:
     a. Compute stop-loss = max(ATR-based, swing-low, EMA50-based)
     b. Compute take-profit = entry + 3 × (entry - stop_loss)
     c. Check min stop distance ($0.20)
     d. Return EntrySignal
  8. Start cooldown (5 bars)
```

### 8.5 Stop-Loss Construction (Multi-Candidate)

For confluence engines, the stop-loss is the **maximum** (tightest, least risk) of:
1. `entry − 1.0 × ATR(14)` on 15m
2. 20-bar swing low on 15m
3. `1H EMA(50) − 0.3 × ATR(14)` on 15m

This design ensures risk is minimized while still giving the trade room to breathe above key support levels.

---

## 9. Risk Management & Safety Layer

### 9.1 Position-Level Guards

| Guard | Scope | Value | Implementation |
|-------|-------|-------|----------------|
| Max concurrent positions | Portfolio | 4 | `_positions_lock` + length check |
| Max notional per position | Per trade | $100K (backtest) / 80% NLV (live) | `min(shares, floor(cap / price))` |
| Minimum stop distance | Per trade | $0.20 | Skip signal if `rps < 0.20` |
| One position per ticker | Per ticker | Hard rule | `if ticker in self._positions: return` |
| Cooldown after signal | Per engine | 5 bars (75 min) | `StrategyState.COOLDOWN` |

### 9.2 Session-Level Guards

| Guard | Implementation |
|-------|----------------|
| No entries before 10:30 ET | Backtester `_NO_ENTRY_BEFORE` check |
| No entries after 15:30 ET | Backtester `_NO_ENTRY_AT_OR_AFTER` check |
| EOD flatten at 15:45 ET | `threading.Timer` → `_eod_flatten()` |
| No overnight holds | EOD flatten is unconditional |
| Day-trading only | No position survives across sessions |

### 9.3 Account-Level Guards

| Guard | Implementation |
|-------|----------------|
| Paper account enforcement | Port 4002 = paper; port 4001 prints bold warning |
| Dry-run mode | `--dry-run` flag; signals logged but no orders sent |
| Dynamic risk sizing | `RiskManager.get_current_risk_dollars()` — `risk_pct × NetLiquidation` updated every 3 s from the IBKR account-summary cache |
| Short borrow filter | `RiskManager.check_short_borrow()` — shares available ≥ 1.5× + borrow fee ≤ 8 % |
| Entry timeout | Cancel unfilled entry after 60s (configurable) |
| Orphan slot watchdog | State writer releases stale reserved slots after timeout + 5s |
| **Daily loss limit (kill-switch)** | `RiskManager.is_halted()` → `DailyPnLTracker.is_halted()` checked as the **first** gate in `PositionManager.handle_signal()`. Blocks all new entries when portfolio-day P&L (NetLiquidation change) exceeds configurable threshold (default −3%). Latched until next trading day. Fed every 3 s via `RiskManager.update()`. Discord alert on first trigger. |

### 9.4 Connectivity Guards

| Guard | Implementation |
|-------|----------------|
| Reconnect with back-off | 5s → 10s → 20s → 30s (capped) |
| Position reconciliation | Cross-check vs IBKR `reqPositions` after reconnect |
| Order reconciliation | Cross-check open orders; re-register fill callbacks |
| Periodic order audit | Every 300s, refresh open orders + reconcile |
| Tick staleness watchdog | Warn if no LAST tick for >60s per ticker |

---

## 10. Edge Cases & Error Handling

### 10.1 Currently Handled

| Edge Case | How Handled |
|-----------|-------------|
| IBKR pacing violation (code 162) | Log warning, abort request, surface to caller |
| Pre-IPO / no-data period | Empty Parquet cached; BarCache returns [] |
| TWS crash mid-session | connectionClosed → unblock all requests → reconnect loop |
| Data loss after reconnect (code 1102) | Resubscribe all market data |
| Gap-down through SL (backtest) | SL hit at bar open (worst case for longs) |
| Both SL and TP within one bar | SL wins (conservative assumption) |
| Partial bar at startup | `fetch_current_partial_bar` → `TickBarBuilder.seed()` |
| Zero-volume heartbeat bars | Detected; fed to engines for continuity but no signal eval |
| Entry fill timeout | Cancel order after N seconds, release position slot |
| Duplicate signal (same ticker) | Position slot reservation prevents double entry |
| Ghost positions from prior session | Detected at startup, logged as WARNING |
| reqGlobalCancel incomplete | Retry verification 3× with sleep between |
| Lambda closure capture bug | `t=t` default arg pattern used consistently |
| IBKR fractional volume truncation (code 2176) | Silently suppressed (no functional impact) |

### 10.2 Missing / Unhandled Edge Cases (Critical for Real Money)

| Missing Edge Case | Risk Level | Description |
|-------------------|-----------|-------------|
| ~~No daily loss limit~~ | ~~HIGH~~ | **Resolved** — `DailyPnLTracker` halts all new entries when daily P&L drops below −3% (configurable via `config.yaml`). |
| **No correlation guard** | MEDIUM | Can take 4 positions in highly-correlated tickers (e.g. all semiconductor names) amplifying sector risk. |
| **No news/earnings filter** | MEDIUM | No check for upcoming earnings, FOMC, or high-impact events. Strategy trades into volatility events blind. |
| ~~No partial fill handling for entry~~ | ~~LOW-MEDIUM~~ | **Resolved** — `place_bracket_order` detects partial fills at timeout, cancels the remainder, and creates independent OCA-grouped SL/TP orders sized to the actual filled quantity via `_place_independent_exit_pair()`. A 3-second grace period handles the race where full fill completes just after timeout. |
| **No market-wide circuit breaker** | MEDIUM | No halt detection (LULD halts, market-wide circuit breakers). Strategy may generate signals on stale prices during a halt. |
| **No commission modeling (backtest)** | LOW | Backtests show gross P&L; commissions ($0.005/share) can significantly erode edge on small trades. |
| **No slippage modeling (backtest)** | LOW | Entry is simulated at close ± $0.02 but SL/TP fills are at exact price. Real slippage on volatile names can be $0.10–0.50. |
| **Live VIX not refreshed** | LOW | `_latest_vix_close` is loaded once during warmup; never updated intraday. VIX multiplier uses stale data. |
| **No margin check pre-trade** | LOW | Relies on IBKR to reject the order if margin is insufficient. No pre-flight check. |

---

## 11. Production Readiness Assessment

### Overall Rating: **6.5 / 10** (Paper-ready, not real-money-ready)

The system is well-designed and well-documented for a paper-trading prototype. The architecture is sound, thread safety is handled correctly, and reconnection resilience is robust. However, several critical safety mechanisms are missing for live deployment with real capital.

### 11.1 Must-Fix Before Real Money

| Priority | Issue | Effort |
|----------|-------|--------|
| ~~P0~~ | ~~**Daily loss limit / kill switch**~~ — ✅ Implemented. `DailyPnLTracker` (configurable, default −3%). | Done |
| ~~P0~~ | ~~**Partial fill edge case** — handle partial entry fills (size SL/TP to partial qty)~~ — ✅ Implemented. See §12.2.3. | Done |
| P0 | **Commission modeling in backtest** — without it, you can't trust edge calculation | 0.5 day |
| P1 | **Correlation / sector cap** — max 2 positions in same sector | 1 day |
| P1 | **Earnings / event calendar integration** — skip tickers with events within 24h | 2 days |
| P1 | **Halt detection** — detect LULD halts via tick gaps or IBKR status codes | 1 day |
| P1 | **VIX intraday refresh** — subscribe to VIX price if multiplier is used | 0.5 day |
| P2 | **Realistic slippage model** — use historical spread data or order book depth | 2 days |
| P2 | **Pre-trade margin check** — verify buying power before placing order | 0.5 day |

### 11.2 What's Done Well (Keep These)

- **BarCache**: Brilliant implementation. Year-granularity Parquet with incomplete-period-never-cached rule is both correct and fast.
- **Threading model**: Clean separation of concerns. No asyncio complexity — just queues and events. Debuggable.
- **Reconnection resilience**: Exponential back-off + position/order reconciliation + TickBarBuilder reseeding is production-grade quality.
- **EOD flatten sequence**: Global cancel → verify → market orders is the safest possible approach. The retry loop on verification is a nice touch.
- **Indicator precomputer**: Transforms backtest performance from "overnight" to "seconds". Well-abstracted.
- **Logging**: Comprehensive, structured, with cycle IDs for correlation. The separate trading-decisions log is excellent for strategy debugging.
- **Callback-based bracket management**: Elegant use of closures for SL/TP exit detection without polling.
- **Orphan slot watchdog**: Catches edge cases in order placement that would otherwise permanently consume a position slot.
- **Discord integration**: Non-blocking, rate-limited, with proper retry logic. Doesn't impact trading performance.
- **Atomic state file writes**: `StateWriter` uses tmp → rename to prevent the dashboard from ever reading a half-written JSON.

### 11.3 Architectural Smells

1. ~~**LiveTrader is a God Object**~~ — **Fully Resolved.** All seven concerns have been extracted into dedicated classes:
   - State writing → `StateWriter` (`src/execution/state_writer.py`)
   - Position tracking / orders / fills / EOD → `PositionManager` (`src/execution/position_manager.py`)
   - Bar infrastructure (tick builders, accumulators, queue, scheduler, signal dispatch) → `BarOrchestrator` (`src/execution/bar_orchestrator.py`)
   - IBKR reconnection (back-off loop, resubscription, reconciliation) → `ReconnectHandler` (`src/execution/reconnect_handler.py`)
   - Risk sizing, daily P&L kill-switch, short-borrow filter → `RiskManager` (`src/execution/risk_manager.py`)
   - Historical warmup (cache loading, engine priming, partial-bar seeding) → `WarmupManager` (`src/execution/warmup_manager.py`)
   - LiveTrader is now ~620 LOC of thin wiring: startup/shutdown and worker thread only.

2. **Duplicated threshold constants**: `STEP4_ENGINE_KWARGS` is defined identically in both `run_backtest.py` and `run_live.py`. Should be a single source of truth (e.g. in `src/strategy/defaults.py`).

3. ~~**No interface / abstract base class for strategies**~~ — **Resolved.** `StrategyBase` ABC in `src/strategy/base.py` now enforces the interface at instantiation time.

4. **`run_backtest.py` imports from `run_sweep.py`**: Entry-point scripts should not depend on each other. `load_all_data()` should live in a shared module.

5. **Unused `src/state/` package**: `runtime_state.py` is a stub. `state_writer.py` is a deprecated stub (real implementation is `src/execution/state_writer.py`). Consider removing both.

6. **`main.py` (317 LOC)**: Appears to be a legacy entry point that duplicates functionality of `run_backtest.py`. Should be removed to avoid confusion.

---

## 12. Recommendations for Future Refactoring

### 12.1 Verdict: Targeted Refactoring, Not a Rewrite

The core architecture is sound. The threading model, cache system, and strategy abstraction are all well-suited to the problem. A rewrite would not yield meaningful structural improvements. Instead, targeted extraction and safety hardening would bring this to production quality.

### 12.2 Proposed Refactoring (Priority Order)

#### Phase 1: Safety (1 week)

1. ~~**Extract `RiskManager` class** from `LiveTrader`~~ — **Completed.** See `src/execution/risk_manager.py`. Owns risk sizing (fixed-USD or pct-of-NetLiq), daily P&L kill-switch (via `DailyPnLTracker`), and short-borrow availability filter. LiveTrader delegates via `self._risk_manager`.

2. ~~**Create `StrategyBase` ABC**~~ — **Completed.** See `src/strategy/base.py`. All 7 engines now inherit from `StrategyBase`; consumers use typed references and the `name` class attribute instead of `isinstance` chains.

3. ~~**Handle partial fills**: Modify `place_bracket_order` to return actual filled quantity; adjust SL/TP child quantities accordingly.~~ — **Completed.** On timeout, `place_bracket_order` now reads `_order_results` for partial fill state before cancelling. If shares filled partially, it cancels the parent (auto-cancels bracket children), waits a 3-second grace period for any last-second full fill, then either returns normally (full fill completed in grace) or calls new helper `_place_independent_exit_pair()` to create OCA-grouped SL/TP orders (STP + LMT, `ocaType=1`, no `parentId`, immediately active) sized to the actual filled quantity. Return dict includes `partial_fill=True` and `original_quantity` so `handle_signal` logs a WARNING. Zero-fill timeout still raises `RuntimeError` as before. See `tests/unit/test_bracket_partial_fill.py`.

#### Phase 2: Code Quality (1 week)

4. ~~**Extract `PositionManager`** from LiveTrader~~ — **Completed.** See `src/execution/position_manager.py`. Owns position tracking, bracket-order fill callbacks, trade log, EOD flatten, reconciliation, and orphan-slot watchdog. LiveTrader delegates via `self._position_manager`.

5. ~~**Extract `BarOrchestrator`** from LiveTrader~~ — **Completed.** See `src/execution/bar_orchestrator.py`. Owns `TickBarBuilder`s, H1/15m accumulators, bar queue, scheduler thread, market data subscriptions, and signal dispatch. LiveTrader delegates all bar operations via `self._bar_orchestrator`.

5b. ~~**Extract `ReconnectHandler`** from LiveTrader~~ — **Completed.** See `src/execution/reconnect_handler.py`. Owns the `_reconnecting` Event, connection-lost and data-restored callbacks, and the exponential back-off reconnect loop. LiveTrader calls `self._reconnect_handler.register_callbacks()` once in `run()`.

6. **Single source of truth for strategy params**:
   ```python
   # src/strategy/defaults.py
   CONFLUENCE_THRESHOLDS = {...}
   ```

7. **Remove dead code**: `main.py`, `src/state/runtime_state.py`, `src/state/state_writer.py` (deprecated stub).

#### Phase 3: Testability (1 week)

8. **Dependency injection for IBKRConnector**: Strategy engines and BarCache accept a connector; inject a mock for unit tests without network.

9. **Integration test harness**: Replay recorded tick streams through the full pipeline (TickBarBuilder → strategy → order mock) to verify end-to-end behavior.

10. **Property-based testing for position sizing**: Verify `shares` never exceeds `max_position_usd / entry_price` under fuzz inputs.

### 12.3 High-Level Target Architecture (Post-Refactoring)

```
LiveTrader (~620 LOC — thin orchestrator, startup/shutdown and worker thread only)
├── WarmupManager         # ✅ DONE — Cache loading, engine priming, partial-bar seeding
├── BarOrchestrator       # ✅ DONE — TickBarBuilders + accumulators + queue + scheduler + signal dispatch
├── PositionManager       # ✅ DONE — Position lifecycle, bracket orders, fills, reconciliation
├── StateWriter           # ✅ DONE — JSON dashboard state (background thread)
├── ReconnectHandler      # ✅ DONE — Back-off reconnect loop + resubscription + reconciliation
├── RiskManager           # ✅ DONE — Risk sizing, daily P&L kill-switch, short-borrow filter
└── StrategyDispatcher    # (future) Routes bars to engines, collects signals
```

**The God Object extraction is complete.** LiveTrader has been reduced from ~3,000 LOC to ~620 LOC of thin orchestration glue. Each extracted component is independently testable with clear DI interfaces.

---

*Document generated 2026-04-12. Last updated 2026-04-19 (WarmupManager extraction — LiveTrader reduced to ~620 LOC of pure orchestration).*
