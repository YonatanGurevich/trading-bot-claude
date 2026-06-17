# Project: IBKR Trading Bot & Backtester

## Core Philosophy
- We are building a clean, modular, production-quality trading system from scratch using official **ibapi**.
- Priority order: Readability > Correctness > Performance > Features.
- All code must be extremely well-commented with docstrings.
- Never assume anything — make every class/method self-documenting.

## Tech Stack & Rules (Never deviate)
- Language: Python 3.12+
- IBKR connection: Use official **ibapi** (EClient + EWrapper). Do NOT use ib_insync.
- Data: pandas, numpy, pandas_ta
- Logging: Use Python's logging module + clean tab-separated log files
- Configuration: config.yaml + argparse
- BarCache: Mandatory disk cache in `data/bar_cache/` (Parquet files organised as `ticker/timeframe/YYYY.parquet`). Always check cache first; only fetch missing periods from IBKR. Incomplete current month/year is never cached and is always fetched live. If `bar_cache_dir: null` in config.yaml, bypass cache entirely.
- Testing: Backtesting phase uses historical 15-minute bars fed bar-by-bar (simulated real-time). Live paper trading uses real-time 15m/1H subscriptions via `reqHistoricalData(keepUpToDate=True)`.
- Live mode: Supported via `run_live.py` + `LiveTrader`. Uses bracket orders (marketable LMT entry + attached Stop-Market SL + Limit TP). EOD flatten at 15:45 ET with market orders. Dry-run mode must be respected (no orders sent). Live dashboard state JSON is written every 3 seconds.
- No real-money orders until explicitly enabled (port 4001 detection must print a bold warning).
- No real-money orders until we explicitly move to live-money mode.

## Timestamp Conventions (Must always preserve)

These conventions are shared by live and backtest — never diverge between them.

- **`Bar.timestamp`** (the `Bar` model, BarCache Parquet files, and everything at the data layer) = **bar open time in naive UTC**. This matches IBKR's `reqHistoricalData` convention. Never shift or mutate this at the data layer.
- **`BAR_*` lines in `trading_decisions_*.log`** (e.g. `BAR_15M | 2026-04-20T11:30 ...`) = **bar OPEN time in ET** (raw `Bar.timestamp` converted UTC→ET, unshifted). So `BAR_15M | 11:30` describes the 11:30–11:45 candle. Daily bars (`BAR_DAILY`, `BAR_SPY_DAILY`) show date only.
- **`SIGNAL`, layer-evaluation (`layer=daily|1h|15m|5m|spy`), and `NO_SIGNAL` lines** in `trading_decisions_*.log` = **bar CLOSE time in ET**, produced by `fmt_bar_ts(bar.timestamp, bar_minutes=<tf>)`. So `SIGNAL ...T11:30` fires on the close of the 11:15–11:30 bar — the OHLCV for that signal lives on the `BAR_15M | ...T11:15` line.
- **`trades_*.tsv` ENTRY timestamp**:
  - **Backtest**: bar close time in ET (e.g. `2026-04-20 11:30:00`) — the moment the signal fired.
  - **Live**: wall-clock ET at order placement (e.g. `2026-04-20 11:30:02`) — usually 0–3s after bar close. Naive string-compare against backtest timestamps will not match; floor to the 15m boundary if diffing.
- **Looking up OHLCV for a signal**: a `SIGNAL` at `HH:MM` on timeframe T is triggered by the bar logged as `BAR_T | <HH:MM minus T>`. Example: 15m `SIGNAL ...T11:30` ↔ `BAR_15M | ...T11:15`.

Preserve this split exactly. Data layer (Bar / BarCache / IBKR) uses open time; decision/signal/trade logs use close time. `log_bar()` and `fmt_bar_ts()` in `src/core/trading_decisions_logger.py` are the canonical formatters — route all bar/decision logging through them.

## Strategy Rules (Must always follow)

We run four modular, parallel day-trading strategies. All are selectable via the backtester and live runner CLI flag `--strategy`.

### Available Strategies (registered names)
- `bullish_confluence`     → Extreme Bullish Confluence (long-only)  [CLI alias: `confluence`]
- `bearish_confluence`     → Extreme Bearish Confluence (short-only) [CLI alias: `bearish`]
- `bullish_consolidation`  → Higher Lows Consolidation Breakout (long-only)
- `bearish_consolidation`  → Lower Highs Consolidation Breakdown (short-only)
- `confluence_5m`          → Extreme Bullish Confluence with 5-minute trigger (long-only). Same as `confluence` but fires on 5m bars instead of 15m.
- `CCS`                    → Conviction Cascade Strategy — config-driven, 6-layer cascade on 5-minute bars with session VWAP and emergency exit (long-only). Requires `--ccs-conf <path(s)>`.
- `pattern_engine`         → Generic, config-driven engine that runs one or more chart-pattern detectors from `src/patterns/` (cup-and-handle today; head-and-shoulders, flags, etc. as they're added). Built iteratively — v1 of the JSON config holds only pattern definitions; future iterations will add filters / risk overrides / execution rules. Requires `--pattern-conf <path(s)>`.

When `--strategy all` is used, all four hardcoded strategies run in parallel. `confluence_5m`, CCS, and `pattern_engine` must be selected explicitly.

### Core Rules (apply to all four strategies)
- Day-trading only — every position is force-closed at the open of the 15:45 ET 15-minute bar (no overnight holds).
- Fixed 0.5% risk per trade in backtest (whole shares only). In live mode default is 0.5% of account (configurable).
- Fixed 1:3 risk-reward (one hard TP, no trailing or scaling).
- Multi-timeframe confluence: Daily (macro bias) + 1-Hour (confirmation) + 15-Minute (precise trigger) + SPY Daily (market gate).
- Hardcoded universe:
  - Backtest: full 20-ticker VOLATILE_MEGACAP_20 list
  - Live default: 12-stock MAG-7+ list (COIN, TSLA, SHOP, MSFT, AFRM, NVDA, AAPL, AMZN, NOW, CRWD, HOOD, GOOG)
- Entry: Marketable Limit order (± $0.02 from 15m trigger close).
- Bracket order: attached Stop-Market SL + Limit TP (live and backtest).
- EOD flatten: Market order at 15:45 ET.
- Cooldown: 5 bars (75 min) per ticker after any signal.
- Portfolio constraints (enforced before every entry):
  - Max concurrent open positions = 4 (longs + shorts combined)
  - Max notional per position = 80% of paper account portfolio net liquidity (live default) or $100,000 (backtest default)
  - Minimum stop distance = $0.20 per share (skip if tighter)

### Short-Specific Rules (bearish_confluence & bearish_consolidation only)
- Short Availability & Borrow Fee Filter must pass before entry:
  - Shares available ≥ (required shares × 1.5)
  - Annualized borrow fee ≤ 8.0%
- If filter fails, skip the signal and log the reason.

### Live-Specific Rules
- Warmup phase: Replay cached historical bars into StrategyEngine / BearishConfluenceEngine etc. before subscribing to real-time bars.  Today's 15m bars are filtered against a single cutoff frozen at warmup start, and per-ticker IBKR fetches are retried if the just-closed bar hasn't been published yet — so engine state does not depend on when in the minute warmup runs or where a ticker falls in the sequential loop.
- Activation-time invariant: `LiveTrader.run()` parks on a pre-market gate until 09:30 ET, then subscribes, seeds `TickBarBuilder`s with the current partial bar, and starts the scheduler — in that order.  Starting the bot pre-market, near the open, or mid-session must leave the engines in the same pre-live state.
- If dry-run mode: Log signals but never send orders to IBKR. Discord notifications are also suppressed (logged to console only).
- Live dashboard state: Write `logs/live_state.json` every 3 seconds (phase, account metrics, open positions, closed_trades, layer scores, recent logs).
- When port 4001 (live money) is detected, print a bold safety warning.

### Strategy Selection
The StrategyEngine (and LiveTrader) must register all strategies so they can be invoked with:
- `--strategy bullish_confluence` or `confluence`
- `--strategy bearish_confluence` or `bearish`
- `--strategy bullish_consolidation`
- `--strategy bearish_consolidation`
- `--strategy all`
- `--strategy confluence_5m`  (5-minute trigger variant of bullish confluence)
- `--strategy CCS --ccs-conf <path> [<path> ...]`  (one CCSEngine instance per config file per ticker)
- `--strategy pattern_engine --pattern-conf <path> [<path> ...]`  (one PatternEngine instance per config file per ticker)

## Code Quality Standards
- Every class must have clear docstrings
- Use type hints everywhere
- Modular design: each concern lives in its own subpackage:
  - `src/core/` — `models.py`, `bar_cache.py`, `trade_logger.py`, `trading_decisions_logger.py`, `indicator_precomputer.py`
  - `src/data/` — `historical_bar_feed.py`, `bar_builder.py`, `market_scanner.py`, `live_scanner.py`
  - `src/execution/` — `ibkr_connector.py`, `live_trader.py`, `bar_orchestrator.py`, `reconnect_handler.py`, `position_manager.py`, `state_writer.py`, `daily_pnl_tracker.py`, `risk_manager.py`, `warmup_manager.py`
  - `src/strategy/` — `base.py` (StrategyBase ABC), `strategy_engine.py`, `strategy_engine_5m.py`, `bearish_confluence_engine.py`, `higher_lows_consolidation_breakout.py`, `lower_highs_consolidation_breakdown.py`, `ccs_engine.py`, `ccs_conditions.py`, `pattern_engine.py` (config-driven engine that runs detectors from `src/patterns/`), `dummy_strategy.py`
  - `src/backtest/` — `backtester.py`, `progress_reporter.py`
  - `src/patterns/` — `base.py` (`PatternDetectorBase` ABC + registry), `cup_and_handle.py` (cup-and-handle detector). Stateless chart-pattern detectors reusable across the scanner and the strategy engine. Add new patterns here and register with `@register_pattern`.
  - `src/scanner/` — `swing_scanner.py` (read-only orchestrator that runs one or more pattern detectors over historical bars). `cup_handle_detector.py` here is now a thin re-export shim for backward compatibility.
  - `src/state/` — `runtime_state.py` (stub), `state_writer.py` (deprecated stub)
  - `src/notifications/` — `discord_notifier.py` (background thread, rate-limited Discord webhook sender)
  - `ui/` — `control_panel.py` (main web UI), `backtest_dashboard.py`, `live_dashboard.py`
  - `ui/components/` — `status_bar.py`, `account_panel.py`, `positions_panel.py`, `trades_panel.py`, `ticker_table.py`
- Always add safety checks (paper account verification, dry-run guard, port-4001 warning)
- When adding new classes and functions add relevant tests to the test suite.
- When updating or changing functions, parameters, classes, or logic - make sure to update relevant existing tests that use them.
- When suggesting changes, show the full updated file or clear diff

## How to Work With Me
- Think step-by-step before writing code
- Ask clarifying questions if anything is ambiguous
- After implementing, always run a mental simulation or suggest test cases
- Prefer small, incremental changes unless I ask for big refactoring
- If you modify existing files, explain what changed and why
- When adding or changing a strategy, always ensure it registers correctly for the `--strategy` flag (including aliases `confluence`/`bearish` and `all`)
- Preserve BarCache logic exactly (year-based Parquet per ticker/timeframe, cold/warm behaviour, incomplete-period handling)
- Preserve LiveTrader bracket-order and EOD-flatten logic exactly
- If the changes made to the strategy, code, or rules are significant enough to impact how the project is understood or used, always suggest adding or updating the relevant section in README.md.
- If you are running python commands, remember to use the venv.
