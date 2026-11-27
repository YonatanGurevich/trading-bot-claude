# 📈 IBKR Trading Bot & Backtester

> A modular algorithmic day-trading system in Python — a bar-by-bar
> backtest engine, a live paper-trading runner, a suite of pluggable strategies, and a
> Streamlit control panel — built end-to-end on the official Interactive Brokers API.

<p align="center">
  <img src="docs/img/dashboard.png" alt="Streamlit control panel — analytics dashboard" width="85%">
</p>

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/tests-pytest-0A9EDC)
![Built with Claude](https://img.shields.io/badge/built%20with-Claude-D97757)

**How it works:** market bars (historical replay or a real-time stream) flow through a
multi-timeframe confluence engine — Daily macro bias + 1-Hour confirmation + 15-minute
trigger + a SPY market gate — which sizes positions at a fixed 0.5% risk and places 1:3
bracket orders (limit entry + stop-loss + take-profit) into an IBKR **paper** account.
A disk-cached data layer, web UI, parameter sweeps, and trade analytics round it out.

> ⚠️ **Disclaimer:** Educational / research project. Paper-trading only — not financial
> advice, and not configured for real-money use.

## Project status: finished and archived

Development ended in August 2026. The repository stays public as a portfolio piece
and is read-only.

**Known limitations, left unfixed:**
- On half-day sessions (13:00 ET close) the 15:45 ET exit never happens, so open
  positions are held overnight, about four days a year.
- The simulation books no commission; costs are applied afterwards in the
  analytics dashboard.
- Entries pay a fixed $0.02 per share of slippage; stops and targets fill exactly
  at their price (or at the open when the bar gaps through them).
- IBKR historical bars carry no bid/ask, so spreads are not modelled.
- Only currently listed tickers can be fetched, so every universe carries
  survivorship bias.

---

## What This Demonstrates

- **Modular, layered architecture** — clear separation of `core` (models, caching, logging), `data` (feeds, bar builders), `strategy` (pluggable engines behind a common ABC), `execution` (IBKR connector, live trader, risk), `backtest`, and `ui`.
- **Real broker-API integration** — built directly on the official `ibapi` `EWrapper`/`EClient` event model (no wrapper libraries), including live bracket-order placement and an end-of-day flatten.
- **Multi-timeframe data pipeline** — Daily + 1-Hour + 15-minute + SPY bars aligned and fed bar-by-bar, with full-series indicator precomputation.
- **Disk-cached data layer** — a Parquet bar cache keyed by ticker/timeframe/year, so multi-year backtests are instant after the first run.
- **Config-driven strategies** — JSON-defined cascade (CCS) and chart-pattern engines, all selectable through a single `--strategy` flag.
- **Execution & risk modeling** — fixed-fractional position sizing, 1:3 R:R brackets, portfolio constraints, a daily-loss kill-switch, and commission/tax-aware analytics.
- **Tested** — unit and regression suites under `tests/`, run with `pytest`.

---

## Table of Contents

1. [Architecture Overview](#architecture-overview)
2. [Project Structure](#project-structure)
3. [Quick Start](#quick-start)
4. [Configuration](#configuration)
5. [Web UI](#web-ui)
6. [Running a Backtest](#running-a-backtest)
7. [Live Paper Trading](#live-paper-trading)
8. [Parameter Sweep](#parameter-sweep)
9. [Stock Scanner](#stock-scanner)
10. [Swing Trade Scanner](#swing-trade-scanner)
11. [Pattern Engine](#pattern-engine)
12. [Analyzing Results](#analyzing-results)
13. [Dashboards](#dashboards)
14. [Trading Strategies](#trading-strategies)
15. [Position Sizing & Risk Rules](#position-sizing--risk-rules)
16. [Output & Logs](#output--logs)
17. [Test Suite](#test-suite)
18. [Tech Stack](#tech-stack)

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│  BACKTESTING                                                    │
│                                                                 │
│  ui/control_panel.py (Streamlit)  OR  run_*.py (CLI)            │
│    └─ Backtester                                                │
│         ├─ MarketScanner           → fixed universe of tickers  │
│         ├─ HistoricalBarFeed       → 3–4 timeframes per ticker  │
│         ├─ BarCache                → Parquet disk cache         │
│         ├─ IndicatorPrecomputer    → full-series precomputation  │
│         ├─ StrategyEngine          → Bullish Confluence (15m)   │
│         ├─ StrategyEngine5m        → Bullish Confluence (5m)    │
│         ├─ BearishConfluenceEngine → Bearish Confluence         │
│         ├─ HigherLowsConsolidationBreakout  → Bullish Consol.  │
│         ├─ LowerHighsConsolidationBreakdown → Bearish Consol.  │
│         ├─ CCSEngine + CCSConditions   → JSON-configured (5m)   │
│         ├─ ProgressReporter        → Web-UI progress JSON       │
│         └─ TradeLogger             → TSV trade journal          │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│  LIVE PAPER TRADING                                             │
│                                                                 │
│  run_live.py                                                    │
│    └─ LiveTrader                                                │
│         ├─ IBKRConnector   → EWrapper/EClient bridge            │
│         ├─ BarCache        → warmup data (same cache as above)  │
│         ├─ All strategy engines (selectable via --strategy)     │
│         ├─ Bracket orders  → LMT entry + SL stop + TP limit     │
│         └─ State writer    → JSON file for dashboard (3 s)      │
└─────────────────────────────────────────────────────────────────┘

ui/control_panel.py       → Streamlit web control panel (6 tabs)
ui/backtest_dashboard.py  → Backtest analysis dashboard (Streamlit)
ui/live_dashboard.py      → Live session dashboard (Streamlit)
ui/components/            → Reusable dashboard panels (status bar, account, positions, trades, tickers)
analyze_trades.py         → CLI analytics tool for any trades TSV
```

---

## Project Structure

<details>
<summary><b>Full directory tree</b></summary>

```
trading-bot-claude/
├── run_backtest.py          # Backtest runner (all 4 strategies)
├── run_live.py              # Live / paper-trading session entry point
├── run_sweep.py             # 7-config parameter sweep
├── analyze_trades.py        # Analytics CLI for trades TSV files
├── config.yaml              # IBKR connection settings
├── requirements.txt         # Python dependencies
├── setup.sh                 # Venv creation + dependency install
├── pytest.ini               # Test runner configuration
│
├── ui/                      # All Streamlit user-interface apps
│   ├── control_panel.py     # Web control panel (backtest queue, sweep, log browser, live trader)
│   ├── backtest_dashboard.py# Post-backtest analytics dashboard
│   ├── live_dashboard.py    # Real-time live-session monitor
│   └── components/          # Reusable dashboard panels (status_bar, account_panel, positions_panel, trades_panel, ticker_table)
│
├── src/
│   ├── core/
│   │   ├── models.py                      # Data classes: Bar, Trade, EntrySignal, …
│   │   ├── bar_cache.py                   # Parquet disk cache — no repeat IBKR fetches
│   │   ├── trade_logger.py                # TSV logging, daily P&L, total P&L (ET times)
│   │   ├── trading_decisions_logger.py    # Per-bar indicator + layer log (--log-trading-decisions)
│   │   └── indicator_precomputer.py       # Pre-computes all indicators once before simulation
│   │
│   ├── data/
│   │   ├── historical_bar_feed.py         # Loads IBKR bars; auto-chunks long ranges
│   │   ├── market_scanner.py              # Fixed ticker universe (VOLATILE_MEGACAP_20)
│   │   ├── bar_builder.py                 # Real-time tick → 15m OHLCV bar aggregation
│   │   └── live_scanner.py                # Standalone intraday momentum scanner (IBKR streaming)
│   │
│   ├── execution/
│   │   ├── ibkr_connector.py              # EWrapper + EClient sync wrapper
│   │   └── live_trader.py                 # Real-time trading loop + bracket order manager
│   │
│   ├── strategy/
│   │   ├── base.py                        # StrategyBase ABC — enforced interface for all engines
│   │   ├── strategy_engine.py             # Bullish multi-timeframe confluence engine (15m trigger)
│   │   ├── strategy_engine_5m.py          # Bullish confluence with 5m trigger (confluence_5m)
│   │   ├── bearish_confluence_engine.py   # Bearish multi-timeframe confluence engine
│   │   ├── higher_lows_consolidation_breakout.py  # Bullish consolidation breakout
│   │   ├── lower_highs_consolidation_breakdown.py # Bearish consolidation breakdown
│   │   ├── ccs_engine.py                  # CCS — config-driven 5m cascade strategy engine
│   │   ├── ccs_conditions.py             # CCS condition evaluators (vwap_compare + standard types)
│   │   └── dummy_strategy.py              # Always-buy engine for live pipeline testing only
│   │
│   ├── backtest/
│   │   ├── backtester.py                  # Simulation orchestration + SPY lazy-flush
│   │   └── progress_reporter.py           # Web-UI progress JSON writer (polling-based)
│   │
│   └── state/
│       ├── runtime_state.py               # Stub — in-memory live trading state
│       └── state_writer.py                # Stub — dashboard JSON writer
│
├── tests/
│   ├── conftest.py
│   ├── unit/
│   │   ├── test_models.py
│   │   ├── test_position_management.py
│   │   ├── test_bar_feed.py
│   │   ├── test_tick_bar_builder.py
│   │   └── test_trade_logger.py
│   └── regression/
│       ├── test_backtest_regression.py
│       └── fixtures/
│           ├── generate_fixtures.py
│           ├── aapl_bars.json
│           ├── spy_bars.json
│           └── expected_results.json
│
├── data/
│   ├── simulation-results/                    # Backtest & sweep output (git-tracked)
│   │   ├── backtest_YYYY-MM-DD_HH-MM.log      # Backtest Python logging
│   │   ├── trades_YYYY-MM-DD_HH-MM.tsv        # Trade journal (backtest)
│   │   ├── trades_YYYY-MM-DD_HH-MM_analytics.tsv  # Generated by analyze_trades.py
│   │   ├── sweep_YYYYMMDD_YYYYMMDD_*.txt      # Parameter sweep summary
│   │   └── YYYY/                              # Year subdirs when using --yearly
│   ├── schemes/                               # Strategy configuration JSON files
│   ├── backtest-results/                      # Curated / hand-picked result saves (git-tracked)
│   └── bar_cache/                             # Parquet bar cache — auto-built from IBKR (git-ignored)
│
└── logs/                                      # Live session only (git-ignored)
    ├── live_YYYYMMDD_HHMMSS.log               # Live session Python logging
    ├── live_YYYY-MM-DD_HH-MM.tsv             # Live session trade journal
    ├── live_state.json                        # Live dashboard state (written every 3 s)
    ├── ui.log                                 # Streamlit UI process log
    └── sim_progress.json                      # Simulation progress state (polled by web UI)
```

</details>

---

## Quick Start

### Prerequisites

- Python 3.12+
- `pyenv` for version management (recommended)
- TWS or IB Gateway running in **paper trading mode** with API enabled

```bash
# 1. Clone the repository
git clone <repo-url>
cd trading-bot-claude

# 2. Pin Python version and create the virtual environment
pyenv install 3.12.11
pyenv local 3.12.11
./setup.sh

# 3. Activate the environment (required every new terminal session)
source .venv/bin/activate

# 4. Configure secrets (.env)
cp .env.example .env
nano .env   # paste your Discord webhook URL (see Discord Notifications section below)

# 5. Edit connection settings if needed
nano config.yaml

# 6. Start TWS / IB Gateway in paper trading mode

# Option A — launch the Streamlit web UI (recommended)
streamlit run ui/control_panel.py
streamlit run ui/control_panel.py -- --log-level DEBUG   # verbose UI logging to logs/ui.log

# Option B — run a backtest directly from the CLI
python run_backtest.py --start-date 20250101 --end-date 20250228 --symbols AAPL NVDA

# Option C — start a live paper-trading session
python run_live.py
```

> **Note on the bar cache.** The `data/bar_cache/` Parquet files are not stored in the repo. The backtester and live trader rebuild the cache automatically by fetching from IBKR on first use — the first run for a given ticker/timeframe is slower, every subsequent run is instant.

---

## Configuration

`config.yaml` holds the IBKR connection details:

```yaml
ibkr:
  host: 127.0.0.1
  port: 4002          # 4002 = IB Gateway paper, 4001 = IB Gateway live (real money!)
  client_id: 1
```

**IB Gateway setup checklist:**
- Launch IB Gateway and log in with your paper account credentials
- Enable API: *Configure → Settings → API → Settings*
- Tick "Enable ActiveX and Socket Clients"
- Set Socket port to match `config.yaml` (default: 4002 for paper)
- Add `127.0.0.1` to *Trusted IP Addresses*

> **Timezone note:** The system uses `formatDate=2` (Unix epoch seconds) for all intraday bar requests, so timestamps are always UTC-correct regardless of your TWS timezone setting. All logs and TSV files display times in **US Eastern Time (ET)**.

---

## Discord Notifications

The live trader sends rich embed messages to a Discord channel for the following events:

| Event | When |
|---|---|
| **Trade Entry** | A bracket order fills and a position is opened |
| **Stop Loss Hit** | The SL child order fills |
| **Take Profit Hit** | The TP child order fills |
| **EOD Flatten** | A position is closed by the 15:45 ET market-order sweep |
| **Connection Lost** | TWS / IB Gateway socket drops unexpectedly |
| **Connection Restored** | Reconnect loop succeeds |

Notifications are delivered via a background thread and never block the trading loop. The sender enforces Discord's 5-requests-per-2-seconds rate limit automatically.

### Setup

1. **Create a webhook in Discord**
   - Open your Discord server → *Server Settings → Integrations → Webhooks → New Webhook*
   - Choose the channel, copy the Webhook URL.

2. **Add the URL to your `.env` file**
   ```bash
   cp .env.example .env
   # then edit .env:
   DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/YOUR_ID/YOUR_TOKEN
   ```
   The `.env` file is git-ignored and never committed. The notifier also falls back to the shell environment variable `DISCORD_WEBHOOK_URL` if the file is absent.

3. **Disable notifications** — leave `DISCORD_WEBHOOK_URL` unset or empty. The system will log a warning and skip all Discord sends gracefully.

> **Dry-run mode** — when `--dry-run` is passed to `run_live.py`, Discord messages are logged to the console but never actually sent to Discord.

---

## Web UI

`ui/control_panel.py` is a Streamlit control panel that wraps the CLI tools in a browser interface. It is the recommended way to run backtests and explore results.

```bash
streamlit run ui/control_panel.py
# Opens at http://localhost:8501

# Verbose UI logging (writes to logs/ui.log at DEBUG level)
streamlit run ui/control_panel.py -- --log-level DEBUG

# Change UI port if 8501 is taken
streamlit run ui/control_panel.py --server.port 8503
```

The `--log-level` flag controls what the UI itself writes to `logs/ui.log` (process launches, runner state, errors).  It does **not** affect the log level of backtests or sweeps — those are configured per-run in their respective form fields.  The `--` separator before `--log-level` is required by Streamlit to distinguish script arguments from its own `--server.*` flags.

### Tabs

#### 🔁 Backtest
Form-based UI for `run_backtest.py`. Fields mirror all CLI arguments.

- **Simulation queue** — clicking "Run Backtest" while a simulation is already running adds it to a queue processed sequentially. The queue is shown below the form and items can be removed individually.
- **Stop button** — gracefully terminates the running subprocess (partial results may be written).
- **Live progress bars** — three bars updated in real time without page reload:
  - *Loading bar data* — feed count (SPY + 3 feeds × N tickers)
  - *Running simulation — month N/M* — overall simulation months progress
  - *Day X / Y* — day within the current simulation month
  - When **Split by calendar year** is ticked, a fourth **Total simulation** bar appears showing cumulative progress across all years (resets each year on the per-year bar; the total bar spans the full range).
- **Console output** — collapsible live stdout panel showing WARNING-level log messages alongside normal print output.

#### 🔬 Parameter Sweep
Form-based UI for `run_sweep.py` with the same field set. Runs 7 progressively stricter threshold configurations of the bullish confluence strategy back-to-back.

#### 📂 Log Browser
Browse, preview, and download all `.log`, `.tsv`, and `.txt` files from any output directory.

#### 📊 Analytics Dashboard
Launches `dashboard.py` as an embedded sub-app (port 8502) and iframes it into the tab. No separate terminal needed.

#### 📺 Live Trader
Start, monitor, and stop a live paper-trading session from the browser. Connects to TWS, displays warmup progress, open positions, and a live log tail. Uses the same `run_live.py` entry point.

#### 📈 Swing Trade Scanner
Scans daily bars for multi-day swing-trade chart patterns (cup-and-handle in v1). Read-only — reports candidate setups with entry / stop / target levels but never places orders. Supports a single as-of date or a date range, and exposes the detector's thresholds (rim proximity, handle tightness, cup depth, handle duration, EMA support) under an advanced expander. Uses `run_swing_scanner.py`.

---

## Running a Backtest

`run_backtest.py` runs any combination of the four strategies in simulation, replaying historical bars bar-by-bar.

```bash
# All four strategies, full 20-ticker universe
python run_backtest.py --start-date 20250101 --end-date 20250630

# Specific tickers, specific strategies
python run_backtest.py --start-date 20250101 --end-date 20250630 \
                       --symbols AAPL NVDA TSLA META MSFT \
                       --strategy confluence bearish

# Bullish strategies only
python run_backtest.py --start-date 20250101 --end-date 20250630 \
                       --strategy confluence bullish_consolidation

# Percentage-of-portfolio risk (0.5% of $100k = $500 per trade)
python run_backtest.py --start-date 20250101 --end-date 20250630 --risk-pct 0.5

# Split into calendar years (one sub-backtest per year, output in data/simulation-results/YYYY/)
python run_backtest.py --start-date 20230101 --end-date 20251231 --yearly

# Write output to a custom directory
python run_backtest.py --start-date 20250101 --end-date 20250630 --log-dir results/q1

# Verbose per-bar indicator output
python run_backtest.py --start-date 20250101 --end-date 20250228 \
                       --symbols AAPL --log-level DEBUG
```

**CLI arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--start-date` | 30 days ago | Backtest start date `YYYYMMDD` |
| `--end-date` | today | Backtest end date `YYYYMMDD` |
| `--symbols` | full universe | Space-separated list of tickers |
| `--max-tickers` | no limit | Cap the number of tickers processed |
| `--strategy` | all four | One or more of: `confluence`, `confluence_5m`, `bearish`, `bullish_consolidation`, `bearish_consolidation`, `CCS` |
| `--ccs-conf` | — | Path(s) to CCS JSON config file(s). Required when `--strategy CCS` |
| `--psize` | `100000` | Simulated portfolio starting value in dollars |
| `--risk` | `100` | Fixed dollar risk per trade |
| `--risk-pct` | — | Risk as % of portfolio (e.g. `0.5`). Overrides `--risk` |
| `--delay` | `60` | Minutes after 9:30 ET market open before entries are allowed |
| `--log-dir` | `data/simulation-results` | Directory for log files and trade journal |
| `--yearly` | off | Split date range into calendar years; each year's output goes to `<log-dir>/<year>/` |
| `--log-level` | `WARNING` | `DEBUG`, `INFO`, or `WARNING` |
| `--log-trading-decisions` | off | Write per-bar indicator values and layer pass/fail detail to a separate log file |

**Runtime notes:**
- IBKR enforces a 15-second pacing limit between historical data requests. The `BarCache` eliminates repeat fetches — only missing periods hit IBKR.
- The strategy pre-loads up to **310 days of daily history** before `start-date` to warm up SMA(200) and EMA(50).
- For date ranges longer than **60 days**, 15m bar requests are auto-split into 58-day chunks (IBKR limitation).

### Daily-bar visibility rule (look-ahead defence)

Daily bars are date-stamped at **naive-UTC midnight**, so `2024-01-03 00:00` is
the 2024-01-03 session. Converting that stamp to Eastern time yields
`2024-01-02 19:00 ET` — *the previous calendar day*. A flush gate that compares
that ET timestamp against the current intraday bar therefore delivers a
session's own daily bar (close, high and low included) before the session has
even opened.

The backtester gates daily flushing on the **session date** instead:

> An engine deciding a trade during session **D** can only see daily bars for
> sessions **≤ D-1**.

This applies to ticker daily bars, SPY daily bars (the market-bias gate) and
VIX daily bars (entry-context analytics) alike, in all three simulation paths
(`_backtest_ticker`, `simulate_from_bars`, `simulate_multi_ticker`). It matches
what live trading can see — today's daily bar does not exist until 16:00 ET.

Consequences worth knowing when reading results:
- A strategy's daily layer scores session D from the **D-1 close**. This is the
  correct information set, and it is what `LiveTrader` uses.
- The `TICKER_GAP_PCT` / `SPX_GAP_PCT` analytics columns read the entry
  session's **open** (public at 09:30 ET) against the prior session's close;
  every other context column is measured as of the prior close.
- Backtest numbers produced before 2026-08-09 for the confluence, consolidation,
  CCS and pattern-engine strategies are **not comparable** to current ones — the
  older runs contained this look-ahead.
- The invariant is pinned by `tests/unit/test_daily_lookahead.py`.

---

## Live Paper Trading

`run_live.py` connects to TWS, warms up all strategy engines from the bar cache, then runs the real-time trading loop until 15:45 ET (EOD auto-flatten) or Ctrl-C.

### How it works

1. **Warmup** — loads historical daily / 1H / 15m bars from the local `BarCache` for each ticker and replays them into all active strategy engines to fill indicator windows. Today's 15m bars are filtered against a single cutoff frozen at warmup start (the most recently closed RTH 15m boundary), and per-ticker IBKR fetches are retried when a just-closed bar hasn't been published yet — so starting the bot mid-session leaves every ticker's engine with the same pre-live state regardless of where it fell in the sequential loop. Progress is written to the dashboard state file in real time.
2. **Pre-market gate** — if the bot is launched before 09:30 ET, `LiveTrader.run()` parks on the stop-event until market open.  Downstream steps (tick subscription, partial-bar seeding, scheduler start) all run against the regular-trading-hours tape so a pre-market launch is behaviourally identical to a 09:30 launch.
3. **Subscribe** — opens a persistent `reqMktData` tick stream per symbol and routes ticks to a `TickBarBuilder` that aggregates them into 15m/5m bars.
4. **Partial-bar seed** — right before the scheduler starts (as close to the first boundary as possible), each ticker's `TickBarBuilder` is pre-populated with the in-progress bar fetched from IBKR so the first boundary emits a correct bar instead of discarding an incomplete one.
5. **Worker thread** — a single background thread drains the bar queue, calls all active strategy engines, and places orders when a signal fires.
6. **Bracket orders** — on signal: a marketable LMT entry order is sent, with attached stop-market (SL) and LMT (TP) child orders. Fill callbacks track when positions close.
7. **Short filter** — before placing a short entry, verifies shares available ≥ required × 1.5 and borrow fee ≤ 8% annualised. Skips and logs if the filter fails.
8. **EOD flatten** — at 15:45 ET a timer fires; all open brackets are cancelled and positions are closed with market orders.
9. **State writer** — a background thread writes `logs/live_state.json` every 3 seconds for the live dashboard.

```bash
# All strategies, all 12 default symbols, 0.5% risk
python run_live.py

# Bullish confluence only, custom symbol list
python run_live.py --strategy confluence --symbols TSLA NVDA AAPL MSFT

# Dry-run — signals logged, no real orders sent to IBKR
python run_live.py --dry-run

# Override port / client-id without editing config.yaml
python run_live.py --port 4001 --client-id 2

# Skip historical warmup (indicators cold — debug only)
python run_live.py --no-warmup --dry-run
```

**CLI arguments:**

| Argument | Default | Description |
|----------|---------|-------------|
| `--symbols` | 12-stock MAG-7+ list | Tickers to monitor |
| `--strategy` | all four | One or more of: `confluence`, `confluence_5m`, `bearish`, `bullish_consolidation`, `bearish_consolidation`, `CCS` |
| `--ccs-conf` | — | Path(s) to CCS JSON config file(s). Required when `--strategy CCS` |
| `--max-positions` | `4` | Maximum concurrent open positions |
| `--risk-pct` | `0.5` | Percent of account to risk per trade |
| `--account-size` | `100000` | Paper account size for position sizing |
| `--max-position-usd` | `100000` | Hard notional cap per position |
| `--dry-run` | off | Log signals but do NOT send orders to IBKR |
| `--port` | from `config.yaml` | IB Gateway API port override |
| `--client-id` | from `config.yaml` | IBKR client ID override |
| `--cache-dir` | `data/bar_cache` | Path to the bar-cache directory |
| `--no-warmup` | off | Skip historical warmup (debug only) |
| `--log-level` | `INFO` | `DEBUG`, `INFO`, or `WARNING` |
| `--log-trading-decisions` | off | Write per-bar indicator values and layer pass/fail detail to a separate log file |

> **Safety:** When `--port 4001` (live trading) is detected, a bold warning banner is printed. Paper trading uses port `4002` by default (IB Gateway).

### Default symbol universe

```
COIN  TSLA  SHOP  MSFT  AFRM
NVDA  AAPL  AMZN  NOW   CRWD
HOOD  GOOG
```

---

## Bar Data Cache

The system maintains a **local Parquet cache** of all historical bars fetched from IBKR at `data/bar_cache/` (configurable via `bar_cache_dir` in `config.yaml`).

Each ticker × timeframe × year is one Parquet file:

```
data/bar_cache/
  AAPL/
    15m/
      2024.parquet
      2025.parquet
    1h/
      2024.parquet
    daily/
      2024.parquet
```

- **Warm cache runs are instant** — no IBKR calls needed.
- **Incomplete periods** (current month/year) are always fetched live and never written to disk.
- **Pre-IPO periods** (IBKR returns 0 bars) are cached as empty files so they are never re-requested.
- Set `bar_cache_dir: null` in `config.yaml` to always fetch directly from IBKR.

| Scenario | 15-ticker, 1-year range | 15-ticker, 5-year range |
|----------|------------------------|------------------------|
| Cold cache | ~45 IBKR requests | ~225 IBKR requests |
| Warm cache | 0 — instant | 0 — instant |
| Extending by 1 year | 15 requests | 15 requests |

---

## Parameter Sweep

`run_sweep.py` runs **7 progressively stricter configurations** of the bullish strategy in a single session. Bar data is fetched once and reused across all 7 runs.

```bash
python run_sweep.py --start-date 20250101 --end-date 20250228
python run_sweep.py --start-date 20250101 --end-date 20250630 --symbols AAPL NVDA TSLA
python run_sweep.py --start-date 20250101 --end-date 20250228 --risk-pct 0.5
```

The 7 sweep steps and their layer thresholds:

| Step | Daily | 1H | 15m | SPY | Notes |
|------|-------|----|-----|-----|-------|
| 1 | ≥1 | ≥1 | ≥1 | ≥1 | Minimal filter — most trades |
| 2 | ≥2 | ≥2 | ≥2 | ≥2 | |
| 3 | ≥3 | ≥3 | ≥3 | ≥3 | |
| **4** | **≥4** | **≥4** | **≥4** | **≥3** | **Best balance (default for run_backtest.py)** |
| 5 | ≥5 | ≥5 | ≥5 | ≥3 | |
| 6 | ≥5 | ≥6 | ≥6 | ≥3 | |
| 7 | ≥5 | ≥6 | ≥7 | ≥3 | Strictest — fewest trades |

---

## Stock Scanner

A standalone intraday momentum scanner that screens the base ticker universe for bullish candidates. It connects to IBKR, fetches live market data for all tickers concurrently, then filters and scores them.

### When to Run

Run the scanner **~30 minutes after market open** (around 10:00 AM ET). At that point enough volume has accumulated for relative volume (RVOL) to be meaningful, and the opening auction noise has settled into a directional move — so % change and gap-up figures reflect genuine intraday momentum rather than pre-market spikes that fade at the open.

### How It Works

1. Subscribes to streaming market data for all tickers in `data/schemes/scanner/base_tickers.csv` (85 tickers by default).
2. Collects current price, previous close, open, today's volume, and 90-day average daily volume.
3. Filters tickers that satisfy **all three** criteria:
   - **Liquidity:** Average daily volume > 1M shares
   - **Activity** (at least one): Relative volume > 1.5x **or** today's volume > 30% of ADV
   - **Strength** (at least one): % change > +2.5% **or** gap up > +2%
4. Scores passing tickers: +2 for RVOL > 2x, +1 for RVOL > 1.5x; +2 for % change > 4%, +1 for > 2.5% (max score = 4).

### Usage

```bash
# CLI
python run_scanner.py

# With options
python run_scanner.py --timeout 20 --port 4002
```

Or use the **Scanner** tab in the web UI — click "Run Scanner", watch the progress bar, and view results directly in the dashboard.

### Output

| File | Contents |
|------|----------|
| `data/schemes/scanner/scanner_results/{ts}_filtered_results.csv` | Tickers that passed all filters (CSV) |
| `data/schemes/scanner/scanner_results/{ts}_scan.tsv` | Full scan data for all tickers (TSV) |
| `logs/scanner/{ts}_scan.log` | Scanner log file |

---

## Swing Trade Scanner

A separate **read-only** scanner that detects multi-day swing-trade chart patterns on daily bars. Does NOT place orders — it reports candidate setups with proposed entry / stop / target levels.

v1 detects one pattern: **cup-and-handle**. Pattern-detection logic lives in `src/patterns/` (each detector subclasses `PatternDetectorBase`) so the same code is reusable from the strategy engine — see [Pattern Engine](#pattern-engine) below.

The scanner accepts a configurable **bar timeframe** (`1d` / `1h` / `15m` / `5m`); cup-and-handle's bar-count thresholds (cup lookback, handle min/max, etc.) are interpreted in whatever timeframe is selected. Defaults are tuned for daily; on shorter timeframes you'll typically want to tighten the Advanced settings.

### Detection Logic

A valid cup-and-handle setup (as of a given date) requires:

- **Cup structure** — left rim, cup bottom, right rim located via pivot scan over the last `cup_lookback_bars` (default 120). Cup depth ≥ 8% of left rim; symmetric arms (≥ 15 bars each, within 2× of each other); right rim within 3% of left rim.
- **Handle** — 3–20 bars after the right rim; range / close < 4% (tightness); close-price regression slope ≤ 0 (no upward drift); last-3-day avg volume below cup avg (volume contraction).
- **Filters** — current close within the band `[left_rim × 0.97, left_rim]`; current close above the 20-day EMA.

When all conditions pass, the scanner emits a `SwingSetup` row with:

- Proposed **entry trigger** = break of prior 2-day high + $0.02
- **Stop loss** = min(handle low, current day low) − $0.02
- **TP1** = left rim (the "cup rim" target)
- **TP2** = left rim + (left rim − cup bottom)  *(measured-move target)*
- **Confidence score** (0–100, for sorting / filtering)

All thresholds live under `swing_scanner.cup_handle` in `config.yaml` and can be tightened or loosened without code changes. The 5 "GTFO" and intraday-confirmation elements from the spec (RVOL > 1.2 in first 90 min, gap-up detection) are intentionally out of scope for v1 — this scanner is an EOD pattern detector, not an intraday confirmation tool.

### Usage

```bash
# Single date (default: today)
python run_swing_scanner.py --tickers AAPL,MSFT,NVDA --as-of-date 2026-04-23

# Date range (one pass per trading day)
python run_swing_scanner.py --tickers AAPL,MSFT,NVDA \
                            --start-date 2026-01-01 --end-date 2026-04-23
```

Or use the **Swing Trade Scanner** tab in the web UI.

### Output

| File | Contents |
|------|----------|
| `data/schemes/swing_scanner/results/[<subfolder>/]setups_{date}_{ts}.tsv` | One row per detected setup, sorted by confidence desc |
| `data/schemes/swing_scanner/results/[<subfolder>/]{ts}_swing.log` | Scanner log file (lives next to the TSV from the same run) |
| `logs/swing_scanner_progress.json` | Progress JSON for UI polling |

The Swing Trade Scanner UI tab exposes an **Output subfolder** field — when set, both the TSV and the log file from that run land in `data/schemes/swing_scanner/results/<subfolder>/`. Slashes are allowed for nested subfolders. Useful for grouping runs (e.g. by ticker universe or threshold variant). The CLI accepts the same path via `--output-dir`. The "Latest Results" panel recurses into subfolders, so the most recent TSV anywhere under the results root is shown.

### Date-Range Mode

When `--start-date`/`--end-date` are passed, the scanner advances day-by-day through the requested window and records every cup-and-handle pattern that was forming on each trading day. Because the same pattern is typically detected on several consecutive days as the handle extends, results are **deduplicated** by `(ticker, left_rim_date, cup_bottom_date)` — these cup anchors stay fixed across consecutive-day detections while only the right rim drifts slightly.

For each distinct pattern, the output row reports:
- `as_of_date`: the **latest** day the pattern was still detected (so the entry / SL / TP levels reflect the most current bars)
- `first_seen_date`: the **earliest** day the pattern was detected (when the handle first became valid)

The lifespan `as_of_date − first_seen_date` shows how long the consolidation persisted before the run ended.

### Backtesting the Scanner

The same detectors that power the read-only scanner can also drive entry signals in the existing intraday backtester via the new **PatternEngine** strategy — see the next section. The scanner remains the right tool for "what setups would have formed in this window?"; PatternEngine is the right tool for "what would my P&L have been if I'd traded those setups?"

---

## Pattern Engine

`PatternEngine` is a config-driven strategy engine (mirroring the existing `CCSEngine`) that runs one or more chart-pattern detectors from `src/patterns/` and emits `EntrySignal`s on hits. It plugs into the standard `--strategy` CLI flag and competes with other engines on the same per-bar event loop.

This engine is built **iteratively**: v1's JSON config holds only pattern-detector specs. Future iterations will layer in entry filters, risk overrides, position-sizing rules, and execution constraints (today those live on `CCSEngine`).

### Config schema (v1)

```json
{
  "name": "swing_pattern_engine_v1",
  "direction": "long",
  "patterns": [
    {
      "type": "cup_and_handle",
      "timeframe": "1 day",
      "config": {
        "cup_lookback_bars": 120,
        "min_cup_depth_pct": 0.08,
        "rim_proximity_pct": 0.03,
        "handle_min_bars": 3,
        "handle_max_bars": 20,
        "handle_tightness_max": 0.04,
        "handle_slope_max": 0.0,
        "ema_support_period": 20
      }
    }
  ],
  "execution": { "cooldown_bars": 5 }
}
```

A reference file ships at [`data/schemes/pattern-configurations/example_cup_and_handle.json`](data/schemes/pattern-configurations/example_cup_and_handle.json). Each entry in `patterns` is a `(type, timeframe, config)` triple; the engine resolves `type` against the registry in `src/patterns/base.py` and instantiates one detector per entry. To add a new pattern, drop a file in `src/patterns/`, subclass `PatternDetectorBase`, decorate it with `@register_pattern`, and reference it by `name` in any engine config — no changes to the engine, scanner, or backtester are required.

### Signal-emission timing

Pattern detectors run on their declared timeframe (daily, 1H, 15m, or 5m). When a daily- or 1H-timeframe pattern matches, the engine parks the resulting `EntrySignal` and emits it on the next 15m / 5m tick — the earliest moment the backtester can act on it. Same-timeframe matches emit immediately on the same bar.

### Usage

```bash
python run_backtest.py --start-date 20240601 --end-date 20240930 \
                       --symbols AMZN META NVDA \
                       --strategy pattern_engine \
                       --pattern-conf data/schemes/pattern-configurations/example_cup_and_handle.json
```

Multiple `--pattern-conf` paths can be supplied to run several engines in parallel (one per config file per ticker, mirroring CCS's behavior).

---

## Analyzing Results

`analyze_trades.py` reads any `trades_*.tsv` file and produces a per-ticker analytics table plus an aggregate summary.

```bash
python analyze_trades.py data/simulation-results/trades_2026-03-20_23-20.tsv
python analyze_trades.py data/simulation-results/trades_2026-03-20_23-20.tsv --sort pnl
python analyze_trades.py data/simulation-results/trades_2026-03-20_23-20.tsv --sort pf
```

> `run_backtest.py` automatically runs the analytics and writes the TSV at the end of every backtest run.

---

## Dashboards

### Backtest Dashboard (`ui/backtest_dashboard.py`)

Interactive Streamlit app for post-backtest analysis. Load any `trades_*.tsv` file from the sidebar.

```bash
streamlit run ui/backtest_dashboard.py
# Or access it from the Analytics tab in ui/control_panel.py
```

**Charts:**
1. **Equity Curve** — cumulative % gain/loss relative to configured account size. Hover shows both % and dollar P&L.
2. **P&L by Ticker** — net P&L bar chart sorted best → worst.
3. **Cumulative P&L per Ticker** — one line per ticker on a shared timeline.
4. **Cumulative P&L per Strategy** — one line per strategy (`confluence`, `bearish`, `bullish_consolidation`, `bearish_consolidation`), colour-coded, legend shows net P&L per strategy.
5. **Intraday Entry Performance** — win/loss counts per 15-minute time bucket (dark theme), showing which entry windows are "golden" vs "toxic".

**Sidebar controls (cost & tax):**

| Control | Default | Description |
|---------|---------|-------------|
| Account size | $100,000 | Base capital for % return calculations |
| Commission per trade | $10 | $5 buy + $5 sell round-trip |
| Capital gains tax % | 25% | Applied to net positive gains per period |
| Tax period | Monthly | Monthly or Yearly grouping |

The **Expected Returns After Costs** section shows four metrics:
- **Gross P&L** — raw dollar + % of account
- **Commission** — total commissions at configured rate
- **Capital Gains Tax** — 25% on net-positive periods only (losing periods = $0 tax)
- **Net After Commission + Tax** — real take-home amount

### Live Session Dashboard (`ui/live_dashboard.py`)

Real-time Streamlit dashboard that reads `logs/live_state.json` (written every 3 seconds by the live trader to the `logs/` directory). Auto-refreshes every 3 seconds. Each section is a standalone component in `ui/components/`.

```bash
streamlit run ui/live_dashboard.py
```

**Layout (live phase):**

1. **Status bar** — bot status, IBKR connectivity, current market time
2. **System alerts** — any errors or warnings emitted by the live trader
3. **Account panel** — net liquidation value, buying power, cash balance
4. **Ticker table** — per-symbol price, status, and layer badges (green/red/grey for each of the 4 confluence layers); expandable rows show indicator detail
5. **Open Positions** — one row per open position with: Symbol, Direction, Qty, Entry price, Current price, Unrealised P&L ($, %), Stop-Loss, Take-Profit, Risk-Reward ratio, Entry time, Bars in trade
6. **Completed Trades** — one row per closed round-trip for the current session, newest first, with: Symbol, Direction, Pattern, Qty, Entry price & time, Exit price & time, Exit reason (`SL Hit` / `TP Hit` / `EOD`), Realised P&L ($, %)
7. **Footer** — strategy name, session start time, last state-file update

**Warmup phase:** while the live trader is loading historical bars a dedicated progress screen is shown (progress bar, current ticker, completed-ticker badges, SPY bar count). The full dashboard appears automatically once warmup finishes.

---

## Trading Strategies

All four strategies share the same day-trading framework: multi-timeframe confluence evaluated at every 15-minute bar, with a fixed 1:3 risk-reward, 5-bar cooldown, and force-close at 15:45 ET. They run in parallel and compete for the shared portfolio's 4-position slot budget.

**Strategy selection** — use the `--strategy` flag (CLI or web UI):

| Name | Direction | Notes |
|------|-----------|-------|
| `confluence` | Long only | Extreme Bullish Confluence (15m trigger) |
| `bearish` | Short only | Extreme Bearish Confluence (15m trigger) |
| `bullish_consolidation` | Long only | Higher Lows Consolidation Breakout |
| `bearish_consolidation` | Short only | Lower Highs Consolidation Breakdown |
| `confluence_5m` | Long only | Bullish Confluence with 5m trigger instead of 15m |
| `CCS` | Long only | Conviction Cascade Strategy; config-driven 5m engine; requires `--ccs-conf` |

When `--strategy all` is used, the four hardcoded strategies run in parallel. `confluence_5m` and `CCS` must be selected explicitly.

> **Short-entry filter** (applies to `bearish` and `bearish_consolidation`): before placing any short, the system verifies that shares available ≥ required × 1.5 **and** annualised borrow fee ≤ 8%. Signals failing this check are logged and skipped.

---

<details>
<summary><b>Strategy 1 — Extreme Bullish Confluence (<code>confluence</code>)</b></summary>


An entry signal requires bullish agreement across all four layers.

#### Layer 1 — Daily Bias (≥4 of 5 must pass)

| # | Condition | Purpose |
|---|-----------|---------|
| ① | `close > SMA(200)` | Long-term uptrend |
| ② | `EMA(50)` rising today vs. yesterday | Intermediate trend accelerating |
| ③ | `RSI(14) > 50` | Daily momentum positive |
| ④ | `MACD histogram > 0` | Daily momentum accelerating |
| ⑤ | `OBV[-1] > OBV[-4]` (3-bar trend) | Institutional accumulation |

#### Layer 2 — 1-Hour Confirmation (≥4 of 6 must pass)

| # | Condition | Purpose |
|---|-----------|---------|
| ① | `close > EMA(50)` | Price above intermediate trend |
| ② | `40 ≤ RSI(14) ≤ 60` | Healthy pullback, not exhausted |
| ③ | `MACD histogram > 0` | Hourly momentum positive |
| ④ | `EMA(10) > EMA(21)` | Short-term bullish alignment |
| ⑤ | `close > open` | 1H bar is bullish |
| ⑥ | `volume > 1.5 × 20-bar SMA` | Above-average participation |

#### Layer 3 — 15-Minute Entry Trigger (≥4 of 7 must pass)

| # | Condition | Purpose |
|---|-----------|---------|
| ① | `close > EMA(10)` | Above fast trend line |
| ② | `close > EMA(21)` | Above slow trend line |
| ③ | `45 ≤ RSI(14) ≤ 70` | Positive momentum, not overbought |
| ④ | `MACD histogram > 0` | 15m momentum bullish |
| ⑤ | `volume > 1.2 × 20-bar SMA` | Above-average trigger volume |
| ⑥ | `close > open` | Trigger bar is bullish |
| ⑦ | `close > max(high of last 5 bars)` | Breakout above consolidation |

#### Layer 4 — SPY Daily Filter (all 3 must pass)

| # | Condition |
|---|-----------|
| ① | `SPY close > SPY EMA(50)` |
| ② | `SPY RSI(14) > 50` |
| ③ | `SPY MACD histogram > 0` |

#### Trade Parameters

| Parameter | Value |
|-----------|-------|
| **Entry price** | Close of trigger bar + **$0.02** slippage |
| **Stop-loss** | `max(entry − ATR(14), lowest low of last 20 bars, 1H EMA(50) − 0.3×ATR)` |
| **Take-profit** | `entry + 3.0 × (entry − stop_loss)` — fixed 1:3 R:R |
| **Cooldown** | 5 bars (75 min) after any signal on the same ticker |
| **No-entry cutoff** | No new entries at or after **15:30 ET** |
| **EOD close** | All open positions force-closed at the **15:45 ET bar** |

---

</details>

<details>
<summary><b>Strategy 2 — Extreme Bearish Confluence (<code>bearish</code>)</b></summary>


The symmetric counterpart to Strategy 1. Requires bearish agreement across the same four layers.

#### Layer 1 — Daily Bias (≥4 of 5 must pass)

| # | Condition | Purpose |
|---|-----------|---------|
| ① | `close < SMA(200)` | Long-term downtrend |
| ② | `EMA(50)` declining today vs. yesterday | Intermediate trend deteriorating |
| ③ | `RSI(14) < 50` | Daily momentum negative |
| ④ | `MACD histogram < 0` | Daily momentum decelerating |
| ⑤ | `OBV[-1] < OBV[-4]` (3-bar trend) | Institutional distribution |

#### Layer 2 — 1-Hour Confirmation (≥4 of 6 must pass)

| # | Condition | Purpose |
|---|-----------|---------|
| ① | `close < EMA(50)` | Price below intermediate trend |
| ② | `40 ≤ RSI(14) ≤ 60` | Healthy bounce, not deeply oversold |
| ③ | `MACD histogram < 0` | Hourly momentum negative |
| ④ | `EMA(10) < EMA(21)` | Short-term bearish alignment |
| ⑤ | `close < open` | 1H bar is bearish |
| ⑥ | `volume > 1.5 × 20-bar SMA` | Above-average participation |

#### Layer 3 — 15-Minute Entry Trigger (≥4 of 7 must pass)

| # | Condition | Purpose |
|---|-----------|---------|
| ① | `close < EMA(10)` | Below fast trend line |
| ② | `close < EMA(21)` | Below slow trend line |
| ③ | `30 ≤ RSI(14) ≤ 55` | Negative momentum, not deeply oversold |
| ④ | `MACD histogram < 0` | 15m momentum bearish |
| ⑤ | `volume > 1.2 × 20-bar SMA` | Above-average trigger volume |
| ⑥ | `close < open` | Trigger bar is bearish |
| ⑦ | `close < min(low of last 5 bars)` | Breakdown below consolidation |

#### Layer 4 — SPY Daily Filter (all 3 must pass)

| # | Condition |
|---|-----------|
| ① | `SPY close < SPY EMA(50)` |
| ② | `SPY RSI(14) < 50` |
| ③ | `SPY MACD histogram < 0` |

#### Trade Parameters

| Parameter | Value |
|-----------|-------|
| **Entry price** | Close of trigger bar − **$0.02** slippage |
| **Stop-loss** | `min(entry + ATR(14), highest high of last 20 bars, 1H EMA(50) + 0.3×ATR)` |
| **Take-profit** | `entry − 3.0 × (stop_loss − entry)` — fixed 1:3 R:R |
| **Cooldown** | 5 bars (75 min) after any signal on the same ticker |
| **No-entry cutoff** | No new entries at or after **15:30 ET** |
| **EOD close** | All open positions force-covered at the **15:45 ET bar** |

---

</details>

<details>
<summary><b>Strategy 3 — Higher Lows Consolidation Breakout (<code>bullish_consolidation</code>)</b></summary>


Identifies stocks in a sideways consolidation that are forming higher lows (bullish pressure building beneath the surface), then enters on a breakout above the consolidation range.

#### Layer 1 — Daily Bias (all required)

| Condition | Purpose |
|-----------|---------|
| `close > EMA(50) > SMA(200)` | Macro uptrend intact |
| `RSI(14) > 50` | Daily momentum positive |
| `MACD histogram > 0` | Daily momentum building |
| Higher lows pattern on daily highs | Long-term compression |
| `ADX(14) < 35` | Not already in a strong trend (room to break out) |

#### Layer 2 — 1-Hour Confirmation (all required)

| Condition | Purpose |
|-----------|---------|
| BB tight (`BBW < threshold`) or `ADX < 25` | Confirmed consolidation on 1H |
| Higher lows pattern on 1H highs | Building pressure on intermediate timeframe |
| `close > EMA(50)` | Still above intermediate trend |
| `35 ≤ RSI(14) ≤ 55` | Neutral range — not exhausted |
| MACD negative or turning up | Momentum about to pivot bullish |
| Subdued volume | Energy coiling before breakout |

#### Layer 3 — 15-Minute Entry Trigger (≥4 of 7 must pass)

| Condition | Purpose |
|-----------|---------|
| `close > max(high of last 10 bars)` | Breakout above consolidation high |
| `volume > 1.8 × 20-bar SMA` | Strong breakout confirmation |
| `close > open` (bullish bar) | Trigger bar closes strong |
| `RSI(14) > 45` and rising | Momentum turning up |
| `MACD histogram > 0` and expanding | 15m momentum confirmed |
| `close > BBU` | Price above upper Bollinger Band |
| Higher lows on 15m | Pattern consistent to trigger timeframe |

#### Layer 4 — SPY Daily Filter (≥2 of 3 must pass)

| Condition |
|-----------|
| `SPY close > SPY EMA(50)` |
| `SPY RSI(14) > 50` |
| `SPY MACD histogram > 0` |

#### Trade Parameters

| Parameter | Value |
|-----------|-------|
| **Entry price** | Close of trigger bar + **$0.02** slippage |
| **Stop-loss** | Tightest valid stop: `max()` of candidates below entry (last swing lows) |
| **Take-profit** | `entry + 3.0 × (entry − stop_loss)` — fixed 1:3 R:R |

---

</details>

<details>
<summary><b>Strategy 4 — Lower Highs Consolidation Breakdown (<code>bearish_consolidation</code>)</b></summary>


The symmetric mirror of Strategy 3. Identifies stocks forming lower highs within a consolidation, then enters on a breakdown below the consolidation range.

#### Layer 1 — Daily Bias (all required)

| Condition | Purpose |
|-----------|---------|
| `close < EMA(50) < SMA(200)` | Macro downtrend intact |
| `RSI(14) < 50` | Daily momentum negative |
| `MACD histogram < 0` | Daily momentum deteriorating |
| Lower highs pattern on daily highs | Long-term distribution |
| `ADX(14) < 35` | Not in a runaway trend (room to break down) |

#### Layer 2 — 1-Hour Confirmation (all required)

| Condition | Purpose |
|-----------|---------|
| BB tight or `ADX < 25` | Confirmed consolidation on 1H |
| Lower highs on 1H highs | Distributional pressure building |
| `close < EMA(50)` | Below intermediate trend |
| `35 ≤ RSI(14) ≤ 55` | Neutral range — not oversold yet |
| MACD positive or turning down | Momentum about to pivot bearish |
| Subdued volume | Energy coiling before breakdown |

#### Layer 3 — 15-Minute Entry Trigger (≥4 of 7 must pass)

| Condition | Purpose |
|-----------|---------|
| `close < min(low of last 10 bars)` | Breakdown below consolidation low |
| `volume > 1.8 × 20-bar SMA` | Strong breakdown confirmation |
| `close < open` (bearish bar) | Trigger bar closes weak |
| `RSI(14) < 45` and falling | Momentum turning down |
| `MACD histogram < 0` and expanding | 15m momentum confirmed |
| `close < BBL` | Price below lower Bollinger Band |
| Lower highs on 15m | Pattern consistent to trigger timeframe |

#### Layer 4 — SPY Daily Filter (≥2 of 3 must pass)

| Condition |
|-----------|
| `SPY close < SPY EMA(50)` |
| `SPY RSI(14) < 50` |
| `SPY MACD histogram < 0` |

#### Trade Parameters

| Parameter | Value |
|-----------|-------|
| **Entry price** | Close of trigger bar − **$0.02** slippage |
| **Stop-loss** | Tightest valid stop: `min()` of candidates above entry (last swing highs) |
| **Take-profit** | `entry − 3.0 × (stop_loss − entry)` — fixed 1:3 R:R |

---

</details>

<details>
<summary><b>Strategy 5 — Extreme Bullish Confluence 5m Trigger (<code>confluence_5m</code>)</b></summary>


Identical to Strategy 1 (Extreme Bullish Confluence) in every respect except the final trigger layer, which fires on a **5-minute** bar instead of a 15-minute bar. Layers 1–3 (daily bias, SPY filter, 1H confirmation) and all trade parameter rules are unchanged.

Use this variant when you want faster intraday entries without changing the higher-timeframe filters.

```bash
python run_backtest.py --strategy confluence_5m --start-date 20250101 --end-date 20250630
```

---

</details>

<details>
<summary><b>Strategy 6 — Conviction Cascade Strategy (<code>CCS</code>)</b></summary>


A fully config-driven strategy engine that evaluates a **6-layer cascade on every closed 5-minute bar**. CCS uses a four-timeframe architecture — Daily / 1H / 15m / 5m — where 15m bars feed the momentum-setup layers and 5m is the precision trigger.

#### Key features

- **Session VWAP** — maintained internally per session (resets at 9:30 ET). A `vwap_compare` condition type is available alongside the standard condition types.
- **Emergency exit** — when a 1H bar closes below a configured EMA threshold (default: 21 EMA), the engine raises an `is_emergency_exit` flag and the Backtester force-closes the open position immediately.
- **Per-config sweep** — multiple `--ccs-conf` paths create independent CCSEngine instances (one per config per ticker).

#### Condition types

| Type | Description |
|------|-------------|
| `indicator_compare` | `lhs_indicator` op `rhs_indicator_or_scalar` |
| `indicator_delta` | indicator at offset A op indicator at offset B |
| `indicator_range` | min ≤ indicator ≤ max |
| `indicator_compare_offset` | indicator[-n] op indicator[-m] |
| `retracement_range` | Fib retracement % within [min, max] |
| `structure_higher_low` | current low > min(lows over lookback) |
| `volume_trend` | linear regression slope of volume over lookback |
| `bar_count_range` | bars since last swing high within [min, max] |
| `price_compare_lookback` | close op max/min(high/low over lookback) |
| `vwap_compare` | Price vs session VWAP (`close` op `vwap`) |

#### CLI usage

```bash
# Single config
python run_backtest.py --strategy CCS \
    --ccs-conf data/schemes/CCS-configurations/ccs_baseline_config.json \
    --symbols AAPL NVDA TSLA --start-date 20240101 --end-date 20241231

# Multi-config sweep
python run_backtest.py --strategy CCS \
    --ccs-conf config_a.json config_b.json \
    --start-date 20240101 --end-date 20241231
```

---

</details>

## Position Sizing & Risk Rules

All strategies share the same sizing logic:

```
risk_per_share  = |entry_price − stop_loss|

# Skip the trade if stop is too tight
if risk_per_share < $0.20: skip

# Size to target exactly risk_dollars risk
shares = floor(risk_dollars / risk_per_share)

# Cap to max notional per position
shares = min(shares, floor(max_position_usd / entry_price))
```

Portfolio-level constraints:

| Rule | Backtest default | Live default |
|------|-----------------|--------------|
| Max concurrent open positions | 4 | 4 (configurable) |
| Max notional per position | $80,000 | $100,000 (configurable) |
| Min stop distance | $0.20 per share | $0.20 per share |
| Risk per trade | $100 fixed or % of portfolio | 0.5% of account |
| Portfolio / account size | $100,000 | $100,000 (configurable) |

---

## Output & Logs

<details>
<summary><b>Log &amp; output file formats</b></summary>

### Timestamp Conventions

All bar/indicator/signal/trade logs follow a deliberate split between the **data layer** (bar open time, IBKR convention) and the **decision/trade layer** (bar close time, matches "the moment the signal fired"). Both live and backtest follow these rules identically.

| Source | Timestamp meaning | Timezone | Example |
|---|---|---|---|
| `Bar.timestamp` (model & BarCache Parquet) | Bar **open** time | naive UTC | 15:15 UTC = 11:15 ET bar (11:15–11:30) |
| `BAR_15M` / `BAR_1H` / `BAR_5M` in `trading_decisions_*.log` | Bar **open** time | ET | `BAR_15M ... T11:30` = the 11:30–11:45 candle |
| `BAR_DAILY` / `BAR_SPY_DAILY` in `trading_decisions_*.log` | Session date | — | `BAR_DAILY ... 2026-04-20` |
| `SIGNAL`, layer-evaluation, `NO_SIGNAL` lines | Bar **close** time | ET | `SIGNAL ... T11:30` = fired when the 11:15–11:30 bar closed |
| `trades_*.tsv` ENTRY (backtest) | Bar **close** time | ET | `2026-04-20 11:30:00` |
| `trades_*.tsv` ENTRY (live) | Wall-clock at order placement | ET | `2026-04-20 11:30:02` (0–3s after bar close) |
| `live_YYYYMMDD_HHMMSS.log` (Python logging) | Wall-clock | local TZ of host | — |

**Why the split?** `Bar.timestamp` follows IBKR's `reqHistoricalData` output (open time), so BarCache can round-trip cleanly against the broker. But a *signal* conceptually happens at the moment the bar **closes**, so SIGNAL/layer lines and backtest trade rows are stamped by close time — more intuitive when reading logs and matches most charting platforms.

**Correlating a SIGNAL with its trigger bar:** A 15m `SIGNAL ... T11:30` is triggered by the bar logged as `BAR_15M ... T11:15` (15 min earlier = that bar's open time). Same pattern for 5m (subtract 5) and 1h (subtract 60).

**Live vs backtest trade diffing:** A naive string-compare of ENTRY timestamps across live and backtest will never match (live = placement wall-clock, backtest = bar close). Floor the live timestamp to the 15m boundary before comparing.

### Trade Journal (`trades_*.tsv`)

One row per trade event. All timestamps are in **US Eastern Time (ET)**:

```
TIMESTAMP              TICKER  ACTION   PRICE    SL       TP       SHARES  PNL              NOTES
2025-01-03 12:45 ET    NVDA    ENTRY    144.67   143.70   147.51   105     -                confluence
2025-01-06 09:30 ET    NVDA    TP_HIT   148.59   -        -        105     +413.70 (+2.72%) confluence
2025-01-03 14:00 ET    TSLA    ENTRY    387.50   390.20   381.30   52      -                bearish
2025-01-03 15:45 ET    TSLA    EOD      382.10   -        -        52      +281.80 (+0.73%) bearish
```

The `NOTES` column carries the strategy name on both ENTRY and exit rows, enabling per-strategy analytics in the backtest dashboard.

**Trade actions:**

| Action | Meaning |
|--------|---------|
| `ENTRY` | Position opened |
| `TP_HIT` | Take-profit reached |
| `SL_HIT` | Stop-loss triggered |
| `EOD` | Force-closed at 15:45 ET (intraday rule) |
| `EXPIRED` | Still open at end of backtest period — no P&L |
| `DAY_PNL` | Daily aggregate row |
| `TOTAL_PNL` | Final summary row |

### Live Session Log (`live_YYYYMMDD_HHMMSS.log`)

Full Python logging output written to `logs/` during live sessions. Mirrors the console. All ibapi internal loggers are suppressed to `WARNING` so the log stays clean. Use `--log-level DEBUG` for detailed per-bar diagnostics.

### Analytics File (`trades_*_analytics.tsv`)

Generated by `analyze_trades.py`. Clean TSV with no ANSI codes, ready for Google Sheets:

```
TICKER  TRADES  WIN  LOSS  WIN%   GROSS_PROFIT  GROSS_LOSS   NET_PNL  NET_AFTER_COMM  PROFIT_FACTOR  AVG_POSITION  MAX_POSITION
HOOD    130     49   81    37.7%  17417.57      -9942.45     7475.12  6175.12         1.75           11221         19126
...
```

### Live Dashboard State (`live_state.json`)

Written atomically every 3 seconds by the live trader. Contains phase (`warmup` or `live`), account summary, open positions, per-ticker strategy scores, and the last 200 log lines. Read by `ui/live_dashboard.py`.

### Trading Decisions Log (`trading_decisions_*.log`) — optional

Activated with `--log-trading-decisions` (available in both `run_backtest.py` and `run_live.py`). Writes a pipe-delimited line per layer evaluation per bar, showing every indicator value and the pass/fail result of each condition. Useful for debugging why a signal fired (or didn't). Format:

```
2025-01-15T10:30 | ticker=AAPL engine=StrategyEngine layer=daily | score=5/5 need=5 PASS | close=148.50 SMA200=142.30 ... | aboveSMA200=T ...
2025-01-15T10:30 | ticker=AAPL engine=StrategyEngine | SIGNAL entry=148.52 SL=147.10 TP=152.78 RR=1:3.00
```

### Simulation Progress (`logs/sim_progress.json`) — live session

Written by `ProgressReporter` during backtests launched from the web UI. Contains phase, current step, fraction complete, and day-within-month detail. Polled every ~0.8 s by `ui/control_panel.py` to drive the live progress bars. Automatically cleared at the start of each new simulation.

---

</details>

## Test Suite

```bash
# Default — unit + AAPL regression (fast, no external dependencies)
pytest

# Slow CLI regression — full-year 2023, 12 symbols (requires bar cache)
pytest -m slow

# Everything
pytest -m "slow or not slow"

# Specific test
pytest tests/unit/test_position_management.py -v
```

| Layer | Marker | Speed | Requirement |
|-------|--------|-------|-------------|
| Unit | *(none)* | < 5 s | None |
| Regression (AAPL fixture) | *(none)* | < 5 s | JSON fixtures generated once via IBKR |
| Regression (slow CLI) | `slow` | several minutes | Bar cache on disk |

**Unit test coverage:**

| File | Tests | What it covers |
|------|-------|----------------|
| `test_models.py` | 6 | `BacktestResult` profit factor, win rate; `Trade` risk/reward/is_open |
| `test_position_management.py` | 10 | SL/TP resolution, 15:30 no-entry gate, 15:45 EOD close, min rps filter, max 4 concurrent, sizing |
| `test_bar_feed.py` | 6 | RTH pre/post-market filter, IBKR duration string construction |
| `test_trade_logger.py` | 4 | TSV header format, UTC→ET conversion, P&L formatting, EXPIRED exclusion |
| `test_tick_bar_builder.py` | — | Real-time tick → 15m bar aggregation |
| `test_ibkr_connector_fill_callbacks.py` | — | `orderStatus()` fill-callback routing for bracket child orders (SL/TP) |

**Regression tests:**

| File | Marker | What it covers |
|------|--------|----------------|
| `test_backtest_regression.py` | *(none)* | AAPL fixture replay — deterministic signal/trade counts |
| `test_mag7_2023_confluence_regression.py` | `slow` | Full-year 2023, 12 symbols — confirms exact trade/P&L totals against a TSV fixture |

**AAPL regression fixture** — replays a fixed bar snapshot and asserts deterministic results. Generate once:

```bash
# Requires TWS running
python tests/regression/fixtures/generate_fixtures.py
```

---

## Tech Stack

| Component | Library |
|-----------|---------|
| IBKR connectivity | `ibapi` (official TWS API) |
| Data manipulation | `pandas`, `numpy` |
| Technical indicators | `pandas-ta 0.4.x` (requires Python ≥ 3.12) |
| Configuration | `PyYAML` |
| Web UI & dashboards | `streamlit`, `plotly` |
| Testing | `pytest` |
| Python version | 3.12+ |
