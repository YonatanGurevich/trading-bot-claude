"""
ui.py — Streamlit web UI for the IBKR Trading Bot.

Provides a browser-based control panel with four tabs:

  1. Backtest      — Form UI for run_backtest.py with queue, stop, and live output.
  2. Sweep         — Form UI for run_sweep.py with live output.
  3. Log Browser   — Browse, preview, and download files from any log directory.
  4. Analytics     — Launch ui/backtest_dashboard.py as an embedded sub-app (port 8502).

Architecture — simulation queue:
  Backtests run in a background thread via SimulationRunner (@st.cache_resource
  singleton).  The Streamlit main thread polls the runner state on every rerun
  and auto-reruns every ~0.8 s while a simulation is active so the output
  display stays current.  Multiple runs queued before the current one finishes
  are executed sequentially; each item can be removed from the queue.

Launch with:
    streamlit run ui.py
    streamlit run ui.py --server.port 8503   # if 8501 is taken
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import json

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# Ensure the project root is on sys.path so that `src.*` and `ui.*` imports
# work regardless of which directory Streamlit was launched from.
_PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

# Dashboard rendering helpers — imported here so the live tab can inline-render
# the same widgets that `streamlit run ui/live_dashboard.py` shows standalone.
# live_dashboard.py's module-level set_page_config is guarded by __name__ == "__main__"
# so importing it here is safe.
from ui import live_dashboard as _dash


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

_ALL_STRATEGIES: List[str] = [
    "confluence",
    "confluence_5m",
    "bearish",
    "bullish_consolidation",
    "bearish_consolidation",
    "CCS",
    "pattern_engine",
    "dummy",
]

_STRATEGY_LABELS: Dict[str, str] = {
    "confluence":            "Extreme Bullish Confluence  (long)",
    "confluence_5m":         "Confluence 5m  (long, 5-min trigger)",
    "bearish":               "Extreme Bearish Confluence  (short)",
    "bullish_consolidation": "Higher Lows Consolidation Breakout  (long)",
    "bearish_consolidation": "Lower Highs Consolidation Breakdown  (short)",
    "CCS":                   "Conviction Cascade  (long, 5-min trigger)",
    "pattern_engine":        "Pattern Engine  (config-driven, chart patterns)",
    "dummy":                 "🧪 Always Buy  (test only)",
}

_DEFAULT_TICKERS: str = "AAPL NVDA TSLA MSFT AMZN GOOG META COIN SHOP CRWD"
_DASHBOARD_PORT:  int = 8502

# Absolute path to the project root (ui/ is one level below the project root).
_ROOT: Path = Path(__file__).parent.parent.resolve()

# Fixed path for the live progress JSON written by ProgressReporter.
# One file is enough because only one simulation runs at a time.
_PROGRESS_FILE: Path = _ROOT / "logs" / "sim_progress.json"

# Default directory for backtest / sweep output (log files, trade journals).
_SIM_RESULTS_DIR: Path = _ROOT / "data" / "simulation-results"

# CCS configuration directory.
_CCS_CONF_DIR: Path = _ROOT / "data" / "schemes" / "CCS-configurations"

# Pattern Engine configuration directory.
_PATTERN_CONF_DIR: Path = _ROOT / "data" / "schemes" / "pattern-configurations"

# State JSON written by LiveTrader every 3 seconds; read by the live tab.
_LIVE_STATE_FILE: Path = _ROOT / "logs" / "live_state.json"

# Scanner progress JSON and results directory.
_SCANNER_PROGRESS_FILE: Path = _ROOT / "logs" / "scanner" / "scanner_progress.json"
_SCANNER_RESULTS_DIR:   Path = _ROOT / "data" / "schemes" / "scanner" / "scanner_results"

# Swing-trade scanner progress JSON and results directory.
_SWING_SCANNER_PROGRESS_FILE: Path = _ROOT / "logs" / "swing_scanner_progress.json"
_SWING_SCANNER_RESULTS_DIR:   Path = _ROOT / "data" / "schemes" / "swing_scanner" / "results"

_PHASE_LABELS: Dict[str, str] = {
    "loading":    "Loading bar data",
    "simulating": "Running simulation",
}

# UI log file — one persistent file so you can tail -f it while the UI runs.
_UI_LOG_FILE: Path = _ROOT / "logs" / "ui.log"


def _progress_bar(value: float) -> None:
    """
    Render a progress bar, but replace a completed (≥ 99%) bar with a static
    caption instead of calling st.progress(1.0).

    Rationale: Streamlit's progress component plays a "fill complete" CSS
    animation every time it receives a fresh render at 100%.  The subprocess
    keeps running for several seconds after the last bar is processed (writing
    journals, logging the summary, disconnecting from IBKR), so the UI auto-
    reruns multiple times with pct=1.0 still in the progress file, causing
    a repeated bright-flash → fade cycle.  Substituting a plain caption at
    100% eliminates the animation entirely.
    """
    clamped = min(max(float(value), 0.0), 1.0)
    if clamped >= 0.99:
        # Render nothing — st.caption is grey and re-triggers on every auto-rerun.
        # A silent no-op at completion is the cleanest way to avoid any flash.
        return
    st.progress(clamped)


def _parse_ui_log_level() -> int:
    """
    Extract ``--log-level`` from sys.argv without conflicting with Streamlit's
    own argument parser.  ``parse_known_args`` silently ignores every flag that
    is not declared here, so Streamlit's ``--server.*`` flags pass through
    untouched.

    Returns the corresponding ``logging.*`` integer (default: ``logging.INFO``).
    """
    import argparse as _ap
    _p = _ap.ArgumentParser(add_help=False)
    _p.add_argument(
        "--log-level",
        choices = ["DEBUG", "INFO", "WARNING"],
        default = "INFO",
    )
    _ns, _ = _p.parse_known_args()
    return getattr(logging, _ns.log_level)


def _setup_ui_logger(level: int = logging.INFO) -> logging.Logger:
    """
    Return a module-level logger that writes to logs/ui.log at *level*.

    Called once at module load time.  Safe to call again (returns the same
    logger because getLogger is idempotent and we check handler count).
    """
    _UI_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    _logger = logging.getLogger("ui")
    if not _logger.handlers:
        _handler = logging.FileHandler(_UI_LOG_FILE, encoding="utf-8")
        _handler.setFormatter(
            logging.Formatter(
                fmt     = "%(asctime)s  %(levelname)-8s  %(message)s",
                datefmt = "%Y-%m-%d %H:%M:%S",
            )
        )
        _logger.addHandler(_handler)
        _logger.propagate = False
    # Always (re-)apply the level — covers the case where Streamlit hot-reloads
    # the module after the logger already exists.
    _logger.setLevel(level)
    return _logger


_ui_log: logging.Logger = _setup_ui_logger(_parse_ui_log_level())


# ─────────────────────────────────────────────────────────────────────────────
# SimulationRunner — background thread pool for sequential run queue
# ─────────────────────────────────────────────────────────────────────────────

class SimulationRunner:
    """
    Thread-safe queue runner for backtest / sweep subprocesses.

    One instance is shared across all Streamlit reruns via @st.cache_resource.
    A background thread drains the queue sequentially; the Streamlit main
    thread only reads state and calls enqueue() / stop() / remove().

    State fields (read from the main thread):
        running        — True while a subprocess is active.
        current_label  — Human-readable label for the running item.
        lines          — Accumulated stdout lines for the running item.
        rc             — Exit code of the most recently completed run (None if
                         nothing has finished yet or a run is active).
        queue          — List of pending items: [{"cmd": [...], "label": str}].
    """

    def __init__(self) -> None:
        self._lock:         threading.Lock            = threading.Lock()
        self.queue:         List[Dict]                = []
        self.current_label: str                       = ""
        self.lines:         List[str]                 = []
        self.running:       bool                      = False
        self.rc:            Optional[int]             = None
        self._proc:         Optional[subprocess.Popen] = None
        self._thread:       Optional[threading.Thread] = None

    # ── Public API ────────────────────────────────────────────────────────────

    def enqueue(self, cmd: List[str], label: str) -> None:
        """
        Add *cmd* to the queue.  Starts processing immediately if idle.

        Args:
            cmd:   Full command list passed to subprocess.Popen.
            label: Human-readable description shown in the queue / status bar.
        """
        _ui_log.info(f"[runner] ENQUEUE  label={label!r}  running={self.running}")
        with self._lock:
            self.queue.append({"cmd": cmd, "label": label})
        if not self.running:
            self._start_next()

    def stop(self) -> None:
        """
        Send SIGTERM to the running subprocess.

        run_backtest.py catches this as KeyboardInterrupt, disconnects IBKR,
        and writes any partial results before exiting — a clean shutdown.
        """
        with self._lock:
            proc = self._proc
        if proc is not None:
            proc.terminate()

    def remove(self, idx: int) -> None:
        """Remove the item at queue index *idx* (0-based, pending items only)."""
        with self._lock:
            if 0 <= idx < len(self.queue):
                self.queue.pop(idx)

    # ── Internal ──────────────────────────────────────────────────────────────

    def _start_next(self) -> None:
        """Pop the first queued item and launch it in a daemon thread."""
        with self._lock:
            if not self.queue:
                return
            item = self.queue.pop(0)

        self.current_label = item["label"]
        self.lines         = []
        self.rc            = None
        self.running       = True

        self._thread = threading.Thread(
            target  = self._worker,
            args    = (item,),
            daemon  = True,   # thread dies with the process if Streamlit exits
        )
        self._thread.start()

    def _worker(self, item: Dict) -> None:
        """Run subprocess, stream its output into self.lines, then start next."""
        _ui_log.info(f"[runner] START  label={item['label']!r}")
        _ui_log.info(f"[runner] CMD    {' '.join(item['cmd'])}")

        # Clear any stale progress from the previous run so the UI
        # doesn't briefly show the old phase before the new one starts.
        try:
            if _PROGRESS_FILE.exists():
                _PROGRESS_FILE.unlink()
        except OSError:
            pass

        # PYTHONUNBUFFERED=1 disables Python's stdout buffering so every
        # print() and logger line appears immediately in the captured pipe.
        _env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        try:
            proc = subprocess.Popen(
                item["cmd"],
                stdout  = subprocess.PIPE,
                stderr  = subprocess.STDOUT,
                text    = True,
                bufsize = 1,
                cwd     = str(_ROOT),
                env     = _env,
            )
        except Exception as exc:
            _ui_log.error(f"[runner] Popen FAILED: {exc}")
            self.lines.append(f"[ui] ERROR launching process: {exc}")
            self.rc      = -1
            self.running = False
            return

        with self._lock:
            self._proc = proc

        _ui_log.info(f"[runner] PID    {proc.pid}")

        for raw in proc.stdout:
            line = raw.rstrip()
            self.lines.append(line)
            _ui_log.debug(f"[stdout] {line}")

        proc.wait()
        self.rc      = proc.returncode
        self.running = False
        with self._lock:
            self._proc = None

        if self.rc == 0:
            _ui_log.info(f"[runner] DONE   rc={self.rc}  label={item['label']!r}")
        elif self.rc == -15:
            # SIGTERM — user clicked Stop; expected, not an error.
            _ui_log.info(f"[runner] STOPPED (user)  rc={self.rc}  label={item['label']!r}")
        else:
            # Non-zero exit — log as warning and surface the last output line
            # as the likely reason (e.g. "Connection failed. Is TWS running?").
            last_line = next(
                (l for l in reversed(self.lines) if l.strip()),
                "(no output captured)"
            )
            _ui_log.warning(
                f"[runner] FAILED  rc={self.rc}  label={item['label']!r}"
                f"  last_output={last_line!r}"
            )

        # Auto-start the next item if the queue is non-empty.
        self._start_next()


@st.cache_resource
def _get_runner() -> SimulationRunner:
    """Return the application-wide SimulationRunner singleton."""
    return SimulationRunner()


# ─────────────────────────────────────────────────────────────────────────────
# Shared helpers
# ─────────────────────────────────────────────────────────────────────────────

def _parse_tickers(raw: str) -> List[str]:
    """Split comma- or space-separated tickers into an upper-cased list."""
    return [t.strip().upper() for t in raw.replace(",", " ").split() if t.strip()]


def _fmt_date(d) -> str:
    """Convert a ``datetime.date`` widget value to an YYYYMMDD string."""
    return d.strftime("%Y%m%d")


def _list_log_files(log_dir: Path) -> List[Path]:
    """Return all .log/.tsv/.txt files under *log_dir*, sorted newest first."""
    if not log_dir.exists():
        return []
    return sorted(
        (p for p in log_dir.rglob("*") if p.is_file() and p.suffix in {".log", ".tsv", ".txt"}),
        key     = lambda p: p.stat().st_mtime,
        reverse = True,
    )


def _file_label(p: Path) -> str:
    """Selectbox label: filename + size + modification time."""
    kb  = p.stat().st_size / 1024
    mod = datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
    return f"{p.name}  ({kb:.1f} KB — {mod})"


# ─────────────────────────────────────────────────────────────────────────────
# Page config  (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title            = "IBKR Trading Bot",
    page_icon             = "📈",
    layout                = "wide",
    initial_sidebar_state = "collapsed",
)

_ui_log.debug(f"[ui] page load  (session_id={id(st.session_state)})")
st.title("📈  IBKR Trading Bot — Control Panel")

tab_bt, tab_sweep, tab_logs, tab_analytics, tab_live, tab_scanner, tab_swing = st.tabs([
    "🔁  Backtest",
    "🔬  Parameter Sweep",
    "📂  Log Browser",
    "📊  Analytics Dashboard",
    "🟢  Live Trading",
    "🔍  Scanner",
    "📈  Swing Trade Scanner",
])


# ─────────────────────────────────────────────────────────────────────────────
# Tab 1 — Backtest
# ─────────────────────────────────────────────────────────────────────────────

with tab_bt:
    runner = _get_runner()

    st.header("Run Backtest")
    st.caption(
        "Wraps `run_backtest.py`.  "
        "Requires TWS / IB Gateway running on the configured port."
    )

    col_l, col_r = st.columns(2, gap="large")

    # ── Left column: what to simulate ─────────────────────────────────────────
    with col_l:
        bt_tickers = st.text_input(
            "Tickers  (space- or comma-separated)",
            value = _DEFAULT_TICKERS,
            key   = "bt_tickers",
            help  = "Leave blank to use the full 20-ticker VOLATILE_MEGACAP universe.",
        )

        c1, c2 = st.columns(2)
        with c1:
            bt_start = st.date_input(
                "Start date",
                value = datetime(2024, 1, 1),
                key   = "bt_start",
            )
        with c2:
            bt_end = st.date_input(
                "End date",
                value = datetime(2024, 12, 31),
                key   = "bt_end",
            )

        bt_strategies = st.multiselect(
            "Strategies",
            options     = _ALL_STRATEGIES,
            default     = [],
            format_func = lambda x: _STRATEGY_LABELS[x],
            key         = "bt_strategies",
            help        = "Select one or more strategies to run in parallel.",
        )

        # ── CCS configuration file selector (shown when CCS is selected) ────
        bt_ccs_conf: Optional[str] = None
        if "CCS" in bt_strategies:
            _ccs_confs = (
                sorted(_CCS_CONF_DIR.glob("*.json"))
                if _CCS_CONF_DIR.exists() else []
            )
            if _ccs_confs:
                bt_ccs_conf = str(
                    _CCS_CONF_DIR / st.selectbox(
                        "CCS configuration",
                        options = [p.name for p in _ccs_confs],
                        key     = "bt_ccs_conf",
                        help    = "Select a CCS configuration JSON from data/schemes/CCS-configurations/.",
                    )
                )
            else:
                st.warning("No CCS config files found in data/schemes/CCS-configurations/")

        # ── Pattern Engine config file selector (shown when pattern_engine selected) ──
        bt_pattern_conf: Optional[str] = None
        if "pattern_engine" in bt_strategies:
            _pat_confs = (
                sorted(_PATTERN_CONF_DIR.glob("*.json"))
                if _PATTERN_CONF_DIR.exists() else []
            )
            if _pat_confs:
                bt_pattern_conf = str(
                    _PATTERN_CONF_DIR / st.selectbox(
                        "Pattern Engine configuration",
                        options = [p.name for p in _pat_confs],
                        key     = "bt_pattern_conf",
                        help    = "Select a pattern config JSON from data/schemes/pattern-configurations/.",
                    )
                )
            else:
                st.warning("No pattern config files found in data/schemes/pattern-configurations/")

    # ── Right column: position sizing & output ────────────────────────────────
    with col_r:
        bt_portfolio = st.number_input(
            "Portfolio size  ($)",
            min_value = 1_000,
            max_value = 10_000_000,
            value     = 100_000,
            step      = 1_000,
            format    = "%d",
            key       = "bt_portfolio",
        )

        bt_risk_mode = st.radio(
            "Risk mode",
            options    = ["Fixed $", "% of portfolio"],
            index      = 1,
            horizontal = True,
            key        = "bt_risk_mode",
        )
        if bt_risk_mode == "Fixed $":
            bt_risk_val = st.number_input(
                "Risk per trade  ($)",
                min_value = 1.0,
                max_value = 10_000.0,
                value     = 100.0,
                step      = 10.0,
                key       = "bt_risk_dollars",
            )
        else:
            bt_risk_pct = st.number_input(
                "Risk per trade  (% of portfolio)",
                min_value = 0.01,
                max_value = 5.0,
                value     = 0.5,
                step      = 0.05,
                format    = "%.2f",
                key       = "bt_risk_pct",
            )

        bt_max_pos = st.number_input(
            "Max concurrent positions",
            min_value = 1,
            max_value = 20,
            value     = 4,
            step      = 1,
            key       = "bt_max_pos",
            help      = "Hard cap on the number of simultaneously open positions "
                        "across all tickers and strategies combined.",
        )

        bt_pos_size_mode = st.radio(
            "Max position size mode",
            options    = ["Fixed $", "% of buying power"],
            index      = 1,
            horizontal = True,
            key        = "bt_pos_size_mode",
            help       = "Buying power = 4× portfolio size (margin account).",
        )
        if bt_pos_size_mode == "Fixed $":
            bt_max_pos_usd = st.number_input(
                "Max position size  ($)",
                min_value = 1_000,
                max_value = 10_000_000,
                value     = 100_000,
                step      = 1_000,
                format    = "%d",
                key       = "bt_max_pos_usd",
                help      = "Hard cap on the notional value of any single position.",
            )
        else:
            bt_max_pos_pct_bp = st.number_input(
                "Max position size  (% of buying power)",
                min_value = 1.0,
                max_value = 100.0,
                value     = 20.0,
                step      = 1.0,
                format    = "%.1f",
                key       = "bt_max_pos_pct_bp",
                help      = "Cap as a percentage of 4× portfolio.  "
                            "20% × 4× = 80% of portfolio (default).",
            )

        bt_delay = st.number_input(
            "Entry delay after market open  (minutes)",
            min_value = 0,
            max_value = 330,
            value     = 60,
            step      = 15,
            key       = "bt_delay",
            help      = "No entries until this many minutes after 9:30 ET.",
        )

        bt_log_dir = st.text_input(
            "Output directory",
            value = "data/simulation-results",
            key   = "bt_log_dir",
            help  = "Log files and trade journals are written here.",
        )

        bt_log_level = st.selectbox(
            "Log level",
            options = ["WARNING", "INFO", "DEBUG"],
            index   = 0,
            key     = "bt_log_level",
            help    = (
                "WARNING — only warnings/errors (fastest, default).  "
                "INFO — strategy signals and bar events.  "
                "DEBUG — all cache stats and internal detail."
            ),
        )

        bt_ibkr_log_level = st.selectbox(
            "IBKR log level",
            options = ["WARNING", "INFO", "DEBUG"],
            index   = 0,
            key     = "bt_ibkr_log_level",
            help    = (
                "Verbosity for ibapi internals (default: WARNING — silent).  "
                "Raise to INFO/DEBUG to diagnose IBKR connectivity or request issues."
            ),
        )

        bt_step5 = st.checkbox(
            "Step 5 high-conviction sizing  (1.5×)",
            value = False,
            key   = "bt_step5",
            help  = (
                "When a confluence signal also meets Step 5 thresholds "
                "(daily≥5, 1h≥5, 15m≥5), scale the position by 1.5× "
                "(0.75%% risk instead of 0.50%%). "
                "Equivalent to --confluence-step5."
            ),
        )

        bt_vix_high = st.checkbox(
            "VIX high-volatility sizing  (2×  when VIX > 25)",
            value = False,
            key   = "bt_vix_high",
            help  = (
                "When VIX daily close > 25 at signal entry, scale the position "
                "by an additional 2×.  Stacks with Step 5: if both are enabled "
                "and conditions are met, the combined multiplier is 3× "
                "(1.5 × 2.0).  Equivalent to --vix-high-multiplier."
            ),
        )

        bt_log_decisions = st.checkbox(
            "Log trading decisions  (per-bar indicator & layer detail)",
            value = False,
            key   = "bt_log_decisions",
            help  = (
                "Write a separate trading_decisions_*.log file alongside the "
                "normal backtest log.  Records every bar's indicator values and "
                "layer pass/fail results — useful for comparing with live output "
                "to find discrepancies.  Equivalent to --log-trading-decisions."
            ),
        )

        bt_yearly = st.checkbox(
            "Split by calendar year",
            value = False,
            key   = "bt_yearly",
            help  = (
                "Run a separate backtest for each calendar year in the date range "
                "and save each year's output to <output dir>/<year>/. "
                "Equivalent to --yearly on the CLI."
            ),
        )
        if bt_yearly:
            _yrs = list(range(bt_start.year, bt_end.year + 1))
            st.caption(
                f"Will run {len(_yrs)} backtest(s): " + "  ·  ".join(str(y) for y in _yrs)
            )

    # ── Build command helper ───────────────────────────────────────────────────
    def _build_bt_cmd() -> tuple[List[str], str]:
        """Return (cmd, label) for the current form values."""
        tickers = _parse_tickers(bt_tickers)
        strat_label = ", ".join(bt_strategies) if bt_strategies else "all strategies"
        label = (
            f"{_fmt_date(bt_start)}→{_fmt_date(bt_end)}  [{strat_label}]"
            + ("  (yearly)" if bt_yearly else "")
        )
        cmd: List[str] = [
            sys.executable, "run_backtest.py",
            "--start-date",    _fmt_date(bt_start),
            "--end-date",      _fmt_date(bt_end),
            "--psize",         str(bt_portfolio),
            "--delay",         str(bt_delay),
            "--log-level",      bt_log_level,
            "--ibkr-log-level", bt_ibkr_log_level,
            "--log-dir",        bt_log_dir,
            "--progress-file", str(_PROGRESS_FILE),
        ]
        if tickers:
            cmd += ["--symbols"] + tickers
        if bt_strategies:
            cmd += ["--strategy"] + bt_strategies
        if bt_risk_mode == "Fixed $":
            cmd += ["--risk", str(bt_risk_val)]
        else:
            cmd += ["--risk-pct", str(bt_risk_pct)]
        cmd += ["--max-positions", str(bt_max_pos)]
        _pos_mode = st.session_state.get("bt_pos_size_mode", "% of buying power")
        if _pos_mode == "Fixed $":
            _max_usd = st.session_state.get("bt_max_pos_usd", 100_000)
            cmd += ["--max-position-usd", str(_max_usd)]
        else:
            _pct_bp   = st.session_state.get("bt_max_pos_pct_bp", 20.0)
            _max_usd  = round(_pct_bp / 100.0 * 4.0 * bt_portfolio)
            cmd += ["--max-position-usd", str(_max_usd)]
        if bt_yearly:
            cmd += ["--yearly"]
        if bt_step5:
            cmd += ["--confluence-step5"]
        if bt_vix_high:
            cmd += ["--vix-high-multiplier"]
        if bt_log_decisions:
            cmd += ["--log-trading-decisions"]
        if "CCS" in bt_strategies and bt_ccs_conf:
            cmd += ["--ccs-conf", bt_ccs_conf]
        if "pattern_engine" in bt_strategies and bt_pattern_conf:
            cmd += ["--pattern-conf", bt_pattern_conf]
        return cmd, label

    # ── Run / Stop / Queue buttons ─────────────────────────────────────────────
    btn_c1, btn_c2, btn_c3 = st.columns([2, 1, 3])

    with btn_c1:
        run_bt = st.button(
            "▶  Run Backtest" if not runner.running else "➕  Add to Queue",
            type               = "primary",
            key                = "run_bt_btn",
            width="stretch",
        )
    with btn_c2:
        # Only render Stop when a run is active — avoids the disabled→enabled
        # flash that occurs when Streamlit re-renders a disabled button on every
        # auto-rerun tick.
        stop_bt = False
        if runner.running:
            stop_bt = st.button(
                "⏹  Stop",
                key                = "stop_bt_btn",
                width="stretch",
            )

    if run_bt:
        cmd, label = _build_bt_cmd()
        st.caption(f"Command: `{' '.join(cmd)}`")
        runner.enqueue(cmd, label)
        st.rerun()

    if stop_bt:
        runner.stop()
        st.rerun()

    # ── Queue display ──────────────────────────────────────────────────────────
    if runner.queue:
        st.markdown("**Queued simulations**")
        for i, item in enumerate(list(runner.queue)):   # snapshot to avoid race
            q_label, q_rm = st.columns([5, 1])
            q_label.write(f"**{i + 1}.** {item['label']}")
            if q_rm.button("✕  Remove", key=f"rm_q_{i}"):
                runner.remove(i)
                st.rerun()

    # ── Status / live output ───────────────────────────────────────────────────
    if runner.running:
        st.info(f"▶  Running: **{runner.current_label}**")

        # ── Web-native progress bars ─────────────────────────────────────────
        # Read the JSON written by ProgressReporter (if it exists yet).
        _prog: Dict = {}
        try:
            if _PROGRESS_FILE.exists():
                _prog = json.loads(_PROGRESS_FILE.read_text())
        except (OSError, json.JSONDecodeError):
            pass

        if _prog:
            _phase      = _prog.get("phase", "")
            _phase_label = _PHASE_LABELS.get(_phase, _phase)
            _pct        = float(_prog.get("pct", 0.0))
            _step       = _prog.get("step", "")
            _cur        = _prog.get("current", 0)
            _tot        = _prog.get("total", 0)

            if _phase == "simulating":
                # ── Simulation progress bars ───────────────────────────────────
                # Overall lifespan bar (only shown in --yearly mode):
                # overall_current / overall_total spans the full multi-year range.
                _ov_cur = _prog.get("overall_current")
                _ov_tot = _prog.get("overall_total")
                _ov_pct = float(_prog.get("overall_pct", 0.0))
                if _ov_cur is not None and _ov_tot is not None:
                    st.caption(f"**Total simulation**  —  month {_ov_cur} / {_ov_tot}")
                    _progress_bar(_ov_pct)

                # Per-year (or single-run) month bar
                st.caption(f"**{_phase_label}**  —  month {_cur} / {_tot}  ({_step})")
                _progress_bar(_pct)

                # Day within the current month
                _day_cur = _prog.get("day_current")
                _day_tot = _prog.get("day_total")
                _day_pct = float(_prog.get("day_pct", 0.0))
                if _day_cur is not None and _day_tot is not None:
                    st.caption(f"Day {_day_cur} / {_day_tot}")
                    _progress_bar(_day_pct)
            else:
                # ── Loading: single feed-level bar ────────────────────────────
                st.caption(f"**{_phase_label}**  —  {_step}  ({_cur} / {_tot})")
                _progress_bar(_pct)
        else:
            st.caption("Waiting for progress data…")
            st.progress(0.0)

        # Show live stdout — updated on every rerun.
        with st.expander("Console output", expanded=False):
            st.code("\n".join(runner.lines[-100:]), language=None)

    elif runner.rc is not None:
        # rc == 0       → clean finish
        # rc == -15/-2  → stopped via Stop button (SIGTERM) or KeyboardInterrupt
        # anything else → real error
        if runner.rc == 0:
            st.success("✅  Simulation complete.  Check the Log Browser tab for output files.")
        elif runner.rc in (-15, -2, 1):
            # -15 = SIGTERM (Stop button), -2 = SIGINT, 1 = KeyboardInterrupt exit
            st.warning("⏹  Simulation stopped.  Partial results may have been written.")
        else:
            st.error(f"❌  Simulation exited with code {runner.rc}.")
        if runner.lines:
            with st.expander("Console output", expanded=False):
                st.code("\n".join(runner.lines[-100:]), language=None)


# ─────────────────────────────────────────────────────────────────────────────
# Tab 2 — Parameter Sweep
# ─────────────────────────────────────────────────────────────────────────────

with tab_sweep:
    st.header("Parameter Sweep")
    st.caption(
        "Wraps `run_sweep.py` — runs 7 progressively stricter configurations of "
        "the selected strategy over the same bar data to identify the optimal "
        "threshold settings.  Per-config `trades_*.tsv` files are written "
        "alongside the summary `.txt` for analysis in the dashboard."
    )

    col_l2, col_r2 = st.columns(2, gap="large")

    with col_l2:
        sw_strategy = st.selectbox(
            "Strategy",
            options = ["confluence", "bearish", "bullish_consolidation", "bearish_consolidation"],
            format_func = {
                "confluence":            "Bullish Confluence (long)",
                "bearish":               "Bearish Confluence (short)",
                "bullish_consolidation": "Bullish Consolidation (long)",
                "bearish_consolidation": "Bearish Consolidation (short)",
            }.get,
            index   = 0,
            key     = "sw_strategy",
            help    = "Strategy to sweep. All four share the same 7-step threshold "
                      "progression (Daily≥1→5, 1H≥1→6, 15m≥1→7, SPY≥1→3).",
        )

        sw_tickers = st.text_input(
            "Tickers  (space- or comma-separated)",
            value = _DEFAULT_TICKERS,
            key   = "sw_tickers",
            help  = "Leave blank to use the full 20-ticker universe.",
        )

        c3, c4 = st.columns(2)
        with c3:
            sw_start = st.date_input(
                "Start date",
                value = datetime(2024, 1, 1),
                key   = "sw_start",
            )
        with c4:
            sw_end = st.date_input(
                "End date",
                value = datetime(2025, 1, 1),
                key   = "sw_end",
            )

    with col_r2:
        sw_portfolio = st.number_input(
            "Portfolio size  ($)",
            min_value = 1_000,
            max_value = 10_000_000,
            value     = 100_000,
            step      = 1_000,
            format    = "%d",
            key       = "sw_portfolio",
        )

        sw_risk_mode = st.radio(
            "Risk mode",
            options    = ["Fixed $", "% of portfolio"],
            index      = 1,
            horizontal = True,
            key        = "sw_risk_mode",
        )
        if sw_risk_mode == "Fixed $":
            sw_risk_val = st.number_input(
                "Risk per trade  ($)",
                min_value = 1.0,
                max_value = 10_000.0,
                value     = 100.0,
                step      = 10.0,
                key       = "sw_risk_dollars",
            )
        else:
            sw_risk_pct = st.number_input(
                "Risk per trade  (% of portfolio)",
                min_value = 0.01,
                max_value = 5.0,
                value     = 0.5,
                step      = 0.05,
                format    = "%.2f",
                key       = "sw_risk_pct",
            )

        sw_log_dir = st.text_input(
            "Output directory",
            value = "data/simulation-results",
            key   = "sw_log_dir",
            help  = "Sweep summary .txt will be written here.",
        )

        sw_log_level = st.selectbox(
            "Log level",
            options = ["WARNING", "INFO", "DEBUG"],
            index   = 0,
            key     = "sw_log_level",
            help    = (
                "WARNING: only errors and warnings (fastest, quietest). "
                "INFO: per-ticker loading progress. "
                "DEBUG: full indicator trace (very verbose)."
            ),
        )

        sw_ibkr_log_level = st.selectbox(
            "IBKR log level",
            options = ["WARNING", "INFO", "DEBUG"],
            index   = 0,
            key     = "sw_ibkr_log_level",
            help    = (
                "Verbosity for ibapi internals (default: WARNING — silent).  "
                "Raise to INFO/DEBUG to diagnose IBKR connectivity or request issues."
            ),
        )

    btn_sw_c1, btn_sw_c2 = st.columns([2, 1])
    with btn_sw_c1:
        run_sw = st.button(
            "▶  Run Sweep" if not runner.running else "➕  Add to Queue",
            type                = "primary",
            key                 = "run_sw_btn",
            width="stretch",
        )
    with btn_sw_c2:
        stop_sw = False
        if runner.running:
            stop_sw = st.button(
                "⏹  Stop",
                key                 = "stop_sw_btn",
                width="stretch",
            )

    if run_sw:
        tickers   = _parse_tickers(sw_tickers)
        cmd_sw: List[str] = [
            sys.executable, "run_sweep.py",
            "--start-date",    _fmt_date(sw_start),
            "--end-date",      _fmt_date(sw_end),
            "--psize",         str(sw_portfolio),
            "--strategy",      sw_strategy,
            "--log-level",      sw_log_level,
            "--ibkr-log-level", sw_ibkr_log_level,
            "--progress-file",  str(_PROGRESS_FILE),
            "--log-dir",       sw_log_dir,
        ]
        if tickers:
            cmd_sw += ["--symbols"] + tickers
        if sw_risk_mode == "Fixed $":
            cmd_sw += ["--risk", str(sw_risk_val)]
        else:
            cmd_sw += ["--risk-pct", str(sw_risk_pct)]

        _sw_label = (
            f"Sweep [{sw_strategy}]  {_fmt_date(sw_start)}→{_fmt_date(sw_end)}"
            f"  [{len(tickers) or 'all'} tickers]"
        )
        _ui_log.info(f"[sweep] Button clicked — enqueueing: {' '.join(cmd_sw)}")
        st.caption(f"Command: `{' '.join(cmd_sw)}`")
        runner.enqueue(cmd_sw, _sw_label)
        st.rerun()

    if stop_sw:
        _ui_log.info("[sweep] Stop button clicked")
        runner.stop()
        st.rerun()

    # ── Runner status — always visible ────────────────────────────────────────
    # Show the raw runner state so it is obvious what is happening.
    _sw_state_parts = [f"running={runner.running}", f"rc={runner.rc}"]
    if runner.current_label:
        _sw_state_parts.append(f"label={runner.current_label!r}")
    st.caption("Runner state: " + "  |  ".join(_sw_state_parts))
    # Only log render state when the output line count changes — avoids a
    # DEBUG line every 0.8 s while the child process is waiting on IBKR.
    _sw_lines_now = len(runner.lines)
    if _sw_lines_now != st.session_state.get("_sw_last_logged_lines", -1):
        _ui_log.debug(f"[sweep] render  running={runner.running}  rc={runner.rc}  "
                      f"lines={_sw_lines_now}  label={runner.current_label!r}")
        st.session_state["_sw_last_logged_lines"] = _sw_lines_now

    if runner.running:
        st.info(f"▶  Running: **{runner.current_label}**")

        _prog_sw: Dict = {}
        try:
            if _PROGRESS_FILE.exists():
                _prog_sw = json.loads(_PROGRESS_FILE.read_text())
        except (OSError, json.JSONDecodeError):
            pass

        if _prog_sw:
            _phase_sw       = _prog_sw.get("phase", "")
            _phase_label_sw = _PHASE_LABELS.get(_phase_sw, _phase_sw)
            _pct_sw         = float(_prog_sw.get("pct", 0.0))
            _step_sw        = _prog_sw.get("step", "")
            _cur_sw         = _prog_sw.get("current", 0)
            _tot_sw         = _prog_sw.get("total", 0)
            st.caption(f"**{_phase_label_sw}**  —  {_step_sw}  ({_cur_sw} / {_tot_sw})")
            _progress_bar(_pct_sw)
        else:
            st.caption("Waiting for progress data…")
            st.progress(0.0)

        # Console output — expanded so output is immediately visible.
        st.subheader("Console output")
        st.code("\n".join(runner.lines[-100:]) or "(no output yet)", language=None)

    elif runner.rc is not None:
        if runner.rc == 0:
            st.success("✅  Sweep complete.  Check the Log Browser tab for the summary file.")
        elif runner.rc in (-15, -2, 1):
            st.warning("⏹  Sweep stopped.  Partial results may have been written.")
        else:
            st.error(f"❌  Sweep exited with code {runner.rc}.")

        # Always show console output after run so errors are visible.
        st.subheader("Console output")
        st.code("\n".join(runner.lines[-200:]) or "(no output captured)", language=None)

    else:
        st.info("No sweep has been run yet in this session.  Click ▶ Run Sweep to start.")


# ─────────────────────────────────────────────────────────────────────────────
# Tab 3 — Log Browser
# ─────────────────────────────────────────────────────────────────────────────

with tab_logs:
    st.header("Log Browser")

    # ── Collect all files under data/simulation-results/ ─────────────────────
    all_lb_files = _list_log_files(_SIM_RESULTS_DIR)

    if not all_lb_files:
        st.info("No .log / .tsv / .txt files found in `data/simulation-results/`.  "
                "Run a backtest or sweep first.")
    else:
        # Build unique folder list preserving newest-first order from all_lb_files.
        lb_folders: List[Path] = list(dict.fromkeys(p.parent for p in all_lb_files))

        col_folder, col_file = st.columns([1, 2])

        with col_folder:
            lb_folder: Path = st.selectbox(
                "Folder",
                options     = lb_folders,
                format_func = lambda p: (
                    "(root)" if p == _SIM_RESULTS_DIR
                    else str(p.relative_to(_SIM_RESULTS_DIR))
                ),
                key = "lb_folder",
            )

        folder_files = [p for p in all_lb_files if p.parent == lb_folder]

        with col_file:
            selected: Optional[Path] = st.selectbox(
                f"{len(folder_files)} file(s)",
                options     = folder_files,
                format_func = _file_label,
                key         = "lb_selected",
            )

        if selected:
            hdr_l, hdr_r = st.columns([3, 1])
            with hdr_l:
                st.subheader(selected.name)
                kb  = selected.stat().st_size / 1024
                mod = datetime.fromtimestamp(selected.stat().st_mtime)
                st.caption(f"Size: {kb:.1f} KB  |  Modified: {mod:%Y-%m-%d %H:%M:%S}")
            with hdr_r:
                st.write("")
                st.write("")
                st.download_button(
                    "⬇  Download",
                    data      = selected.read_bytes(),
                    file_name = selected.name,
                    key       = "lb_dl",
                )

            content = selected.read_text(encoding="utf-8", errors="replace")
            if selected.suffix == ".tsv":
                try:
                    df = pd.read_csv(selected, sep="\t", low_memory=False)
                    st.dataframe(df, width="stretch", height=500)
                except Exception:
                    st.code(content, language=None)
            else:
                st.code(content, language=None)


# ─────────────────────────────────────────────────────────────────────────────
# Dashboard process holder — server-scoped singleton so the handle survives
# page refreshes.  st.session_state is session-scoped and is lost on refresh,
# which would leave the subprocess orphaned and holding the port.
# ─────────────────────────────────────────────────────────────────────────────

class _DashboardHolder:
    """Wraps the dashboard subprocess so it outlives individual browser sessions."""
    def __init__(self) -> None:
        self.proc: Optional[subprocess.Popen] = None


@st.cache_resource
def _get_dashboard() -> _DashboardHolder:
    return _DashboardHolder()


class _LiveTraderHolder:
    """
    Server-scoped singleton that owns the run_live.py subprocess handle.

    Using @st.cache_resource (not st.session_state) means the Popen handle
    survives Streamlit page refreshes.  Without this the child process would
    become orphaned — holding the IBKR connection — whenever the browser
    reloads the page.
    """
    def __init__(self) -> None:
        self.proc: Optional[subprocess.Popen] = None


@st.cache_resource
def _get_live_trader() -> _LiveTraderHolder:
    """Return the application-wide LiveTrader process holder singleton."""
    return _LiveTraderHolder()


# ─────────────────────────────────────────────────────────────────────────────
# Tab 4 — Analytics Dashboard (embedded)
# ─────────────────────────────────────────────────────────────────────────────

with tab_analytics:
    st.header("Analytics Dashboard")
    st.caption(
        f"Launches `ui/backtest_dashboard.py` as a separate Streamlit server on port **{_DASHBOARD_PORT}** "
        "and embeds it below.  The dashboard reads trade journals from the `data/simulation-results/` directory."
    )

    _dash_holder  = _get_dashboard()
    _dash_running = _dash_holder.proc is not None and _dash_holder.proc.poll() is None

    btn_col, status_col = st.columns([1, 3])

    with btn_col:
        if not _dash_running:
            if st.button("▶  Launch Dashboard", type="primary", key="launch_dash"):
                _dash_holder.proc = subprocess.Popen(
                    [
                        sys.executable, "-m", "streamlit", "run",
                        "ui/backtest_dashboard.py",
                        "--server.port",     str(_DASHBOARD_PORT),
                        "--server.headless", "true",
                        "--global.developmentMode", "false",
                    ],
                    stdout = subprocess.DEVNULL,
                    stderr = subprocess.DEVNULL,
                    cwd    = str(_ROOT),
                )
                time.sleep(3)   # let the server bind its port before the iframe loads
                st.rerun()
        else:
            if st.button("⏹  Stop Dashboard", key="stop_dash"):
                _dash_holder.proc.terminate()
                _dash_holder.proc = None
                st.rerun()

    with status_col:
        if _dash_running:
            st.success(
                f"Dashboard is running on port {_DASHBOARD_PORT}  —  "
                f"[open in new tab ↗](http://localhost:{_DASHBOARD_PORT})"
            )
        else:
            st.info("Dashboard is not running.  Click **Launch Dashboard** to start it.")

    if _dash_running:
        components.iframe(
            src       = f"http://localhost:{_DASHBOARD_PORT}",
            height    = 920,
            scrolling = True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Tab 5 — Live Trading
# ─────────────────────────────────────────────────────────────────────────────

with tab_live:
    st.header("Live Trading")
    st.caption(
        "Launches `run_live.py` as a background process that connects to TWS/IB Gateway, "
        "warms up strategy engines from the disk cache, then runs the real-time trading loop "
        "until 15:45 ET.  The live dashboard below reads "
        "`logs/live_state.json` which StateWriter updates every 3 s."
    )

    _lt_holder  = _get_live_trader()
    _lt_running = _lt_holder.proc is not None and _lt_holder.proc.poll() is None

    # ── Config form ───────────────────────────────────────────────────────────
    # Hidden while trader is running to avoid accidental edits; the command is
    # already live in that case.
    if not _lt_running:
        st.subheader("Configuration")
        live_col_l, live_col_r = st.columns(2, gap="large")

        # ── Left column: what to run ──────────────────────────────────────────
        with live_col_l:
            live_tickers = st.text_input(
                "Tickers  (space- or comma-separated)",
                value = "COIN TSLA SHOP MSFT AFRM NVDA AAPL AMZN NOW CRWD HOOD GOOG",
                key   = "live_tickers",
                help  = "Default: 12-stock MAG-7+ live universe.",
            )

            live_strategies = st.multiselect(
                "Strategies",
                options     = ["confluence", "confluence_5m", "bearish", "dummy"],
                default     = ["confluence", "bearish"],
                format_func = lambda x: _STRATEGY_LABELS.get(x, x),
                key         = "live_strategies",
                help        = (
                    "Select which strategy engines to run (multiple supported).  "
                    "🧪 Always Buy is for data-flow testing only — "
                    "select it alone; it takes precedence if mixed with real strategies."
                ),
            )

            live_risk_mode = st.radio(
                "Risk mode",
                options    = ["Fixed $", "% of account"],
                index      = 1,
                horizontal = True,
                key        = "live_risk_mode",
                help       = (
                    "Fixed $: dollar amount risked per trade regardless of account size.  "
                    "% of account: percentage of live IBKR NetLiquidation, "
                    "updated every 30 s."
                ),
            )
            if live_risk_mode == "Fixed $":
                live_risk_val = st.number_input(
                    "Risk per trade  ($)",
                    min_value = 1.0,
                    max_value = 50_000.0,
                    value     = 500.0,
                    step      = 50.0,
                    format    = "%.0f",
                    key       = "live_risk_dollars",
                )
            else:
                live_risk_val = st.number_input(
                    "Risk per trade  (% of account)",
                    min_value = 0.01,
                    max_value = 5.0,
                    value     = 0.5,
                    step      = 0.05,
                    format    = "%.2f",
                    key       = "live_risk_pct",
                    help      = "Uses live IBKR NetLiquidation for sizing (updated every 30 s).",
                )

            live_step5 = st.checkbox(
                "Step 5 high-conviction sizing  (1.5×)",
                value = False,
                key   = "live_step5",
                help  = (
                    "Confluence signals that also meet Step 5 thresholds "
                    "(daily≥5, 1h≥5, 15m≥5) are sized at 1.5× normal risk "
                    "(0.75% instead of 0.50%).  Equivalent to --confluence-step5."
                ),
            )

            live_vix_high = st.checkbox(
                "VIX high-volatility sizing  (2×  when VIX > 25)",
                value = False,
                key   = "live_vix_high",
                help  = (
                    "When VIX daily close > 25 at signal entry, scale the position "
                    "by an additional 2×.  Stacks with Step 5: if both are enabled "
                    "and conditions are met, the combined multiplier is 3× "
                    "(1.5 × 2.0).  Equivalent to --vix-high-multiplier."
                ),
            )

            live_dry_run = st.checkbox(
                "Dry-run mode  (no orders sent to IBKR)",
                value = True,
                key   = "live_dry_run",
                help  = (
                    "All signals are logged but no orders are submitted.  "
                    "Uncheck only when you intend to place real paper/live orders."
                ),
            )

            live_log_decisions = st.checkbox(
                "Log trading decisions  (per-bar indicator & layer detail)",
                value = False,
                key   = "live_log_decisions",
                help  = (
                    "Write a separate trading_decisions_*.log file alongside the "
                    "normal live log.  Records every bar's indicator values and "
                    "layer pass/fail results — useful for comparing with backtest "
                    "output to find discrepancies.  Equivalent to --log-trading-decisions."
                ),
            )

        # ── Right column: sizing & advanced ──────────────────────────────────
        with live_col_r:
            live_max_pos = st.number_input(
                "Max concurrent positions",
                min_value = 1,
                max_value = 20,
                value     = 4,
                step      = 1,
                key       = "live_max_pos",
            )

            live_entry_delay = st.number_input(
                "Entry delay after market open  (minutes)",
                min_value = 0,
                max_value = 180,
                value     = 60,
                step      = 15,
                key       = "live_entry_delay",
                help      = (
                    "No new entries are placed until this many minutes after the "
                    "09:30 ET open.  Default 60 → first valid entry at 10:30 ET, "
                    "matching the backtest setting.  Set to 0 to allow entries from "
                    "the very first bar."
                ),
            )

            live_log_level = st.selectbox(
                "Log level",
                options = ["WARNING", "INFO", "DEBUG"],
                index   = 1,   # INFO by default for live sessions
                key     = "live_log_level",
            )

            live_ibkr_log_level = st.selectbox(
                "IBKR log level",
                options = ["WARNING", "INFO", "DEBUG"],
                index   = 0,   # WARNING default — ibapi is very noisy
                key     = "live_ibkr_log_level",
                help    = (
                    "Verbosity for ibapi internals (default: WARNING — silent).  "
                    "Raise to INFO/DEBUG to diagnose IBKR connectivity or order issues."
                ),
            )

            with st.expander("Advanced options"):
                st.caption(
                    "TWS port is read from `config.yaml`.  "
                    "Change it there, not here."
                )
                live_port = st.number_input(
                    "IB Gateway port  (4002 = paper, 4001 = live money)",
                    min_value = 1000,
                    max_value = 9999,
                    value     = 4002,
                    step      = 1,
                    key       = "live_port",
                    disabled  = True,
                    help      = "Port is set in config.yaml.  "
                                "Override support coming in a future release.",
                )
                live_no_warmup = st.checkbox(
                    "Skip warmup  (--no-warmup, debug only)",
                    value = False,
                    key   = "live_no_warmup",
                    help  = "Skips historical bar replay.  Indicators will be cold.",
                )
                live_max_pos_usd = st.number_input(
                    "Max position size  ($)",
                    min_value = 1_000,
                    max_value = 10_000_000,
                    value     = 100_000,
                    step      = 1_000,
                    format    = "%d",
                    key       = "live_max_pos_usd",
                    help      = "Hard cap on the notional value of any single position, "
                                "regardless of risk-based sizing.",
                )
    else:
        # Provide dummy locals so _build_live_cmd can reference them even when
        # the form widgets are not rendered (trader already running).
        live_tickers     = st.session_state.get("live_tickers",     "")
        live_strategies  = st.session_state.get("live_strategies",  ["confluence", "bearish"])
        live_risk_mode   = st.session_state.get("live_risk_mode",   "% of account")
        live_risk_val    = st.session_state.get(
            "live_risk_dollars" if live_risk_mode == "Fixed $" else "live_risk_pct",
            500.0 if live_risk_mode == "Fixed $" else 0.5,
        )
        live_step5       = st.session_state.get("live_step5",       False)
        live_vix_high    = st.session_state.get("live_vix_high",    False)
        live_dry_run     = st.session_state.get("live_dry_run",     True)
        live_max_pos     = st.session_state.get("live_max_pos",     4)
        live_log_level        = st.session_state.get("live_log_level",        "INFO")
        live_ibkr_log_level   = st.session_state.get("live_ibkr_log_level",   "WARNING")
        live_port             = st.session_state.get("live_port",              4002)
        live_no_warmup      = st.session_state.get("live_no_warmup",      False)
        live_log_decisions  = st.session_state.get("live_log_decisions",  False)
        live_max_pos_usd    = st.session_state.get("live_max_pos_usd",    100_000)
        live_entry_delay    = st.session_state.get("live_entry_delay",    60)

    # ── Live-money safety warning ─────────────────────────────────────────────
    if live_port == 4001 and not live_dry_run:
        st.error(
            "**LIVE MONEY WARNING** — port 4001 is the live brokerage port and "
            "dry-run is disabled.  Orders WILL be sent to your real account.",
            icon="🚨",
        )

    # ── Build command helper ──────────────────────────────────────────────────
    def _build_live_cmd() -> List[str]:
        """Return the full run_live.py command list from the current form values."""
        _tickers = _parse_tickers(live_tickers)

        # Map multiselect → --strategy CLI values.
        # run_live.py now accepts multiple strategies (nargs="+").
        # "dummy" takes precedence when selected (testing-only, run alone).
        _sel = set(live_strategies)
        if "dummy" in _sel:
            _strat_list = ["dummy"]
        elif not _sel:
            _strat_list = ["all"]
        elif _sel == {"confluence", "bearish"}:
            _strat_list = ["all"]
        else:
            _strat_list = sorted(_sel)  # deterministic order

        _cmd: List[str] = [
            sys.executable, "run_live.py",
            "--strategy",         *_strat_list,
            "--max-positions",    str(live_max_pos),
            "--max-position-usd", str(live_max_pos_usd),
            "--log-level",        live_log_level,
            "--ibkr-log-level",   live_ibkr_log_level,
            "--cache-dir",        "data/bar_cache",
        ]

        # Risk mode: fixed dollar or percentage of live account
        if live_risk_mode == "Fixed $":
            _cmd += ["--risk", str(live_risk_val)]
        else:
            _cmd += ["--risk-pct", str(live_risk_val)]

        if _tickers:
            _cmd += ["--symbols"] + _tickers
        if live_dry_run:
            _cmd += ["--dry-run"]
        if live_step5:
            _cmd += ["--confluence-step5"]
        if live_vix_high:
            _cmd += ["--vix-high-multiplier"]
        if live_no_warmup:
            _cmd += ["--no-warmup"]
        if live_log_decisions:
            _cmd += ["--log-trading-decisions"]
        _cmd += ["--entry-delay-minutes", str(live_entry_delay)]
        return _cmd

    # ── Start / Stop buttons ──────────────────────────────────────────────────
    btn_lt_c1, btn_lt_c2, btn_lt_status = st.columns([1, 1, 4])

    with btn_lt_c1:
        if not _lt_running:
            _start_live = st.button(
                "▶  Start Live Trader",
                type                = "primary",
                key                 = "start_live_btn",
                width="stretch",
            )
        else:
            _start_live = False
            st.button(
                "▶  Start Live Trader",
                type                = "primary",
                key                 = "start_live_btn",
                disabled            = True,
                width="stretch",
            )

    with btn_lt_c2:
        _stop_live = st.button(
            "⏹  Stop",
            key                 = "stop_live_btn",
            disabled            = not _lt_running,
            width="stretch",
        )

    with btn_lt_status:
        if _lt_running:
            st.success(
                f"Live trader is running  (PID {_lt_holder.proc.pid})  —  "
                "dashboard auto-refreshes every 3 s"
            )
        elif _lt_holder.proc is not None:
            # proc was set at some point but is now dead
            rc = _lt_holder.proc.returncode
            msg = (
                f"Live trader exited  (code {rc}).  "
                "Check `logs/` for the session log file."
            )
            if rc == 1:
                msg += (
                    "  \n**Tip:** make sure IBKR Trader Workstation (or IB Gateway) "
                    "is open and connected before starting the live trader."
                )
            st.warning(msg)

    # ── Start action ──────────────────────────────────────────────────────────
    if _start_live:
        _lt_cmd = _build_live_cmd()
        _ui_log.info(f"[live] START  cmd={' '.join(_lt_cmd)}")
        st.caption(f"Command: `{' '.join(_lt_cmd)}`")
        # stdout/stderr → DEVNULL: run_live.py writes its own timestamped log in logs/
        _lt_holder.proc = subprocess.Popen(
            _lt_cmd,
            stdout = subprocess.DEVNULL,
            stderr = subprocess.DEVNULL,
            cwd    = str(_ROOT),
            env    = {**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        st.rerun()

    # ── Stop action ───────────────────────────────────────────────────────────
    if _stop_live and _lt_holder.proc is not None:
        _ui_log.info(f"[live] STOP  pid={_lt_holder.proc.pid}")
        try:
            _lt_holder.proc.terminate()
        except ProcessLookupError:
            pass   # process already exited
        st.rerun()

    # ── Inline live dashboard — reads state file written by LiveTrader ────────
    st.divider()

    _live_state = _dash.load_state()   # reads logs/live_state.json

    if _live_state is None:
        if _lt_running:
            st.info("Waiting for state file — live trader is starting up…")
        else:
            st.info(
                "No state file found at `logs/live_state.json`.  "
                "Start the live trader above, or run `python run_live.py` from the CLI."
            )
    else:
        # render_dashboard() has no sleep/rerun — safe to call inline here.
        _dash.render_dashboard(_live_state)


# ─────────────────────────────────────────────────────────────────────────────
# Tab 6 — Scanner
# ─────────────────────────────────────────────────────────────────────────────

with tab_scanner:
    st.header("🔍  Stock Scanner")
    st.caption(
        "Scans the base universe for bullish intraday momentum candidates. "
        "Best run ~30 min after market open. Requires TWS / IB Gateway running."
    )

    _scanner_running = runner.running and "Scanner" in (runner.current_label or "")

    col_run, col_stop, _ = st.columns([1, 1, 4])
    with col_run:
        _run_scanner = st.button(
            "▶  Run Scanner",
            disabled=runner.running,
            key="run_scanner_btn",
        )
    with col_stop:
        _stop_scanner = st.button(
            "⏹  Stop",
            disabled=not _scanner_running,
            key="stop_scanner_btn",
        )

    if _run_scanner and not runner.running:
        cmd = [
            sys.executable,
            str(_ROOT / "run_scanner.py"),
            "--progress-file", str(_SCANNER_PROGRESS_FILE),
        ]
        runner.enqueue(cmd, label="Scanner")
        st.rerun()

    if _stop_scanner:
        runner.stop()
        st.rerun()

    # ── Progress display (while running) ──
    if _scanner_running:
        st.info(f"▶  Running: **{runner.current_label}**")
        _scan_prog: dict = {}
        try:
            if _SCANNER_PROGRESS_FILE.exists():
                _scan_prog = json.loads(_SCANNER_PROGRESS_FILE.read_text())
        except (OSError, json.JSONDecodeError):
            pass

        if _scan_prog:
            _scan_phase = _scan_prog.get("phase", "")
            _scan_step  = _scan_prog.get("step", "")
            _scan_pct   = float(_scan_prog.get("pct", 0.0))
            _scan_cur   = _scan_prog.get("current", 0)
            _scan_tot   = _scan_prog.get("total", 0)
            st.caption(f"**{_scan_phase.title()}**  —  {_scan_step}  ({_scan_cur} / {_scan_tot})")
            _progress_bar(_scan_pct)
        else:
            st.caption("Initialising scanner...")
            st.progress(0.0)

        with st.expander("Console output", expanded=True):
            st.code("\n".join(runner.lines[-100:]), language=None)

    # ── Completed state ──
    elif not runner.running and runner.rc is not None and "Scanner" in (runner.current_label or ""):
        if runner.rc == 0:
            st.success("✅  Scanner finished successfully.")
        elif runner.rc in (-15, -2, 1):
            st.warning("⏹  Scanner stopped.")
        else:
            st.error(f"❌  Scanner failed (code {runner.rc})")
        if runner.lines:
            with st.expander("Console output", expanded=False):
                st.code("\n".join(runner.lines[-100:]), language=None)

    # ── Results display ──
    st.subheader("Latest Results")
    if _SCANNER_RESULTS_DIR.exists():
        _tsv_files = sorted(_SCANNER_RESULTS_DIR.glob("*_scan.tsv"), reverse=True)
        if _tsv_files:
            _latest_tsv = _tsv_files[0]
            st.caption(f"File: `{_latest_tsv.name}`")
            try:
                import pandas as _pd
                _scan_df = _pd.read_csv(_latest_tsv, sep="\t")
                st.dataframe(_scan_df, use_container_width=True, hide_index=True)

                # Also show filtered count
                _csv_files = sorted(_SCANNER_RESULTS_DIR.glob("*_filtered_results.csv"), reverse=True)
                if _csv_files:
                    _filtered_df = _pd.read_csv(_csv_files[0])
                    _n_passed = len(_filtered_df)
                    _n_total  = len(_scan_df)
                    st.metric("Filtered candidates", f"{_n_passed} / {_n_total}")
            except Exception as _e:
                st.error(f"Error reading results: {_e}")
        else:
            st.info("No scan results yet. Click **Run Scanner** to start.")
    else:
        st.info("No scan results yet. Click **Run Scanner** to start.")


# ─────────────────────────────────────────────────────────────────────────────
# Tab 7 — Swing Trade Scanner
# ─────────────────────────────────────────────────────────────────────────────

with tab_swing:
    st.header("📈  Swing Trade Scanner")
    st.caption(
        "Scans daily bars for multi-day swing-trade chart patterns "
        "(cup-and-handle in v1). Read-only — reports candidate setups with "
        "entry / stop / target levels. Does NOT place orders."
    )

    _swing_running = runner.running and "Swing Scanner" in (runner.current_label or "")

    # ── Mode selector lives OUTSIDE the form so changes trigger an
    #     immediate re-render (widgets inside a Streamlit form only update
    #     their values on submit, so any conditional rendering against the
    #     selected mode would otherwise stay stale).
    swing_mode = st.radio(
        "Scan mode",
        options=["Single as-of date", "Date range"],
        index=0,
        horizontal=True,
        key="swing_mode",
    )

    # ── Input form ──
    with st.form("swing_scanner_form"):
        swing_tickers = st.text_input(
            "Tickers  (space- or comma-separated)",
            value=_DEFAULT_TICKERS,
            key="swing_tickers",
            help="Daily bars will be loaded for each ticker from the bar cache.",
        )

        swing_subfolder = st.text_input(
            "Output subfolder  (optional)",
            value="",
            key="swing_subfolder",
            placeholder="e.g. mag7-q1 — leave blank to write to the base results dir",
            help=(
                f"Both the results TSV and the log file land in "
                f"`{_SWING_SCANNER_RESULTS_DIR.relative_to(_ROOT)}/<subfolder>/`. "
                "Useful for grouping scan runs (e.g. by ticker universe or test variant). "
                "Slashes create nested subfolders."
            ),
        )

        col_d1, col_d2, col_d3, col_d4 = st.columns([2, 2, 1, 1])
        with col_d1:
            swing_as_of = st.date_input(
                "As-of date" if swing_mode == "Single as-of date" else "Start date",
                value=datetime.now().date(),
                key="swing_as_of",
            )
        with col_d2:
            if swing_mode == "Date range":
                swing_end = st.date_input(
                    "End date",
                    value=datetime.now().date(),
                    key="swing_end",
                )
            else:
                # Single-date mode: hide the end-date widget entirely.
                swing_end = None
        with col_d3:
            swing_bar_tf = st.selectbox(
                "Bar timeframe",
                options=["1d", "1h", "15m", "5m"],
                index=0,
                key="swing_bar_tf",
                help=(
                    "Bar timeframe the cup-and-handle detector scans on. "
                    "Threshold defaults are tuned for daily; on shorter "
                    "timeframes you may want to tighten the Advanced settings."
                ),
            )
        with col_d4:
            swing_log_level = st.selectbox(
                "Log level",
                options=["INFO", "DEBUG", "WARNING", "ERROR"],
                index=0,
                key="swing_log_level",
                help=(
                    "Controls scanner log verbosity. DEBUG also surfaces ibapi "
                    "internals and pandas_ta warnings in the log file."
                ),
            )

        with st.expander("Advanced thresholds (cup-and-handle)", expanded=False):
            cfg_col1, cfg_col2 = st.columns(2)
            with cfg_col1:
                st.number_input(
                    "Rim proximity %", value=3.0, min_value=0.5, max_value=15.0,
                    step=0.5, key="swing_rim_prox",
                    help="Right rim & current close must be within this % of left rim.")
                st.number_input(
                    "Handle tightness max %", value=4.0, min_value=1.0, max_value=15.0,
                    step=0.5, key="swing_tight",
                    help="(handle_high - handle_low) / close must be below this.")
                st.number_input(
                    "Min cup depth %", value=8.0, min_value=3.0, max_value=40.0,
                    step=1.0, key="swing_min_depth")
            with cfg_col2:
                st.number_input(
                    "Handle min bars", value=3, min_value=1, max_value=30, step=1,
                    key="swing_handle_min")
                st.number_input(
                    "Handle max bars", value=20, min_value=3, max_value=60, step=1,
                    key="swing_handle_max")
                st.selectbox(
                    "EMA support period", options=[10, 20, 50], index=1,
                    key="swing_ema_period")

        swing_submit = st.form_submit_button(
            "▶  Run Swing Scanner",
            disabled=runner.running,
        )

    col_stop, _ = st.columns([1, 5])
    with col_stop:
        _stop_swing = st.button(
            "⏹  Stop",
            disabled=not _swing_running,
            key="stop_swing_btn",
        )

    if swing_submit and not runner.running:
        _tickers_list = _parse_tickers(swing_tickers)
        if not _tickers_list:
            st.error("Please enter at least one ticker.")
        else:
            # Compose --output-dir: base results dir + optional user subfolder.
            _output_dir = _SWING_SCANNER_RESULTS_DIR
            _sub = swing_subfolder.strip().strip("/").strip("\\")
            if _sub:
                _output_dir = _output_dir / _sub

            cmd = [
                sys.executable,
                str(_ROOT / "run_swing_scanner.py"),
                "--tickers", ",".join(_tickers_list),
                "--progress-file", str(_SWING_SCANNER_PROGRESS_FILE),
                "--log-level", swing_log_level,
                "--output-dir", str(_output_dir),
                "--bar-timeframe", swing_bar_tf,
            ]
            if swing_mode == "Single as-of date":
                cmd += ["--as-of-date", swing_as_of.strftime("%Y-%m-%d")]
            else:
                if swing_end < swing_as_of:
                    st.error("End date must be on/after the start date.")
                    st.stop()
                cmd += [
                    "--start-date", swing_as_of.strftime("%Y-%m-%d"),
                    "--end-date",   swing_end.strftime("%Y-%m-%d"),
                ]
            runner.enqueue(cmd, label="Swing Scanner")
            st.rerun()

    if _stop_swing:
        runner.stop()
        st.rerun()

    # ── Progress display (while running) ──
    if _swing_running:
        st.info(f"▶  Running: **{runner.current_label}**")
        _sw_prog: dict = {}
        try:
            if _SWING_SCANNER_PROGRESS_FILE.exists():
                _sw_prog = json.loads(_SWING_SCANNER_PROGRESS_FILE.read_text())
        except (OSError, json.JSONDecodeError):
            pass

        if _sw_prog:
            _sw_phase = _sw_prog.get("phase", "")
            _sw_step  = _sw_prog.get("step", "")
            _sw_pct   = float(_sw_prog.get("pct", 0.0))
            _sw_cur   = _sw_prog.get("current", 0)
            _sw_tot   = _sw_prog.get("total", 0)
            st.caption(f"**{_sw_phase.title()}**  —  {_sw_step}  ({_sw_cur} / {_sw_tot})")
            _progress_bar(_sw_pct)
        else:
            st.caption("Initialising swing scanner...")
            st.progress(0.0)

        with st.expander("Console output", expanded=True):
            st.code("\n".join(runner.lines[-100:]), language=None)

    # ── Completed state ──
    elif not runner.running and runner.rc is not None and "Swing Scanner" in (runner.current_label or ""):
        if runner.rc == 0:
            st.success("✅  Swing scanner finished successfully.")
        elif runner.rc in (-15, -2, 1):
            st.warning("⏹  Swing scanner stopped.")
        else:
            st.error(f"❌  Swing scanner failed (code {runner.rc})")
        if runner.lines:
            with st.expander("Console output", expanded=False):
                st.code("\n".join(runner.lines[-100:]), language=None)

    # ── Results display ──
    st.subheader("Latest Results")
    if _SWING_SCANNER_RESULTS_DIR.exists():
        # Recurse so subfolder runs (e.g. `mag7-q1/setups_*.tsv`) also surface here.
        _setup_tsvs = sorted(
            _SWING_SCANNER_RESULTS_DIR.rglob("setups_*.tsv"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if _setup_tsvs:
            _latest_tsv = _setup_tsvs[0]
            # Show a path relative to the results root so users can tell which
            # subfolder a file came from at a glance.
            try:
                _rel = _latest_tsv.relative_to(_SWING_SCANNER_RESULTS_DIR)
            except ValueError:
                _rel = _latest_tsv.name
            st.caption(f"File: `{_rel}`")
            try:
                _swing_df = pd.read_csv(_latest_tsv, sep="\t")
                if _swing_df.empty:
                    st.info("No setups found in the latest scan.")
                else:
                    # Sort by confidence descending for display.
                    if "confidence" in _swing_df.columns:
                        _swing_df = _swing_df.sort_values("confidence", ascending=False)
                    st.dataframe(_swing_df, use_container_width=True, hide_index=True)
                    st.metric("Setups found", len(_swing_df))
            except Exception as _e:
                st.error(f"Error reading results: {_e}")
        else:
            st.info("No swing-scanner results yet. Fill the form above and click Run.")
    else:
        st.info("No swing-scanner results yet. Fill the form above and click Run.")


# ─────────────────────────────────────────────────────────────────────────────
# Auto-refresh loop — single rerun at the bottom so ALL tabs stay current.
#
# Placing time.sleep + st.rerun() inside a tab block meant st.rerun() fired
# before later tabs were rendered, leaving them permanently blank during a run.
# Moving it here ensures every tab renders on every poll cycle.
# ─────────────────────────────────────────────────────────────────────────────

_lt_holder_check = _get_live_trader()
_lt_is_alive     = (
    _lt_holder_check.proc is not None
    and _lt_holder_check.proc.poll() is None
)

if runner.running:
    # Backtest / sweep in progress — poll at 0.8 s for smooth progress output.
    # Only log when output grew to avoid a line every 0.8 s during idle waits.
    _tick_lines = len(runner.lines)
    if _tick_lines != st.session_state.get("_tick_last_logged_lines", -1):
        _ui_log.debug(f"[ui] auto-rerun tick  lines={_tick_lines}  "
                      f"label={runner.current_label!r}")
        st.session_state["_tick_last_logged_lines"] = _tick_lines
    time.sleep(0.8)
    st.rerun()
elif _lt_is_alive or _LIVE_STATE_FILE.exists():
    # Live trader is active (or a state file exists from a recent session) —
    # poll at 3 s to match LiveTrader's state-file write cadence.
    time.sleep(3)
    st.rerun()
