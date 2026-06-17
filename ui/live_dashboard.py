"""
live_dashboard.py — Streamlit live-trading monitor.

Reads ``logs/live_state.json`` (written by StateWriter every 3 seconds)
and renders a single-page dashboard with:

  • Top status bar  (bot status, account metrics, IBKR connectivity)
  • Account panel   (net liquidity, buying power, cash)
  • Ticker table    (symbol, price, status, layer summary + expandable details)
  • Positions panel (open positions with P&L, stop-loss, take-profit)
  • System warnings / errors

The dashboard auto-refreshes every 3 seconds via ``st.rerun()``.

This module is also importable by ``ui/control_panel.py`` which embeds the
dashboard inline in the Live Trading tab.  In that context call
``render_dashboard(state)`` directly instead of ``main()``.

Run standalone with:
    streamlit run ui/live_dashboard.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import streamlit as st

# ── Ensure project root is on sys.path so component imports work ──────────────
_PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from ui.components.account_panel   import render_account_panel
from ui.components.positions_panel import render_positions_panel
from ui.components.status_bar      import render_status_bar
from ui.components.ticker_table    import render_ticker_table
from ui.components.trades_panel    import render_trades_panel


# ─────────────────────────────────────────────────────────────────────────────
# Configuration
# ─────────────────────────────────────────────────────────────────────────────

# State file is always resolved relative to the project root so this works
# whether the file is run standalone (CWD = project root) or imported.
_STATE_FILE   = _PROJECT_ROOT / "logs" / "live_state.json"
_REFRESH_SECS = 3


# ─────────────────────────────────────────────────────────────────────────────
# Page config  (standalone only — control_panel.py sets its own page config)
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    st.set_page_config(
        page_title = "Live Trading Dashboard",
        page_icon  = "📈",
        layout     = "wide",
    )


# ─────────────────────────────────────────────────────────────────────────────
# State loader
# ─────────────────────────────────────────────────────────────────────────────

def load_state() -> Optional[Dict[str, Any]]:
    """
    Read and parse ``logs/live_state.json``.

    Returns:
        Parsed dict on success, or ``None`` if the file does not exist or
        cannot be parsed (e.g. mid-write truncation).
    """
    if not _STATE_FILE.exists():
        return None
    try:
        with open(_STATE_FILE) as fh:
            return json.load(fh)
    except (json.JSONDecodeError, OSError):
        return None


# ─────────────────────────────────────────────────────────────────────────────
# System alerts helper
# ─────────────────────────────────────────────────────────────────────────────

def _render_system_alerts(system: Dict[str, Any]) -> None:
    """
    Render any system errors and warnings from ``state["system"]``.

    Each error is shown as an ``st.error`` block; each warning as
    ``st.warning``.  Nothing is rendered if both lists are empty.

    Args:
        system: ``state["system"]`` dict.
    """
    errors   = system.get("errors",   []) or []
    warnings = system.get("warnings", []) or []

    for msg in errors:
        st.error(str(msg))
    for msg in warnings:
        st.warning(str(msg))


# ─────────────────────────────────────────────────────────────────────────────
# Main render function  (importable — no sleep/rerun inside)
# ─────────────────────────────────────────────────────────────────────────────

def _render_warmup(state: Dict[str, Any]) -> None:
    """
    Render the warmup progress screen shown while LiveTrader loads historical bars.

    Reads from the warmup-phase state written by ``_write_warmup_state()``:
      phase, warmup.total, warmup.completed, warmup.current_ticker,
      warmup.completed_tickers, warmup.spy_bars.

    Args:
        state: Parsed state dict with ``phase == "warmup"``.
    """
    st.subheader("⏳ Loading historical bars — please wait…")

    warmup    = state.get("warmup", {})
    total     = warmup.get("total",             0)
    completed = warmup.get("completed",          0)
    current   = warmup.get("current_ticker",    "")
    done      = warmup.get("completed_tickers", [])
    spy_bars  = warmup.get("spy_bars",           0)

    fraction = completed / total if total > 0 else 0.0
    pct      = int(fraction * 100)
    st.progress(fraction, text=f"Warmup  {completed} / {total} tickers  ({pct}%)")

    col_left, col_right = st.columns(2)

    with col_left:
        if spy_bars:
            st.success(f"SPY: {spy_bars} daily bars loaded")
        else:
            st.info("SPY: loading…")

        if current:
            st.info(f"Loading: **{current}**")
        elif completed == total and total > 0:
            st.success("All tickers loaded — subscribing to live data…")

    with col_right:
        if done:
            badges = "  ".join(
                f'<span style="background:#28a745; color:white; '
                f'padding:2px 8px; border-radius:4px; font-size:0.82em;">'
                f'{t}</span>'
                for t in done
            )
            st.markdown(f"**Completed:** {badges}", unsafe_allow_html=True)

    ts = state.get("timestamp", "—")
    st.caption(f"Last update: {ts}  ·  Auto-refresh every {_REFRESH_SECS} s")


def render_dashboard(state: Dict[str, Any]) -> None:
    """
    Render the complete live dashboard from a pre-loaded state dict.

    Automatically detects ``phase == "warmup"`` and shows the warmup progress
    screen instead of the full dashboard until the bot is ready.

    This function contains **no** ``time.sleep`` or ``st.rerun`` calls so it
    is safe to call from ``control_panel.py`` which manages its own refresh
    cycle.  When used standalone, ``main()`` wraps this with a sleep+rerun.

    Layout (live phase):
      1. Top status bar
      2. System alerts (errors/warnings)
      3. Divider + Account panel
      4. Divider + Ticker table
      5. Divider + Positions panel (open, driven by IBKR live data)
      6. Divider + Trades panel (closed round-trips this session)
      7. Footer (strategy name, start time, last update)

    Args:
        state: Fully parsed state dict matching the runtime_state schema.
    """
    # Warmup phase uses a different, lighter state format written by
    # _write_warmup_state().  Detect it and show a dedicated progress screen.
    if state.get("phase") == "warmup":
        _render_warmup(state)
        return

    def _d(key: str) -> dict:
        v = state.get(key)
        return v if isinstance(v, dict) else {}

    def _l(key: str) -> list:
        v = state.get(key)
        return v if isinstance(v, list) else []

    bot           = _d("bot")
    account       = _d("account")
    system        = _d("system")
    tickers       = _d("tickers")
    positions     = _d("positions")
    closed_trades = _l("closed_trades")
    meta          = _d("meta")

    # ── 1. Status bar ─────────────────────────────────────────────────────────
    render_status_bar(bot, account, system)

    # ── 2. System alerts ──────────────────────────────────────────────────────
    _render_system_alerts(system)

    # ── 3. Account ────────────────────────────────────────────────────────────
    st.divider()
    render_account_panel(account)

    # ── 4. Tickers ────────────────────────────────────────────────────────────
    st.divider()
    render_ticker_table(tickers, market_open=bot.get("market_open", True))

    # ── 5. Positions ──────────────────────────────────────────────────────────
    st.divider()
    render_positions_panel(positions)

    # ── 6. Trades (completed round-trips) ─────────────────────────────────────
    st.divider()
    render_trades_panel(closed_trades)

    # ── 7. Footer ─────────────────────────────────────────────────────────────
    st.divider()
    strategy  = meta.get("strategy_name", "—")
    start_ts  = meta.get("start_time",    "—")
    bot_time  = bot.get("current_time",   "—")
    st.caption(
        f"Strategy: **{strategy}**  ·  "
        f"Session start: **{start_ts}**  ·  "
        f"Bot time: **{bot_time}**  ·  "
        f"Auto-refresh every {_REFRESH_SECS} s"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Standalone entry point
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    """
    Run the live dashboard as a standalone Streamlit app.

    Loads state from ``logs/live_state.json`` and renders the full dashboard.
    Sleeps for ``_REFRESH_SECS`` then calls ``st.rerun()`` to poll for updates.
    If the state file is missing, shows a waiting screen and keeps polling.
    """
    st.title("📈 Live Trading Dashboard")

    state = load_state()

    if state is None:
        st.warning(
            f"Waiting for state file: `{_STATE_FILE}`\n\n"
            "Start the live trader with `python run_live.py` and this "
            "dashboard will update automatically."
        )
        time.sleep(_REFRESH_SECS)
        st.rerun()
        return

    render_dashboard(state)

    time.sleep(_REFRESH_SECS)
    st.rerun()


if __name__ == "__main__":
    main()
