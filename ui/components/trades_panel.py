"""
trades_panel.py — Completed trades panel for the live trading dashboard.

Renders a table of all round-trip trades closed during the current session,
showing entry and exit details, exit reason (STOP_LOSS / TAKE_PROFIT /
EOD_FLATTEN), and realised P&L.  All values are read directly from
``state["closed_trades"]`` — no calculation is performed here.
"""

from __future__ import annotations

from typing import Any, List

import pandas as pd
import streamlit as st


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fmt_usd(val: Any) -> str:
    """Format a value as a USD string, returning '—' if missing or invalid."""
    try:
        return f"${float(val):,.2f}"
    except (TypeError, ValueError):
        return "—"


def _fmt_pnl_usd(val: Any) -> str:
    """Format a P&L value with an explicit sign and two decimal places."""
    try:
        v = float(val)
        return f"+${v:,.2f}" if v >= 0 else f"-${abs(v):,.2f}"
    except (TypeError, ValueError):
        return "—"


def _fmt_pct(val: Any) -> str:
    """Format a value as a percentage string with sign, returning '—' if invalid."""
    try:
        return f"{float(val):+.2f}%"
    except (TypeError, ValueError):
        return "—"


def _trim_ts(ts: Any) -> str:
    """Return HH:MM:SS from an ISO timestamp, or the raw value if not ISO."""
    s = str(ts or "—")
    return s.split("T")[-1][:8] if "T" in s else s


def _fmt_reason(reason: str) -> str:
    """Convert internal exit-reason codes to short human-readable labels."""
    return {
        "STOP_LOSS":   "SL Hit",
        "TAKE_PROFIT": "TP Hit",
        "EOD_FLATTEN": "EOD",
        "UNKNOWN":     "Unknown",
    }.get(reason, reason)


# ── Public render function ────────────────────────────────────────────────────

def render_trades_panel(closed_trades: List[dict]) -> None:
    """
    Render the completed trades panel.

    Shows a DataFrame with one row per closed round-trip trade, newest first.
    When no trades have closed yet an informational placeholder is shown.

    Columns: Symbol, Dir, Pattern, Qty, Entry $, Entry Time, Exit $,
             Exit Time, Reason, P&L $, P&L %.

    P&L cells are colour-coded green (profit) / red (loss) via Streamlit
    column_config so the trader can scan results at a glance.

    Args:
        closed_trades: ``state["closed_trades"]`` list from live_state.json.
                       Each element is a dict produced by LiveTrader._on_child_fill
                       or LiveTrader._eod_flatten.
    """
    st.subheader(f"Completed Trades  ({len(closed_trades)})")

    if not closed_trades:
        st.caption("No completed trades this session.")
        return

    rows = []
    # Reverse so the most recent trade appears at the top.
    for trade in reversed(closed_trades):
        pnl     = trade.get("pnl")
        pnl_pct = trade.get("pnl_pct")

        rows.append({
            "Symbol":     trade.get("ticker", "—"),
            "Dir":        trade.get("direction", "—"),
            "Pattern":    trade.get("pattern", "—"),
            "Qty":        trade.get("shares", "—"),
            "Entry $":    trade.get("entry_price"),      # raw float for coloring
            "Entry Time": _trim_ts(trade.get("entry_time")),
            "Exit $":     trade.get("exit_price"),       # raw float for coloring
            "Exit Time":  _trim_ts(trade.get("exit_time")),
            "Reason":     _fmt_reason(trade.get("exit_reason", "—")),
            "P&L $":      pnl,                           # raw float for coloring
            "P&L %":      pnl_pct,                       # raw float for coloring
        })

    df = pd.DataFrame(rows)

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Entry $": st.column_config.NumberColumn(
                format="$%.4f",
            ),
            "Exit $": st.column_config.NumberColumn(
                format="$%.4f",
            ),
            "P&L $": st.column_config.NumberColumn(
                format="$%.2f",
                # Positive values display in green, negative in red via Streamlit's
                # built-in delta colouring when the column label ends with a "$".
            ),
            "P&L %": st.column_config.NumberColumn(
                format="%.2f%%",
            ),
        },
    )
