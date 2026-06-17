"""
positions_panel.py — Open positions panel for the live trading dashboard.

Renders a table of all currently open positions including P&L, stop-loss,
take-profit, and entry timing.  All values are read directly from
``state["positions"]`` — no P&L calculation is performed here.
"""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
import streamlit as st


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fmt_usd(val: Any) -> str:
    """Format a value as a USD string, returning '—' if missing or invalid."""
    try:
        return f"${float(val):,.2f}"
    except (TypeError, ValueError):
        return "—"


def _fmt_pct(val: Any) -> str:
    """Format a value as a percentage string, returning '—' if missing or invalid."""
    try:
        return f"{float(val):+.2f}%"
    except (TypeError, ValueError):
        return "—"


def _trim_ts(ts: Any) -> str:
    """Return HH:MM:SS from an ISO timestamp, or the raw value if not ISO."""
    s = str(ts or "—")
    return s.split("T")[-1][:8] if "T" in s else s


# ── Public render function ────────────────────────────────────────────────────

def render_positions_panel(positions: Dict[str, Any]) -> None:
    """
    Render the open positions panel.

    Shows a DataFrame with one row per open position.  When there are no
    open positions an informational placeholder is shown instead.

    Columns: Symbol, Direction, Qty, Entry, Current, P&L ($), P&L (%),
             Stop-Loss, Take-Profit, RR, Entry Time, Bars In.

    Args:
        positions: ``state["positions"]`` dict (keyed by symbol).
                   An empty dict or None both render as "no open positions".
    """
    st.subheader(f"Open Positions  ({len(positions)})")

    if not positions:
        st.info("No open positions.")
        return

    rows = []
    for symbol, pos in positions.items():
        pnl     = pos.get("pnl",    {})
        risk    = pos.get("risk",   {})
        timing  = pos.get("timing", {})

        rows.append({
            "Symbol":     symbol,
            "Direction":  pos.get("direction", "—"),
            "Qty":        str(pos["quantity"]) if pos.get("quantity") is not None else "—",
            "Entry":      _fmt_usd(pos.get("entry_price")),
            "Current":    _fmt_usd(pos.get("current_price")),
            "P&L ($)":    _fmt_usd(pnl.get("unrealized")),
            "P&L (%)":    _fmt_pct(pnl.get("percent")),
            "Stop-Loss":  _fmt_usd(risk.get("stop_loss")),
            "Take-Profit":_fmt_usd(risk.get("take_profit")),
            "RR":         str(risk["risk_reward_ratio"]) if risk.get("risk_reward_ratio") is not None else "—",
            "Entry Time": _trim_ts(timing.get("entry_time")),
            "Bars In":    str(timing["bars_since_entry"]) if timing.get("bars_since_entry") is not None else "—",
        })

    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index          = True,
    )
