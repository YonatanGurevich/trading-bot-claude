"""
account_panel.py — Account summary panel for the live trading dashboard.

Renders account balance metrics and the last update timestamp.
All data is read directly from ``state["account"]`` — no logic performed here.
"""

from __future__ import annotations

from typing import Any, Dict

import streamlit as st


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fmt_usd(val: Any) -> str:
    """Format a value as a USD string, returning '—' if missing or invalid."""
    try:
        return f"${float(val):,.2f}"
    except (TypeError, ValueError):
        return "—"


def _trim_ts(ts: Any) -> str:
    """Return HH:MM:SS from an ISO timestamp, or the raw value if not ISO."""
    s = str(ts or "—")
    return s.split("T")[-1][:8] if "T" in s else s


# ── Public render function ────────────────────────────────────────────────────

def render_account_panel(account: Dict[str, Any]) -> None:
    """
    Render the account balance panel.

    Displays net liquidity, buying power, cash, currency, and last update
    time as Streamlit metric widgets.

    Args:
        account: ``state["account"]`` dict.  Missing keys are shown as '—'.
    """
    st.subheader("Account")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Net Liquidity",  _fmt_usd(account.get("net_liquidity")))
    col2.metric("Buying Power",   _fmt_usd(account.get("buying_power")))
    col3.metric("Cash",           _fmt_usd(account.get("cash")))
    col4.metric(
        "Currency",
        account.get("currency") or "—",
    )

    # ── Daily P&L row ────────────────────────────────────────────────────
    daily_pnl_usd = account.get("daily_pnl_usd")
    daily_pnl_pct = account.get("daily_pnl_pct")
    halted        = account.get("daily_loss_halted", False)

    pnl_usd_str = _fmt_usd(daily_pnl_usd) if daily_pnl_usd is not None else "—"
    pnl_pct_str = f"{daily_pnl_pct:+.2f}%" if daily_pnl_pct is not None else "—"

    pnl_col1, pnl_col2, _ = st.columns(3)
    pnl_col1.metric("Daily P&L", pnl_usd_str, delta=pnl_pct_str)
    pnl_col2.metric("Daily P&L %", pnl_pct_str)

    if halted:
        st.error(
            "🚨 **DAILY LOSS LIMIT HIT** — Trading halted for the day. "
            "No new entries until next trading day."
        )

    last_update = _trim_ts(account.get("last_update"))
    st.caption(f"Last account update: **{last_update}**")
