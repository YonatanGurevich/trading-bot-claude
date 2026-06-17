"""
status_bar.py — Top status bar component for the live trading dashboard.

Renders a single horizontal row showing bot status, sub-status, account
metrics, and IBKR connectivity.  All data is read directly from the state
dict — no logic is performed here.
"""

from __future__ import annotations

from typing import Any, Dict, Optional

import streamlit as st


# ── Colour mappings ───────────────────────────────────────────────────────────

_STATUS_COLOURS: Dict[str, str] = {
    "RUNNING": "green",
    "STOPPED": "grey",
    "ERROR":   "red",
}

_SUB_STATUS_LABELS: Dict[str, str] = {
    "WAITING_FOR_BAR_CLOSE": "Waiting for bar close",
    "EVALUATING":            "Evaluating signals",
    "PLACING_ORDER":         "Placing order",
    "COOLDOWN":              "Cooldown",
    "IDLE":                  "Idle",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fmt_usd(val: Any) -> str:
    """Format a value as a USD string, returning '—' if missing or invalid."""
    try:
        return f"${float(val):,.2f}"
    except (TypeError, ValueError):
        return "—"


def _connected_badge(connected: Optional[bool]) -> str:
    """Return a coloured HTML badge for IBKR connection state."""
    if connected is True:
        colour, label = "#28a745", "IBKR Connected"
    elif connected is False:
        colour, label = "#dc3545", "IBKR Disconnected"
    else:
        colour, label = "#6c757d", "IBKR Unknown"
    return (
        f'<span style="background:{colour}; color:white; padding:3px 10px; '
        f'border-radius:4px; font-size:0.82em; font-weight:bold;">{label}</span>'
    )


def _status_badge(status: Optional[str]) -> str:
    """Return a coloured HTML badge for bot status."""
    colour = _STATUS_COLOURS.get(status or "", "#6c757d")
    label  = status or "—"
    return (
        f'<span style="background:{colour}; color:white; padding:3px 10px; '
        f'border-radius:4px; font-size:0.85em; font-weight:bold;">{label}</span>'
    )


# ── Public render function ────────────────────────────────────────────────────

def render_status_bar(bot: Dict[str, Any], account: Dict[str, Any], system: Dict[str, Any]) -> None:
    """
    Render the top status bar.

    Displays (left to right):
      • Bot status badge + sub-status label
      • Account net liquidity + buying power
      • IBKR connectivity badge + last heartbeat

    Args:
        bot:     ``state["bot"]`` dict.
        account: ``state["account"]`` dict.
        system:  ``state["system"]`` dict.
    """
    ibkr = system.get("ibkr", {})

    col_status, col_substatus, col_liquidity, col_bp, col_conn, col_hb = st.columns(
        [1.4, 2.2, 1.6, 1.6, 1.8, 2.2]
    )

    with col_status:
        st.markdown(_status_badge(bot.get("status")), unsafe_allow_html=True)

    with col_substatus:
        if bot.get("daily_loss_halted"):
            st.markdown(
                '<span style="background:#dc3545; color:white; padding:3px 10px; '
                'border-radius:4px; font-size:0.85em; font-weight:bold;">'
                'TRADING HALTED</span>',
                unsafe_allow_html=True,
            )
        else:
            raw_sub = bot.get("sub_status", "")
            label   = _SUB_STATUS_LABELS.get(raw_sub, raw_sub or "—")
            st.caption(f"**{label}**")

    with col_liquidity:
        st.metric("Net Liquidity", _fmt_usd(account.get("net_liquidity")))

    with col_bp:
        st.metric("Buying Power", _fmt_usd(account.get("buying_power")))

    with col_conn:
        st.markdown(_connected_badge(ibkr.get("connected")), unsafe_allow_html=True)

    with col_hb:
        hb = ibkr.get("last_heartbeat") or "—"
        # Trim to HH:MM:SS if it looks like an ISO timestamp
        if "T" in str(hb):
            hb = str(hb).split("T")[-1][:8]
        st.caption(f"Heartbeat: **{hb}**")
