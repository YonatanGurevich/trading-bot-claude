"""
ticker_table.py — Ticker overview table + per-ticker expandable detail rows.

Renders two sections:
  1. A DataFrame summary table (Symbol, Price, Status, Strategy Layers).
  2. One ``st.expander`` per ticker with a per-strategy layer breakdown,
     failure reason, last 15m candle OHLCV, and ticker state.

All data is read from ``state["tickers"]`` and ``state["bot"]``.
No trading logic is performed here — display only.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st


# ── Helpers ───────────────────────────────────────────────────────────────────

def _fmt_price(val: Any) -> str:
    """Format a price value, returning '—' for missing data."""
    try:
        return f"${float(val):.2f}"
    except (TypeError, ValueError):
        return "—"


# ── Status string ─────────────────────────────────────────────────────────────

def _ticker_status(ticker_data: Dict[str, Any], market_open: bool) -> str:
    """
    Derive a human-readable status string for a single ticker.

    Precedence:
      1. IN POSITION — state.in_position is True (shown regardless of market hours)
      2. Market Closed — market_open is False (suppresses cooldown / eligible noise)
      3. ELIGIBLE — any strategy's eligible flag is True
      4. COOLDOWN (N bars) — state.cooldown is True and market is open
      5. ✗ <layer> — first failing layer from the first strategy
      6. — — no evaluation data yet

    Args:
        ticker_data: One entry from ``state["tickers"]``.
        market_open: Whether the market is currently in regular trading hours.
    """
    state = ticker_data.get("state", {})

    # Always show open positions — even outside market hours
    if state.get("in_position"):
        return "IN POSITION"

    # When market is closed, cooldown and eligibility are stale — hide them
    if not market_open:
        return "Market Closed"

    # Top-level eligible flag (True if any strategy is eligible)
    if ticker_data.get("eligible"):
        return "ELIGIBLE"

    if state.get("cooldown"):
        remaining = state.get("cooldown_remaining", 0)
        return f"COOLDOWN ({remaining} bars)"

    # Fall back to the first strategy's failed layer
    strategies = ticker_data.get("strategies", {})
    for strat_data in strategies.values():
        failed = strat_data.get("failed_layer")
        if failed:
            return f"✗ {failed}"

    return "—"


# ── Layer summary string (for table column) ───────────────────────────────────

def _layers_summary(ticker_data: Dict[str, Any], market_open: bool) -> str:
    """
    Build a compact multi-strategy layer summary for the table cell.

    When market is closed, returns "—" to avoid showing stale scores.
    For each strategy, shows ``passed/total`` and the first failing layer
    if not eligible.

    Args:
        ticker_data: One entry from ``state["tickers"]``.
        market_open: Whether the market is currently in regular trading hours.
    """
    if not market_open:
        return "—"

    strategies = ticker_data.get("strategies", {})
    if not strategies:
        return "—"

    parts: List[str] = []
    for name, strat in strategies.items():
        layers    = {k: v for k, v in strat.get("layers", {}).items() if not k.startswith("_")}
        eligible  = strat.get("eligible", False)
        failed    = strat.get("failed_layer")

        # Dummy strategy has no layers — show a fixed label instead of "0/0"
        if name == "dummy":
            parts.append("dummy: always ✓" if eligible else "dummy: ✗")
            continue

        non_skip  = [v for v in layers.values() if not v.get("skipped")]
        total     = len(non_skip)
        passed_n  = sum(1 for v in non_skip if v.get("passed"))

        summary = f"{name}: {passed_n}/{total}"
        if not eligible and failed:
            layer_data = layers.get(failed, {})
            s = layer_data.get("score",    "?")
            r = layer_data.get("required", "?")
            summary += f" ✗{failed} {s}/{r}"
        elif eligible:
            summary += " ✓"
        parts.append(summary)

    return "  |  ".join(parts)


# ── Layer detail table ────────────────────────────────────────────────────────

def _render_strategy_section(name: str, strat: Dict[str, Any]) -> None:
    """
    Render one strategy's layer breakdown inside the ticker expander.

    Shows a layers table and an eligible/failed alert beneath it.

    Args:
        name:  Strategy name (e.g. "confluence", "bearish").
        strat: One entry from ``ticker["strategies"]``.
    """
    label_map = {
        "confluence":            "Bullish Confluence",
        "bearish":               "Bearish Confluence",
        "bullish_consolidation": "Higher Lows Breakout",
        "bearish_consolidation": "Lower Highs Breakdown",
        "dummy":                 "Always Buy (Test)",
    }
    icon_map = {
        "confluence":            "🐂",
        "bearish":               "🐻",
        "bullish_consolidation": "🐂",
        "bearish_consolidation": "🐻",
        "dummy":                 "🧪",
    }

    icon  = icon_map.get(name, "")
    label = label_map.get(name, name)
    st.markdown(f"**{icon} {label}**")

    layers = {k: v for k, v in strat.get("layers", {}).items() if not k.startswith("_")}
    if not layers:
        if name == "dummy":
            st.info("No layers — fires a long order on every 15m bar.")
        else:
            st.caption("No layer data available.")
        if strat.get("eligible"):
            st.success("All layers passed — signal eligible.")
        return

    rows = []
    for layer_name, layer in layers.items():
        rows.append({
            "Layer":    layer_name,
            "Passed":   "✓" if layer.get("passed") else ("—" if layer.get("skipped") else "✗"),
            "Score":    layer.get("score",    "—"),
            "Required": layer.get("required", "—"),
            "Skipped":  "yes" if layer.get("skipped") else "",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    # Eligible / failed alert — per strategy, not per ticker
    failed_layer     = strat.get("failed_layer")
    failed_condition = strat.get("failed_condition")
    if strat.get("eligible"):
        st.success("All layers passed — signal eligible.")
    elif failed_layer:
        detail = f" — condition `{failed_condition}`" if failed_condition else ""
        st.error(f"Failed at layer `{failed_layer}`{detail}")
    else:
        st.caption("Not yet evaluated.")


# ── Public render function ────────────────────────────────────────────────────

def render_ticker_table(tickers: Dict[str, Any], market_open: bool) -> None:
    """
    Render the full ticker component: summary table + expandable detail rows.

    Summary table columns:
      Symbol | Price | Status | Strategy Layers

    Expandable detail (per ticker):
      • One section per active strategy (layers table + eligible/failed alert)
      • Last 15m candle OHLCV (when available)
      • Ticker state (in position / cooldown)

    Args:
        tickers:     ``state["tickers"]`` dict (keyed by symbol).
        market_open: ``state["bot"]["market_open"]`` — controls status display.
    """
    st.subheader(f"Tickers  ({len(tickers)})")

    if not tickers:
        st.info("No ticker data available yet.")
        return

    # ── 1. Summary table ──────────────────────────────────────────────────────
    rows: List[Dict] = []
    for symbol, data in tickers.items():
        rows.append({
            "Symbol":          symbol,
            "Price":           _fmt_price(data.get("price", {}).get("last")),
            "Status":          _ticker_status(data, market_open),
            "Strategy Layers": _layers_summary(data, market_open),
        })

    st.dataframe(
        pd.DataFrame(rows),
        width="stretch",
        hide_index          = True,
    )

    # ── 2. Expandable detail rows ─────────────────────────────────────────────
    if not market_open:
        st.caption(
            "Market is closed — showing last session's prices and scores.  "
            "Layer evaluation resumes when bars arrive at market open (09:30 ET)."
        )

    for symbol, data in tickers.items():
        state      = data.get("state",      {})
        strategies = data.get("strategies", {})

        status_str     = _ticker_status(data, market_open)
        expander_title = f"{symbol}  —  {status_str}"

        with st.expander(expander_title, expanded=False):
            strat_col, candle_col = st.columns(2)

            # ── Left: per-strategy layer breakdown ────────────────────────────
            with strat_col:
                if not market_open:
                    st.info(
                        "Market is closed.  "
                        "Scores below are from the last completed trading session."
                    )
                if strategies:
                    for strat_name, strat_data in strategies.items():
                        _render_strategy_section(strat_name, strat_data)
                        st.divider()
                else:
                    st.caption("No strategy data available.")

            # ── Right: last candle + ticker state ─────────────────────────────
            with candle_col:
                candle = data.get("last_candle")
                if candle:
                    st.markdown("**Last 15m Candle**")
                    candle_rows = [
                        {"Field": "Time",   "Value": candle.get("time",   "—")},
                        {"Field": "Open",   "Value": _fmt_price(candle.get("open"))},
                        {"Field": "High",   "Value": _fmt_price(candle.get("high"))},
                        {"Field": "Low",    "Value": _fmt_price(candle.get("low"))},
                        {"Field": "Close",  "Value": _fmt_price(candle.get("close"))},
                        {"Field": "Volume", "Value": f"{candle.get('volume', 0):,}"},
                    ]
                    st.dataframe(
                        pd.DataFrame(candle_rows),
                        width="stretch",
                        hide_index          = True,
                    )
                else:
                    st.caption("No candle data available.")

                # Ticker state callout — only meaningful during market hours
                if state.get("in_position"):
                    st.info("Currently in an open position.")
                elif market_open and state.get("cooldown"):
                    remaining = state.get("cooldown_remaining", 0)
                    st.warning(f"Cooldown active — {remaining} bar(s) remaining.")
