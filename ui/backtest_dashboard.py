"""
dashboard.py — Streamlit dashboard for backtest trade analysis.

Charts:
  1. Equity curve       — cumulative % gain/loss over the full simulation
  2. P&L by ticker      — net P&L bar chart, sorted best→worst
  3. Per-ticker equity  — one cumulative P&L line per ticker
  4. Per-strategy equity — one cumulative P&L line per strategy
  5. Intraday entry performance — win/loss counts per 15-min bucket (dark theme)

Sidebar controls:
  - Account size         — base capital for % calculations (default $100,000)
  - Commission per trade — $5 buy + $5 sell = $10 total (configurable)
  - Capital gains tax %  — applied to net positive gains per period (default 25%)
  - Tax period           — Monthly or Yearly

Usage:
    streamlit run dashboard.py
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(page_title="Backtest Dashboard", layout="wide")
st.title("Backtest Dashboard")

# ── Sidebar — cost / tax settings ─────────────────────────────────────────────

with st.sidebar:
    st.header("Cost & Tax Settings")
    account_size = st.number_input(
        "Account size ($)",
        min_value    = 1_000,
        max_value    = 10_000_000,
        value        = 100_000,
        step         = 1_000,
        format       = "%d",
        help         = "Base capital used to convert dollar P&L to percentage returns.",
    )
    commission_per_trade = st.number_input(
        "Commission per trade ($)",
        min_value = 0.0,
        max_value = 100.0,
        value     = 10.0,
        step      = 0.5,
        format    = "%.2f",
        help      = "$5 buy + $5 sell = $10 total per round-trip.",
    )
    cap_gains_rate = st.slider(
        "Capital gains tax (%)",
        min_value = 0,
        max_value = 50,
        value     = 25,
        step      = 1,
        help      = "Applied to net positive gains in each tax period.",
    )
    tax_period = st.radio(
        "Tax period",
        options   = ["Monthly", "Yearly"],
        index     = 0,
        help      = "Frequency at which capital gains tax is calculated.",
    )

# ── File selection ────────────────────────────────────────────────────────────

logs_dir = Path("data/simulation-results")

# Recursively find all trade journals, newest-modified first.
all_tsv: list[Path] = (
    sorted(
        (p for p in logs_dir.rglob("trades_*.tsv") if not p.name.endswith("_analytics.tsv")),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if logs_dir.exists()
    else []
)

if not all_tsv:
    st.error("No trades_*.tsv files found in data/simulation-results/. Run a backtest first.")
    st.stop()

# Derive the unique set of folders that contain at least one trade journal.
# Folders are shown relative to logs/ for readability; root files map to ".".
folders: list[Path] = list(
    dict.fromkeys(p.parent for p in all_tsv)   # dict preserves insertion order
)

col_folder, col_file = st.columns([1, 2])

with col_folder:
    selected_folder: Path = st.selectbox(
        "Folder",
        options  = folders,
        format_func = lambda p: (
            str(p.relative_to(logs_dir)) if p != logs_dir else "simulation-results/ (root)"
        ),
    )

with col_file:
    folder_files = [p for p in all_tsv if p.parent == selected_folder]
    selected_path: Path = st.selectbox(
        "Trade journal",
        options      = folder_files,
        format_func  = lambda p: p.name,
    )

# ── Parsing helpers ───────────────────────────────────────────────────────────

# Actions that represent a real closed trade (have a dollar P&L)
_CLOSED_ACTIONS = {"TP_HIT", "SL_HIT", "EOD"}


def _parse_pnl(cell: str) -> float | None:
    """
    Extract the dollar amount from a PNL cell such as '+413.70 (+2.72%)'.
    Returns None when the cell is '-' (ENTRY row) or unparseable.
    """
    if not isinstance(cell, str) or cell.strip() in ("-", ""):
        return None
    m = re.match(r"([+-]?\d[\d,]*\.?\d*)", cell.strip())
    return float(m.group(1).replace(",", "")) if m else None


@st.cache_data
def load_exits(path: str) -> pd.DataFrame:
    """
    Read the TSV and return only the closed-trade exit rows with P&L parsed.

    Columns added:
      PNL_VALUE   — float dollar P&L for this trade
      PORTFOLIO_F — float portfolio value after this trade (NaN when not tracked)
    """
    df = pd.read_csv(path, sep="\t", dtype=str)
    df.columns = df.columns.str.strip()
    df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"], errors="coerce")

    # Keep only real exits with a dollar P&L
    exits = df[df["ACTION"].isin(_CLOSED_ACTIONS)].copy()
    exits["PNL_VALUE"] = exits["PNL"].apply(_parse_pnl)
    exits = exits.dropna(subset=["PNL_VALUE"])
    exits = exits.sort_values("TIMESTAMP").reset_index(drop=True)

    # Parse portfolio column (may be "-" when portfolio tracking is disabled)
    exits["PORTFOLIO_F"] = pd.to_numeric(
        exits["PORTFOLIO"].str.replace(",", "", regex=False),
        errors="coerce",
    )

    # ── Parse analytics context columns (written on EXIT rows since v2) ──────
    _NUMERIC_CTX = [
        "SPX_GAP_PCT", "TICKER_GAP_PCT",
        "SPX_5D_PCT", "SPX_20D_PCT",
        "TICKER_5D_PCT", "TICKER_20D_PCT",
        "VIX_LEVEL",
    ]
    for col in _NUMERIC_CTX:
        if col in exits.columns:
            exits[col] = pd.to_numeric(exits[col], errors="coerce")

    if "SPX_ABOVE_200MA" in exits.columns:
        exits["SPX_ABOVE_200MA"] = exits["SPX_ABOVE_200MA"].str.strip().str.lower() == "true"

    if "ENTRY_HOUR" in exits.columns:
        exits["ENTRY_HOUR"] = pd.to_numeric(exits["ENTRY_HOUR"], errors="coerce")

    # SECTOR stays as string — no conversion needed

    # Flag: True when at least one context column has non-null data
    _any_ctx = _NUMERIC_CTX + ["SPX_ABOVE_200MA", "ENTRY_HOUR", "SECTOR"]
    _present = [c for c in _any_ctx if c in exits.columns]
    exits["_HAS_CONTEXT"] = exits[_present].notna().any(axis=1) if _present else False

    return exits


exits = load_exits(str(selected_path))

if exits.empty:
    st.warning("No closed trades found in this file.")
    st.stop()

# ── Derived series ────────────────────────────────────────────────────────────

exits["CUMULATIVE_PNL"] = exits["PNL_VALUE"].cumsum()
exits["CUMULATIVE_PCT"] = exits["CUMULATIVE_PNL"] / account_size * 100

winners      = exits[exits["PNL_VALUE"] > 0]
losers       = exits[exits["PNL_VALUE"] <= 0]
net_pnl      = exits["PNL_VALUE"].sum()
gross_profit = winners["PNL_VALUE"].sum()
gross_loss   = losers["PNL_VALUE"].sum()
win_rate     = len(winners) / len(exits) * 100
profit_factor = (
    abs(gross_profit / gross_loss) if gross_loss != 0
    else (float("inf") if gross_profit > 0 else 0.0)
)
pf_str = f"{profit_factor:.2f}" if profit_factor != float("inf") else "∞"

# ── Cost calculations ─────────────────────────────────────────────────────────

total_commission = len(exits) * commission_per_trade
pnl_after_commission = net_pnl - total_commission

# Capital gains tax: group P&L by period; tax applies only when the period
# closes with a net positive gain.  Losses in one period do NOT offset gains
# in another (conservative worst-case, matching how many jurisdictions work).
_period_key = "YE" if tax_period == "Yearly" else "ME"
_period_pnl = (
    exits.set_index("TIMESTAMP")["PNL_VALUE"]
    .resample(_period_key)
    .sum()
)
# Tax is owed only on periods with a net gain; losing periods = $0 tax.
capital_gains_tax = float(
    (_period_pnl[_period_pnl > 0] * (cap_gains_rate / 100)).sum()
)

net_after_all = pnl_after_commission - capital_gains_tax
net_pct       = net_pnl / account_size * 100
net_after_pct = net_after_all / account_size * 100

# ── Summary metrics ───────────────────────────────────────────────────────────

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Trades",        len(exits))
c2.metric("Winners",       len(winners))
c3.metric("Losers",        len(losers))
c4.metric("Win Rate",      f"{win_rate:.1f}%")
c5.metric("Net P&L",       f"${net_pnl:+,.2f}", f"{net_pct:+.2f}%")
c6.metric("Profit Factor", pf_str)

# ── Expected returns after costs ──────────────────────────────────────────────

st.subheader("Expected Returns After Costs")

ec1, ec2, ec3, ec4 = st.columns(4)
ec1.metric(
    "Gross P&L",
    f"${net_pnl:+,.2f}",
    f"{net_pct:+.2f}% of ${account_size:,}",
)
ec2.metric(
    f"Commission ({len(exits)} trades × ${commission_per_trade:.0f})",
    f"-${total_commission:,.2f}",
    f"P&L after: ${pnl_after_commission:+,.2f}",
    delta_color = "inverse",
)
ec3.metric(
    f"Capital Gains Tax ({cap_gains_rate}% · {tax_period})",
    f"-${capital_gains_tax:,.2f}",
    f"Taxable periods: {int((_period_pnl > 0).sum())}",
    delta_color = "inverse",
)
ec4.metric(
    "Net After Commission + Tax",
    f"${net_after_all:+,.2f}",
    f"{net_after_pct:+.2f}% of account",
    delta_color = "normal",
)

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Chart 1 — Equity curve (cumulative % gain/loss across all trades)
# ─────────────────────────────────────────────────────────────────────────────

st.subheader("Equity Curve — Cumulative % Gain / Loss")

_equity_color = "royalblue"

fig_equity = go.Figure()

# Prepend a zero-origin point so the curve starts at 0% at the first trade date
_zero_ts  = exits["TIMESTAMP"].iloc[0]
_ts_list  = [_zero_ts] + exits["TIMESTAMP"].tolist()
_pct_list = [0.0]      + exits["CUMULATIVE_PCT"].tolist()
# Mirror dollar values for the secondary hover info
_pnl_list = [0.0]      + exits["CUMULATIVE_PNL"].tolist()

fig_equity.add_trace(go.Scatter(
    x             = _ts_list,
    y             = _pct_list,
    mode          = "lines",
    name          = "Cumulative %",
    line          = dict(color=_equity_color, width=2),
    fill          = "tozeroy",
    fillcolor     = "rgba(65,105,225,0.08)",
    customdata    = _pnl_list,
    hovertemplate = (
        "%{x|%Y-%m-%d %H:%M}<br>"
        "Return: %{y:+.2f}%<br>"
        "P&L: $%{customdata:+,.2f}"
        "<extra></extra>"
    ),
))
fig_equity.add_hline(y=0, line_color="gray", line_dash="dash", line_width=1)
fig_equity.update_layout(
    xaxis_title = "Date",
    yaxis_title = f"Cumulative Return (% of ${account_size:,})",
    yaxis       = dict(ticksuffix="%"),
    hovermode   = "x unified",
    height      = 380,
    margin      = dict(t=20),
)
st.plotly_chart(fig_equity, width="stretch")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Chart 2 — P&L by ticker (bar chart)
# ─────────────────────────────────────────────────────────────────────────────

st.subheader("Net P&L by Ticker")

ticker_pnl = (
    exits.groupby("TICKER")["PNL_VALUE"]
    .agg(net_pnl="sum", trades="count")
    .reset_index()
    .sort_values("net_pnl", ascending=False)
)

_bar_colors = [
    "rgba(34,197,94,0.85)" if v >= 0 else "rgba(239,68,68,0.85)"
    for v in ticker_pnl["net_pnl"]
]

fig_bar = go.Figure(go.Bar(
    x             = ticker_pnl["TICKER"],
    y             = ticker_pnl["net_pnl"],
    marker_color  = _bar_colors,
    text          = [f"${v:+,.2f}" for v in ticker_pnl["net_pnl"]],
    textposition  = "outside",
    customdata    = ticker_pnl["trades"],
    hovertemplate = (
        "<b>%{x}</b><br>"
        "Net P&L: $%{y:+,.2f}<br>"
        "Trades: %{customdata}<extra></extra>"
    ),
))
fig_bar.add_hline(y=0, line_color="gray", line_width=1)
fig_bar.update_layout(
    xaxis_title = "Ticker",
    yaxis_title = "Net P&L ($)",
    height      = 380,
    margin      = dict(t=20),
)
st.plotly_chart(fig_bar, width="stretch")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Chart 3 — Per-ticker cumulative P&L (one line per ticker)
# ─────────────────────────────────────────────────────────────────────────────

st.subheader("Cumulative P&L per Ticker")

tickers = ticker_pnl["TICKER"].tolist()   # already sorted best→worst

fig_tickers = go.Figure()

for ticker in tickers:
    df_t = exits[exits["TICKER"] == ticker].sort_values("TIMESTAMP").copy()
    df_t["CUM_PNL"] = df_t["PNL_VALUE"].cumsum()

    # Prepend origin point so each line starts at $0
    _t0  = df_t["TIMESTAMP"].iloc[0]
    _ts  = [_t0] + df_t["TIMESTAMP"].tolist()
    _cum = [0.0] + df_t["CUM_PNL"].tolist()

    fig_tickers.add_trace(go.Scatter(
        x             = _ts,
        y             = _cum,
        mode          = "lines+markers",
        name          = ticker,
        marker        = dict(size=5),
        hovertemplate = f"<b>{ticker}</b><br>%{{x|%Y-%m-%d %H:%M}}<br>P&L: $%{{y:+,.2f}}<extra></extra>",
    ))

fig_tickers.add_hline(y=0, line_color="gray", line_dash="dash", line_width=1)
fig_tickers.update_layout(
    xaxis_title = "Date",
    yaxis_title = "Cumulative P&L ($)",
    hovermode   = "x unified",
    height      = 500,
    margin      = dict(t=20),
    legend      = dict(
        orientation = "h",
        yanchor     = "top",
        y           = -0.15,
        xanchor     = "center",
        x           = 0.5,
    ),
)
st.plotly_chart(fig_tickers, width="stretch")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Chart 4 — Cumulative P&L per Strategy
# ─────────────────────────────────────────────────────────────────────────────

st.subheader("Cumulative P&L per Strategy")

# Strategy name lives in NOTES on both ENTRY and EXIT rows (since the pattern
# is written to every row by TradeLogger).  Exit rows that pre-date this change
# may have an empty NOTES; fall back to "unknown" for those.
exits["STRATEGY"] = exits["NOTES"].fillna("").str.strip().replace("", "unknown")

_strategy_order = exits.groupby("STRATEGY")["PNL_VALUE"].sum().sort_values(ascending=False).index.tolist()

# Colour palette — distinct colours per strategy
_STRAT_COLORS = {
    "confluence":            "royalblue",
    "bearish":               "tomato",
    "bullish_consolidation": "mediumseagreen",
    "bearish_consolidation": "darkorange",
    "unknown":               "gray",
}

fig_strat = go.Figure()

for strat in _strategy_order:
    df_s = exits[exits["STRATEGY"] == strat].sort_values("TIMESTAMP").copy()
    df_s["CUM_PNL"] = df_s["PNL_VALUE"].cumsum()

    # Prepend origin point so each line starts at $0
    _t0  = df_s["TIMESTAMP"].iloc[0]
    _ts  = [_t0] + df_s["TIMESTAMP"].tolist()
    _cum = [0.0] + df_s["CUM_PNL"].tolist()

    net = df_s["PNL_VALUE"].sum()
    color = _STRAT_COLORS.get(strat, "gray")

    fig_strat.add_trace(go.Scatter(
        x             = _ts,
        y             = _cum,
        mode          = "lines+markers",
        name          = f"{strat}  (${net:+,.0f})",
        line          = dict(color=color, width=2),
        marker        = dict(size=4, color=color),
        hovertemplate = (
            f"<b>{strat}</b><br>"
            "%{x|%Y-%m-%d %H:%M}<br>"
            "Cumulative P&L: $%{y:+,.2f}"
            "<extra></extra>"
        ),
    ))

fig_strat.add_hline(y=0, line_color="gray", line_dash="dash", line_width=1)
fig_strat.update_layout(
    xaxis_title = "Date",
    yaxis_title = "Cumulative P&L ($)",
    hovermode   = "x unified",
    height      = 420,
    margin      = dict(t=20),
    legend      = dict(
        orientation = "h",
        yanchor     = "top",
        y           = -0.18,
        xanchor     = "center",
        x           = 0.5,
    ),
)
st.plotly_chart(fig_strat, width="stretch")

st.divider()

# ─────────────────────────────────────────────────────────────────────────────
# Chart 5 — Intraday Entry Performance (Toxic vs Golden Windows)
# ─────────────────────────────────────────────────────────────────────────────

st.subheader("Intraday Entry Performance — Toxic vs Golden Windows")


@st.cache_data
def build_entry_pairs(path: str) -> pd.DataFrame:
    """
    Reconstruct (entry_timestamp, pnl) pairs by matching each ENTRY row
    with its next exit (TP_HIT, SL_HIT, EOD) for the same ticker.

    Uses a per-ticker FIFO queue so trades that overlap in time are matched
    in chronological order.
    """
    df = pd.read_csv(path, sep="\t", dtype=str)
    df.columns = df.columns.str.strip()
    df["TIMESTAMP"] = pd.to_datetime(df["TIMESTAMP"], errors="coerce")
    df = df.sort_values("TIMESTAMP")

    entry_queues: dict[str, deque] = defaultdict(deque)
    pairs: list[dict] = []

    for _, row in df.iterrows():
        action = row["ACTION"]
        if action == "ENTRY":
            entry_queues[row["TICKER"]].append(row["TIMESTAMP"])
        elif action in _CLOSED_ACTIONS:
            pnl = _parse_pnl(row["PNL"])
            if pnl is not None and entry_queues[row["TICKER"]]:
                entry_ts = entry_queues[row["TICKER"]].popleft()
                pairs.append({"entry_time": entry_ts, "pnl": pnl})

    return (
        pd.DataFrame(pairs)
        if pairs
        else pd.DataFrame(columns=["entry_time", "pnl"])
    )


# All 15-minute slots from 09:30 to 15:45 (inclusive).
# 15:45 is the last possible bucket; entries are blocked at/after 15:30 but
# we keep 15:30 and 15:45 so the x-axis extends to the full 16:00 close.
_ALL_SLOTS: list[str] = []
_h, _m = 9, 30
while (_h, _m) < (16, 0):
    _ALL_SLOTS.append(f"{_h:02d}:{_m:02d}")
    _m += 15
    if _m >= 60:
        _m -= 60
        _h += 1

pairs_df = build_entry_pairs(str(selected_path))

if pairs_df.empty:
    st.info("No matched entry/exit pairs found — run a backtest to populate this chart.")
else:
    # Floor each entry timestamp to the nearest 15-min boundary
    pairs_df["bucket"] = pairs_df["entry_time"].apply(
        lambda ts: ts.replace(minute=(ts.minute // 15) * 15, second=0, microsecond=0)
    )
    pairs_df["bucket_str"] = pairs_df["bucket"].dt.strftime("%H:%M")
    pairs_df["is_win"]     = pairs_df["pnl"] > 0

    wins_by_bucket   = pairs_df[pairs_df["is_win"]].groupby("bucket_str").size()
    losses_by_bucket = pairs_df[~pairs_df["is_win"]].groupby("bucket_str").size()

    wins   = [int(wins_by_bucket.get(s, 0))   for s in _ALL_SLOTS]
    losses = [int(losses_by_bucket.get(s, 0)) for s in _ALL_SLOTS]
    totals = [w + l for w, l in zip(wins, losses)]

    # Win-rate annotation text: shown above each bar pair that has ≥1 trade.
    # Positioned just above the taller of the two bars in the group.
    annotations = []
    for slot, w, l, total in zip(_ALL_SLOTS, wins, losses, totals):
        if total == 0:
            continue
        win_rate = w / total * 100
        annotations.append(dict(
            x         = slot,
            y         = max(w, l) + 0.25,
            text      = f"{win_rate:.0f}%",
            showarrow = False,
            font      = dict(size=9, color="#e0e0e0"),
            xanchor   = "center",
            yanchor   = "bottom",
        ))

    fig_intraday = go.Figure()

    fig_intraday.add_trace(go.Bar(
        x             = _ALL_SLOTS,
        y             = wins,
        name          = "Win",
        marker_color  = "rgba(34,197,94,0.85)",
        hovertemplate = "<b>%{x}</b>  Win<br>Trades: %{y}<extra></extra>",
    ))
    fig_intraday.add_trace(go.Bar(
        x             = _ALL_SLOTS,
        y             = losses,
        name          = "Loss",
        marker_color  = "rgba(239,68,68,0.85)",
        hovertemplate = "<b>%{x}</b>  Loss<br>Trades: %{y}<extra></extra>",
    ))

    fig_intraday.update_layout(
        template    = "plotly_dark",
        barmode     = "group",
        bargap      = 0.25,
        bargroupgap = 0.05,
        annotations = annotations,
        xaxis       = dict(
            title      = "Entry Time (ET)",
            tickangle  = -45,
            tickfont   = dict(size=10),
            # Force all slots to appear even when a bucket has 0 trades
            type       = "category",
        ),
        yaxis       = dict(
            title      = "Number of Trades",
            tickformat = "d",
            rangemode  = "tozero",
        ),
        height      = 480,
        margin      = dict(t=50, b=80),
        legend      = dict(
            orientation = "h",
            yanchor     = "bottom",
            y           = 1.02,
            xanchor     = "right",
            x           = 1,
        ),
        paper_bgcolor = "#1e1e1e",
        plot_bgcolor  = "#1e1e1e",
    )

    st.plotly_chart(fig_intraday, width="stretch")


# ═════════════════════════════════════════════════════════════════════════════
# ENTRY CONTEXT ANALYTICS  (requires context columns on EXIT rows)
# ═════════════════════════════════════════════════════════════════════════════

import numpy as np
from plotly.subplots import make_subplots


def _bin_stats(df: pd.DataFrame) -> dict:
    """Compute win rate, profit factor, expectancy, and trade count from a PNL_VALUE column."""
    n = len(df)
    if n == 0:
        return dict(win_rate=0.0, profit_factor=0.0, expectancy=0.0, num_trades=0)
    wins = df[df["PNL_VALUE"] > 0]
    losses = df[df["PNL_VALUE"] <= 0]
    gp = wins["PNL_VALUE"].sum()
    gl = losses["PNL_VALUE"].sum()
    wr = len(wins) / n * 100
    pf = abs(gp / gl) if gl != 0 else (float("inf") if gp > 0 else 0.0)
    return dict(
        win_rate=wr,
        profit_factor=min(pf, 99.9),   # cap for display
        expectancy=df["PNL_VALUE"].mean(),
        num_trades=n,
    )


def _gap_bin(val: float) -> str:
    """Categorise a gap % into 5 human-readable bins."""
    if pd.isna(val):
        return "N/A"
    if val < -0.5:
        return "< -0.5%"
    if val < -0.1:
        return "-0.5 to -0.1%"
    if val <= 0.1:
        return "Flat (±0.1%)"
    if val <= 0.5:
        return "+0.1 to +0.5%"
    return "> +0.5%"


_GAP_BIN_ORDER = ["< -0.5%", "-0.5 to -0.1%", "Flat (±0.1%)", "+0.1 to +0.5%", "> +0.5%"]


def _vix_bin(val: float) -> str:
    """Categorise VIX level into Low / Medium / High / Very High / Extreme."""
    if pd.isna(val):
        return "N/A"
    if val < 15:
        return "Low (< 15)"
    if val <= 25:
        return "Medium (15–25)"
    if val <= 30:
        return "High (25–30)"
    if val <= 40:
        return "Very High (30–40)"
    return "Extreme (> 40)"


_VIX_BIN_ORDER = ["Low (< 15)", "Medium (15–25)", "High (25–30)", "Very High (30–40)", "Extreme (> 40)"]


if exits["_HAS_CONTEXT"].any():

    st.divider()
    st.header("Entry Context Analytics")
    st.caption("How strategy performance correlates with market regime, momentum, volatility, and sector at entry time.")

    # Pre-filter to rows that actually have context data
    ctx = exits[exits["_HAS_CONTEXT"]].copy()

    # ─────────────────────────────────────────────────────────────────────────
    # Section 6 — Gap Analysis
    # ─────────────────────────────────────────────────────────────────────────

    if "SPX_GAP_PCT" in ctx.columns and ctx["SPX_GAP_PCT"].notna().any():
        st.divider()
        st.subheader("Gap Analysis")

        ctx["_SPX_GAP_BIN"] = ctx["SPX_GAP_PCT"].apply(_gap_bin)
        ctx["_TICKER_GAP_BIN"] = ctx["TICKER_GAP_PCT"].apply(_gap_bin)

        # ── Chart A & B: Bar charts for SPX and Ticker gap bins ──────────────
        for col_name, bin_col, label in [
            ("SPX_GAP_PCT", "_SPX_GAP_BIN", "SPX Gap"),
            ("TICKER_GAP_PCT", "_TICKER_GAP_BIN", "Ticker Gap"),
        ]:
            stats_by_bin = []
            for b in _GAP_BIN_ORDER:
                sub = ctx[ctx[bin_col] == b]
                s = _bin_stats(sub)
                s["bin"] = b
                stats_by_bin.append(s)

            bins_df = pd.DataFrame(stats_by_bin)

            fig_gap = make_subplots(specs=[[{"secondary_y": True}]])
            fig_gap.add_trace(go.Bar(
                x=bins_df["bin"], y=bins_df["win_rate"],
                name="Win Rate %", marker_color="rgba(34,197,94,0.85)",
                hovertemplate="%{x}<br>Win Rate: %{y:.1f}%<extra></extra>",
            ), secondary_y=False)
            fig_gap.add_trace(go.Bar(
                x=bins_df["bin"], y=bins_df["profit_factor"],
                name="Profit Factor", marker_color="rgba(59,130,246,0.85)",
                hovertemplate="%{x}<br>PF: %{y:.2f}<extra></extra>",
            ), secondary_y=False)
            fig_gap.add_trace(go.Scatter(
                x=bins_df["bin"], y=bins_df["expectancy"],
                name="Expectancy ($)", mode="lines+markers",
                line=dict(color="gold", width=2),
                hovertemplate="%{x}<br>Expectancy: $%{y:+,.2f}<extra></extra>",
            ), secondary_y=True)
            fig_gap.update_layout(
                title=f"{label} — Performance by Gap Bin",
                barmode="group", height=400, margin=dict(t=40),
                xaxis=dict(type="category"),
            )
            fig_gap.update_yaxes(title_text="Win Rate % / Profit Factor", secondary_y=False)
            fig_gap.update_yaxes(title_text="Expectancy ($)", secondary_y=True)

            # Add trade count annotations
            for i, row in bins_df.iterrows():
                fig_gap.add_annotation(
                    x=row["bin"], y=0, yref="paper", yshift=-20,
                    text=f"n={row['num_trades']}", showarrow=False,
                    font=dict(size=9, color="gray"),
                )
            st.plotly_chart(fig_gap, width="stretch")

        # ── Chart C: SPX × Ticker Gap heatmap ────────────────────────────────
        st.markdown("**SPX Gap × Ticker Gap — Win Rate Heatmap**")

        heat_data = []
        heat_text = []
        for spx_bin in _GAP_BIN_ORDER:
            row_vals = []
            row_text = []
            for tkr_bin in _GAP_BIN_ORDER:
                sub = ctx[(ctx["_SPX_GAP_BIN"] == spx_bin) & (ctx["_TICKER_GAP_BIN"] == tkr_bin)]
                s = _bin_stats(sub)
                row_vals.append(s["win_rate"] if s["num_trades"] > 0 else None)
                row_text.append(f"{s['win_rate']:.0f}% ({s['num_trades']})" if s["num_trades"] > 0 else "—")
            heat_data.append(row_vals)
            heat_text.append(row_text)

        fig_heat = go.Figure(go.Heatmap(
            z=heat_data,
            x=_GAP_BIN_ORDER,
            y=_GAP_BIN_ORDER,
            text=heat_text,
            texttemplate="%{text}",
            colorscale="RdYlGn",
            zmin=0, zmax=100,
            colorbar=dict(title="Win Rate %"),
            hovertemplate="SPX: %{x}<br>Ticker: %{y}<br>%{text}<extra></extra>",
        ))
        fig_heat.update_layout(
            xaxis_title="Ticker Gap Bin",
            yaxis_title="SPX Gap Bin",
            height=420, margin=dict(t=20),
        )
        st.plotly_chart(fig_heat, width="stretch")

    # ─────────────────────────────────────────────────────────────────────────
    # Section 7 — Market Momentum (SPX_5D_PCT & SPX_20D_PCT)
    # ─────────────────────────────────────────────────────────────────────────

    _has_mkt_mom = (
        "SPX_5D_PCT" in ctx.columns and ctx["SPX_5D_PCT"].notna().sum() >= 8
    )
    if _has_mkt_mom:
        st.divider()
        st.subheader("Market Momentum")

        col_l, col_r = st.columns(2)

        for col_target, label, st_col in [
            ("SPX_5D_PCT", "SPX 5-Day Return", col_l),
            ("SPX_20D_PCT", "SPX 20-Day Return", col_r),
        ]:
            valid = ctx[ctx[col_target].notna()].copy()
            if len(valid) < 8:
                with st_col:
                    st.info(f"Not enough data for {label} bins.")
                continue

            try:
                valid["_mom_bin"] = pd.qcut(valid[col_target], q=8, duplicates="drop")
            except ValueError:
                with st_col:
                    st.info(f"Not enough unique values to bin {label}.")
                continue

            bin_stats = []
            for b in sorted(valid["_mom_bin"].unique()):
                sub = valid[valid["_mom_bin"] == b]
                s = _bin_stats(sub)
                s["bin_label"] = f"{b.left:.1f}% – {b.right:.1f}%"
                bin_stats.append(s)

            bdf = pd.DataFrame(bin_stats)

            fig_mom = make_subplots(specs=[[{"secondary_y": True}]])
            fig_mom.add_trace(go.Scatter(
                x=bdf["bin_label"], y=bdf["win_rate"],
                name="Win Rate %", mode="lines+markers",
                line=dict(color="rgba(34,197,94,0.9)", width=2),
            ), secondary_y=False)
            fig_mom.add_trace(go.Scatter(
                x=bdf["bin_label"], y=bdf["expectancy"],
                name="Expectancy ($)", mode="lines+markers",
                line=dict(color="gold", width=2),
            ), secondary_y=True)
            fig_mom.update_layout(
                title=label, height=380, margin=dict(t=40),
                xaxis=dict(tickangle=-45, type="category"),
            )
            fig_mom.update_yaxes(title_text="Win Rate %", secondary_y=False)
            fig_mom.update_yaxes(title_text="Expectancy ($)", secondary_y=True)

            with st_col:
                st.plotly_chart(fig_mom, width="stretch")

    # ─────────────────────────────────────────────────────────────────────────
    # Section 8 — Ticker Momentum (TICKER_5D_PCT & TICKER_20D_PCT)
    # ─────────────────────────────────────────────────────────────────────────

    _has_tkr_mom = (
        "TICKER_5D_PCT" in ctx.columns and ctx["TICKER_5D_PCT"].notna().sum() >= 8
    )
    if _has_tkr_mom:
        st.divider()
        st.subheader("Ticker Momentum")

        col_l, col_r = st.columns(2)

        for col_target, label, st_col in [
            ("TICKER_5D_PCT", "Ticker 5-Day Return", col_l),
            ("TICKER_20D_PCT", "Ticker 20-Day Return", col_r),
        ]:
            valid = ctx[ctx[col_target].notna()].copy()
            if len(valid) < 8:
                with st_col:
                    st.info(f"Not enough data for {label} bins.")
                continue

            try:
                valid["_mom_bin"] = pd.qcut(valid[col_target], q=8, duplicates="drop")
            except ValueError:
                with st_col:
                    st.info(f"Not enough unique values to bin {label}.")
                continue

            bin_stats = []
            for b in sorted(valid["_mom_bin"].unique()):
                sub = valid[valid["_mom_bin"] == b]
                s = _bin_stats(sub)
                s["bin_label"] = f"{b.left:.1f}% – {b.right:.1f}%"
                bin_stats.append(s)

            bdf = pd.DataFrame(bin_stats)

            fig_tmom = make_subplots(specs=[[{"secondary_y": True}]])
            fig_tmom.add_trace(go.Scatter(
                x=bdf["bin_label"], y=bdf["win_rate"],
                name="Win Rate %", mode="lines+markers",
                line=dict(color="rgba(34,197,94,0.9)", width=2),
            ), secondary_y=False)
            fig_tmom.add_trace(go.Scatter(
                x=bdf["bin_label"], y=bdf["expectancy"],
                name="Expectancy ($)", mode="lines+markers",
                line=dict(color="gold", width=2),
            ), secondary_y=True)
            fig_tmom.update_layout(
                title=label, height=380, margin=dict(t=40),
                xaxis=dict(tickangle=-45, type="category"),
            )
            fig_tmom.update_yaxes(title_text="Win Rate %", secondary_y=False)
            fig_tmom.update_yaxes(title_text="Expectancy ($)", secondary_y=True)

            with st_col:
                st.plotly_chart(fig_tmom, width="stretch")

        # ── Scatter: Ticker 5D vs SPX 5D coloured by win/loss ────────────────
        _scatter_ok = (
            "SPX_5D_PCT" in ctx.columns
            and ctx[["SPX_5D_PCT", "TICKER_5D_PCT"]].notna().all(axis=1).sum() >= 5
        )
        if _scatter_ok:
            sc = ctx[ctx[["SPX_5D_PCT", "TICKER_5D_PCT"]].notna().all(axis=1)].copy()
            sc["_win"] = sc["PNL_VALUE"] > 0
            sc["_abs_pnl"] = sc["PNL_VALUE"].abs()
            # Normalise marker size (5–25 range)
            _max_pnl = sc["_abs_pnl"].max() if sc["_abs_pnl"].max() > 0 else 1.0
            sc["_size"] = 5 + 20 * (sc["_abs_pnl"] / _max_pnl)

            fig_sc = go.Figure()
            for is_win, color, name in [(True, "rgba(34,197,94,0.7)", "Win"), (False, "rgba(239,68,68,0.7)", "Loss")]:
                sub = sc[sc["_win"] == is_win]
                fig_sc.add_trace(go.Scatter(
                    x=sub["SPX_5D_PCT"], y=sub["TICKER_5D_PCT"],
                    mode="markers", name=name,
                    marker=dict(color=color, size=sub["_size"], line=dict(width=0.5, color="white")),
                    hovertemplate=(
                        "SPX 5D: %{x:.2f}%<br>Ticker 5D: %{y:.2f}%<br>"
                        f"P&L: $%{{customdata:+,.2f}}<extra></extra>"
                    ),
                    customdata=sub["PNL_VALUE"],
                ))
            fig_sc.update_layout(
                title="Ticker vs SPX 5-Day Momentum (size = |P&L|)",
                xaxis_title="SPX 5-Day Return %",
                yaxis_title="Ticker 5-Day Return %",
                height=450, margin=dict(t=40),
            )
            st.plotly_chart(fig_sc, width="stretch")

    # ─────────────────────────────────────────────────────────────────────────
    # Section 9 — Market Regime: SPX Above 200MA
    # ─────────────────────────────────────────────────────────────────────────

    if "SPX_ABOVE_200MA" in ctx.columns and ctx["SPX_ABOVE_200MA"].notna().any():
        st.divider()
        st.subheader("Market Regime — SPX Above 200-Day MA")

        regime_stats = []
        for val in [True, False]:
            sub = ctx[ctx["SPX_ABOVE_200MA"] == val]
            s = _bin_stats(sub)
            s["regime"] = "Above 200MA" if val else "Below 200MA"
            regime_stats.append(s)

        rdf = pd.DataFrame(regime_stats)

        fig_regime = go.Figure()
        for metric, color, fmt in [
            ("win_rate", "rgba(34,197,94,0.85)", ".1f"),
            ("profit_factor", "rgba(59,130,246,0.85)", ".2f"),
            ("expectancy", "rgba(255,193,7,0.85)", "+.2f"),
        ]:
            label = metric.replace("_", " ").title()
            fig_regime.add_trace(go.Bar(
                x=rdf["regime"], y=rdf[metric],
                name=label, marker_color=color,
                text=[f"{v:{fmt}}" for v in rdf[metric]],
                textposition="outside",
            ))

        # Trade count annotations
        for i, row in rdf.iterrows():
            fig_regime.add_annotation(
                x=row["regime"], y=0, yref="paper", yshift=-20,
                text=f"n={row['num_trades']}", showarrow=False,
                font=dict(size=10, color="gray"),
            )

        fig_regime.update_layout(
            barmode="group", height=400, margin=dict(t=20),
            yaxis_title="Value",
        )
        st.plotly_chart(fig_regime, width="stretch")

    # ─────────────────────────────────────────────────────────────────────────
    # Section 10 — Sector Performance
    # ─────────────────────────────────────────────────────────────────────────

    if "SECTOR" in ctx.columns and ctx["SECTOR"].notna().any():
        _sector_valid = ctx[ctx["SECTOR"].notna() & (ctx["SECTOR"].str.strip() != "")].copy()

        if len(_sector_valid) > 0:
            st.divider()
            st.subheader("Sector Performance")

            sector_stats = []
            for sec in _sector_valid["SECTOR"].unique():
                sub = _sector_valid[_sector_valid["SECTOR"] == sec]
                s = _bin_stats(sub)
                s["sector"] = sec
                s["net_pnl"] = sub["PNL_VALUE"].sum()
                sector_stats.append(s)

            sdf = pd.DataFrame(sector_stats).sort_values("win_rate", ascending=True)

            # ── Chart A: Horizontal bar sorted by win rate ────────────────────
            bar_colors = [
                "rgba(34,197,94,0.85)" if v >= 0 else "rgba(239,68,68,0.85)"
                for v in sdf["net_pnl"]
            ]
            fig_sector = go.Figure(go.Bar(
                y=sdf["sector"], x=sdf["win_rate"],
                orientation="h", marker_color=bar_colors,
                text=[f"{wr:.0f}% (n={n})" for wr, n in zip(sdf["win_rate"], sdf["num_trades"])],
                textposition="outside",
                hovertemplate="<b>%{y}</b><br>Win Rate: %{x:.1f}%<br>Net P&L: $%{customdata:+,.2f}<extra></extra>",
                customdata=sdf["net_pnl"],
            ))
            fig_sector.update_layout(
                title="Win Rate by Sector",
                xaxis_title="Win Rate %",
                height=max(300, len(sdf) * 45 + 80),
                margin=dict(t=40, l=140),
            )
            st.plotly_chart(fig_sector, width="stretch")

            # ── Chart B: Treemap (sized by trades, coloured by win rate) ──────
            fig_tree = go.Figure(go.Treemap(
                labels=sdf["sector"],
                parents=[""] * len(sdf),
                values=sdf["num_trades"],
                marker=dict(
                    colors=sdf["win_rate"],
                    colorscale="RdYlGn",
                    cmin=0, cmax=100,
                    colorbar=dict(title="Win Rate %"),
                ),
                text=[
                    f"{sec}<br>{wr:.0f}% WR<br>{n} trades<br>${pnl:+,.0f}"
                    for sec, wr, n, pnl in zip(sdf["sector"], sdf["win_rate"], sdf["num_trades"], sdf["net_pnl"])
                ],
                textinfo="text",
                hovertemplate="<b>%{label}</b><br>Trades: %{value}<br>Win Rate: %{color:.1f}%<extra></extra>",
            ))
            fig_tree.update_layout(
                title="Sector Treemap (size = trades, color = win rate)",
                height=450, margin=dict(t=40),
            )
            st.plotly_chart(fig_tree, width="stretch")

    # ─────────────────────────────────────────────────────────────────────────
    # Section 11 — Volatility Regime (VIX_LEVEL)
    # ─────────────────────────────────────────────────────────────────────────

    if "VIX_LEVEL" in ctx.columns and ctx["VIX_LEVEL"].notna().any():
        st.divider()
        st.subheader("Volatility Regime — VIX Level")

        ctx["_VIX_BIN"] = ctx["VIX_LEVEL"].apply(_vix_bin)

        vix_stats = []
        for b in _VIX_BIN_ORDER:
            sub = ctx[ctx["_VIX_BIN"] == b]
            s = _bin_stats(sub)
            s["bin"] = b
            vix_stats.append(s)

        vdf = pd.DataFrame(vix_stats)

        fig_vix = go.Figure()
        for metric, color, fmt in [
            ("win_rate", "rgba(34,197,94,0.85)", ".1f"),
            ("profit_factor", "rgba(59,130,246,0.85)", ".2f"),
            ("expectancy", "rgba(255,193,7,0.85)", "+.2f"),
        ]:
            label = metric.replace("_", " ").title()
            fig_vix.add_trace(go.Bar(
                x=vdf["bin"], y=vdf[metric],
                name=label, marker_color=color,
                text=[f"{v:{fmt}}" for v in vdf[metric]],
                textposition="outside",
            ))

        for i, row in vdf.iterrows():
            fig_vix.add_annotation(
                x=row["bin"], y=0, yref="paper", yshift=-20,
                text=f"n={row['num_trades']}", showarrow=False,
                font=dict(size=10, color="gray"),
            )

        fig_vix.update_layout(
            barmode="group", height=400, margin=dict(t=20),
            xaxis=dict(type="category"),
            yaxis_title="Value",
        )
        st.plotly_chart(fig_vix, width="stretch")

else:
    # Old TSV without context columns — show a hint
    st.divider()
    st.info(
        "Entry context columns not found in this trade journal. "
        "Run a new backtest to populate Gap, Momentum, Sector, VIX, and Regime analytics."
    )
