"""
debug_indicator_divergence.py — Diagnose indicator divergence between legacy
(per-bar rolling window) and precomputed (full-series) paths.

Target: SHOP 2023-01-09 11:00:00 ET — this bar triggered an ENTRY in the
optimized run but NOT in the reference (legacy) run.

Run with:
    source .venv/bin/activate && python debug_indicator_divergence.py
"""

from __future__ import annotations

import sys
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pandas_ta  # noqa: F401  — registers .ta accessor

# ── Repo root on path ─────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from src.core.models import Bar
from src.core.indicator_precomputer import IndicatorPrecomputer, PrecomputedIndicatorStore
from src.strategy.strategy_engine import StrategyEngine

_UTC = ZoneInfo("UTC")
_ET  = ZoneInfo("America/New_York")

# ── Target bar ────────────────────────────────────────────────────────────────
# The 15m bar that fired an ENTRY in the optimized run but not the legacy run.
TARGET_ET = datetime(2023, 1, 9, 11, 0, tzinfo=_ET)

CACHE_BASE = Path("data/bar_cache")


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_parquet(path: Path) -> list[Bar]:
    """Load a Parquet file and return a list of Bar objects."""
    if not path.exists():
        return []
    df = pd.read_parquet(path)
    if df.empty:
        return []
    bars = []
    for _, row in df.iterrows():
        ts = row.timestamp
        if hasattr(ts, "to_pydatetime"):
            ts = ts.to_pydatetime()
        bars.append(Bar(
            timestamp = ts,
            open      = float(row.open),
            high      = float(row.high),
            low       = float(row.low),
            close     = float(row.close),
            volume    = int(row.volume),
        ))
    return bars


def load_ticker_bars(ticker: str, years: list[int]) -> dict[str, list[Bar]]:
    """Load daily/1h/15m bars for a ticker across the given years."""
    result: dict[str, list[Bar]] = {"daily": [], "1h": [], "15m": []}
    tf_map = {"daily": "daily", "1h": "1h", "15m": "15m"}
    for tf_key, tf_dir in tf_map.items():
        for yr in years:
            path = CACHE_BASE / ticker / tf_dir / f"{yr}.parquet"
            result[tf_key].extend(load_parquet(path))
    # Sort by timestamp
    for tf_key in result:
        result[tf_key].sort(key=lambda b: b.timestamp)
    return result


def to_et(ts: datetime) -> datetime:
    return ts.replace(tzinfo=_UTC).astimezone(_ET)


def find_col(df: pd.DataFrame, prefix: str) -> str | None:
    """Return the first column starting with prefix, or None."""
    matches = [c for c in df.columns if c.startswith(prefix)]
    return matches[0] if matches else None


# ─────────────────────────────────────────────────────────────────────────────
# Build indicator slice manually for the legacy path (mirrors engine internals)
# ─────────────────────────────────────────────────────────────────────────────

def build_legacy_15m_df(buf_15m: deque) -> pd.DataFrame:
    """Replicate exactly what the legacy engine does on every bar."""
    import numpy as np
    n = len(buf_15m)
    opens  = [b.open   for b in buf_15m]
    highs  = [b.high   for b in buf_15m]
    lows   = [b.low    for b in buf_15m]
    closes = [b.close  for b in buf_15m]
    vols   = [b.volume for b in buf_15m]
    df = pd.DataFrame({"open": opens, "high": highs, "low": lows,
                       "close": closes, "volume": vols})
    df.ta.ema(length=10, append=True)
    df.ta.ema(length=21, append=True)
    df.ta.rsi(length=14, append=True)
    df.ta.macd(fast=12, slow=26, signal=9, append=True)
    df.ta.atr(length=14, append=True)
    df["vol_sma"] = df["volume"].rolling(20).mean()
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Evaluate all 7 trigger conditions
# ─────────────────────────────────────────────────────────────────────────────

_RSI_15M_LOW  = 45.0
_RSI_15M_HIGH = 70.0
_VOL_MULT_15M = 1.2
_CONSOL_BARS  = 5
_SWING_BARS   = 20
_RSI_1H_LOW   = 40.0
_RSI_1H_HIGH  = 60.0
_VOL_MULT_1H  = 1.5
_OBV_LOOKBACK = 3


def build_legacy_daily_df(buf_daily: deque) -> pd.DataFrame:
    """Replicate exactly what the legacy engine does for the daily layer."""
    opens  = [b.open   for b in buf_daily]
    highs  = [b.high   for b in buf_daily]
    lows   = [b.low    for b in buf_daily]
    closes = [b.close  for b in buf_daily]
    vols   = [b.volume for b in buf_daily]
    df = pd.DataFrame({"open": opens, "high": highs, "low": lows,
                       "close": closes, "volume": vols})
    df.ta.ema(length=50, append=True)
    df.ta.sma(length=200, append=True)
    df.ta.rsi(length=14, append=True)
    df.ta.macd(fast=12, slow=26, signal=9, append=True)
    df.ta.obv(append=True)
    return df


def build_legacy_spy_df(buf_spy: deque) -> pd.DataFrame:
    """Replicate exactly what the legacy engine does for the SPY filter."""
    opens  = [b.open  for b in buf_spy]
    highs  = [b.high  for b in buf_spy]
    lows   = [b.low   for b in buf_spy]
    closes = [b.close for b in buf_spy]
    df = pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes})
    df.ta.ema(length=50, append=True)
    df.ta.rsi(length=14, append=True)
    df.ta.macd(fast=12, slow=26, signal=9, append=True)
    return df


def eval_daily_conditions(df: pd.DataFrame, label: str) -> int:
    """Evaluate and print the 5 daily bias conditions. Return pass count."""
    if len(df) < _OBV_LOOKBACK + 2:
        print(f"\n  --- {label} --- DAILY: not enough bars ({len(df)})")
        return 0

    last = df.iloc[-1]
    prev = df.iloc[-2]

    ema50_col  = find_col(df, "EMA_50")
    sma200_col = find_col(df, "SMA_200")
    rsi_col    = find_col(df, "RSI_")
    macdh_col  = find_col(df, "MACDh_")
    obv_col    = find_col(df, "OBV")

    print(f"\n  --- {label} --- raw daily indicator values ---")
    for col in [ema50_col, sma200_col, rsi_col, macdh_col, obv_col]:
        if col:
            print(f"    {col:<25} = {last[col]:.6f}")
    print(f"    {'close':<25} = {last['close']:.6f}")

    obv_now  = last[obv_col] if obv_col else float("nan")
    obv_then = df.iloc[-1 - _OBV_LOOKBACK][obv_col] if obv_col else float("nan")

    cond1 = bool(last["close"] > last[sma200_col]) if sma200_col else False
    cond2 = bool(last[ema50_col] > prev[ema50_col]) if ema50_col else False
    cond3 = bool(last[rsi_col] > 50.0) if rsi_col else False
    cond4 = bool(last[macdh_col] > 0.0) if macdh_col else False
    cond5 = bool(obv_now > obv_then)

    conds = [cond1, cond2, cond3, cond4, cond5]
    ema50_val = last[ema50_col] if ema50_col else float("nan")
    sma200_val = last[sma200_col] if sma200_col else float("nan")
    rsi_val = last[rsi_col] if rsi_col else float("nan")
    macdh_val = last[macdh_col] if macdh_col else float("nan")
    names = [
        f"1. close({last['close']:.4f}) > SMA200({sma200_val:.4f})",
        f"2. EMA50 rising ({ema50_val:.4f} > {prev[ema50_col] if ema50_col else 'N/A':.4f})",
        f"3. RSI > 50  (RSI={rsi_val:.4f})",
        f"4. MACDh > 0  (MACDh={macdh_val:.6f})",
        f"5. OBV rising  (now={obv_now:.0f}, then={obv_then:.0f})",
    ]
    score = 0
    print(f"\n  --- {label} --- DAILY conditions (need ≥4/5) ---")
    for name, passed in zip(names, conds):
        mark = "PASS ✓" if passed else "FAIL ✗"
        print(f"    {mark}  {name}")
        if passed:
            score += 1
    print(f"\n  Daily score: {score}/5  → {'PASS' if score >= 4 else 'FAIL'}")
    return score


def eval_spy_conditions(df: pd.DataFrame, label: str) -> int:
    """Evaluate and print the 3 SPY filter conditions. Return pass count."""
    if df is None or len(df) == 0:
        print(f"\n  --- {label} --- SPY: no data")
        return 0

    last = df.iloc[-1]
    ema50_col = find_col(df, "EMA_50")
    rsi_col   = find_col(df, "RSI_")
    macdh_col = find_col(df, "MACDh_")

    print(f"\n  --- {label} --- raw SPY indicator values ---")
    for col in [ema50_col, rsi_col, macdh_col]:
        if col:
            print(f"    {col:<25} = {last[col]:.6f}")
    print(f"    {'close':<25} = {last['close']:.6f}")

    cond1 = bool(last["close"] > last[ema50_col]) if ema50_col else False
    cond2 = bool(last[rsi_col] > 50.0) if rsi_col else False
    cond3 = bool(last[macdh_col] > 0.0) if macdh_col else False

    conds = [cond1, cond2, cond3]
    ema50_val = last[ema50_col] if ema50_col else float("nan")
    rsi_val   = last[rsi_col]   if rsi_col   else float("nan")
    macdh_val = last[macdh_col] if macdh_col else float("nan")
    names = [
        f"1. SPY close({last['close']:.4f}) > EMA50({ema50_val:.4f})",
        f"2. SPY RSI > 50  (RSI={rsi_val:.4f})",
        f"3. SPY MACDh > 0  (MACDh={macdh_val:.6f})",
    ]
    score = 0
    print(f"\n  --- {label} --- SPY conditions (need ≥3/3) ---")
    for name, passed in zip(names, conds):
        mark = "PASS ✓" if passed else "FAIL ✗"
        print(f"    {mark}  {name}")
        if passed:
            score += 1
    print(f"\n  SPY score: {score}/3  → {'PASS' if score >= 3 else 'FAIL'}")
    return score


def eval_1h_conditions(df: pd.DataFrame, label: str) -> int:
    """Evaluate and print the 6 1H confirmation conditions. Return pass count."""
    last = df.iloc[-1]

    ema10_col = find_col(df, "EMA_10")
    ema21_col = find_col(df, "EMA_21")
    ema50_col = find_col(df, "EMA_50")
    rsi_col   = find_col(df, "RSI_")
    macdh_col = find_col(df, "MACDh_")

    print(f"\n  --- {label} --- raw 1H indicator values ---")
    for col in [ema10_col, ema21_col, ema50_col, rsi_col, macdh_col, "vol_sma"]:
        if col:
            val = last.get(col, float("nan"))
            print(f"    {col:<25} = {val:.6f}")
    print(f"    {'close':<25} = {last['close']:.6f}")
    print(f"    {'open':<25}  = {last['open']:.6f}")
    print(f"    {'volume':<25} = {int(last['volume'])}")

    vol_sma = last.get("vol_sma", float("nan"))
    cond1 = bool(last["close"] > last[ema50_col]) if ema50_col else False
    cond2 = bool(_RSI_1H_LOW <= last[rsi_col] <= _RSI_1H_HIGH) if rsi_col else False
    cond3 = bool(last[macdh_col] > 0.0) if macdh_col else False
    cond4 = bool(last[ema10_col] > last[ema21_col]) if (ema10_col and ema21_col) else False
    cond5 = bool(last["close"] > last["open"])
    cond6 = bool(not pd.isna(vol_sma) and last["volume"] > _VOL_MULT_1H * vol_sma)

    conds = [cond1, cond2, cond3, cond4, cond5, cond6]
    ema50_val  = last[ema50_col]  if ema50_col  else float("nan")
    ema10_val  = last[ema10_col]  if ema10_col  else float("nan")
    ema21_val  = last[ema21_col]  if ema21_col  else float("nan")
    rsi_val    = last[rsi_col]    if rsi_col    else float("nan")
    macdh_val  = last[macdh_col]  if macdh_col  else float("nan")
    names = [
        f"1. close({last['close']:.4f}) > EMA50({ema50_val:.4f})",
        f"2. RSI in [{_RSI_1H_LOW},{_RSI_1H_HIGH}]  (RSI={rsi_val:.4f})",
        f"3. MACDh > 0  (MACDh={macdh_val:.6f})",
        f"4. EMA10({ema10_val:.4f}) > EMA21({ema21_val:.4f})",
        f"5. close({last['close']:.4f}) > open({last['open']:.4f})  (bullish bar)",
        f"6. vol({int(last['volume'])}) > 1.5×sma({vol_sma:.0f}={_VOL_MULT_1H*vol_sma:.0f})",
    ]
    score = 0
    print(f"\n  --- {label} --- 1H conditions (need ≥4/6) ---")
    for name, passed in zip(names, conds):
        mark = "PASS ✓" if passed else "FAIL ✗"
        print(f"    {mark}  {name}")
        if passed:
            score += 1
    print(f"\n  1H score: {score}/6  → {'PASS' if score >= 4 else 'FAIL'}")
    return score


def eval_15m_conditions(df15: pd.DataFrame, df1h: pd.DataFrame, label: str) -> int:
    """Print all 7 conditions and return the pass count."""
    last = df15.iloc[-1]

    ema10_col = find_col(df15, "EMA_10")
    ema21_col = find_col(df15, "EMA_21")
    rsi_col   = find_col(df15, "RSI_")
    macdh_col = find_col(df15, "MACDh_")
    atr_col   = find_col(df15, "ATRr_")

    # Print raw indicator values
    print(f"\n  --- {label} --- raw indicator values at target bar ---")
    for col in [ema10_col, ema21_col, rsi_col, macdh_col, atr_col, "vol_sma"]:
        if col:
            val = last.get(col, float("nan"))
            print(f"    {col:<25} = {val:.6f}")
    print(f"    {'close':<25} = {last['close']:.6f}")
    print(f"    {'open':<25} = {last['open']:.6f}")
    print(f"    {'volume':<25} = {int(last['volume'])}")

    # Conditions
    cond1 = bool(last["close"] > last[ema10_col]) if ema10_col else False
    cond2 = bool(last["close"] > last[ema21_col]) if ema21_col else False
    rsi   = last[rsi_col] if rsi_col else float("nan")
    cond3 = bool(_RSI_15M_LOW <= rsi <= _RSI_15M_HIGH)
    macdh = last[macdh_col] if macdh_col else float("nan")
    cond4 = bool(macdh > 0.0)
    vol_sma = last.get("vol_sma", float("nan"))
    cond5 = bool(not pd.isna(vol_sma) and last["volume"] > _VOL_MULT_15M * vol_sma)
    cond6 = bool(last["close"] > last["open"])
    consol_high = df15["high"].iloc[-(1 + _CONSOL_BARS):-1].max() if len(df15) >= _CONSOL_BARS + 2 else float("nan")
    cond7 = bool(last["close"] > consol_high)

    conds = [cond1, cond2, cond3, cond4, cond5, cond6, cond7]
    names = [
        "1. close > EMA10",
        "2. close > EMA21",
        f"3. RSI in [{_RSI_15M_LOW}, {_RSI_15M_HIGH}]  (RSI={rsi:.4f})",
        f"4. MACDh > 0  (MACDh={macdh:.6f})",
        f"5. vol > 1.2×sma  (vol={int(last['volume'])}, sma={vol_sma:.0f})",
        "6. close > open (bullish bar)",
        f"7. close > consol_high  (high={consol_high:.4f})",
    ]
    score = 0
    print(f"\n  --- {label} --- 15m conditions ---")
    for name, passed in zip(names, conds):
        mark = "PASS ✓" if passed else "FAIL ✗"
        print(f"    {mark}  {name}")
        if passed:
            score += 1
    print(f"\n  Score: {score}/7  (need ≥4)  → {'ENTRY SIGNAL' if score >= 4 else 'no signal'}")
    return score


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    print("=" * 70)
    print("  Indicator Divergence Debug: SHOP 2023-01-09 11:00:00 ET")
    print("=" * 70)

    # ── 1. Load bars ─────────────────────────────────────────────────────────
    print("\nLoading SHOP bars from cache...")
    shop = load_ticker_bars("SHOP", [2021, 2022, 2023])
    print(f"  daily: {len(shop['daily'])} bars")
    print(f"  1h:    {len(shop['1h'])} bars")
    print(f"  15m:   {len(shop['15m'])} bars")

    print("\nLoading SPY bars from cache...")
    spy = load_ticker_bars("SPY", [2021, 2022, 2023])
    print(f"  daily: {len(spy['daily'])} bars")

    # ── 2. Precompute indicators (full-series path) ───────────────────────────
    print("\nPrecomputing SHOP indicators (full-series)...")
    store = PrecomputedIndicatorStore()
    store.set_spy_daily(IndicatorPrecomputer.precompute_spy_daily(spy["daily"]))
    store.add("SHOP", "daily", IndicatorPrecomputer.precompute_daily(shop["daily"]))
    store.add("SHOP", "1h",   IndicatorPrecomputer.precompute_1h(shop["1h"]))
    store.add("SHOP", "15m",  IndicatorPrecomputer.precompute_15m(shop["15m"]))
    print("  Done.")

    # ── 3. Instantiate two engines ────────────────────────────────────────────
    kwargs = dict(min_daily_score=4, min_1h_score=4, min_15m_score=4,
                  min_spy_score=3, track_scores=False)
    engine_legacy = StrategyEngine("SHOP", **kwargs)
    engine_pre    = StrategyEngine("SHOP", **kwargs, indicator_store=store)

    # Pre-convert ET timestamps for all bars
    shop_daily_et = [(to_et(b.timestamp), b) for b in shop["daily"]]
    shop_1h_et    = [(to_et(b.timestamp), b) for b in shop["1h"]]
    shop_15m_et   = [(to_et(b.timestamp), b) for b in shop["15m"]]
    spy_daily_et  = [(to_et(b.timestamp), b) for b in spy["daily"]]

    # ── 4. Feed bars up to target bar ────────────────────────────────────────
    print(f"\nFeeding bars up to {TARGET_ET}...")
    d_idx = h_idx = s_idx = 0
    target_bar = None

    for bar_et, bar_15m in shop_15m_et:
        # Flush daily bars
        while d_idx < len(shop_daily_et) and shop_daily_et[d_idx][0] <= bar_et:
            b = shop_daily_et[d_idx][1]
            engine_legacy.update_daily(b)
            engine_pre.update_daily(b)
            d_idx += 1

        # Flush SPY daily
        while s_idx < len(spy_daily_et) and spy_daily_et[s_idx][0] <= bar_et:
            b = spy_daily_et[s_idx][1]
            engine_legacy.update_spy_daily(b)
            engine_pre.update_spy_daily(b)
            s_idx += 1

        # Flush 1H bars
        while h_idx < len(shop_1h_et) and shop_1h_et[h_idx][0] <= bar_et:
            b = shop_1h_et[h_idx][1]
            engine_legacy.update_1h(b)
            engine_pre.update_1h(b)
            h_idx += 1

        # Stop processing 15m bars just before flushing into engines at target
        if bar_et == TARGET_ET:
            target_bar = bar_15m
            break

        # Feed to both engines (bars before target)
        engine_legacy.process_15m(bar_15m)
        engine_pre.process_15m(bar_15m)

    if target_bar is None:
        print(f"\nERROR: Target bar {TARGET_ET} not found in 15m series.")
        print("Available ET times around that date:")
        for et, _ in shop_15m_et:
            if et.date() == TARGET_ET.date():
                print(f"  {et}")
        return

    print(f"  Reached target bar. Buffer sizes:")
    print(f"    buf_15m:   {len(engine_legacy._buf_15m)}")
    print(f"    buf_1h:    {len(engine_legacy._buf_1h)}")
    print(f"    buf_daily: {len(engine_legacy._buf_daily)}")
    print(f"    bar_idx_15m (pre): {engine_pre._bar_idx_15m}")

    # ── 5. Feed target bar and compare ───────────────────────────────────────
    print(f"\nFeeding TARGET bar: SHOP {bar_et}  close={target_bar.close}")
    sig_legacy = engine_legacy.process_15m(target_bar)
    sig_pre    = engine_pre.process_15m(target_bar)
    print(f"  Legacy result:      {'ENTRY SIGNAL' if sig_legacy else 'None (no signal)'}")
    print(f"  Precomputed result: {'ENTRY SIGNAL' if sig_pre    else 'None (no signal)'}")

    # ── 6. Rebuild indicator DataFrames for inspection ────────────────────────
    print("\n" + "=" * 70)
    print("  INDICATOR COMPARISON")
    print("=" * 70)

    # Legacy: rebuild from the engine's deque (which now includes the target bar)
    df_15m_legacy = build_legacy_15m_df(engine_legacy._buf_15m)

    # Precomputed: slice from store (bar_idx has been incremented by process_15m)
    df_15m_pre = store.get_slice("SHOP", "15m", engine_pre._bar_idx_15m, 120)

    # Indicator comparison table
    prefixes = [
        ("EMA_10",    "EMA_10"),
        ("EMA_21",    "EMA_21"),
        ("RSI_",      "RSI_14"),
        ("MACDh_",    "MACDh_12_26_9"),
        ("ATRr_",     "ATRr_14"),
        ("vol_sma",   "vol_sma"),
    ]
    print(f"\n{'Indicator':<20} {'Legacy':>15} {'Precomputed':>15} {'Diff':>15}")
    print("-" * 70)
    for prefix, label in prefixes:
        leg_col = find_col(df_15m_legacy, prefix)
        pre_col = find_col(df_15m_pre,    prefix)
        leg_val = df_15m_legacy.iloc[-1][leg_col] if leg_col else float("nan")
        pre_val = df_15m_pre.iloc[-1][pre_col]   if pre_col else float("nan")
        diff    = pre_val - leg_val if not (pd.isna(leg_val) or pd.isna(pre_val)) else float("nan")
        flag = "  ← THRESHOLD?" if abs(diff) > 0.01 else ""
        print(f"{label:<20} {leg_val:>15.6f} {pre_val:>15.6f} {diff:>15.6f}{flag}")

    # ── 7. Build 1H DataFrames (needed for both 15m and 1H evaluations) ─────────
    df_1h_legacy = StrategyEngine._build_df(engine_legacy._buf_1h, include_volume=True)
    df_1h_legacy.ta.ema(length=10, append=True)
    df_1h_legacy.ta.ema(length=21, append=True)
    df_1h_legacy.ta.ema(length=50, append=True)
    df_1h_legacy.ta.rsi(length=14, append=True)
    df_1h_legacy.ta.macd(fast=12, slow=26, signal=9, append=True)
    df_1h_legacy["vol_sma"] = df_1h_legacy["volume"].rolling(20).mean()

    df_1h_pre = store.get_slice("SHOP", "1h", engine_pre._bar_idx_1h, 120)

    # ── 8. 15m condition breakdown ────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  15m CONDITION BREAKDOWN")
    print("=" * 70)

    score_15m_legacy = eval_15m_conditions(df_15m_legacy, df_1h_legacy, "LEGACY  (per-bar rolling)")
    score_15m_pre    = eval_15m_conditions(df_15m_pre,    df_1h_pre,    "PRECOMP (full-series)")

    print("\n" + "=" * 70)
    print("  15m SUMMARY")
    print("=" * 70)
    print(f"  Legacy  15m score: {score_15m_legacy}/7 → {'SIGNAL' if score_15m_legacy >= 4 else 'no signal'}")
    print(f"  Precomp 15m score: {score_15m_pre}/7    → {'SIGNAL' if score_15m_pre    >= 4 else 'no signal'}")

    if score_15m_legacy != score_15m_pre:
        print("\n  ✓ Divergence is in the 15m layer.")
        rsi_leg = df_15m_legacy.iloc[-1].get(find_col(df_15m_legacy, "RSI_"), float("nan"))
        rsi_pre = df_15m_pre.iloc[-1].get(find_col(df_15m_pre, "RSI_"), float("nan"))
        print(f"  RSI legacy={rsi_leg:.4f}  precomp={rsi_pre:.4f}  threshold={_RSI_15M_LOW}")
    else:
        print("\n  15m scores match — checking DAILY, SPY, and 1H layers...\n")

        # ── 9. Build daily DataFrames ─────────────────────────────────────────
        df_daily_legacy = build_legacy_daily_df(engine_legacy._buf_daily)
        df_daily_pre    = store.get_slice("SHOP", "daily", engine_pre._bar_idx_daily, 250)

        print("=" * 70)
        print("  DAILY CONDITION BREAKDOWN")
        print("=" * 70)
        score_d_leg = eval_daily_conditions(df_daily_legacy, "LEGACY  daily")
        score_d_pre = eval_daily_conditions(df_daily_pre,    "PRECOMP daily")

        # ── 10. Build SPY DataFrames ──────────────────────────────────────────
        df_spy_legacy = build_legacy_spy_df(engine_legacy._buf_spy)
        df_spy_pre    = store.get_spy_slice(engine_pre._bar_idx_spy, 120)

        print("\n" + "=" * 70)
        print("  SPY CONDITION BREAKDOWN")
        print("=" * 70)
        score_s_leg = eval_spy_conditions(df_spy_legacy, "LEGACY  SPY")
        score_s_pre = eval_spy_conditions(df_spy_pre,    "PRECOMP SPY")

        # ── 11. 1H condition breakdown ────────────────────────────────────────
        print("\n" + "=" * 70)
        print("  1H CONDITION BREAKDOWN")
        print("=" * 70)
        score_1h_leg = eval_1h_conditions(df_1h_legacy, "LEGACY  1H")
        score_1h_pre = eval_1h_conditions(df_1h_pre,    "PRECOMP 1H")

        # ── 12. Final summary ─────────────────────────────────────────────────
        print("\n" + "=" * 70)
        print("  FULL LAYER SUMMARY")
        print("=" * 70)
        layer_results = [
            ("Daily (need ≥4/5)", score_d_leg,  score_d_pre,  4),
            ("SPY   (need ≥3/3)", score_s_leg,  score_s_pre,  3),
            ("1H    (need ≥4/6)", score_1h_leg, score_1h_pre, 4),
            ("15m   (need ≥4/7)", score_15m_legacy, score_15m_pre, 4),
        ]
        print(f"\n  {'Layer':<25} {'Legacy':>8} {'Precomp':>8}  Diverges?")
        print("  " + "-" * 55)
        for layer_name, s_leg, s_pre, threshold in layer_results:
            leg_result = "PASS" if s_leg >= threshold else "FAIL"
            pre_result = "PASS" if s_pre >= threshold else "FAIL"
            diverges = "  ← !!!" if leg_result != pre_result else ""
            print(f"  {layer_name:<25} {s_leg:>4}/{threshold} {s_pre:>4}/{threshold}  "
                  f"{leg_result} vs {pre_result}{diverges}")
        print()
    print()


if __name__ == "__main__":
    main()
