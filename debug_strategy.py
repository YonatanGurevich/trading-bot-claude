"""
debug_strategy.py — Synthetic engine test (no IBKR required).

Creates artificial bar data that should comfortably satisfy at least 1 condition
per layer, then runs through StrategyEngine with min_*_score=1.

Prints a detailed breakdown of every layer check result so we can see
exactly where signals are or aren't being generated.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timedelta
from typing import List

import pandas as pd
import pandas_ta  # noqa

from src.models import Bar
from src.strategy_engine import StrategyEngine

# ── Logging: show DEBUG so we see every layer's score ────────────────────────
logging.basicConfig(
    level   = logging.DEBUG,
    format  = "%(levelname)-8s %(message)s",
    stream  = sys.stdout,
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Synthetic bar generator
# ─────────────────────────────────────────────────────────────────────────────

def make_bars(
    n:          int,
    start:      datetime,
    interval:   timedelta,
    start_price: float = 200.0,
    trend:      float = 0.05,   # daily drift per bar (%)
    noise:      float = 0.3,    # ATR-like noise (%)
    volume:     int   = 2_000_000,
) -> List[Bar]:
    """
    Generate n synthetic OHLCV bars with a gentle upward trend.

    The bars are designed to have:
    - Steady upward drift (close > SMA200 after warmup)
    - EMA50 rising (trend is positive)
    - RSI typically between 50-65 (healthy bullish)
    - MACD histogram positive (momentum up)
    - OBV rising (volume on up-bars)
    - Bullish bars (close > open ~60% of the time)
    """
    import random
    random.seed(42)

    bars: List[Bar] = []
    price = start_price
    ts    = start

    for i in range(n):
        drift = price * (trend / 100)
        noise_val = price * (noise / 100)

        open_  = price
        close  = price + drift + random.uniform(-noise_val, noise_val * 2)
        high   = max(open_, close) + random.uniform(0, noise_val)
        low    = min(open_, close) - random.uniform(0, noise_val)
        vol    = int(volume * random.uniform(0.7, 1.5))

        close = max(close, low + 0.01)
        bars.append(Bar(
            timestamp = ts,
            open      = round(open_, 2),
            high      = round(high, 2),
            low       = round(low, 2),
            close     = round(close, 2),
            volume    = vol,
        ))

        price = close
        ts   += interval

    return bars


# ─────────────────────────────────────────────────────────────────────────────
# Verify pandas-ta column names
# ─────────────────────────────────────────────────────────────────────────────

def check_pandas_ta_columns() -> None:
    """Print every column pandas-ta produces so we know exact names."""
    print("\n" + "=" * 60)
    print("  pandas-ta column names (on 60-row test DataFrame)")
    print("=" * 60)

    n = 60
    df = pd.DataFrame({
        "open":   [100.0 + i * 0.1 for i in range(n)],
        "high":   [100.5 + i * 0.1 for i in range(n)],
        "low":    [99.5  + i * 0.1 for i in range(n)],
        "close":  [100.2 + i * 0.1 for i in range(n)],
        "volume": [1_000_000.0] * n,
    })

    # Run every indicator we use
    df.ta.ema(length=10, append=True)
    df.ta.ema(length=21, append=True)
    df.ta.ema(length=50, append=True)
    df.ta.sma(length=200, append=True)   # Will be all NaN with only 60 rows — that's expected
    df.ta.rsi(length=14, append=True)
    df.ta.macd(fast=12, slow=26, signal=9, append=True)
    df.ta.atr(length=14, append=True)
    df.ta.obv(append=True)
    df["vol_sma"] = df["volume"].rolling(20).mean()

    for col in sorted(df.columns):
        last_val = df[col].iloc[-1]
        nan_count = df[col].isna().sum()
        print(f"  {col:<30} last={last_val:>12.4f}  NaN rows={nan_count}")

    print()


# ─────────────────────────────────────────────────────────────────────────────
# Main diagnostic
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    check_pandas_ta_columns()

    print("=" * 60)
    print("  StrategyEngine test with min_*_score=1")
    print("=" * 60)

    # Engine with absolute minimum thresholds
    engine = StrategyEngine(
        ticker          = "TEST",
        min_daily_score = 1,
        min_1h_score    = 1,
        min_15m_score   = 1,
        min_spy_score   = 1,
    )

    # ── 1. Feed synthetic SPY daily bars ──────────────────────────────────────
    now = datetime(2025, 1, 2, 0, 0, 0)   # midnight UTC for daily bars

    # Need 210+ trading days for SMA(200) warmup. 350 calendar days × 5/7 ≈ 250 weekday bars.
    print("\n[1] Feeding 350-day SPY daily bars…")
    spy_bars = make_bars(
        n=350, start=now - timedelta(days=370),
        interval=timedelta(days=1),
        start_price=480.0, trend=0.05, noise=0.3,
    )
    spy_bars = [b for b in spy_bars if b.timestamp.weekday() < 5]
    print(f"    SPY bars after weekday filter: {len(spy_bars)}")
    for bar in spy_bars:
        engine.update_spy_daily(bar)
    print("    Done.")

    # ── 2. Feed synthetic daily bars for ticker ───────────────────────────────
    print("\n[2] Feeding 350-day ticker daily bars…")
    daily_bars = make_bars(
        n=350, start=now - timedelta(days=370),
        interval=timedelta(days=1),
        start_price=200.0, trend=0.05, noise=0.3,
    )
    daily_bars = [b for b in daily_bars if b.timestamp.weekday() < 5]
    print(f"    Daily bars after weekday filter: {len(daily_bars)}")
    for bar in daily_bars:
        engine.update_daily(bar)
    print("    Done.")

    # ── 3. Feed synthetic 1H bars ─────────────────────────────────────────────
    print("\n[3] Feeding 1H bars (80 days × ~7 bars/day = ~560)…")
    h1_start = now - timedelta(days=80)
    h1_bars = make_bars(
        n=560, start=h1_start,
        interval=timedelta(hours=1),
        start_price=200.0, trend=0.01, noise=0.15,
    )
    print(f"    1H bars: {len(h1_bars)}")
    for bar in h1_bars:
        engine.update_1h(bar)
    print("    Done.")

    # ── 4. Feed 15m bars and watch for signals ────────────────────────────────
    print("\n[4] Feeding 15m bars and watching for signals…")
    print(f"    Buffer sizes before 15m feed:")
    print(f"      daily_buf : {len(engine._buf_daily)}")
    print(f"      spy_buf   : {len(engine._buf_spy)}")
    print(f"      1h_buf    : {len(engine._buf_1h)}")
    print()

    m15_start = now - timedelta(days=5)
    m15_bars = make_bars(
        n=500, start=m15_start,
        interval=timedelta(minutes=15),
        start_price=200.0, trend=0.005, noise=0.1,
    )

    signals_found = 0
    first_eligible_bar = None

    for i, bar in enumerate(m15_bars):
        signal = engine.process_15m(bar)
        buf_size = len(engine._buf_15m)

        # Log first 60 bars verbosely to watch warmup gates open
        if i < 60:
            print(f"    bar[{i:>3}]  buf_15m={buf_size:>3}  buf_daily={len(engine._buf_daily):>3}  "
                  f"buf_1h={len(engine._buf_1h):>3}  cooldown={engine._cooldown}  "
                  f"signal={'YES' if signal else 'no'}")

        if signal is not None:
            if signals_found == 0:
                first_eligible_bar = i
            signals_found += 1
            print(f"\n  ★ SIGNAL at bar[{i}]  entry={signal.entry_price:.2f}  "
                  f"SL={signal.stop_loss:.2f}  TP={signal.take_profit:.2f}")

    print(f"\n  Total signals: {signals_found}")
    if signals_found == 0:
        print("  ✗ NO SIGNALS generated — investigating…")
        print()

        # Feed one bar manually and add extensive tracing
        print("  Running a single bar through each layer manually…")
        _manual_layer_trace(engine, m15_bars[-1])
    else:
        print(f"  ✓ First signal at bar {first_eligible_bar}")


def _manual_layer_trace(engine: StrategyEngine, bar_15m: Bar) -> None:
    """
    Manually run each layer check and print every intermediate value.
    This bypasses the engine's return-early logic so we can see all scores.
    """
    import pandas as pd
    from src.strategy_engine import (
        _MIN_BARS_15M, _MIN_BARS_1H, _MIN_BARS_DAILY, _MIN_BARS_SPY,
    )

    print(f"\n  Buffer sizes:")
    print(f"    15m:   {len(engine._buf_15m)}  (need ≥ {_MIN_BARS_15M})")
    print(f"    1H:    {len(engine._buf_1h)}   (need ≥ {_MIN_BARS_1H})")
    print(f"    daily: {len(engine._buf_daily)} (need ≥ {_MIN_BARS_DAILY})")
    print(f"    SPY:   {len(engine._buf_spy)}  (need ≥ {_MIN_BARS_SPY})")

    if len(engine._buf_15m) < _MIN_BARS_15M:
        print("  ✗ FAIL: not enough 15m bars for warmup")
        return
    if len(engine._buf_daily) < _MIN_BARS_DAILY:
        print("  ✗ FAIL: not enough daily bars for warmup")
        return
    if len(engine._buf_1h) < _MIN_BARS_1H:
        print("  ✗ FAIL: not enough 1H bars for warmup")
        return

    # Build DataFrames
    df_15m   = engine._build_df(engine._buf_15m,   include_volume=True)
    df_1h    = engine._build_df(engine._buf_1h,    include_volume=True)
    df_daily = engine._build_df(engine._buf_daily, include_volume=True)

    df_15m   = engine._compute_15m_indicators(df_15m)
    df_1h    = engine._compute_1h_indicators(df_1h)
    df_daily = engine._compute_daily_indicators(df_daily)

    print(f"\n  15m DataFrame shape: {df_15m.shape}")
    print(f"  15m columns: {list(df_15m.columns)}")
    print(f"  15m last-2 NaN count: {df_15m.iloc[-2:].isnull().sum().sum()}")
    print(f"  15m last row:\n{df_15m.iloc[-1].to_string()}")

    print(f"\n  1H DataFrame shape: {df_1h.shape}")
    print(f"  1H columns: {list(df_1h.columns)}")
    print(f"  1H last-1 NaN count: {df_1h.iloc[-1:].isnull().sum().sum()}")

    print(f"\n  Daily DataFrame shape: {df_daily.shape}")
    print(f"  Daily columns: {list(df_daily.columns)}")
    print(f"  Daily last-2 NaN count: {df_daily.iloc[-2:].isnull().sum().sum()}")
    print(f"  Daily last row:\n{df_daily.iloc[-1].to_string()}")

    # Try layer 1
    print("\n  --- Daily bias layer ---")
    try:
        result = engine._check_daily_bias(df_daily)
        print(f"  Result: {result}")
    except Exception as e:
        print(f"  EXCEPTION: {e}")

    # Try SPY
    print("\n  --- SPY filter layer ---")
    if len(engine._buf_spy) >= _MIN_BARS_SPY:
        df_spy = engine._build_df(engine._buf_spy, include_volume=False)
        df_spy = engine._compute_spy_indicators(df_spy)
        print(f"  SPY columns: {list(df_spy.columns)}")
        print(f"  SPY last-1 NaN: {df_spy.iloc[-1:].isnull().sum().sum()}")
        try:
            result = engine._check_spy_filter(df_spy)
            print(f"  Result: {result}")
        except Exception as e:
            print(f"  EXCEPTION: {e}")
    else:
        print(f"  SKIPPED (only {len(engine._buf_spy)} SPY bars)")

    # Try 1H
    print("\n  --- 1H confirmation layer ---")
    try:
        result = engine._check_1h_confirmation(df_1h)
        print(f"  Result: {result}")
    except Exception as e:
        print(f"  EXCEPTION: {e}")

    # Try 15m
    print("\n  --- 15m trigger layer ---")
    try:
        result = engine._check_15m_trigger(df_15m, df_1h)
        print(f"  Result: {result}")
    except Exception as e:
        print(f"  EXCEPTION: {e}")


if __name__ == "__main__":
    main()
