"""
models.py — Core data classes for the trading bot.

Pure data classes with no external dependencies.  These are the shared
"nouns" used by every other module (IBKRConnector, StrategyEngine,
Backtester, TradeLogger, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from enum import Enum
from typing import Dict, Optional, List


# ─────────────────────────────────────────────────────────────────────────────
# Enumerations
# ─────────────────────────────────────────────────────────────────────────────

class TradeAction(str, Enum):
    """All possible ways a trade can be closed (or its current status)."""
    ENTRY   = "ENTRY"
    TP_HIT  = "TP_HIT"    # Take-profit level reached
    SL_HIT  = "SL_HIT"    # Stop-loss level reached
    EOD     = "EOD"        # Forced close at 15:45 ET bar open (day-trading rule)
    EXPIRED    = "EXPIRED"     # Still open when entire backtest period ended (safety net)
    EMERGENCY  = "EMERGENCY"   # CCS emergency exit (e.g. 1H close breaches key EMA)


class StrategyState(str, Enum):
    """States of the StrategyEngine detection loop."""
    WATCHING  = "WATCHING"   # Scanning bars, accumulating indicator history
    COOLDOWN  = "COOLDOWN"   # Brief pause after a signal fires (prevents re-entry)


class SetupPattern(str, Enum):
    """Trade setup patterns that can trigger an entry signal."""
    EXTREME_CONFLUENCE    = "confluence"             # Long:  multi-timeframe bullish momentum alignment
    EXTREME_CONFLUENCE_5M = "confluence_5m"          # Long:  same as above but 5-minute trigger layer
    BEARISH_CONFLUENCE    = "bearish"                # Short: multi-timeframe bearish momentum alignment
    BULLISH_CONSOLIDATION = "bullish_consolidation"  # Long:  ascending-triangle / higher-lows breakout
    BEARISH_CONSOLIDATION = "bearish_consolidation"  # Short: descending-triangle / lower-highs breakdown
    CONVICTION_CASCADE    = "conviction_cascade"     # CCS:   multi-timeframe conviction cascade (5m trigger)
    CUP_AND_HANDLE        = "cup_and_handle"         # Long:  classic cup-and-handle (PatternEngine)
    BULL_FLAG             = "bull_flag"              # Long:  bull-flag continuation (PatternEngine)


# ─────────────────────────────────────────────────────────────────────────────
# Price Bar
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Bar:
    """A single OHLCV price bar (any timeframe)."""

    timestamp: datetime
    open:      float
    high:      float
    low:       float
    close:     float
    volume:    int

    # ── Derived helpers (computed on demand, no extra storage) ────────────────

    @property
    def is_green(self) -> bool:
        """True when close > open (bullish / green candle)."""
        return self.close > self.open

    @property
    def body_size(self) -> float:
        """Absolute size of the candle body (|close - open|)."""
        return abs(self.close - self.open)

    @property
    def upper_wick(self) -> float:
        """Length of the upper shadow (high − max(open, close))."""
        return self.high - max(self.open, self.close)

    @property
    def lower_wick(self) -> float:
        """Length of the lower shadow (min(open, close) − low)."""
        return min(self.open, self.close) - self.low

    @property
    def total_range(self) -> float:
        """Full high-to-low range of the bar."""
        return self.high - self.low

    def __repr__(self) -> str:
        return (
            f"Bar({self.timestamp:%Y-%m-%d %H:%M} "
            f"O={self.open:.2f} H={self.high:.2f} "
            f"L={self.low:.2f} C={self.close:.2f} "
            f"V={self.volume:,})"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Strategy Signals
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class EntrySignal:
    """
    An entry signal emitted by a strategy engine when all setup conditions
    are satisfied.  The Backtester converts this into a live Trade.
    """
    ticker:          str
    bar:             Bar           # The trigger candle
    entry_price:     float         # Simulated fill price (close ± slippage)
    stop_loss:       float         # Long: below entry; Short: above entry
    take_profit:     float         # Long: above entry; Short: below entry
    pattern:         SetupPattern  # Which pattern fired
    direction:       str   = "long"  # "long" or "short"
    risk_multiplier: float = 1.0     # Position-size multiplier (1.5 for Step 5 high-conviction)


# ─────────────────────────────────────────────────────────────────────────────
# Trade Lifecycle
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Trade:
    """
    Represents a single trade from entry to exit.

    Fields are populated incrementally:
    - At entry  : ticker, entry_time, entry_price, stop_loss, take_profit, pattern, shares
    - At exit   : exit_time, exit_price, action, pnl, pnl_pct

    Position sizing rules:
      shares = floor($100 risk / risk_per_share)   where risk_per_share = entry − stop_loss
      shares = min(shares, floor($100,000 / entry_price))   ← position cap
    """
    ticker:       str
    entry_time:   datetime
    entry_price:  float
    stop_loss:    float
    take_profit:  float
    pattern:      str            # Human-readable pattern name (CandlePattern.value)
    shares:       int            # Number of whole shares (no fractional)

    exit_time:    Optional[datetime]  = None
    exit_price:   Optional[float]     = None
    action:       Optional[TradeAction] = None
    pnl:          Optional[float]     = None   # Total $ profit/loss (shares × per-share move)
    pnl_pct:      Optional[float]     = None   # % profit/loss relative to entry price

    # Optional analytics context captured at entry time for post-hoc analysis.
    # Keys: SPX_GAP_PCT, TICKER_GAP_PCT, SPX_5D_PCT, SPX_20D_PCT,
    #        TICKER_5D_PCT, TICKER_20D_PCT, SPX_ABOVE_200MA, ENTRY_HOUR,
    #        VIX_LEVEL, SECTOR
    entry_context: Dict[str, str] = field(default_factory=dict)

    # ── Convenience properties ────────────────────────────────────────────────

    @property
    def risk(self) -> float:
        """Dollar risk per share (entry − stop_loss)."""
        return self.entry_price - self.stop_loss

    @property
    def reward(self) -> float:
        """Dollar reward per share (take_profit − entry)."""
        return self.take_profit - self.entry_price

    @property
    def is_open(self) -> bool:
        """True while the trade has no exit."""
        return self.exit_time is None


# ─────────────────────────────────────────────────────────────────────────────
# Scanner Output
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ScanResult:
    """
    Result of the daily market scanner for a single ticker.
    Stores the raw values used for filtering so we can log the reasons.
    """
    ticker:            str
    last_close:        float
    avg_volume_20d:    float
    sma50_today:       float
    sma50_yesterday:   float
    sma200_today:      float
    sma200_yesterday:  float
    reason:            str       # Human-readable explanation of why it qualified

    @property
    def sma50_rising(self) -> bool:
        return self.sma50_today > self.sma50_yesterday

    @property
    def sma200_rising(self) -> bool:
        return self.sma200_today > self.sma200_yesterday


# ─────────────────────────────────────────────────────────────────────────────
# Swing-Trade Scanner Output
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SwingSetup:
    """
    A potential swing-trade setup detected on daily bars for a single ticker
    as of a specific date.

    The scanner is read-only — these objects describe *candidate* setups and
    their proposed entry/stop/target levels.  Nothing is ever sent to IBKR.

    Fields are deliberately flat (all primitives) so the object serialises
    cleanly to a tab-separated results file.
    """
    ticker:               str
    as_of_date:           date
    pattern:              str      # e.g. "cup_and_handle"

    # Pattern structure
    left_rim_date:        date
    left_rim_price:       float
    cup_bottom_date:      date
    cup_bottom_price:     float
    right_rim_date:       date
    right_rim_price:      float
    handle_low:           float
    handle_high:          float
    handle_tightness_pct: float    # (handle_high - handle_low) / current_close
    handle_slope:         float    # Linear-regression slope on handle closes
    ema_support_value:    float    # EMA used as support (e.g. 20-day EMA)
    current_close:        float

    # Proposed trade levels (reporting only, no orders)
    entry_trigger:        float    # Break of prior 2-day high
    stop_loss:            float    # Below handle low / current day low
    tp1:                  float    # Left rim
    tp2:                  float    # Measured move: left_rim + (left_rim - cup_bottom)
    rr_to_tp2:            float    # (tp2 - entry) / (entry - stop_loss)

    confidence:           float    # 0-100, for UI sorting
    reason:               str      # Human-readable summary

    # IBKR bar-size string the pattern was detected on (``"1 day"``,
    # ``"1 hour"``, ``"15 mins"``, …).  The detector algorithm itself is
    # timeframe-agnostic — its bar-count thresholds are interpreted in
    # whatever timeframe was fed in — so this field tells callers which
    # timescale the structural fields above (rim/bottom/handle) refer to.
    bar_timeframe:        str = "1 day"

    # Populated by SwingScanner when running in date-range mode: the earliest
    # date this pattern was detected during the sweep.  In single-date scans
    # this defaults to ``as_of_date`` (the only date in scope).  The lifespan
    # of the pattern can be derived as ``as_of_date - first_seen_date``.
    first_seen_date:      Optional[date] = None


# ─────────────────────────────────────────────────────────────────────────────
# Backtest Summary
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BacktestResult:
    """
    Aggregate performance statistics for a completed backtest run.
    Computed by Backtester._build_result() at the end of the run.
    """
    start_date:      str
    end_date:        str
    tickers_scanned: int
    tickers_traded:  int
    total_trades:    int
    winning_trades:  int
    losing_trades:   int
    total_pnl:       float
    gross_profit:    float
    gross_loss:      float

    @property
    def win_rate(self) -> float:
        """Win rate as a percentage (0–100)."""
        if self.total_trades == 0:
            return 0.0
        return self.winning_trades / self.total_trades * 100

    @property
    def profit_factor(self) -> float:
        """
        Profit factor = gross_profit / |gross_loss|.
        > 1.0 means the strategy makes more than it loses overall.
        """
        if self.gross_loss == 0:
            return float("inf") if self.gross_profit > 0 else 0.0
        return abs(self.gross_profit / self.gross_loss)


# ─────────────────────────────────────────────────────────────────────────────
# Daily P&L summary (one per calendar day)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class DailyPnL:
    """Aggregated performance for a single trading day."""
    date:           str    # "YYYY-MM-DD"
    num_trades:     int
    winning_trades: int
    losing_trades:  int
    gross_profit:   float
    gross_loss:     float

    @property
    def net_pnl(self) -> float:
        return self.gross_profit + self.gross_loss

    @property
    def win_rate(self) -> float:
        if self.num_trades == 0:
            return 0.0
        return self.winning_trades / self.num_trades * 100
