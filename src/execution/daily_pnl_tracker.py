"""
daily_pnl_tracker.py — Thread-safe daily P&L tracker with configurable loss limit.

Monitors the change in NetLiquidation since the start of each trading day (ET)
and latches a halt flag when the portfolio drawdown exceeds a configurable
threshold.  Once halted, the flag stays True for the rest of the trading day
and resets automatically at midnight ET.

Usage (from LiveTrader._state_writer_pre_write, every 3 seconds):

    just_halted = tracker.update(net_liq)
    if just_halted:
        # fire Discord notification, log critical event

Usage (from LiveTrader._handle_signal, on every signal):

    if tracker.is_halted():
        return   # reject signal — trading halted for the day
"""

from __future__ import annotations

import logging
import threading
from datetime import date, datetime
from typing import Optional
from zoneinfo import ZoneInfo

logger = logging.getLogger(__name__)

_ET = ZoneInfo("America/New_York")


class DailyPnLTracker:
    """
    Track daily portfolio P&L as a percentage of start-of-day NetLiquidation
    and latch a halt flag when the drawdown exceeds a configurable threshold.

    Thread safety:
        All mutable state is guarded by a single ``threading.Lock``.  The lock
        is held only for trivial reads/writes (no I/O), so contention is
        negligible even with the state-writer thread updating every 3 s and
        multiple strategy threads reading ``is_halted()`` concurrently.

    Args:
        daily_loss_limit_pct:  Positive float — the drawdown percentage that
                               triggers the halt.  For example, 3.0 means
                               trading halts when daily P&L reaches −3%.
    """

    def __init__(self, daily_loss_limit_pct: float = 3.0) -> None:
        self._daily_loss_limit_pct: float = abs(daily_loss_limit_pct)

        # Baseline NetLiquidation captured from the first valid reading of
        # the trading day.  ``None`` means no baseline yet (bot just started
        # or no account data received).
        self._day_start_net_liq: Optional[float] = None

        # Latest NetLiquidation reading fed by ``update()``.
        self._current_net_liq: Optional[float] = None

        # The ET calendar date for which the current baseline was set.
        # When this differs from today's date, the tracker resets.
        self._current_date: Optional[date] = None

        # Latched halt flag.  Once True, stays True until the next trading
        # day begins (detected by a date change in ``update()``).
        self._halted: bool = False

        # Timestamp (ET) when the halt was triggered; None if not halted.
        self._halt_triggered_at: Optional[datetime] = None

        # Single lock protecting all mutable fields above.
        self._lock = threading.Lock()

    # ─────────────────────────────────────────────────────────────────────────
    # Public API
    # ─────────────────────────────────────────────────────────────────────────

    def update(self, net_liq: float) -> bool:
        """
        Feed the latest NetLiquidation value into the tracker.

        Called from the state-writer thread every ~3 seconds.

        Args:
            net_liq:  Current account NetLiquidation (must be > 0 to be
                      accepted).

        Returns:
            True **exactly once** when the halt is first triggered (so the
            caller can fire a one-shot Discord notification).  False otherwise.
        """
        if net_liq <= 0:
            return False

        now_et = datetime.now(_ET)
        today  = now_et.date()

        with self._lock:
            # ── Day rollover: reset baseline and halt flag ────────────────
            if self._current_date is None or today != self._current_date:
                self._current_date      = today
                self._day_start_net_liq = net_liq
                self._current_net_liq   = net_liq
                self._halted            = False
                self._halt_triggered_at = None
                logger.info(
                    "DailyPnLTracker: new trading day %s — baseline set to $%.2f",
                    today.isoformat(), net_liq,
                )
                return False

            # ── Normal update ─────────────────────────────────────────────
            self._current_net_liq = net_liq

            # Already halted — nothing more to do.
            if self._halted:
                return False

            # ── Check if loss limit is breached ──────────────────────────
            pnl_pct = (
                (net_liq - self._day_start_net_liq)
                / self._day_start_net_liq
                * 100.0
            )
            if pnl_pct <= -self._daily_loss_limit_pct:
                self._halted            = True
                self._halt_triggered_at = now_et
                logger.critical(
                    "DailyPnLTracker: HALT TRIGGERED — daily P&L %.2f%% "
                    "breached -%.1f%% limit (NetLiq $%.2f → $%.2f)",
                    pnl_pct, self._daily_loss_limit_pct,
                    self._day_start_net_liq, net_liq,
                )
                return True   # one-shot notification signal

            return False

    def is_halted(self) -> bool:
        """
        Return True if trading is halted for the current day.

        Thread-safe — safe to call from any thread (strategy workers,
        state-writer, main thread).
        """
        with self._lock:
            return self._halted

    @property
    def daily_pnl_pct(self) -> float:
        """
        Current daily P&L as a percentage of start-of-day NetLiquidation.

        Returns 0.0 if no baseline has been established yet.
        """
        with self._lock:
            if (self._day_start_net_liq is None
                    or self._current_net_liq is None
                    or self._day_start_net_liq <= 0):
                return 0.0
            return (
                (self._current_net_liq - self._day_start_net_liq)
                / self._day_start_net_liq
                * 100.0
            )

    @property
    def daily_pnl_usd(self) -> float:
        """
        Current daily P&L in USD (current NetLiq − start-of-day NetLiq).

        Returns 0.0 if no baseline has been established yet.
        """
        with self._lock:
            if self._day_start_net_liq is None or self._current_net_liq is None:
                return 0.0
            return self._current_net_liq - self._day_start_net_liq

    @property
    def day_start_net_liq(self) -> Optional[float]:
        """Return the baseline NetLiquidation for the current trading day."""
        with self._lock:
            return self._day_start_net_liq

    @property
    def halt_triggered_at(self) -> Optional[datetime]:
        """Return the ET datetime when the halt was triggered, or None."""
        with self._lock:
            return self._halt_triggered_at
