"""
risk_manager.py — Account-level risk logic for the live trading session.

Extracted from LiveTrader to give risk a clean, focused home.

Responsibilities
----------------
  • Risk sizing — computes risk-dollars per trade from either a fixed dollar
    amount or a percentage of IBKR-reported NetLiquidation.  In pct mode the
    figure is recomputed every time ``update()`` is called (every 3 s) from the
    latest account summary pushed by IBKR.
  • Daily P&L kill-switch — owns a ``DailyPnLTracker`` instance; calls
    ``update()`` each cycle and fires a one-shot Discord alert the first time
    the daily drawdown limit is breached.  Once halted, ``is_halted()`` returns
    True for the remainder of the trading day so PositionManager skips all new
    entries.
  • Short-borrow filter — queries IBKR for share availability and annualised
    borrow fee before any short entry is permitted.  Both thresholds must pass
    or the signal is rejected (fail-safe: on any error, returns False).

Thread safety
-------------
  ``_risk_dollars`` is a plain Python float.  The state-writer thread writes it
  every 3 s (inside ``update()``); the order-executor thread reads it via
  ``get_current_risk_dollars()``.  Python's GIL guarantees that a simple float
  assignment is atomic — no torn reads.  No additional locking is required.

  ``DailyPnLTracker`` is itself thread-safe (uses an internal Lock); see its
  module docstring for details.
"""

from __future__ import annotations

import logging
from typing import Optional

from src.execution.ibkr_connector import IBKRConnector, ShortAvailability
from src.execution.daily_pnl_tracker import DailyPnLTracker
from src.notifications.discord_notifier import DiscordNotifier

logger = logging.getLogger(__name__)


# ── Short-sale borrow filter thresholds ──────────────────────────────────────
# These apply only to bearish (short) signals.  Adjust here to tighten or
# loosen the filter without touching strategy logic.

# Minimum shares that must be available: (shares to short) × this multiplier.
# 1.5 = 50 % safety buffer so we are not competing for the last available
# shares on a hard-to-borrow name.
_SHORT_AVAIL_BUFFER: float = 1.5

# Maximum acceptable annualised borrow fee (percent).  Shorts with a fee above
# this threshold eat deeply into the expected 1:3 R:R.  8 % is a common
# industry threshold separating "normal borrow" from "hard-to-borrow" costs.
_SHORT_BORROW_MAX_PCT: float = 8.0

# Seconds to wait for IBKR to respond to a shortability snapshot request.
# 5 s is ample even on a slow connection; on timeout the short is skipped
# (fail-safe).
_SHORT_AVAIL_TIMEOUT: float = 5.0


# ─────────────────────────────────────────────────────────────────────────────
# RiskManager
# ─────────────────────────────────────────────────────────────────────────────

class RiskManager:
    """
    Owns all account-level risk state for a live trading session.

    LiveTrader instantiates this once in ``__init__`` and then:
      • passes ``get_current_risk_dollars`` and ``check_short_borrow`` as
        dependency-injection callables to PositionManager;
      • passes ``daily_pnl_tracker`` (the owned DailyPnLTracker instance)
        directly to PositionManager so it can check the kill-switch;
      • registers ``update`` via the StateWriter pre-write callback so risk
        dollars and P&L are refreshed every 3 s;
      • reads ``daily_pnl_usd``, ``daily_pnl_pct``, and ``is_halted()`` in
        StateWriter for dashboard display.

    Design principles:
      - Dependency injection: ``connector`` and ``discord`` are passed in
        rather than looked up, keeping RiskManager independently testable.
      - Single write path: only ``update()`` mutates ``_risk_dollars``; all
        other callers read via ``get_current_risk_dollars()``.
      - Fail-safe shorts: ``check_short_borrow()`` returns False on any error
        (timeout, no data, connection drop) so shorts are never entered blind.

    Args:
        connector:            IBKRConnector used for short-availability queries.
        discord:              DiscordNotifier for the daily-loss-limit alert.
        risk_pct:             Fraction of account at risk per trade (e.g. 0.005
                              = 0.5 %).  Ignored when ``risk_usd`` is provided.
        risk_usd:             Fixed dollar risk per trade.  When set, overrides
                              ``risk_pct`` and is never recomputed.
        account_size:         Fallback account size used to seed ``_risk_dollars``
                              before the first IBKR account summary arrives.
                              Ignored in fixed-USD mode.
        daily_loss_limit_pct: Percentage drawdown from day-start NetLiquidation
                              that triggers the portfolio kill-switch (default 3 %).
    """

    def __init__(
        self,
        connector:            IBKRConnector,
        discord:              DiscordNotifier,
        risk_pct:             float           = 0.005,
        risk_usd:             Optional[float] = None,
        account_size:         float           = 100_000.0,
        daily_loss_limit_pct: float           = 3.0,
    ) -> None:
        self._connector = connector
        self._discord   = discord

        # ── Risk sizing ────────────────────────────────────────────────────
        # Two modes:
        #   fixed — risk_usd provided; _risk_dollars is constant for the session.
        #   pct   — risk_pct of live account; _risk_dollars is updated each time
        #           update() is called with a fresh account summary.
        if risk_usd is not None:
            self._risk_dollars: float        = float(risk_usd)
            self._risk_pct:     Optional[float] = None   # not used in fixed mode
            self._risk_mode:    str          = "fixed"
        else:
            self._risk_pct      = risk_pct
            self._risk_dollars  = account_size * risk_pct   # seed until IBKR responds
            self._risk_mode     = "pct"

        # ── Daily P&L tracker ──────────────────────────────────────────────
        self._daily_loss_limit_pct = daily_loss_limit_pct
        self._daily_pnl_tracker    = DailyPnLTracker(
            daily_loss_limit_pct = daily_loss_limit_pct,
        )

    # ─────────────────────────────────────────────────────────────────────────
    # Public interface — risk sizing
    # ─────────────────────────────────────────────────────────────────────────

    def get_current_risk_dollars(self) -> float:
        """
        Return the current risk-dollar amount for position sizing.

        Thread-safe: Python's GIL guarantees atomic reads of a float attribute.
        This method is designed to be passed as a callable to PositionManager
        so it always reads the freshest value without a stale closure.
        """
        return self._risk_dollars

    # ─────────────────────────────────────────────────────────────────────────
    # Public interface — daily P&L kill-switch
    # ─────────────────────────────────────────────────────────────────────────

    def is_halted(self) -> bool:
        """
        Return True if the daily loss kill-switch has fired.

        Delegates to the owned DailyPnLTracker.  Safe to call from any thread.
        """
        return self._daily_pnl_tracker.is_halted()

    @property
    def daily_pnl_tracker(self) -> DailyPnLTracker:
        """
        Expose the owned DailyPnLTracker for PositionManager dependency injection.

        PositionManager reads ``is_halted()`` directly from this instance to
        guard signal handling; having a single shared object ensures both
        consumers see the same halt state.
        """
        return self._daily_pnl_tracker

    @property
    def daily_pnl_usd(self) -> float:
        """Current daily P&L in USD (positive = gain, negative = loss)."""
        return self._daily_pnl_tracker.daily_pnl_usd

    @property
    def daily_pnl_pct(self) -> float:
        """Current daily P&L as a percentage of start-of-day NetLiquidation."""
        return self._daily_pnl_tracker.daily_pnl_pct

    # ─────────────────────────────────────────────────────────────────────────
    # Public interface — display helpers for LiveTrader startup log
    # ─────────────────────────────────────────────────────────────────────────

    @property
    def risk_mode(self) -> str:
        """Risk sizing mode: ``"fixed"`` (constant USD) or ``"pct"`` (% of NetLiq)."""
        return self._risk_mode

    @property
    def risk_pct(self) -> Optional[float]:
        """
        The risk fraction in pct mode (e.g. 0.005 for 0.5 %).

        Returns ``None`` in fixed-USD mode.
        """
        return self._risk_pct

    @property
    def daily_loss_limit_pct(self) -> float:
        """The configured daily loss limit percentage (e.g. 3.0 for 3 %)."""
        return self._daily_loss_limit_pct

    # ─────────────────────────────────────────────────────────────────────────
    # Periodic update (called every 3 s from LiveTrader._state_writer_pre_write)
    # ─────────────────────────────────────────────────────────────────────────

    def update(self, acct_summary: dict) -> None:
        """
        Refresh risk dollars and daily P&L from the latest account summary.

        Called every 3 s by ``LiveTrader._state_writer_pre_write``.  The dict
        is the output of ``IBKRConnector.get_cached_account_summary()``, which
        returns numeric values (already cast to float) keyed by IBKR tag name.

        Side-effects:
          1. In pct mode: recompute ``_risk_dollars`` from ``NetLiquidation``
             so position sizing always tracks current account equity.
          2. Feed ``NetLiquidation`` to DailyPnLTracker.  If the daily loss
             limit is breached for the first time this session, log a CRITICAL
             message and fire a Discord notification.

        Args:
            acct_summary: Dict of IBKR account tags → float values.  Missing
                          keys and non-positive NetLiquidation are treated as
                          no-ops to guard against stale / incomplete snapshots.
        """
        net_liq: Optional[float] = acct_summary.get("NetLiquidation")

        # ── 1. Risk-dollar recalculation (pct mode only) ───────────────────
        if self._risk_mode == "pct" and self._risk_pct is not None:
            if isinstance(net_liq, float) and net_liq > 0:
                new_risk = net_liq * self._risk_pct
                if new_risk != self._risk_dollars:
                    self._risk_dollars = new_risk
                    logger.debug(
                        f"Risk updated from IBKR NetLiq: "
                        f"${net_liq:,.0f} × {self._risk_pct:.4f} "
                        f"= ${self._risk_dollars:,.2f}"
                    )

        # ── 2. Daily P&L tracker update ────────────────────────────────────
        if isinstance(net_liq, float) and net_liq > 0:
            just_halted = self._daily_pnl_tracker.update(net_liq)
            if just_halted:
                logger.critical(
                    "DAILY LOSS LIMIT BREACHED — all new entries halted for "
                    "the rest of the day.  P&L: $%.2f (%.2f%%)",
                    self._daily_pnl_tracker.daily_pnl_usd,
                    self._daily_pnl_tracker.daily_pnl_pct,
                )
                self._discord.notify_daily_loss_limit(
                    pnl_usd   = self._daily_pnl_tracker.daily_pnl_usd,
                    pnl_pct   = self._daily_pnl_tracker.daily_pnl_pct,
                    limit_pct = self._daily_loss_limit_pct,
                )

    # ─────────────────────────────────────────────────────────────────────────
    # Short-borrow filter
    # ─────────────────────────────────────────────────────────────────────────

    def check_short_borrow(self, ticker: str, shares: int) -> bool:
        """
        Query IBKR for short availability and borrow fee before placing a short.

        Only called for bearish (short) signals.  Both conditions must pass:

          1. shares_available  ≥  shares × _SHORT_AVAIL_BUFFER  (default ×1.5)
          2. borrow_fee_pct    ≤  _SHORT_BORROW_MAX_PCT          (default 8 %)

        On any failure (timeout, no data, connection error) the method returns
        False so the short is skipped (fail-safe behaviour).

        Args:
            ticker: Ticker symbol being considered for a short entry.
            shares: Number of shares the sizing logic wants to short.

        Returns:
            True  — both conditions pass; proceed to place the order.
            False — at least one condition failed; skip this signal.
        """
        avail: ShortAvailability = self._connector.query_short_availability(
            symbol  = ticker,
            timeout = _SHORT_AVAIL_TIMEOUT,
        )

        required_shares = shares * _SHORT_AVAIL_BUFFER

        # ── Check 1: shares available ─────────────────────────────────────────
        if avail.shares_available < required_shares:
            logger.info(
                f"Short skipped [{ticker}]: only {avail.shares_available:,.0f} shares "
                f"available, need {required_shares:,.0f} ({shares} × {_SHORT_AVAIL_BUFFER}× "
                f"buffer) — {avail.reason}"
            )
            return False

        # ── Check 2: borrow fee ───────────────────────────────────────────────
        if avail.borrow_fee_pct > _SHORT_BORROW_MAX_PCT:
            logger.info(
                f"Short skipped [{ticker}]: borrow fee ~{avail.borrow_fee_pct:.1f}% "
                f"exceeds max {_SHORT_BORROW_MAX_PCT}% — {avail.reason}"
            )
            return False

        logger.info(
            f"Short borrow check passed [{ticker}]: "
            f"factor={avail.factor:.1f}  "
            f"shares≥{avail.shares_available:,.0f}  "
            f"fee≈{avail.borrow_fee_pct:.1f}%"
        )
        return True
