"""
discord_notifier.py — Thread-safe Discord webhook notifier for live trading events.

Sends rich embed messages to a Discord channel for the following events:
  - Trade entry (BUY / SELL)
  - Trade exit via stop-loss, take-profit, or EOD flatten
  - Raw order fill / partial fill (every execDetails callback from IBKR)
  - IBKR connection lost
  - IBKR connection restored

Rate limiting:
  Discord webhooks permit a maximum of 5 requests per 2 seconds per webhook URL.
  To stay within this budget, a dedicated background sender thread drains an
  internal queue and enforces a sliding-window rate limit before every HTTP POST.
  This means Discord calls are fully decoupled from the trading threads — no
  trading logic is ever blocked waiting for an HTTP response.

Configuration:
  The webhook URL is read from the environment variable DISCORD_WEBHOOK_URL.
  Load it from a project-level .env file by calling load_dotenv() before
  instantiating DiscordNotifier (done automatically by this module at import time
  if python-dotenv is installed).

Usage:
    notifier = DiscordNotifier()           # URL loaded from env
    notifier.notify_trade_entry(pos)
    notifier.notify_trade_exit(pos, exit_price=150.25, pnl=312.50, reason="TAKE_PROFIT")
    notifier.notify_connection_lost()
    notifier.notify_connection_restored()
    notifier.shutdown()                    # call on app exit to flush the queue
"""

from __future__ import annotations

import collections
import json
import logging
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# ── Attempt to load .env automatically at import time ────────────────────────
# python-dotenv is an optional but recommended dependency.  If not installed the
# webhook URL must be exported in the shell environment before launching.
try:
    from dotenv import load_dotenv as _load_dotenv
    _load_dotenv(override=False)   # shell env vars always win
except ImportError:
    pass   # python-dotenv not installed — rely on shell environment


# ─────────────────────────────────────────────────────────────────────────────
# Rate-limit constants
# ─────────────────────────────────────────────────────────────────────────────

# Discord's documented limit: 5 requests per 2 seconds per webhook.
# We use a conservative 4/2s to give headroom for retries.
_RATE_LIMIT_REQUESTS: int   = 4
_RATE_LIMIT_WINDOW:   float = 2.0   # seconds

# How many seconds to wait before retrying a failed HTTP POST (e.g. 429 / 5xx).
_RETRY_DELAY:         float = 2.5

# Maximum times to retry a single message before giving up.
_MAX_RETRIES:         int   = 3

# Sentinel value used to signal the sender thread to stop.
_STOP_SENTINEL = object()


# ─────────────────────────────────────────────────────────────────────────────
# Discord embed colour palette
# ─────────────────────────────────────────────────────────────────────────────

_GREEN  = 0x2ECC71   # trade entry / reconnected
_RED    = 0xE74C3C   # stop-loss / connection lost
_GOLD   = 0xF1C40F   # take-profit / EOD exit
_BLUE   = 0x3498DB   # informational
_ORANGE = 0xE67E22   # warning


@dataclass
class _Message:
    """
    An outbound Discord message waiting to be sent.

    Attributes:
        payload: The JSON body dict for the webhook POST.
        retries: Number of retries already attempted for this message.
    """
    payload: dict
    retries: int = 0


# ─────────────────────────────────────────────────────────────────────────────
# DiscordNotifier
# ─────────────────────────────────────────────────────────────────────────────

class DiscordNotifier:
    """
    Queues Discord embed notifications and delivers them from a background thread.

    Args:
        webhook_url: Discord webhook URL.  If None, reads DISCORD_WEBHOOK_URL
                     from the environment.  Pass an empty string to disable all
                     notifications without raising an error (useful for testing).
        dry_run:     When True, messages are logged but never sent to Discord.
                     Mirrors the LiveTrader dry-run concept.
    """

    def __init__(
        self,
        webhook_url: Optional[str] = None,
        dry_run: bool = False,
    ) -> None:
        self._url     = webhook_url or os.getenv("DISCORD_WEBHOOK_URL", "")
        self._dry_run = dry_run

        if not self._url:
            logger.warning(
                "DiscordNotifier: DISCORD_WEBHOOK_URL is not set — "
                "Discord notifications are disabled."
            )
        elif dry_run:
            logger.info("DiscordNotifier: dry-run mode — messages will be logged, not sent.")
        else:
            logger.info("DiscordNotifier: initialized with webhook URL.")

        # ── Message queue ─────────────────────────────────────────────────────
        # Unbounded queue; the sender thread drains it.  Large enough for any
        # realistic burst of trading events without ever blocking the caller.
        self._queue: queue.Queue = queue.Queue()

        # ── Rate-limit tracking ───────────────────────────────────────────────
        # Timestamps of the last _RATE_LIMIT_REQUESTS successful sends.
        # Stored as a fixed-size deque so checking the window is O(1).
        self._send_times: collections.deque = collections.deque(
            maxlen=_RATE_LIMIT_REQUESTS
        )
        self._rate_lock  = threading.Lock()

        # ── Sender thread ─────────────────────────────────────────────────────
        self._sender = threading.Thread(
            target=self._sender_loop,
            name="discord-sender",
            daemon=True,
        )
        self._sender.start()

    # ─────────────────────────────────────────────────────────────────────────
    # Public notification API
    # ─────────────────────────────────────────────────────────────────────────

    def notify_trade_entry(
        self,
        ticker:      str,
        direction:   str,   # "long" or "short"
        shares:      int,
        entry_price: float,
        stop_loss:   float,
        take_profit: float,
        pattern:     str = "",
    ) -> None:
        """
        Queue a trade-entry notification.

        Args:
            ticker:      Stock symbol, e.g. "TSLA".
            direction:   "long" or "short".
            shares:      Number of shares.
            entry_price: Actual fill price.
            stop_loss:   Stop-loss price level.
            take_profit: Take-profit price level.
            pattern:     Strategy / setup pattern name (optional).
        """
        action       = "BUY" if direction == "long" else "SELL SHORT"
        risk_per_sh  = abs(entry_price - stop_loss)
        reward_per_sh = abs(take_profit - entry_price)
        risk_usd     = risk_per_sh * shares
        reward_usd   = reward_per_sh * shares
        colour       = _GREEN if direction == "long" else _RED

        embed = self._build_embed(
            title       = f"📈 Trade Entry — {ticker}",
            colour      = colour,
            description = f"**{action}** {shares:,} shares @ **${entry_price:.2f}**",
            fields      = [
                ("Direction",    direction.upper(),          True),
                ("Shares",       f"{shares:,}",              True),
                ("Entry",        f"${entry_price:.2f}",      True),
                ("Stop Loss",    f"${stop_loss:.2f}",        True),
                ("Take Profit",  f"${take_profit:.2f}",      True),
                ("Pattern",      pattern or "—",             True),
                ("Risk",         f"${risk_usd:,.2f}",        True),
                ("Reward (1:3)", f"${reward_usd:,.2f}",      True),
            ],
        )
        self._enqueue({"embeds": [embed]})

    def notify_trade_exit(
        self,
        ticker:      str,
        direction:   str,
        shares:      int,
        entry_price: float,
        exit_price:  float,
        pnl:         float,
        reason:      str,   # "STOP_LOSS", "TAKE_PROFIT", or "EOD_FLATTEN"
    ) -> None:
        """
        Queue a trade-exit notification.

        Args:
            ticker:      Stock symbol.
            direction:   "long" or "short".
            shares:      Number of shares closed.
            entry_price: Price at which the position was entered.
            exit_price:  Price at which the position was closed.
            pnl:         Realised P&L in USD (signed).
            reason:      Exit trigger: "STOP_LOSS", "TAKE_PROFIT", or "EOD_FLATTEN".
        """
        pnl_sign = "+" if pnl >= 0 else ""
        cost_basis = entry_price * shares
        pnl_pct    = (pnl / cost_basis * 100) if cost_basis > 0 else 0.0

        reason_labels = {
            "STOP_LOSS":   ("🛑 Stop Loss Hit",    _RED),
            "TAKE_PROFIT": ("✅ Take Profit Hit",  _GOLD),
            "EOD_FLATTEN": ("🔔 EOD Flatten",      _ORANGE),
        }
        title, colour = reason_labels.get(reason, (f"Exit — {reason}", _BLUE))
        title = f"{title} — {ticker}"

        embed = self._build_embed(
            title       = title,
            colour      = colour,
            description = (
                f"Closed **{direction.upper()}** {shares:,} shares\n"
                f"P&L: **{pnl_sign}${pnl:,.2f}** ({pnl_sign}{pnl_pct:.2f}%)"
            ),
            fields = [
                ("Entry",  f"${entry_price:.2f}", True),
                ("Exit",   f"${exit_price:.2f}",  True),
                ("Reason", reason,                 True),
            ],
        )
        self._enqueue({"embeds": [embed]})

    def notify_fill(
        self,
        ticker:    str,
        side:      str,     # "BOT" (bought) or "SLD" (sold) from IBKR
        shares:    float,   # shares filled in this execution leg
        cum_qty:   float,   # cumulative qty filled across all legs for this order
        price:     float,   # fill price of this specific leg
        avg_price: float,   # average fill price across all legs
        order_id:  int,
        perm_id:   int,
    ) -> None:
        """
        Queue a raw fill notification for any execution reported by IBKR.

        Fires for both full and partial fills.  A partial fill is detected when
        ``shares < cum_qty`` (prior legs existed) or when the caller signals it.
        Entry and exit fills each produce one notification here; the richer
        ``notify_trade_entry`` / ``notify_trade_exit`` messages fire separately
        with SL/TP/P&L context added by LiveTrader.

        Args:
            ticker:    Stock symbol, e.g. "TSLA".
            side:      "BOT" (buy fill) or "SLD" (sell fill) per IBKR convention.
            shares:    Shares matched in this specific execution leg.
            cum_qty:   Total shares filled for the order so far (including this leg).
            price:     Fill price of this specific leg.
            avg_price: Weighted-average fill price across all legs so far.
            order_id:  IBKR orderId.
            perm_id:   IBKR permId (permanent, survives reconnect).
        """
        side_label  = "BUY fill" if side == "BOT" else "SELL fill"
        is_partial  = shares < cum_qty   # prior legs existed before this one
        status_tag  = "⚡ Partial Fill" if is_partial else "✅ Fill"
        colour      = _BLUE if is_partial else (_GREEN if side == "BOT" else _ORANGE)

        embed = self._build_embed(
            title       = f"{status_tag} — {ticker}",
            colour      = colour,
            description = (
                f"**{side_label}** {shares:g} shares @ **${price:.4f}**"
            ),
            fields = [
                ("Side",       side_label,           True),
                ("This leg",   f"{shares:g} sh",     True),
                ("Cum. filled",f"{cum_qty:g} sh",    True),
                ("Leg price",  f"${price:.4f}",      True),
                ("Avg price",  f"${avg_price:.4f}",  True),
                ("Order ID",   str(order_id),         True),
                ("Perm ID",    str(perm_id),          True),
            ],
        )
        self._enqueue({"embeds": [embed]})

    def notify_connection_lost(self) -> None:
        """Queue a connection-lost notification."""
        embed = self._build_embed(
            title       = "⚠️ IBKR Connection Lost",
            colour      = _RED,
            description = "The connection to TWS / IB Gateway dropped unexpectedly.\nReconnect loop starting…",
        )
        self._enqueue({"embeds": [embed]})

    def notify_connection_restored(self) -> None:
        """Queue a connection-restored notification."""
        embed = self._build_embed(
            title       = "✅ IBKR Connection Restored",
            colour      = _GREEN,
            description = "Reconnected to TWS / IB Gateway. Market data and orders are live.",
        )
        self._enqueue({"embeds": [embed]})

    def notify_daily_loss_limit(
        self,
        pnl_usd:   float,
        pnl_pct:   float,
        limit_pct: float,
    ) -> None:
        """
        Queue a high-priority alert when the daily loss limit is breached.

        Args:
            pnl_usd:   Current daily P&L in dollars (negative).
            pnl_pct:   Current daily P&L as a percentage (negative).
            limit_pct: The configured daily loss limit percentage.
        """
        embed = self._build_embed(
            title       = "🚨 TRADING HALTED — Daily Loss Limit Breached",
            colour      = _RED,
            description = (
                f"Daily P&L has exceeded the **-{limit_pct:.1f}%** limit.\n"
                f"All new entries are **blocked** for the rest of the trading day.\n"
                f"Open positions remain active (SL/TP brackets still in place)."
            ),
            fields = [
                ("Daily P&L",   f"${pnl_usd:,.2f}",  True),
                ("Daily P&L %", f"{pnl_pct:+.2f}%",   True),
                ("Limit",       f"-{limit_pct:.1f}%",  True),
            ],
        )
        self._enqueue({"embeds": [embed]})

    def shutdown(self, timeout: float = 10.0) -> None:
        """
        Signal the sender thread to finish and wait for it to drain the queue.

        Call this once during application shutdown to ensure all queued messages
        are delivered before the process exits.

        Args:
            timeout: Maximum seconds to wait for the sender thread to finish.
        """
        self._queue.put(_STOP_SENTINEL)
        self._sender.join(timeout=timeout)

    # ─────────────────────────────────────────────────────────────────────────
    # Internal helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _enqueue(self, payload: dict) -> None:
        """Add a message to the outbound queue (always non-blocking)."""
        if not self._url:
            return   # Webhook not configured — silently discard.
        self._queue.put(_Message(payload=payload))

    @staticmethod
    def _build_embed(
        title:       str,
        colour:      int,
        description: str = "",
        fields:      list | None = None,
    ) -> dict:
        """
        Build a Discord embed dict ready for JSON serialisation.

        Args:
            title:       Embed title text.
            colour:      Integer colour value (e.g. 0x2ECC71 for green).
            description: Short description shown below the title.
            fields:      List of (name, value, inline) tuples.

        Returns:
            A dict matching the Discord embed object schema.
        """
        embed: dict = {
            "title":       title,
            "color":       colour,
            "description": description,
            "timestamp":   _utc_iso_now(),
        }
        if fields:
            embed["fields"] = [
                {"name": name, "value": str(value), "inline": inline}
                for name, value, inline in fields
            ]
        return embed

    def _sender_loop(self) -> None:
        """
        Background thread: drain the queue and POST messages to Discord.

        Enforces the sliding-window rate limit before every send so we never
        exceed Discord's 5 requests / 2 seconds limit.  Failed sends are retried
        up to _MAX_RETRIES times with a short delay.
        """
        while True:
            item = self._queue.get()
            if item is _STOP_SENTINEL:
                break

            msg: _Message = item

            if self._dry_run:
                logger.info(f"[DRY RUN] Discord message: {json.dumps(msg.payload)}")
                self._queue.task_done()
                continue

            self._wait_for_rate_limit()
            success = self._post(msg.payload)

            if not success and msg.retries < _MAX_RETRIES:
                msg.retries += 1
                logger.warning(
                    f"Discord send failed — retry {msg.retries}/{_MAX_RETRIES} "
                    f"in {_RETRY_DELAY:.1f}s"
                )
                time.sleep(_RETRY_DELAY)
                self._queue.put(msg)   # re-queue for retry
            elif not success:
                logger.error(
                    "Discord send failed after max retries — message dropped."
                )

            self._queue.task_done()

    def _wait_for_rate_limit(self) -> None:
        """
        Block until it is safe to send without breaching the rate limit.

        Logic: the deque tracks timestamps of the last _RATE_LIMIT_REQUESTS sends.
        If it is full and the oldest entry is within the rate-limit window, sleep
        until the window expires.
        """
        with self._rate_lock:
            if len(self._send_times) == _RATE_LIMIT_REQUESTS:
                oldest    = self._send_times[0]
                elapsed   = time.monotonic() - oldest
                remaining = _RATE_LIMIT_WINDOW - elapsed
                if remaining > 0:
                    time.sleep(remaining)
            self._send_times.append(time.monotonic())

    def _post(self, payload: dict) -> bool:
        """
        POST the payload to the Discord webhook.

        Args:
            payload: Dict to JSON-serialise and send.

        Returns:
            True if Discord accepted the message (2xx), False otherwise.
        """
        body = json.dumps(payload).encode("utf-8")
        req  = urllib.request.Request(
            url     = self._url,
            data    = body,
            method  = "POST",
            headers = {
                "Content-Type": "application/json; charset=utf-8",
                # Discord/Cloudflare blocks Python's default urllib user-agent (error 1010).
                "User-Agent": "DiscordBot (trading-bot, 1.0)",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:
                status = resp.status
                if 200 <= status < 300:
                    return True
                logger.warning(f"Discord webhook returned HTTP {status}")
                return False
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                # Discord is telling us we are rate-limited — parse retry_after if present.
                try:
                    body_text = exc.read().decode("utf-8", errors="replace")
                    data      = json.loads(body_text)
                    retry_after = float(data.get("retry_after", _RETRY_DELAY))
                except Exception:
                    retry_after = _RETRY_DELAY
                logger.warning(
                    f"Discord rate-limit (429) — sleeping {retry_after:.2f}s"
                )
                time.sleep(retry_after)
            else:
                logger.warning(f"Discord HTTP error: {exc.code} {exc.reason}")
            return False
        except Exception as exc:
            logger.warning(f"Discord send error: {exc}")
            return False


# ─────────────────────────────────────────────────────────────────────────────
# Utility
# ─────────────────────────────────────────────────────────────────────────────

def _utc_iso_now() -> str:
    """Return the current UTC time as an ISO 8601 string (Discord timestamp format)."""
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
