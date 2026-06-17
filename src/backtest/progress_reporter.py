"""
progress_reporter.py — Lightweight file-based progress sink for web-UI polling.

The CLI subprocess writes its current progress to a JSON file on disk.
The Streamlit UI reads that file on every polling rerun and renders native
progress bars alongside the live console output.

File schema (written atomically via a temp-file rename):
  {
    "phase":      "loading" | "simulating",
    "step":       "AAPL 15m",          // human-readable step description
    "current":    6,                   // steps completed so far
    "total":      31,                  // total steps in current phase
    "pct":        0.194,               // current / total (0.0 – 1.0)
    "updated_at": "2026-03-24T10:30:00"
  }

An empty dict `{}` (or a missing file) means nothing is running yet or the
simulation has just started and no progress has been written yet.

Usage:
    reporter = ProgressReporter("/path/to/logs/.sim_progress.json")
    reporter.reset()           # clear at the start of each phase
    reporter.update("loading", "AAPL daily", current=4, total=31)
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional


class ProgressReporter:
    """
    Writes simulation progress to a JSON file for web-UI consumption.

    All writes are atomic (temp-file + rename) so the reader never sees
    a partial file.  If the output directory does not exist it is created
    automatically on the first write.

    Args:
        path:                Destination JSON file (e.g. ``logs/.sim_progress.json``).
                             Relative paths are resolved against the current working directory.
        months_offset:       Months already completed before this subprocess started
                             (used in ``--yearly`` mode so the overall bar doesn't reset
                             each year).  Only applied during the ``"simulating"`` phase.
        global_total_months: Total months across all years in the full simulation range.
                             When > 0, ``overall_current`` / ``overall_total`` / ``overall_pct``
                             fields are added to the JSON so the UI can render a second
                             "total simulation lifespan" progress bar.
    """

    def __init__(
        self,
        path:                str | Path,
        months_offset:       int = 0,
        global_total_months: int = 0,
    ) -> None:
        self._path                = Path(path)
        self._months_offset       = months_offset
        self._global_total_months = global_total_months

    # ── Public API ─────────────────────────────────────────────────────────────

    def update(
        self,
        phase:       str,
        step:        str,
        current:     int,
        total:       int,
        day_current: Optional[int] = None,
        day_total:   Optional[int] = None,
    ) -> None:
        """
        Write current progress to disk.

        Args:
            phase:       High-level phase name shown as a header in the UI
                         (e.g. ``"loading"`` or ``"simulating"``).
            step:        Short description of the item currently being processed
                         (e.g. ``"AAPL 15m"`` or ``"2025-03"``).
            current:     Number of steps (months/feeds) completed so far.
            total:       Total steps in this phase (used to compute the fraction).
            day_current: Day-of-month currently being simulated (1-based).
                         Only meaningful during the ``"simulating"`` phase.
            day_total:   Total calendar days in the current month (28-31).
                         Only meaningful during the ``"simulating"`` phase.
        """
        pct = current / total if total > 0 else 0.0
        payload: dict = {
            "phase":      phase,
            "step":       step,
            "current":    current,
            "total":      total,
            "pct":        round(pct, 4),
            "updated_at": datetime.now().isoformat(timespec="seconds"),
        }
        if day_current is not None and day_total is not None:
            payload["day_current"] = day_current
            payload["day_total"]   = day_total
            payload["day_pct"]     = round(day_current / day_total, 4) if day_total > 0 else 0.0
        # In --yearly mode the outer runner passes months_offset (months already done
        # in previous years) and global_total_months (total across all years).
        # Write overall_* fields so the UI can show one persistent progress bar
        # that spans the entire multi-year simulation without resetting each year.
        if phase == "simulating" and self._global_total_months > 0:
            overall_cur = current + self._months_offset
            payload["overall_current"] = overall_cur
            payload["overall_total"]   = self._global_total_months
            payload["overall_pct"]     = round(
                overall_cur / self._global_total_months, 4
            ) if self._global_total_months > 0 else 0.0
        self._write(payload)

    def clear(self) -> None:
        """
        Remove the progress file (or write an empty dict) so the UI shows
        no stale progress from a previous run.
        """
        try:
            if self._path.exists():
                self._path.unlink()
        except OSError:
            # Non-fatal — worst case the UI sees stale progress briefly.
            pass

    # ── Internal ───────────────────────────────────────────────────────────────

    def _write(self, payload: dict) -> None:
        """Atomically write *payload* as JSON."""
        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.with_suffix(".tmp")
        try:
            tmp.write_text(json.dumps(payload))
            os.replace(tmp, self._path)   # atomic on POSIX and Windows ≥ Vista
        except OSError:
            # Progress reporting is non-critical — never crash the simulation.
            pass
