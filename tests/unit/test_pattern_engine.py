"""
test_pattern_engine.py — Unit tests for PatternEngine.

Verifies the *signal-emission timing contract*:

  * `update_daily(bar)` runs daily-timeframe detectors and parks any hit
    in `self._pending` — no signal returned (return type is None).
  * `process_15m(bar)` returns the parked signal on the next 15m tick.

We feed a synthetic, hand-crafted cup-and-handle daily bar series into a
PatternEngine, then deliver one extra 15m bar to confirm the engine emits
an EntrySignal with the detector's reported entry / stop / TP levels.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta

import pytest

from src.core.models import Bar, EntrySignal, SetupPattern, SwingSetup
from src.strategy.pattern_engine import PatternEngine

# Reuse the synthetic-bar fixture from the cup-and-handle detector tests.
from tests.unit.test_cup_handle_detector import _build_cup_handle_bars


# ─────────────────────────────────────────────────────────────────────────────
# Config helpers
# ─────────────────────────────────────────────────────────────────────────────

def _cup_handle_engine_config() -> dict:
    """Minimal v1 config: cup-and-handle on daily, no execution overrides."""
    return {
        "name": "test_cup_and_handle",
        "direction": "long",
        "patterns": [
            {
                "type": "cup_and_handle",
                "timeframe": "1 day",
                "config": {},   # all defaults
            }
        ],
        "execution": {"cooldown_bars": 1},
    }


def _trigger_15m_bar(after_daily: Bar) -> Bar:
    """A 15m bar dated one day after the last daily bar (for triggering)."""
    return Bar(
        timestamp=after_daily.timestamp + timedelta(days=1, hours=14, minutes=30),
        open=after_daily.close,
        high=after_daily.close + 0.10,
        low=after_daily.close - 0.10,
        close=after_daily.close + 0.05,
        volume=300_000,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Construction
# ─────────────────────────────────────────────────────────────────────────────

class TestConstruction:
    def test_empty_config_rejected(self):
        with pytest.raises(ValueError, match="non-empty"):
            PatternEngine(ticker="AAPL", config={})

    def test_missing_patterns_list_rejected(self):
        with pytest.raises(ValueError, match="patterns"):
            PatternEngine(ticker="AAPL", config={"name": "x"})

    def test_empty_patterns_list_rejected(self):
        with pytest.raises(ValueError, match="patterns"):
            PatternEngine(ticker="AAPL", config={"patterns": []})

    def test_unknown_pattern_type_rejected(self):
        bad = {"patterns": [{"type": "definitely_not_real"}]}
        with pytest.raises(ValueError, match="Unknown pattern type"):
            PatternEngine(ticker="AAPL", config=bad)

    def test_valid_config_constructs(self):
        eng = PatternEngine(ticker="AAPL", config=_cup_handle_engine_config())
        assert eng.name == "pattern_engine"
        assert len(eng._detectors) == 1
        assert eng._detectors[0].name == "cup_and_handle"
        assert eng._detectors[0].bar_timeframe == "1 day"


# ─────────────────────────────────────────────────────────────────────────────
# Signal-emission timing
# ─────────────────────────────────────────────────────────────────────────────

class TestSignalEmission:
    def test_daily_pattern_fires_on_next_15m_bar(self):
        """
        After all daily bars (including the handle's last) are flushed, the
        engine should have a pending signal.  The first process_15m() call
        returns it; the second returns None.
        """
        bars = _build_cup_handle_bars()
        eng = PatternEngine(ticker="TEST", config=_cup_handle_engine_config())

        # Flush every daily bar.
        for b in bars:
            eng.update_daily(b)
        assert eng._pending is not None, "Cup-and-handle should be pending"

        # First 15m tick drains the pending signal.
        signal = eng.process_15m(_trigger_15m_bar(bars[-1]))
        assert signal is not None
        assert isinstance(signal, EntrySignal)
        assert signal.ticker == "TEST"
        assert signal.pattern == SetupPattern.CUP_AND_HANDLE
        assert signal.direction == "long"
        # Levels: entry > stop, TP > entry.
        assert signal.entry_price > signal.stop_loss
        assert signal.take_profit > signal.entry_price

        # Second tick (within cooldown) — no signal.
        next_bar = _trigger_15m_bar(bars[-1])
        next_bar = Bar(
            timestamp=next_bar.timestamp + timedelta(minutes=15),
            open=next_bar.close, high=next_bar.close + 0.05,
            low=next_bar.close - 0.05, close=next_bar.close, volume=200_000,
        )
        # Cooldown was set to 1 in the fixture's config; first tick decremented it
        # to 0 then drained pending.  Second tick fires no detector (no new daily)
        # so pending stays None.
        assert eng.process_15m(next_bar) is None

    def test_no_signal_when_no_pattern(self):
        """A flat price series should never produce a pending signal."""
        flat_bars = [
            Bar(
                timestamp=datetime(2024, 1, 1) + timedelta(days=i),
                open=100.0, high=100.5, low=99.5, close=100.0, volume=1_000_000,
            )
            for i in range(220)
        ]
        eng = PatternEngine(ticker="FLAT", config=_cup_handle_engine_config())
        for b in flat_bars:
            eng.update_daily(b)
        assert eng._pending is None

        out = eng.process_15m(_trigger_15m_bar(flat_bars[-1]))
        assert out is None

    def test_reset_clears_pending_and_cooldown(self):
        bars = _build_cup_handle_bars()
        eng = PatternEngine(ticker="TEST", config=_cup_handle_engine_config())
        for b in bars:
            eng.update_daily(b)
        assert eng._pending is not None

        eng.reset()
        assert eng._pending is None
        assert eng._cooldown_remaining == 0


# ─────────────────────────────────────────────────────────────────────────────
# StrategyBase contract — abstract methods don't crash with empty buffers
# ─────────────────────────────────────────────────────────────────────────────

class TestStrategyBaseContract:
    def test_priming_methods_are_no_op_safe(self):
        eng = PatternEngine(ticker="AAPL", config=_cup_handle_engine_config())
        eng.prime_15m_buffer([])
        eng.prime_5m_buffer([])
        # No exceptions; buffers and indices are consistent.
        assert eng._bar_idx["15 mins"] == -1
        assert eng._bar_idx["5 mins"] == -1

    def test_get_last_scores_returns_zero_before_any_evaluation(self):
        eng = PatternEngine(ticker="AAPL", config=_cup_handle_engine_config())
        scores = eng.get_last_scores()
        assert "cup_and_handle@1 day" in scores
        assert scores["cup_and_handle@1 day"] == 0


# ─────────────────────────────────────────────────────────────────────────────
# Per-pattern `enabled` flag
# ─────────────────────────────────────────────────────────────────────────────

class TestEnabledFlag:
    def test_disabled_pattern_is_not_built(self):
        cfg = _cup_handle_engine_config()
        cfg["patterns"][0]["enabled"] = False
        # Two-pattern config: cup_and_handle disabled, bull_flag enabled.
        cfg["patterns"].append({"type": "bull_flag", "timeframe": "1 day"})
        eng = PatternEngine(ticker="TEST", config=cfg)
        # Only the enabled detector survives construction.
        assert len(eng._detectors) == 1
        assert eng._detectors[0].name == "bull_flag"

    def test_missing_enabled_defaults_to_true(self):
        # Existing configs (no `enabled` field) must keep working unchanged.
        eng = PatternEngine(ticker="TEST", config=_cup_handle_engine_config())
        assert len(eng._detectors) == 1
        assert eng._detectors[0].name == "cup_and_handle"

    def test_all_disabled_rejected(self):
        cfg = _cup_handle_engine_config()
        cfg["patterns"][0]["enabled"] = False
        with pytest.raises(ValueError, match="enabled"):
            PatternEngine(ticker="TEST", config=cfg)

    def test_disabled_cup_handle_does_not_fire_on_matching_bars(self):
        """
        Synthetic bars that *would* match cup-and-handle produce no pending
        signal when cup-and-handle is disabled.

        We pair the disabled cup detector with a 5-minute bull-flag detector
        — different timeframe so it never runs during daily bar updates,
        keeping the test isolated to "disabled cup did not fire".
        """
        cfg = _cup_handle_engine_config()
        cfg["patterns"][0]["enabled"] = False
        cfg["patterns"].append({"type": "bull_flag", "timeframe": "5 mins"})

        bars = _build_cup_handle_bars()
        eng = PatternEngine(ticker="TEST", config=cfg)
        for b in bars:
            eng.update_daily(b)
        assert eng._pending is None


# ─────────────────────────────────────────────────────────────────────────────
# Highest-confidence wins when multiple patterns match the same bar
# ─────────────────────────────────────────────────────────────────────────────

def _make_swing_setup(pattern: str, confidence: float, entry: float) -> SwingSetup:
    """Tiny SwingSetup factory for mocked detector returns."""
    today = date(2024, 6, 1)
    return SwingSetup(
        ticker="TEST",
        as_of_date=today,
        pattern=pattern,
        left_rim_date=today, left_rim_price=100.0,
        cup_bottom_date=today, cup_bottom_price=90.0,
        right_rim_date=today, right_rim_price=99.0,
        handle_low=98.0, handle_high=99.5,
        handle_tightness_pct=0.015, handle_slope=-0.01,
        ema_support_value=95.0, current_close=99.0,
        entry_trigger=entry, stop_loss=entry - 1.0,
        tp1=entry + 1.0, tp2=entry + 3.0, rr_to_tp2=3.0,
        confidence=confidence, reason="mock",
        bar_timeframe="1 day",
    )


class TestHighestConfidenceWins:
    def _two_pattern_config(self):
        return {
            "name": "test_two_pattern",
            "direction": "long",
            "patterns": [
                {"type": "cup_and_handle", "timeframe": "1 day"},
                {"type": "bull_flag",      "timeframe": "1 day"},
            ],
            "execution": {"cooldown_bars": 1},
        }

    def test_higher_confidence_wins_among_simultaneous_matches(self):
        eng = PatternEngine(ticker="TEST", config=self._two_pattern_config())

        # Mock both detectors to fire on the next daily bar with different
        # confidence values.  Cup at 40, flag at 80 → flag should win.
        cup_setup  = _make_swing_setup("cup_and_handle", confidence=40.0, entry=110.0)
        flag_setup = _make_swing_setup("bull_flag",      confidence=80.0, entry=120.0)
        eng._detectors[0].detect = lambda *a, **kw: cup_setup    # noqa: E731
        eng._detectors[1].detect = lambda *a, **kw: flag_setup   # noqa: E731

        # Drive a single daily bar through.  _build_df_and_timestamps needs
        # at least one bar to produce a non-empty DataFrame.
        bar = Bar(
            timestamp=datetime(2024, 6, 1),
            open=99.0, high=100.0, low=98.5, close=99.5, volume=1_000_000,
        )
        eng.update_daily(bar)

        assert eng._pending is not None
        # Levels come from the higher-confidence (bull_flag) setup.
        assert eng._pending.entry_price == pytest.approx(120.0)
        assert eng._pending.pattern == SetupPattern.BULL_FLAG

    def test_lower_confidence_loses_even_when_registered_first(self):
        eng = PatternEngine(ticker="TEST", config=self._two_pattern_config())

        # Cup is registered first but has *lower* confidence — flag still wins.
        cup_setup  = _make_swing_setup("cup_and_handle", confidence=10.0, entry=110.0)
        flag_setup = _make_swing_setup("bull_flag",      confidence=90.0, entry=120.0)
        eng._detectors[0].detect = lambda *a, **kw: cup_setup    # noqa: E731
        eng._detectors[1].detect = lambda *a, **kw: flag_setup   # noqa: E731

        bar = Bar(
            timestamp=datetime(2024, 6, 1),
            open=99.0, high=100.0, low=98.5, close=99.5, volume=1_000_000,
        )
        eng.update_daily(bar)
        assert eng._pending is not None
        assert eng._pending.pattern == SetupPattern.BULL_FLAG

    def test_tie_break_uses_registration_order(self):
        eng = PatternEngine(ticker="TEST", config=self._two_pattern_config())
        # Both detectors return the same confidence — first-registered wins.
        cup_setup  = _make_swing_setup("cup_and_handle", confidence=50.0, entry=110.0)
        flag_setup = _make_swing_setup("bull_flag",      confidence=50.0, entry=120.0)
        eng._detectors[0].detect = lambda *a, **kw: cup_setup    # noqa: E731
        eng._detectors[1].detect = lambda *a, **kw: flag_setup   # noqa: E731

        bar = Bar(
            timestamp=datetime(2024, 6, 1),
            open=99.0, high=100.0, low=98.5, close=99.5, volume=1_000_000,
        )
        eng.update_daily(bar)
        assert eng._pending is not None
        assert eng._pending.pattern == SetupPattern.CUP_AND_HANDLE


# ─────────────────────────────────────────────────────────────────────────────
# Trading-decisions logger emission
# ─────────────────────────────────────────────────────────────────────────────

class _CapturingHandler(logging.Handler):
    """Test handler that buffers every formatted record into a list."""
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


@pytest.fixture
def td_capture():
    """Attach a capturing handler to the trading_decisions logger for one test."""
    td = logging.getLogger("trading_decisions")
    handler = _CapturingHandler()
    td.addHandler(handler)
    td.setLevel(logging.DEBUG)
    try:
        yield handler
    finally:
        td.removeHandler(handler)


class TestTradingDecisionsLogging:
    def _two_pattern_daily_config(self):
        return {
            "name": "test_td",
            "direction": "long",
            "patterns": [
                {"type": "cup_and_handle", "timeframe": "1 day"},
                {"type": "bull_flag",      "timeframe": "1 day"},
            ],
            "execution": {"cooldown_bars": 1},
        }

    def _drive_one_daily(self, eng):
        bar = Bar(
            timestamp=datetime(2024, 6, 3),
            open=99.0, high=100.0, low=98.5, close=99.5, volume=1_000_000,
        )
        eng.update_daily(bar)

    def test_no_match_emits_layer_and_no_signal_lines(self, td_capture):
        eng = PatternEngine(ticker="TEST", config=self._two_pattern_daily_config())
        # Neither detector matches.
        eng._detectors[0].detect = lambda *a, **kw: None   # noqa: E731
        eng._detectors[1].detect = lambda *a, **kw: None   # noqa: E731
        self._drive_one_daily(eng)

        joined = "\n".join(td_capture.lines)
        # Per-detector NO_MATCH lines, one per detector.
        assert "layer=cup_and_handle@1 day | result=NO_MATCH" in joined
        assert "layer=bull_flag@1 day | result=NO_MATCH" in joined
        # Single tick-summary NO_SIGNAL line listing both detectors.
        assert "NO_SIGNAL" in joined
        assert "cup_and_handle:no" in joined
        assert "bull_flag:no" in joined

    def test_match_emits_layer_and_signal_lines(self, td_capture):
        eng = PatternEngine(ticker="TEST", config=self._two_pattern_daily_config())
        cup_setup  = _make_swing_setup("cup_and_handle", confidence=40.0, entry=110.0)
        flag_setup = _make_swing_setup("bull_flag",      confidence=80.0, entry=120.0)
        eng._detectors[0].detect = lambda *a, **kw: cup_setup    # noqa: E731
        eng._detectors[1].detect = lambda *a, **kw: flag_setup   # noqa: E731
        self._drive_one_daily(eng)

        joined = "\n".join(td_capture.lines)
        # Both detectors logged their MATCH with confidence + reason.
        assert "layer=cup_and_handle@1 day | result=MATCH conf=40.0" in joined
        assert "layer=bull_flag@1 day | result=MATCH conf=80.0" in joined
        # Single SIGNAL line names the winner and lists who it beat.
        assert "SIGNAL pattern=bull_flag@1 day" in joined
        assert "conf=80.0" in joined
        assert "beat=[cup_and_handle@1 day(40.0)]" in joined

    def test_daily_uses_date_only_timestamp(self, td_capture):
        eng = PatternEngine(ticker="TEST", config=self._two_pattern_daily_config())
        eng._detectors[0].detect = lambda *a, **kw: None   # noqa: E731
        eng._detectors[1].detect = lambda *a, **kw: None   # noqa: E731
        self._drive_one_daily(eng)

        # Every emitted line should start with the date-only stamp for daily bars
        # (matches BAR_DAILY convention; no "T<HH:MM>" suffix).
        assert td_capture.lines, "expected td-log lines"
        for line in td_capture.lines:
            stamp = line.split(" | ", 1)[0]
            assert stamp == "2024-06-03", f"unexpected stamp: {stamp!r}"


# ─────────────────────────────────────────────────────────────────────────────
# Pre-pattern gates integration
# ─────────────────────────────────────────────────────────────────────────────

class TestGatesIntegration:
    """Verify gates short-circuit detection, log to td, and honour `enabled`."""

    def _gated_config(self, *, gate_enabled: bool = True):
        return {
            "name": "test_gated",
            "direction": "long",
            "gates": [
                # Period-200 SMA on SPY — without any SPY bars buffered the
                # gate fails its warmup check, which is the easiest way to
                # observe a gate failure deterministically in tests.
                {"type": "spy_above_sma", "enabled": gate_enabled,
                 "config": {"period": 200}},
            ],
            "patterns": [
                {"type": "cup_and_handle", "timeframe": "1 day"},
            ],
            "execution": {"cooldown_bars": 1},
        }

    def _drive_one_daily(self, eng):
        bar = Bar(
            timestamp=datetime(2024, 6, 3),
            open=99.0, high=100.0, low=98.5, close=99.5, volume=1_000_000,
        )
        eng.update_daily(bar)

    def test_disabled_gate_not_built(self):
        eng = PatternEngine(ticker="TEST",
                            config=self._gated_config(gate_enabled=False))
        assert eng._gates == []
        assert eng._gates_need_spy is False

    def test_missing_gates_section_back_compat(self):
        # Existing configs (no `gates` key) keep working — zero gates built.
        eng = PatternEngine(ticker="TEST", config=_cup_handle_engine_config())
        assert eng._gates == []
        assert eng._gates_need_spy is False

    def test_failing_gate_short_circuits_detection(self):
        eng = PatternEngine(ticker="TEST",
                            config=self._gated_config(gate_enabled=True))
        # No SPY bars buffered → spy_above_sma gate fails on warmup.
        # Detector should NEVER be called.  We monkey-patch detect to flag
        # any unexpected invocation.
        called = []
        eng._detectors[0].detect = lambda *a, **kw: (   # noqa: E731
            called.append("called") or _make_swing_setup(
                "cup_and_handle", confidence=99.0, entry=110.0)
        )
        self._drive_one_daily(eng)

        assert eng._pending is None, "gate failure must block signal emission"
        assert called == [], "detector must not run when a gate fails"

    def test_passing_gate_lets_detector_fire(self):
        # SPY ascending → gate passes → detector fires.
        cfg = self._gated_config(gate_enabled=True)
        eng = PatternEngine(ticker="TEST", config=cfg)
        # Seed enough SPY bars for the SMA(200) warmup with a clearly
        # uptrending series so the gate passes.
        for i in range(220):
            eng.update_spy_daily(Bar(
                timestamp=datetime(2024, 1, 1) + timedelta(days=i),
                open=100.0 + i, high=101.0 + i, low=99.5 + i,
                close=100.5 + i, volume=1_000_000,
            ))
        # Detector fires when called.
        eng._detectors[0].detect = lambda *a, **kw: _make_swing_setup(   # noqa: E731
            "cup_and_handle", confidence=72.0, entry=110.0)
        self._drive_one_daily(eng)

        assert eng._pending is not None
        assert eng._pending.entry_price == pytest.approx(110.0)

    def test_failing_gate_emits_td_log_lines(self, td_capture):
        eng = PatternEngine(ticker="TEST",
                            config=self._gated_config(gate_enabled=True))
        # Detector won't be called but stub anyway in case the gate passes
        # unexpectedly — that would surface as a different assertion below.
        eng._detectors[0].detect = lambda *a, **kw: None   # noqa: E731
        self._drive_one_daily(eng)

        joined = "\n".join(td_capture.lines)
        # Per-gate verdict line.
        assert "gate=spy_above_sma@1 day | result=FAIL" in joined
        # Tick-summary NO_SIGNAL line that names the gate as the cause.
        assert "NO_SIGNAL reason=gate_failed gate=spy_above_sma@1 day" in joined
        # Detector layer lines must NOT appear — gate short-circuited the tick.
        assert "layer=cup_and_handle@1 day" not in joined
