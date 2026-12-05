"""Backtest gate before orders (spec §12.2): fail closed, force only in paper."""
import pytest

from valbot.config import load_settings
from valbot.gate import orders_allowed
from valbot.strategy import Calibration


def _settings(mode="paper"):
    s = load_settings(env={})
    s.trading.mode = mode
    return s


def _calib(path, passed):
    Calibration({}, {}, 1.75, passed, {"gate_reasons": ["avg return -1.0% <= 0.0%"]}).save(path)
    return path


@pytest.mark.parametrize("case, mode, force, expect_ok, expect_text", [
    ("missing", "paper", False, False, "backtest gate"),
    ("malformed", "paper", False, False, "backtest gate"),
    ("failed", "paper", False, False, "backtest gate not passed"),
    ("passed", "paper", False, True, "backtest gate passed"),
    ("failed", "live", True, False, "cannot force in live mode"),
    ("failed", "paper", True, True, "forced"),
])
def test_orders_allowed_matrix(tmp_path, case, mode, force, expect_ok, expect_text):
    path = tmp_path / "calibration.json"
    if case == "malformed":
        path.write_text("{not json")
    elif case in ("failed", "passed"):
        _calib(path, case == "passed")
    ok, reason = orders_allowed(_settings(mode), path, force)
    assert ok is expect_ok
    assert expect_text in reason


def test_force_in_live_refused_even_when_gate_passed(tmp_path):
    ok, reason = orders_allowed(_settings("live"), _calib(tmp_path / "c.json", True), True)
    assert not ok and "cannot force in live mode" in reason


def test_force_in_paper_overrides_missing_calibration(tmp_path):
    ok, reason = orders_allowed(_settings(), tmp_path / "absent.json", True)
    assert ok and reason.startswith("forced")


def test_failed_gate_reason_lists_backtest_reasons(tmp_path):
    ok, reason = orders_allowed(_settings(), _calib(tmp_path / "c.json", False), False)
    assert not ok and "avg return -1.0% <= 0.0%" in reason


def test_live_mode_without_force_follows_gate(tmp_path):
    assert orders_allowed(_settings("live"), _calib(tmp_path / "c.json", True), False)[0]
    assert not orders_allowed(_settings("live"), _calib(tmp_path / "d.json", False), False)[0]
