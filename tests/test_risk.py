import pytest

from valbot.config import load_settings
from valbot.risk import (
    LiveTradingRefused, PortfolioState, PositionView, activate_kill,
    assert_live_allowed, check_new_trade, clear_kill, kill_switch_active, size_trade,
)

PHRASE = "I UNDERSTAND THIS USES REAL MONEY"


@pytest.fixture
def risk():
    return load_settings(env={}).risk


def state(positions=(), equity=100_000.0, open_equity=100_000.0):
    return PortfolioState(equity, open_equity, list(positions))


def test_size_trade(risk):
    assert size_trade(4.10, 100_000, risk)[0] == 4
    n, reason = size_trade(25, 100_000, risk)
    assert n == 0 and "2%" in reason


def test_max_positions(risk):
    pos = [PositionView(f"T{i}", f"S{i}", 100, position_id=i) for i in range(8)]
    ok, reason = check_new_trade("NEW", "X", 100, state(pos), risk)
    assert not ok and "max positions" in reason
    ok, _ = check_new_trade("T0", "S0", 100, state(pos), risk, is_roll=True,
                            outgoing_position_id=0)
    assert ok


def test_sector_cap(risk):
    pos = [PositionView("A", "Tech", 2500), PositionView("B", "Tech", 2500)]
    ok, reason = check_new_trade("C", "Tech", 1500, state(pos), risk)
    assert not ok and "sector" in reason
    ok, _ = check_new_trade("C", "Tech", 1000, state(pos), risk)
    assert ok


def test_roll_excludes_outgoing_from_sector(risk):
    pos = [PositionView("A", "Tech", 3000, position_id=1), PositionView("B", "Tech", 2500)]
    ok, _ = check_new_trade("A", "Tech", 3000, state(pos), risk, is_roll=True,
                            outgoing_position_id=1)
    assert ok


def test_one_per_ticker(risk):
    ok, reason = check_new_trade("A", "Tech", 100, state([PositionView("A", "Tech", 100)]), risk)
    assert not ok and "ticker" in reason


def test_daily_loss_blocks_entries(risk):
    ok, reason = check_new_trade("A", "Tech", 100, state(equity=96_900), risk)
    assert not ok and "daily loss" in reason
    ok, _ = check_new_trade("A", "Tech", 100, state(equity=97_100), risk)
    assert ok
    ok, reason = check_new_trade("A", "Tech", 100, state([PositionView("A", "Tech", 100, position_id=1)], equity=96_900),
                                 risk, is_roll=True, outgoing_position_id=1)
    assert not ok and "daily loss" in reason


def test_kill_switch_file(tmp_path, risk):
    assert not kill_switch_active(tmp_path)
    activate_kill(tmp_path)
    assert kill_switch_active(tmp_path)
    ok, reason = check_new_trade("A", "Tech", 100, state(), risk, kill=kill_switch_active(tmp_path))
    assert not ok and "kill" in reason
    clear_kill(tmp_path)
    assert not kill_switch_active(tmp_path)


def _live(paper):
    s = load_settings(env={"ALPACA_PAPER": "true" if paper else "false"})
    s.trading.mode = "live"
    return s


def test_live_gate():
    def boom(_):
        raise AssertionError("must not prompt")
    assert_live_allowed(load_settings(env={}), boom)
    with pytest.raises(LiveTradingRefused):
        assert_live_allowed(_live(True), lambda _: PHRASE)
    with pytest.raises(LiveTradingRefused):
        assert_live_allowed(_live(False), lambda _: "yes")
    seen = []
    assert_live_allowed(_live(False), lambda p: seen.append(p) or PHRASE)
    assert "real money" in seen[0].lower() and PHRASE in seen[0]


def test_roll_excludes_only_the_outgoing_position_not_the_ticker(risk):
    pos = [PositionView("A", "Tech", 1000, position_id=1),
           PositionView("A", "Tech", 1000, position_id=2)]
    ok, reason = check_new_trade("A", "Tech", 1000, state(pos), risk, is_roll=True,
                                 outgoing_position_id=1)
    assert not ok and "ticker" in reason
    ok, _ = check_new_trade("A", "Tech", 1000, state(pos[:1]), risk, is_roll=True,
                            outgoing_position_id=1)
    assert ok
