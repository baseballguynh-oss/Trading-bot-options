from datetime import date

import pytest

from valbot.config import load_settings
from valbot.consensus import Consensus, GateResult
from valbot.exits import OpenPosition
from valbot.options.chain import OptionContract
from valbot.reporting.daily import write_daily_summary
from valbot.store import Store
from valbot.strategy import Calibration
from valbot.valuation.base import ModelResult

D = date(2026, 12, 4)
C = OptionContract("ACME", date(2027, 6, 18), 100.0, "C")
STRIKE_REASON = "chose 100C: EV +42% beats 90C (+30%) and 110C (+25%)"


def _calib(passed=True):
    return Calibration({}, {}, 1.75, passed, {})


@pytest.fixture
def settings():
    return load_settings(env={})


@pytest.fixture
def store(tmp_path):
    s = Store(tmp_path / "v.db")
    yield s
    s.close()


def _seed(store, forced=False):
    rid = store.start_run("paper", "scan", forced, "", as_of=D)
    dcf = ModelResult.ok("dcf", "intrinsic", 130.0, "ok")
    pe = ModelResult.ok("pe_hist", "multiples", 125.0, "ok")
    bad = ModelResult.ok("graham", "intrinsic", 300.0, "ok")
    store.save_valuations(rid, D, "ACME", [dcf, pe, bad,
                                           ModelResult.na("ddm", "intrinsic", "no dividends")])
    c = Consensus(128.0, 0.1, 125.0, 130.0, 2, 0.8, "standard", [dcf, pe],
                  [(bad, "MAD outlier")], {"dcf": 0.6, "pe_hist": 0.4}, 0.5)
    store.save_consensus(rid, D, "ACME", 90.0, c, GateResult(True, 0.30, "mos 30%"))
    evals = [{"label": l, "strike": k, "ev": ev, "p_hit_consensus": 0.5, "entry_cost": 5.0,
              "exit_mean": 9.0, "reason": ""} for l, k, ev in
             [("ITM", 90.0, 0.30), ("ATM", 100.0, 0.42), ("OTM", 110.0, 0.25)]]
    store.save_decision(rid, D, "ACME", "buy", "buy 2 ACME270618C00100000 limit 5.00", {
        "analyst": "analyst target 140 is +9% vs consensus",
        "expiry": {"reason": "expiry 2027-06-18: 1.75x est close days"},
        "strike": {"reason": STRIKE_REASON, "evals": evals}})
    store.save_decision(rid, D, "OLD", "sell", "target reached: spot 150 >= consensus 140", {})
    store.save_decision(rid, D, "SKIPA", "skip", "skip filters: spread too wide", {})
    store.save_decision(rid, D, "SKIPB", "skip", "no option chain available", {})
    store.save_consensus(rid, D, "SKIPA", 50.0, None, GateResult(True, 0.20, "mos 20%"))
    store.save_consensus(rid, D, "SKIPB", 50.0, None, GateResult(True, 0.35, "mos 35%"))
    pid = store.open_position(OpenPosition(None, "HELD", "Tech", C, 1, 5.0, 90.0,
                                           date(2026, 11, 1), date(2026, 11, 1), 0))
    store.save_decision(rid, D, "HELD", "hold", "within limits", {
        "position_id": pid, "spot": 95.0, "mid": 6.0, "consensus": 110.0, "dte": 196})
    store.save_equity(D, 99000.0, 100000.0)


def test_summary_sections_and_reasons(store, settings, tmp_path):
    _seed(store)
    p = write_daily_summary(D, store, settings, _calib(), tmp_path / "out")
    assert p == tmp_path / "out" / "2026-12-04.md" and p.exists()
    txt = p.read_text()
    for h in ("## Account and risk", "## New trades", "## Exits and rolls",
              "## Open positions", "## Top skipped gate-passers"):
        assert h in txt
    assert "PAPER" in txt
    assert STRIKE_REASON in txt
    assert "+42.0%" in txt and "+30.0%" in txt and "+25.0%" in txt
    assert "MAD outlier" in txt and "no dividends" in txt
    assert "analyst target 140" in txt
    assert "target reached: spot 150" in txt
    assert "skip filters: spread too wide" in txt
    assert txt.index("SKIPB") < txt.index("SKIPA")  # ranked by margin of safety
    assert "1/8" in txt
    assert "+20.0%" in txt  # open position P&L 5 -> 6
    assert "GATE OVERRIDDEN" not in txt


def test_force_override_shown(store, settings, tmp_path):
    _seed(store, forced=True)
    txt = write_daily_summary(D, store, settings, _calib(passed=False), tmp_path).read_text()
    assert "GATE OVERRIDDEN (--force)" in txt


def test_empty_store_degrades(store, settings, tmp_path):
    txt = write_daily_summary(D, store, settings, _calib(), tmp_path).read_text()
    assert txt.count("none") >= 4
