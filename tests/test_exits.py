from dataclasses import replace
from datetime import date, timedelta

import pytest

from valbot.config import load_settings
from valbot.exits import ExitDecision, OpenPosition, decide_exit
from valbot.options.chain import OptionContract

AS_OF = date(2026, 6, 1)


@pytest.fixture
def xcfg():
    return load_settings(env={}).exits


def make_pos(**kw):
    base = dict(
        id=1,
        ticker="ACME",
        sector="Tech",
        contract=OptionContract("ACME", AS_OF + timedelta(days=300), 100.0),
        qty=2,
        entry_premium=10.0,
        entry_spot=80.0,
        entry_date=AS_OF - timedelta(days=30),
        first_entry_date=AS_OF - timedelta(days=30),
        rolls=0,
    )
    base.update(kw)
    return OpenPosition(**base)


def call(pos=None, spot=85.0, mid=9.0, consensus=120.0, gate=True, kill=False, cfg=None, **kw):
    return decide_exit(
        pos or make_pos(), AS_OF, spot, mid, consensus, gate, kill, cfg, **kw
    )


def near(**kw):
    return make_pos(contract=OptionContract("ACME", AS_OF + timedelta(days=21), 100.0), **kw)


def test_target_hit(xcfg):
    d = call(spot=125.0, cfg=xcfg)
    assert d.action == "sell" and "target" in d.reason and "125" in d.reason


def test_thesis_broken(xcfg):
    d = call(spot=70.0, consensus=75.0, cfg=xcfg)
    assert d.action == "sell" and "thesis broken" in d.reason and "75" in d.reason


def test_consensus_na_is_thesis_broken(xcfg):
    d = call(consensus=None, cfg=xcfg)
    assert d.action == "sell" and "thesis broken" in d.reason


def test_premium_stop(xcfg):
    d = call(mid=5.0, cfg=xcfg)
    assert d.action == "sell" and "premium stop" in d.reason and "5.00" in d.reason


def test_roll_once(xcfg):
    d = call(near(), cfg=xcfg)
    assert d.action == "roll" and "DTE 21" in d.reason


def test_no_second_roll(xcfg):
    d = call(near(rolls=1), cfg=xcfg)
    assert d.action == "sell" and "rolls 1" in d.reason


def test_no_roll_when_gate_fails(xcfg):
    d = call(near(), gate=False, cfg=xcfg)
    assert d.action == "sell" and "gate" in d.reason


def test_no_roll_past_hold_cap(xcfg):
    pos = near(first_entry_date=AS_OF - timedelta(days=500))
    d = call(pos, cfg=xcfg)
    assert d.action == "sell" and "hold cap" in d.reason
    ok = near(first_entry_date=AS_OF - timedelta(days=487))
    assert call(ok, cfg=xcfg).action == "roll"
    edge = near(first_entry_date=AS_OF - timedelta(days=488))
    assert call(edge, cfg=xcfg).action == "sell"


def test_kill_sells(xcfg):
    d = call(kill=True, cfg=xcfg)
    assert d.action == "sell" and "kill" in d.reason


def test_missing_quote_holds_position(xcfg):
    for spot, mid in [(None, 9.0), (85.0, None), (None, None)]:
        d = call(
            spot=spot, mid=mid, consensus=50.0, cfg=xcfg
        )
        assert d == ExitDecision("hold", d.reason) and "no quote" in d.reason


def test_order_target_beats_stop(xcfg):
    d = call(spot=130.0, mid=1.0, cfg=xcfg)
    assert d.action == "sell" and "target" in d.reason


def test_hold_otherwise(xcfg):
    d = call(cfg=xcfg)
    assert d.action == "hold" and "DTE 300" in d.reason


def test_kill_beats_missing_quote(xcfg):
    assert call(spot=None, mid=None, kill=True, cfg=xcfg).action == "sell"


def test_min_new_dte_keyword(xcfg):
    pos = near(first_entry_date=AS_OF - timedelta(days=500))
    assert call(pos, cfg=xcfg, min_new_dte=30).action == "roll"
    assert replace(pos, rolls=0).rolls == 0


# ---- consensus unknown (no valuation today) ------------------------------

def test_unknown_consensus_skips_target_and_thesis(xcfg):
    # spot above consensus and consensus below entry spot would both sell if known
    d = call(spot=200.0, mid=9.0, consensus=None, gate=False, cfg=xcfg,
             consensus_known=False)
    assert d.action == "hold" and d.reason.startswith("no valuation today")


def test_unknown_consensus_still_applies_premium_stop(xcfg):
    d = call(mid=4.0, consensus=None, cfg=xcfg, consensus_known=False)
    assert d.action == "sell" and d.reason.startswith("premium stop")


def test_unknown_consensus_never_rolls(xcfg):
    pos = make_pos(contract=OptionContract("ACME", AS_OF + timedelta(days=20), 100.0))
    d = call(pos, consensus=None, gate=True, cfg=xcfg, consensus_known=False)
    assert d.action == "sell"
    assert d.reason == "DTE 20 <= 21 and no valuation today; cannot roll"


def test_unknown_consensus_no_quote_holds(xcfg):
    d = call(mid=None, consensus=None, cfg=xcfg, consensus_known=False)
    assert d.action == "hold" and d.reason.startswith("no quote")


def test_unknown_consensus_kill_still_sells(xcfg):
    d = call(consensus=None, kill=True, cfg=xcfg, consensus_known=False)
    assert d.action == "sell" and d.reason == "kill switch active"
