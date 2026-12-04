from pytest import approx

from tests.factories import make_acme
from valbot.valuation.ddm import ddm_eligible, ddm_value
from valbot.valuation.wacc import compute_rates


def test_ddm_acme(acme, cfg):
    r = ddm_value(acme, compute_rates(acme, cfg), cfg)
    assert r.model == "ddm" and r.family == "ddm"
    assert r.value == approx(6.271552, rel=1e-5)
    assert r.inputs["g_div"] == approx(0.0592238, rel=1e-5)
    assert r.inputs["ke"] == approx(0.1005)


def test_ddm_na_non_payer(cfg):
    snap = make_acme(dps=(0.0,) * 6)
    r = ddm_value(snap, compute_rates(snap, cfg), cfg)
    assert r.value is None and "dividend" in r.reason
    assert ddm_eligible(snap)[0] is False


def test_ddm_na_payout_over_100pct(cfg):
    snap = make_acme(dps=(0.30, 0.32, 0.34, 0.36, 0.38, 2.0))
    r = ddm_value(snap, compute_rates(snap, cfg), cfg)
    assert r.value is None and "payout" in r.reason


def test_ddm_growth_capped(cfg):
    snap = make_acme(dps=(1.0, 2.0, 4.0, 8.0, 16.0, 32.0), eps=(1, 2, 4, 8, 16, 40))
    r = ddm_value(snap, compute_rates(snap, cfg), cfg)
    assert r.inputs["g_div"] == 0.10


def test_ddm_na_on_empty(empty_snap, cfg):
    r = ddm_value(empty_snap, compute_rates(empty_snap, cfg), cfg)
    assert r.value is None and r.reason


def test_ddm_na_non_positive_eps(cfg):
    snap = make_acme(eps=(0.8, 0.86, 0.9, 0.97, 1.04, -0.5))
    ok, reason = ddm_eligible(snap)
    assert not ok and "payout" in reason
