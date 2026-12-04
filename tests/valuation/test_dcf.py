from dataclasses import replace

from pytest import approx

from tests.factories import make_acme
from valbot.valuation.dcf import dcf_value
from valbot.valuation.reverse_dcf import reverse_dcf
from valbot.valuation.wacc import compute_rates


def test_dcf_acme(acme, cfg):
    """FCFF = cfo + 15*0.79 - capex -> last three 105.85, 113.85, 121.85; base 113.85."""
    r = dcf_value(acme, compute_rates(acme, cfg), cfg)
    assert r.model == "dcf" and r.family == "dcf"
    assert r.value == approx(18.48402, rel=1e-5)
    assert r.inputs["base_fcff"] == approx(113.85)
    assert r.inputs["g0"] == approx(0.0715136, rel=1e-5)
    assert r.inputs["wacc"] == approx(0.0883)


def test_dcf_na_negative_fcff(cfg):
    snap = make_acme(cfo=(10,) * 6)
    r = dcf_value(snap, compute_rates(snap, cfg), cfg)
    assert r.value is None and "FCFF" in r.reason


def test_dcf_na_financial(cfg):
    snap = make_acme(sector="Financials")
    r = dcf_value(snap, compute_rates(snap, cfg), cfg)
    assert r.value is None and "financial" in r.reason


def test_dcf_na_wacc_minus_g_too_small(acme, cfg):
    rates = replace(compute_rates(acme, cfg), wacc=0.04)
    r = dcf_value(acme, rates, cfg)
    assert r.value is None and "WACC" in r.reason


def test_dcf_na_on_empty(empty_snap, cfg):
    r = dcf_value(empty_snap, compute_rates(empty_snap, cfg), cfg)
    assert r.value is None and r.reason


def test_reverse_dcf_acme(acme, cfg):
    res = reverse_dcf(acme, compute_rates(acme, cfg), cfg)
    assert res.implied_growth == approx(-0.089785, abs=1e-5)
    assert res.growth_input == approx(0.0715136, rel=1e-5)


def test_reverse_dcf_out_of_bounds(cfg):
    snap = make_acme(price=10_000.0)
    res = reverse_dcf(snap, compute_rates(snap, cfg), cfg)
    assert res.implied_growth is None and res.reason


def test_reverse_dcf_na_when_dcf_na(cfg):
    snap = make_acme(sector="Financials")
    res = reverse_dcf(snap, compute_rates(snap, cfg), cfg)
    assert res.implied_growth is None and "N/A" in res.reason
