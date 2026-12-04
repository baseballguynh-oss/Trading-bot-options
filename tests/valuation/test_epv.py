from pytest import approx

from tests.factories import make_acme
from valbot.config import load_settings
from valbot.valuation.analyst import analyst_check
from valbot.valuation.epv import epv_value
from valbot.valuation.wacc import compute_rates


def test_epv_acme(acme, cfg):
    r = epv_value(acme, compute_rates(acme, cfg), cfg)
    assert r.model == "epv" and r.family == "epv"
    assert r.inputs["margin"] == approx(0.1473221, rel=1e-5)
    assert r.value == approx(12.89405, rel=1e-5)


def test_epv_na_financial(cfg):
    snap = make_acme(sector="Financials")
    r = epv_value(snap, compute_rates(snap, cfg), cfg)
    assert r.value is None and "financial" in r.reason.lower()


def test_epv_na_non_positive_ebit(cfg):
    snap = make_acme(ebit=(-10, -10, -10, -10, -10, -10))
    r = epv_value(snap, compute_rates(snap, cfg), cfg)
    assert r.value is None and r.reason


def test_epv_na_empty(empty_snap, cfg):
    r = epv_value(empty_snap, compute_rates(empty_snap, cfg), cfg)
    assert r.value is None and r.reason


def test_analyst_flag():
    c = load_settings(env={}).consensus
    r = analyst_check(make_acme(analyst_target=16.0), 11.0, c)
    assert r.diff_pct == approx(0.4545, abs=1e-4) and r.flagged is True
    r = analyst_check(make_acme(analyst_target=16.0), 15.0, c)
    assert r.flagged is False


def test_analyst_missing_inputs():
    c = load_settings(env={}).consensus
    r = analyst_check(make_acme(analyst_target=None), 11.0, c)
    assert r.flagged is False and r.diff_pct is None and r.reason
    r = analyst_check(make_acme(analyst_target=16.0), None, c)
    assert r.flagged is False and r.diff_pct is None and r.reason
