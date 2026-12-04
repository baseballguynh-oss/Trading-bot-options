from dataclasses import replace

from pytest import approx

from tests.factories import make_acme
from valbot.valuation.residual_income import residual_income_value
from valbot.valuation.wacc import compute_rates


def test_ri_acme(acme, cfg):
    r = residual_income_value(acme, compute_rates(acme, cfg), cfg)
    assert r.model == "residual_income" and r.family == "residual_income"
    assert r.inputs["roe0"] == approx(0.1443814, rel=1e-5)
    assert r.inputs["payout"] == approx(0.360360, rel=1e-5)
    assert r.inputs["b0"] == approx(8.0)
    assert r.value == approx(9.381920, rel=1e-5)


def test_ri_na_negative_book(cfg):
    snap = make_acme(book_value=(600, 640, 680, 720, 760, -50))
    r = residual_income_value(snap, compute_rates(snap, cfg), cfg)
    assert r.value is None and "book value" in r.reason


def test_ri_na_short_history(cfg):
    snap = make_acme(book_value=(720, 760, 800))
    r = residual_income_value(snap, compute_rates(snap, cfg), cfg)
    assert r.value is None


def test_ri_equals_book_when_roe_equals_ke(cfg):
    base = make_acme()
    ke = compute_rates(base, cfg).ke
    bv = base.book_value
    ni = tuple([0.0] * 3 + [ke * bv[i - 1] for i in range(3, 6)])
    snap = replace(base, net_income=ni)
    r = residual_income_value(snap, compute_rates(snap, cfg), cfg)
    assert r.value == approx(snap.bvps, rel=1e-9)
