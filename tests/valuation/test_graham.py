from pytest import approx

from tests.factories import make_acme
from valbot.valuation.graham import graham_growth, graham_number


def test_graham_number_acme(acme):
    r = graham_number(acme)
    assert r.model == "graham_number" and r.family == "graham_number"
    assert r.value == approx(14.13506, rel=1e-5)


def test_graham_growth_acme(acme, cfg):
    r = graham_growth(acme, cfg)
    assert r.model == "graham_growth" and r.family == "graham_growth"
    assert r.inputs["g"] == approx(7.240827, rel=1e-5)
    assert r.value == approx(22.44848, rel=1e-5)


def test_graham_na_negative_eps_or_book(cfg):
    neg_eps = make_acme(ttm_eps=-1.0)
    r = graham_number(neg_eps)
    assert r.value is None and r.reason
    assert graham_growth(neg_eps, cfg).value is None
    neg_book = make_acme(book_value=(600, 640, 680, 720, 760, -800))
    r = graham_number(neg_book)
    assert r.value is None and r.reason


def test_graham_growth_g_capped(cfg):
    snap = make_acme(eps=(0.5, 0.6, 1.0, 1.4, 1.96, 2.744))
    r = graham_growth(snap, cfg)
    assert r.inputs["g"] == 15


def test_graham_growth_negative_cagr_clamps_to_zero(cfg):
    snap = make_acme(eps=(2.0, 1.9, 1.8, 1.5, 1.3, 1.11))
    assert graham_growth(snap, cfg).inputs["g"] == 0


def test_graham_growth_na_when_cagr_none(cfg):
    snap = make_acme(eps=(0.8, 0.9, -0.5, 0.97, 1.04, 1.11))
    r = graham_growth(snap, cfg)
    assert r.value is None and "growth" in r.reason


def test_graham_growth_aaa_fallback(cfg):
    snap = make_acme(aaa_yield=None)
    assert graham_growth(snap, cfg).value == approx(22.44848, rel=1e-5)


def test_graham_na_on_empty(empty_snap, cfg):
    assert graham_number(empty_snap).value is None
    assert graham_growth(empty_snap, cfg).value is None
