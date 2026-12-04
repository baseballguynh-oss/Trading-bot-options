from pytest import approx

from tests.factories import make_acme
from valbot.valuation.growth import cagr, eps_cagr_3y, revenue_growth_input


def test_cagr():
    assert cagr(800, 1130, 5) == approx(0.0715136, rel=1e-6)
    assert cagr(-1, 5, 3) is None
    assert cagr(1, 5, 0) is None


def test_revenue_growth_input_acme(acme, cfg):
    assert revenue_growth_input(acme, cfg) == approx(0.0715136, rel=1e-6)


def test_revenue_growth_input_short_series(cfg):
    assert revenue_growth_input(make_acme(revenue=(1000, 1100)), cfg) is None


def test_revenue_growth_input_clamped(cfg):
    s = make_acme(revenue=(100, 150, 225, 337.5, 506.25, 759.375))
    assert revenue_growth_input(s, cfg) == 0.20


def test_eps_cagr_3y_acme(acme):
    assert eps_cagr_3y(acme) == approx(0.0724083, rel=1e-6)


def test_empty_snapshot_na(empty_snap, cfg):
    assert revenue_growth_input(empty_snap, cfg) is None
    assert eps_cagr_3y(empty_snap) is None
