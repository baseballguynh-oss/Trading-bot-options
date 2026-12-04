from pytest import approx

from tests.factories import make_acme
from valbot.valuation.wacc import compute_rates, regress_beta


def test_compute_rates_acme(acme, cfg):
    r = compute_rates(acme, cfg)
    assert r.ke == approx(0.1005, rel=1e-9)
    assert r.kd_after_tax == approx(0.0395, rel=1e-9)
    assert r.wacc == approx(0.0883, rel=1e-9)
    assert r.tax_rate == approx(0.21)


def test_kd_clamped_to_rf_floor(cfg):
    r = compute_rates(make_acme(interest_expense=(3,) * 6), cfg)
    assert r.kd_after_tax == approx(0.04 * 0.79, rel=1e-9)


def test_tax_default_and_cap(cfg):
    assert compute_rates(make_acme(tax_rate=None), cfg).tax_rate == approx(0.21)
    assert compute_rates(make_acme(tax_rate=0.45), cfg).tax_rate == approx(0.30)


def test_regress_beta_exact_and_clamped(cfg):
    m = [0.01, -0.02, 0.03, 0.015, -0.01, 0.02, -0.03, 0.005]
    assert regress_beta([1.5 * x for x in m], m, cfg) == approx(1.5)
    assert regress_beta([4 * x for x in m], m, cfg) == 2.5
