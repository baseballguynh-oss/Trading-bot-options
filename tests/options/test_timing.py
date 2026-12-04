import math
from datetime import date, timedelta

import pytest

from valbot.config import load_settings
from valbot.options.chain import synthetic_expiries
from valbot.options.timing import (
    TimingEstimate,
    choose_expiry,
    estimate_close_days,
    gap_bucket,
    kappa_for,
)

AS_OF = date(2026, 12, 4)


@pytest.fixture
def ocfg():
    return load_settings(env={}).options


def _est(days):
    return TimingEstimate(days=days, base_days=days, adjustments=[])


def test_gap_bucket():
    assert gap_bucket(0.26) == "25-40"
    assert gap_bucket(0.40) == "40-60"
    assert gap_bucket(0.59) == "40-60"
    assert gap_bucket(0.60) == ">60"


def test_default_kappa(ocfg):
    k, src = kappa_for("Industrials", 0.30, None, ocfg)
    assert k == pytest.approx(0.0071970, rel=1e-4)
    assert src == "default"


def test_close_days_default(ocfg):
    k, _ = kappa_for("Industrials", 0.30, None, ocfg)
    est = estimate_close_days(70, 100, k, None, None, None, ocfg)
    assert est.days == pytest.approx(273.0, rel=1e-6)
    assert est.adjustments == []


def test_adjustments_multiply(ocfg):
    k, _ = kappa_for("Industrials", 0.30, None, ocfg)
    est = estimate_close_days(70, 100, k, 0.1, 0.4, 0.3, ocfg)
    assert est.days == pytest.approx(273 * 0.85 * 0.9, rel=1e-6)
    assert est.days == pytest.approx(208.845, rel=1e-5)
    assert est.base_days == pytest.approx(273.0, rel=1e-6)
    assert len(est.adjustments) == 2
    assert any("momentum" in a for a in est.adjustments)
    assert any("vol" in a for a in est.adjustments)


def test_negative_momentum_low_vol(ocfg):
    k, _ = kappa_for("X", 0.30, None, ocfg)
    est = estimate_close_days(70, 100, k, -0.1, 0.2, 0.3, ocfg)
    assert est.days == pytest.approx(273 * 1.2 * 1.1, rel=1e-6)


def test_already_within_band(ocfg):
    k, _ = kappa_for("X", 0.02, None, ocfg)
    est = estimate_close_days(100, 102, k, None, None, None, ocfg)
    assert est.days == 0.0
    assert any("band" in a for a in est.adjustments)


def test_expiry_leaps_when_slow(ocfg):
    exps = synthetic_expiries(AS_OF)
    ch = choose_expiry(AS_OF, exps, _est(208.8), 0.30, None, ocfg, 1.75)
    assert ch.leaps is True
    assert ch.expiry is not None
    assert (ch.expiry - AS_OF).days >= 365
    assert "LEAPS" in ch.reason


def test_expiry_min_60(ocfg):
    exps = synthetic_expiries(AS_OF)
    ch = choose_expiry(AS_OF, exps, _est(20), 0.26, None, ocfg, 1.75)
    assert ch.target_dte == 60
    assert ch.leaps is False
    assert (ch.expiry - AS_OF).days >= 60


def test_expiry_extends_past_earnings(ocfg):
    exps = synthetic_expiries(AS_OF)
    ch = choose_expiry(
        AS_OF, exps, _est(40), 0.26, AS_OF + timedelta(days=120), ocfg, 1.75
    )
    assert (ch.expiry - AS_OF).days >= 127
    assert "earnings" in ch.reason


def test_cap_548(ocfg):
    exps = synthetic_expiries(AS_OF)
    ch = choose_expiry(AS_OF, exps, _est(500), 0.5, None, ocfg, 2.0, max_dte=548)
    assert ch.target_dte == 548


def test_no_long_enough_expiry(ocfg):
    ch = choose_expiry(
        AS_OF, [AS_OF + timedelta(days=30)], _est(100), 0.3, None, ocfg, 1.75
    )
    assert ch.expiry is None
    assert "no expiry ≥ 60 days" in ch.reason


def test_falls_back_to_longest_when_at_least_60(ocfg):
    far = AS_OF + timedelta(days=90)
    ch = choose_expiry(AS_OF, [AS_OF + timedelta(days=30), far], _est(200), 0.3, None, ocfg, 1.75)
    assert ch.expiry == far


def test_kappa_lookup_fallbacks(ocfg):
    cal = {"kappa": {"Industrials|25-40": 0.01, "*|25-40": 0.02, "*|*": 0.03}}
    assert kappa_for("Industrials", 0.30, cal, ocfg) == (0.01, "calibrated Industrials|25-40")
    assert kappa_for("Energy", 0.30, cal, ocfg) == (0.02, "calibrated *|25-40")
    assert kappa_for("Energy", 0.50, cal, ocfg) == (0.03, "calibrated *|*")
    k, src = kappa_for("Energy", 0.50, {"kappa": {}}, ocfg)
    assert src == "default"
    assert k == pytest.approx(math.log(math.log(1 / 0.7) / 0.05) / 273)
