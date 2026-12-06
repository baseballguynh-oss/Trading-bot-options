import pytest

from tests.factories import make_acme
from valbot.config import load_settings
from valbot.consensus import (
    BASE_WEIGHTS,
    Consensus,
    ConsensusFailure,
    build_consensus,
    classify,
    confidence_score,
    rdcf_score,
    trade_gate,
)
from valbot.valuation.base import ModelResult
from valbot.valuation.registry import ValuationRun
from valbot.valuation.reverse_dcf import ReverseDcfResult


@pytest.fixture
def ccfg():
    return load_settings(env={}).consensus


STD_MODELS = ["dcf", "residual_income", "comps_pe", "comps_ev_ebitda", "epv",
              "graham_number", "graham_growth"]


def family(model: str) -> str:
    return "comps" if model.startswith("comps_") else model


def standard_snap():
    return make_acme(dps=())


def run_of(values: dict[str, float | None], implied=0.05, inp=0.05) -> ValuationRun:
    results = [
        ModelResult(m, family(m), v, "x") if v is not None else ModelResult.na(m, family(m), "n/a")
        for m, v in values.items()
    ]
    return ValuationRun(results, ReverseDcfResult(implied, inp, "r"))


def unit_mults(models, profile="standard"):
    return {m: 1.0 / BASE_WEIGHTS[profile][m] for m in models}


def test_classify_profiles():
    assert classify(make_acme(sector="Financials")) == "financial"
    assert classify(make_acme(ttm_eps=-1.0, revenue_growth_yoy=0.30)) == "unprofitable_growth"
    assert classify(make_acme()) == "dividend"
    assert classify(standard_snap()) == "standard"
    # financial wins over unprofitable growth
    assert classify(make_acme(sector="Financials", ttm_eps=-1.0, revenue_growth_yoy=0.5)) == "financial"


def test_base_weights_table():
    assert set(BASE_WEIGHTS) == {"standard", "dividend", "financial", "unprofitable_growth"}
    assert BASE_WEIGHTS["financial"]["residual_income"] == 1.5
    assert BASE_WEIGHTS["unprofitable_growth"]["comps_ps"] == 1.5
    assert BASE_WEIGHTS["standard"]["ddm"] == 0


def test_mad_drops_outlier(ccfg):
    models = STD_MODELS[:5]
    run = run_of(dict(zip(models, [100, 105, 110, 95, 300])))
    c = build_consensus(standard_snap(), run, ccfg, unit_mults(models))
    assert isinstance(c, Consensus)
    assert [r.model for r, _ in c.dropped] == [models[4]]
    assert "z=26.3" in c.dropped[0][1]
    assert c.consensus == pytest.approx(102.5)
    assert any(r.model == models[3] for r in c.used)


def test_mad_zero_keeps_all(ccfg):
    models = STD_MODELS[:4]
    run = run_of(dict(zip(models, [100, 100, 100, 130])))
    c = build_consensus(standard_snap(), run, ccfg, unit_mults(models))
    assert c.dropped == []
    assert len(c.used) == 4


def test_ddm_weight_zero_for_standard(ccfg):
    run = run_of({"dcf": 100.0, "ddm": 500.0})
    c = build_consensus(standard_snap(), run, ccfg, {})
    assert [r.model for r in c.used] == ["dcf"]
    assert "ddm" not in c.weights
    assert c.consensus == pytest.approx(100.0)


def test_comps_count_as_one_family(ccfg):
    comps = ["comps_pe", "comps_fwd_pe", "comps_ev_ebitda", "comps_ps", "comps_pb", "comps_peg"]
    run = run_of({**{m: 100.0 for m in comps}, "dcf": 100.0})
    c = build_consensus(standard_snap(), run, ccfg, {})
    assert c.n_families == 2


def test_confidence_formula(ccfg):
    assert confidence_score(5, 0.10, 1.0, ccfg) == pytest.approx(0.4 * 5 / 6 + 0.4 * 0.8 + 0.2)
    assert confidence_score(5, 0.10, 1.0, ccfg) == pytest.approx(0.853333, abs=1e-6)


def test_rdcf_score_partial():
    cfg = load_settings(env={}).consensus
    assert rdcf_score(ReverseDcfResult(0.10, 0.05, ""), cfg) == pytest.approx(0.5)
    assert rdcf_score(ReverseDcfResult(0.04, 0.05, ""), cfg) == 1.0
    assert rdcf_score(ReverseDcfResult(0.20, 0.05, ""), cfg) == 0.0
    assert rdcf_score(ReverseDcfResult(None, None, "na"), cfg) == 0.5


def make_c(consensus=100.0, n=5, conf=0.85):
    return Consensus(consensus, 0.1, 90.0, 110.0, n, conf, "standard", [], [], {}, 1.0)


def test_gate_passes_and_fails_with_reasons(ccfg):
    g = trade_gate(70.0, make_c(), ccfg)
    assert g.passed and g.margin_of_safety == pytest.approx(0.30)
    g = trade_gate(80.0, make_c(), ccfg)
    assert not g.passed and "margin" in g.reason
    g = trade_gate(70.0, make_c(n=3), ccfg)
    assert not g.passed and "models" in g.reason
    g = trade_gate(70.0, make_c(conf=0.5), ccfg)
    assert not g.passed and "confidence" in g.reason


def test_multipliers_scale_weights(ccfg):
    run = run_of({"dcf": 100.0, "epv": 100.0})
    base = build_consensus(standard_snap(), run, ccfg, {})
    c = build_consensus(standard_snap(), run, ccfg, {"dcf": 2.0})
    assert c.weights["dcf"] == pytest.approx(2 * base.weights["dcf"])


def test_failure_when_nothing_usable(ccfg):
    run = run_of({"dcf": None, "ddm": 10.0})
    r = build_consensus(standard_snap(), run, ccfg, {})
    assert isinstance(r, ConsensusFailure) and r.reason


@pytest.mark.parametrize("price, consensus", [
    (70.0, float("nan")), (float("nan"), 100.0), (70.0, float("inf")),
    (float("inf"), 100.0), (float("-inf"), 100.0)])
def test_gate_fails_on_non_finite_values(ccfg, price, consensus):
    g = trade_gate(price, make_c(consensus=consensus), ccfg)
    assert not g.passed and "not finite" in g.reason
