from unittest.mock import patch

from tests.factories import make_acme, make_empty
from valbot.valuation import registry
from valbot.valuation.comparables import MULTIPLES
from valbot.valuation.registry import run_all_models
from valbot.valuation.wacc import compute_rates

MEDIANS = {"pe": 15.0, "fwd_pe": 14.0, "ev_ebitda": 9.0, "ps": 1.5, "pb": 1.8, "peg": 1.5}
EXPECTED = {
    "dcf", "ddm", "residual_income", "graham_number", "graham_growth", "epv",
    *(f"comps_{m}" for m in MULTIPLES),
}


def test_run_all_models_acme_has_12_results(acme, cfg):
    run = run_all_models(acme, compute_rates(acme, cfg), MEDIANS, "g", cfg)
    assert len(run.results) == 12
    assert {r.model for r in run.results} == EXPECTED


def test_all_models_na_on_empty_snapshot(empty_snap, cfg):
    run = run_all_models(empty_snap, compute_rates(empty_snap, cfg), {}, "g", cfg)
    assert len(run.results) == 12
    assert all(r.value is None and r.reason for r in run.results)
    assert run.reverse.implied_growth is None and run.reverse.reason


def test_exception_becomes_na(acme, cfg):
    with patch.object(registry, "ddm_value", side_effect=ValueError("boom")):
        run = run_all_models(acme, compute_rates(acme, cfg), MEDIANS, "g", cfg)
    ddm = next(r for r in run.results if r.model == "ddm")
    assert ddm.value is None and ddm.reason == "error: boom"
    assert len(run.results) == 12


def test_comps_and_reverse_exceptions_keep_count(acme, cfg):
    with patch.object(registry, "comparables_values", side_effect=KeyError("x")), \
         patch.object(registry, "reverse_dcf", side_effect=ValueError("bad")):
        run = run_all_models(acme, compute_rates(acme, cfg), MEDIANS, "g", cfg)
    assert len(run.results) == 12
    comps = [r for r in run.results if r.family == "comps"]
    assert len(comps) == 6 and all(r.value is None and "error" in r.reason for r in comps)
    assert run.reverse.reason.startswith("error: ")
