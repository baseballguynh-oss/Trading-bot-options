from collections.abc import Callable
from dataclasses import dataclass

from valbot.config import ValuationConfig
from valbot.valuation.base import ModelResult
from valbot.valuation.comparables import FAMILY as COMPS_FAMILY
from valbot.valuation.comparables import MULTIPLES, comparables_values
from valbot.valuation.dcf import dcf_value
from valbot.valuation.ddm import ddm_value
from valbot.valuation.epv import epv_value
from valbot.valuation.graham import GROWTH, NUMBER, graham_growth, graham_number
from valbot.valuation.inputs import CompanySnapshot
from valbot.valuation.residual_income import residual_income_value
from valbot.valuation.reverse_dcf import ReverseDcfResult, reverse_dcf
from valbot.valuation.wacc import Rates


@dataclass(frozen=True)
class ValuationRun:
    results: list[ModelResult]
    reverse: ReverseDcfResult


def _safe(model: str, family: str, fn: Callable[[], ModelResult]) -> ModelResult:
    try:
        return fn()
    except Exception as exc:  # one bad model must never abort a scan
        return ModelResult.na(model, family, f"error: {exc}")


def run_all_models(
    snap: CompanySnapshot,
    rates: Rates,
    peer_medians: dict[str, float | None],
    peer_group: str,
    cfg: ValuationConfig,
) -> ValuationRun:
    results = [
        _safe("dcf", "dcf", lambda: dcf_value(snap, rates, cfg)),
        _safe("ddm", "ddm", lambda: ddm_value(snap, rates, cfg)),
        _safe("residual_income", "residual_income",
              lambda: residual_income_value(snap, rates, cfg)),
    ]
    try:
        results.extend(comparables_values(snap, peer_medians, peer_group))
    except Exception as exc:
        results.extend(
            ModelResult.na(f"{COMPS_FAMILY}_{m}", COMPS_FAMILY, f"error: {exc}")
            for m in MULTIPLES
        )
    results += [
        _safe(NUMBER, NUMBER, lambda: graham_number(snap)),
        _safe(GROWTH, GROWTH, lambda: graham_growth(snap, cfg)),
        _safe("epv", "epv", lambda: epv_value(snap, rates, cfg)),
    ]
    try:
        reverse = reverse_dcf(snap, rates, cfg)
    except Exception as exc:
        reverse = ReverseDcfResult(None, None, f"error: {exc}")
    return ValuationRun(results, reverse)
