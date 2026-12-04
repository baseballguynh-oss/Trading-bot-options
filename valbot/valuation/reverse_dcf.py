from dataclasses import dataclass

from valbot.config import ValuationConfig
from valbot.valuation.dcf import dcf_value
from valbot.valuation.growth import revenue_growth_input
from valbot.valuation.inputs import CompanySnapshot
from valbot.valuation.wacc import Rates

ITERATIONS = 100


@dataclass(frozen=True)
class ReverseDcfResult:
    implied_growth: float | None
    growth_input: float | None
    reason: str


def reverse_dcf(snap: CompanySnapshot, rates: Rates, cfg: ValuationConfig) -> ReverseDcfResult:
    growth_input = revenue_growth_input(snap, cfg)
    lo, hi = cfg.reverse_dcf_bounds
    v_lo = dcf_value(snap, rates, cfg, growth_override=lo)
    v_hi = dcf_value(snap, rates, cfg, growth_override=hi)
    for r in (v_lo, v_hi):
        if r.value is None:
            return ReverseDcfResult(None, growth_input, f"DCF N/A: {r.reason}")
    if snap.price < v_lo.value or snap.price > v_hi.value:
        return ReverseDcfResult(
            None, growth_input,
            f"price {snap.price:.2f} outside DCF range "
            f"[{v_lo.value:.2f}, {v_hi.value:.2f}] for growth in [{lo:.2f}, {hi:.2f}]",
        )
    for _ in range(ITERATIONS):
        mid = (lo + hi) / 2.0
        v = dcf_value(snap, rates, cfg, growth_override=mid).value
        if v < snap.price:
            lo = mid
        else:
            hi = mid
    implied = (lo + hi) / 2.0
    return ReverseDcfResult(implied, growth_input, f"market price implies stage-1 growth {implied:.4f}")
