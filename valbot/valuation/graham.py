import math

from valbot.config import ValuationConfig
from valbot.valuation.base import ModelResult
from valbot.valuation.growth import clamp, eps_cagr_3y
from valbot.valuation.inputs import CompanySnapshot

NUMBER = "graham_number"
GROWTH = "graham_growth"
GRAHAM_MULTIPLIER = 22.5
BASE_PE = 8.5
GROWTH_FACTOR = 2.0
REFERENCE_YIELD = 4.4  # AAA yield (%) in Graham's original formula


def graham_number(snap: CompanySnapshot) -> ModelResult:
    eps, bvps = snap.ttm_eps, snap.bvps
    if eps is None or eps <= 0:
        return ModelResult.na(NUMBER, NUMBER, "Graham number needs positive TTM EPS")
    if bvps is None or bvps <= 0:
        return ModelResult.na(NUMBER, NUMBER, "Graham number needs positive book value per share")
    value = math.sqrt(GRAHAM_MULTIPLIER * eps * bvps)
    return ModelResult.ok(
        NUMBER, NUMBER, value,
        f"sqrt({GRAHAM_MULTIPLIER} x EPS {eps:.2f} x BVPS {bvps:.2f})",
        eps=eps, bvps=bvps,
    )


def graham_growth(snap: CompanySnapshot, cfg: ValuationConfig) -> ModelResult:
    eps = snap.ttm_eps
    if eps is None or eps <= 0:
        return ModelResult.na(GROWTH, GROWTH, "Graham growth needs positive TTM EPS")
    cagr = eps_cagr_3y(snap)
    if cagr is None:
        return ModelResult.na(GROWTH, GROWTH, "3-year EPS growth unavailable (history short or base EPS <= 0)")
    g = clamp(cagr * 100.0, 0.0, cfg.graham_g_max)
    aaa = snap.aaa_yield if snap.aaa_yield and snap.aaa_yield > 0 else cfg.aaa_fallback
    y = aaa * 100.0
    value = eps * (BASE_PE + GROWTH_FACTOR * g) * REFERENCE_YIELD / y
    return ModelResult.ok(
        GROWTH, GROWTH, value,
        f"EPS {eps:.2f} x (8.5 + 2 x {g:.2f}) x 4.4 / {y:.2f}",
        g=g, eps=eps, aaa_yield=aaa,
    )
