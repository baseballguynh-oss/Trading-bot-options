from valbot.config import ValuationConfig
from valbot.valuation.base import ModelResult
from valbot.valuation.growth import clamp
from valbot.valuation.inputs import CompanySnapshot
from valbot.valuation.wacc import Rates

MODEL = "ddm"
HISTORY_YEARS = 5
MAX_PAYOUT = 1.0


def ddm_eligible(snap: CompanySnapshot) -> tuple[bool, str]:
    dps = snap.dps
    if len(dps) < HISTORY_YEARS + 1:
        return False, f"need {HISTORY_YEARS + 1} years of dividend history"
    if any(d <= 0 for d in dps[-HISTORY_YEARS:]):
        return False, f"no dividend paid in each of the last {HISTORY_YEARS} years"
    if not snap.eps or snap.eps[-1] <= 0:
        return False, "payout ratio undefined (EPS <= 0)"
    payout = dps[-1] / snap.eps[-1]
    if payout > MAX_PAYOUT:
        return False, f"payout ratio {payout:.2f} > {MAX_PAYOUT:.2f}"
    return True, "eligible"


def ddm_value(snap: CompanySnapshot, rates: Rates, cfg: ValuationConfig) -> ModelResult:
    ok, why = ddm_eligible(snap)
    if not ok:
        return ModelResult.na(MODEL, MODEL, f"DDM not applicable: {why}")
    ke, g_t = rates.ke, cfg.terminal_growth
    if ke - g_t < cfg.min_spread_over_g:
        return ModelResult.na(
            MODEL, MODEL,
            f"ke {ke:.4f} - terminal growth {g_t:.4f} < {cfg.min_spread_over_g:.4f}",
        )
    d0 = snap.dps[-1]
    if snap.dps[-1 - HISTORY_YEARS] <= 0:
        return ModelResult.na(MODEL, MODEL, "dividend growth base <= 0")
    cagr = (d0 / snap.dps[-1 - HISTORY_YEARS]) ** (1.0 / HISTORY_YEARS) - 1.0
    g_d = clamp(cagr, 0.0, cfg.ddm_growth_max)
    div, pv = d0, 0.0
    for y in range(1, HISTORY_YEARS + 1):
        div *= 1.0 + g_d
        pv += div / (1.0 + ke) ** y
    tv = div * (1.0 + g_t) / (ke - g_t)
    value = pv + tv / (1.0 + ke) ** HISTORY_YEARS
    return ModelResult.ok(
        MODEL, MODEL, value,
        f"2-stage DDM: D0 {d0:.2f}, g_div {g_d:.4f}, ke {ke:.4f}, g_T {g_t:.4f}",
        g_div=g_d, ke=ke, d0=d0,
    )
