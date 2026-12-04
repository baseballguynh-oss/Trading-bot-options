from valbot.config import ValuationConfig
from valbot.valuation.base import ModelResult
from valbot.valuation.growth import revenue_growth_input
from valbot.valuation.inputs import CompanySnapshot
from valbot.valuation.wacc import Rates

MODEL = "dcf"
FCFF_AVG_YEARS = 3


def _fcff_series(snap: CompanySnapshot, tax: float) -> list[float]:
    n = min(len(snap.cfo), len(snap.capex), len(snap.interest_expense))
    if n == 0:
        return []
    cfo, capex, interest = snap.cfo[-n:], snap.capex[-n:], snap.interest_expense[-n:]
    return [c + i * (1.0 - tax) - x for c, i, x in zip(cfo, interest, capex)]


def dcf_value(
    snap: CompanySnapshot,
    rates: Rates,
    cfg: ValuationConfig,
    growth_override: float | None = None,
) -> ModelResult:
    if snap.is_financial:
        return ModelResult.na(MODEL, MODEL, "DCF not meaningful for financial sector (FCFF)")
    series = _fcff_series(snap, rates.tax_rate)
    if len(series) < FCFF_AVG_YEARS:
        return ModelResult.na(MODEL, MODEL, f"need {FCFF_AVG_YEARS} years of FCFF inputs")
    base = sum(series[-FCFF_AVG_YEARS:]) / FCFF_AVG_YEARS
    if base <= 0:
        return ModelResult.na(MODEL, MODEL, f"base FCFF {base:.2f} <= 0")
    g0 = growth_override if growth_override is not None else revenue_growth_input(snap, cfg)
    if g0 is None:
        return ModelResult.na(MODEL, MODEL, "no growth input (insufficient revenue history)")
    g_t, wacc = cfg.terminal_growth, rates.wacc
    if wacc - g_t < cfg.min_spread_over_g:
        return ModelResult.na(
            MODEL, MODEL,
            f"WACC {wacc:.4f} - terminal growth {g_t:.4f} < {cfg.min_spread_over_g:.4f}",
        )
    if snap.shares <= 0:
        return ModelResult.na(MODEL, MODEL, "no share count")
    years = cfg.dcf_years
    fcff, pv = base, 0.0
    for y in range(1, years + 1):
        frac = (y - 1) / (years - 1) if years > 1 else 1.0
        fcff *= 1.0 + g0 + (g_t - g0) * frac
        pv += fcff / (1.0 + wacc) ** y
    tv = fcff * (1.0 + g_t) / (wacc - g_t)
    ev = pv + tv / (1.0 + wacc) ** years
    value = (ev - snap.total_debt + snap.cash) / snap.shares
    return ModelResult.ok(
        MODEL, MODEL, value,
        f"2-stage FCFF DCF: base FCFF {base:.2f}, g0 {g0:.4f}, WACC {wacc:.4f}",
        base_fcff=base, g0=g0, wacc=wacc,
    )
