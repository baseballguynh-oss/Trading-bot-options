from valbot.config import ValuationConfig
from valbot.valuation.inputs import CompanySnapshot

MAX_YEARS = 5
MIN_YEARS = 3


def cagr(first: float, last: float, years: int) -> float | None:
    if first <= 0 or last <= 0 or years < 1:
        return None
    return (last / first) ** (1.0 / years) - 1.0


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def revenue_growth_input(snap: CompanySnapshot, cfg: ValuationConfig) -> float | None:
    years = min(MAX_YEARS, len(snap.revenue) - 1)
    if years < MIN_YEARS:
        return None
    g = cagr(snap.revenue[-years - 1], snap.revenue[-1], years)
    if g is None:
        return None
    return clamp(g, cfg.growth_min, cfg.growth_max)


def eps_cagr_3y(snap: CompanySnapshot) -> float | None:
    if len(snap.eps) < 4:
        return None
    return cagr(snap.eps[-4], snap.eps[-1], 3)
