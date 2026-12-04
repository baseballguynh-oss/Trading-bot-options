from collections.abc import Sequence
from dataclasses import dataclass

from valbot.config import ValuationConfig
from valbot.valuation.growth import clamp
from valbot.valuation.inputs import CompanySnapshot


@dataclass(frozen=True)
class Rates:
    ke: float
    kd_after_tax: float
    wacc: float
    tax_rate: float


def compute_rates(snap: CompanySnapshot, cfg: ValuationConfig) -> Rates:
    tax = cfg.tax_default if snap.tax_rate is None else clamp(snap.tax_rate, 0.0, cfg.tax_max)
    ke = snap.rf + snap.beta * cfg.erp
    if snap.interest_expense and snap.total_debt > 0:
        kd = clamp(snap.interest_expense[-1] / snap.total_debt, snap.rf, snap.rf + cfg.kd_spread_max)
    else:
        kd = snap.rf
    kd_at = kd * (1.0 - tax)
    e, d = snap.market_cap, max(snap.total_debt, 0.0)
    wacc = ke if e + d <= 0 else (ke * e + kd_at * d) / (e + d)
    return Rates(ke=ke, kd_after_tax=kd_at, wacc=wacc, tax_rate=tax)


def regress_beta(
    stock_monthly_returns: Sequence[float],
    market_monthly_returns: Sequence[float],
    cfg: ValuationConfig,
) -> float:
    n = min(len(stock_monthly_returns), len(market_monthly_returns))
    if n < 2:
        return 1.0
    s, m = stock_monthly_returns[-n:], market_monthly_returns[-n:]
    ms, mm = sum(s) / n, sum(m) / n
    var = sum((x - mm) ** 2 for x in m)
    if var == 0:
        return 1.0
    cov = sum((x - mm) * (y - ms) for x, y in zip(m, s))
    return clamp(cov / var, cfg.beta_min, cfg.beta_max)
