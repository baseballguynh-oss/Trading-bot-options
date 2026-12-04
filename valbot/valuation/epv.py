from valbot.config import ValuationConfig
from valbot.valuation.base import ModelResult
from valbot.valuation.inputs import CompanySnapshot
from valbot.valuation.wacc import Rates

MODEL = "epv"
MARGIN_YEARS = 5


def epv_value(snap: CompanySnapshot, rates: Rates, cfg: ValuationConfig) -> ModelResult:
    if snap.is_financial:
        return ModelResult.na(MODEL, MODEL, "EPV not applicable to financial companies")
    n = min(len(snap.ebit), len(snap.revenue), MARGIN_YEARS)
    if n == 0:
        return ModelResult.na(MODEL, MODEL, "EPV needs EBIT and revenue history")
    ebit, revenue = snap.ebit[-n:], snap.revenue[-n:]
    if any(r <= 0 for r in revenue):
        return ModelResult.na(MODEL, MODEL, "EPV needs positive revenue in the margin window")
    margin = sum(e / r for e, r in zip(ebit, revenue)) / n
    normalized_ebit = margin * snap.revenue[-1]
    if normalized_ebit <= 0:
        return ModelResult.na(MODEL, MODEL, f"normalized EBIT {normalized_ebit:.2f} <= 0")
    if rates.wacc <= 0 or snap.shares <= 0:
        return ModelResult.na(MODEL, MODEL, "EPV needs positive WACC and share count")
    epv = normalized_ebit * (1.0 - rates.tax_rate) / rates.wacc
    value = (epv + snap.cash - snap.total_debt) / snap.shares
    return ModelResult.ok(
        MODEL, MODEL, value,
        f"EPV: {n}y avg margin {margin:.4f} x revenue {snap.revenue[-1]:.0f} x "
        f"(1-{rates.tax_rate:.2f}) / WACC {rates.wacc:.4f}",
        margin=margin, normalized_ebit=normalized_ebit, wacc=rates.wacc, epv=epv,
    )
