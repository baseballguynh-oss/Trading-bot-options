from valbot.config import ValuationConfig
from valbot.valuation.base import ModelResult
from valbot.valuation.inputs import CompanySnapshot
from valbot.valuation.wacc import Rates

MODEL = "residual_income"
ROE_YEARS = 3


def residual_income_value(snap: CompanySnapshot, rates: Rates, cfg: ValuationConfig) -> ModelResult:
    bv, ni = snap.book_value, snap.net_income
    if len(bv) < ROE_YEARS + 1 or len(ni) < ROE_YEARS:
        return ModelResult.na(
            MODEL, MODEL,
            f"RI not applicable: need {ROE_YEARS + 1} book values and {ROE_YEARS} net incomes",
        )
    b0 = snap.bvps
    if b0 is None or b0 <= 0 or any(b <= 0 for b in bv[-(ROE_YEARS + 1):]):
        return ModelResult.na(MODEL, MODEL, "RI not applicable: book value <= 0")
    roes = [ni[-i] / bv[-i - 1] for i in range(1, ROE_YEARS + 1)]
    roe0 = sum(roes) / ROE_YEARS
    ke = rates.ke
    payout = 0.0
    if snap.dps and snap.eps and snap.eps[-1] > 0 and snap.dps[-1] > 0:
        payout = snap.dps[-1] / snap.eps[-1]
    n = cfg.ri_years
    value, b = b0, b0
    for y in range(1, n + 1):
        roe_y = roe0 + (ke - roe0) * y / n
        value += (roe_y - ke) * b / (1.0 + ke) ** y
        b *= 1.0 + roe_y * (1.0 - payout)
    return ModelResult.ok(
        MODEL, MODEL, value,
        f"Residual income: b0 {b0:.2f}, ROE0 {roe0:.4f} fading to ke {ke:.4f} over {n}y, "
        f"payout {payout:.2f}",
        roe0=roe0, ke=ke, payout=payout, b0=b0,
    )
