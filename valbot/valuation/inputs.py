from dataclasses import dataclass
from datetime import date


@dataclass(frozen=True)
class CompanySnapshot:
    ticker: str
    as_of: date
    sector: str
    industry: str
    sic: int | None
    price: float
    shares: float
    total_debt: float
    cash: float
    beta: float
    rf: float
    aaa_yield: float
    tax_rate: float | None
    # Annual series, oldest -> newest.
    revenue: tuple[float, ...]
    cfo: tuple[float, ...]
    capex: tuple[float, ...]
    ebit: tuple[float, ...]
    da: tuple[float, ...]
    net_income: tuple[float, ...]
    interest_expense: tuple[float, ...]
    eps: tuple[float, ...]
    book_value: tuple[float, ...]
    dps: tuple[float, ...]
    ttm_eps: float | None
    ttm_revenue: float | None
    ttm_ebitda: float | None
    forward_eps: float | None = None
    analyst_target: float | None = None
    revenue_growth_yoy: float | None = None

    @property
    def market_cap(self) -> float:
        return self.price * self.shares

    @property
    def bvps(self) -> float | None:
        if not self.book_value or self.shares <= 0:
            return None
        return self.book_value[-1] / self.shares

    @property
    def is_financial(self) -> bool:
        return self.sector == "Financials"
