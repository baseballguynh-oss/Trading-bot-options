"""Point-in-time CompanySnapshot from EDGAR companyfacts.

A fact is visible on date D only if it was filed strictly before D, so a backtest on D
never sees data (or restatements) published later. No network calls, no clock."""
from __future__ import annotations

from datetime import date
from typing import NamedTuple

import pandas as pd

from valbot.data.sic_map import industry_for_sic, is_reit, sector_for_sic
from valbot.valuation.inputs import CompanySnapshot

TAGS: dict[str, list[str]] = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    "cfo": ["NetCashProvidedByUsedInOperatingActivities"],
    "capex": ["PaymentsToAcquirePropertyPlantAndEquipment"],
    "ebit": ["OperatingIncomeLoss"],
    "da": ["DepreciationDepletionAndAmortization", "DepreciationAndAmortization"],
    "net_income": ["NetIncomeLoss"],
    "interest_expense": ["InterestExpense"],
    "eps": ["EarningsPerShareDiluted"],
    "book_value": ["StockholdersEquity"],
    "dps": ["CommonStockDividendsPerShareDeclared", "CommonStockDividendsPerShareCashPaid"],
    # total_debt = LongTermDebt, else LongTermDebtNoncurrent + LongTermDebtCurrent, else DebtCurrent
    "total_debt": ["LongTermDebt", "LongTermDebtNoncurrent", "LongTermDebtCurrent", "DebtCurrent"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue"],
    "tax": ["IncomeTaxExpenseBenefit"],
    "pretax": [
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
        "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
    ],
    # Total across share classes first; cover-page counts are per class (summed as a fallback).
    "shares": ["WeightedAverageNumberOfDilutedSharesOutstanding", "dei:EntityCommonStockSharesOutstanding"],
}

USD, USD_PER_SHARE, SHARES = "USD", "USD/shares", "shares"


def unit_for(field: str) -> str:
    """Expected XBRL unit of a field's facts; other units (EUR, pure, ...) are ignored."""
    if field in ("eps", "dps"):
        return USD_PER_SHARE
    if field == "shares":
        return SHARES
    return USD

PER_SHARE_FIELDS = frozenset({"eps", "dps"})   # divided by later splits
SHARE_COUNT_FIELDS = frozenset({"shares"})     # multiplied by later splits

MAX_ANNUAL_POINTS = 6
MIN_REVENUE_YEARS = 3
ANNUAL_DAYS = (350, 380)
YTD_DAYS = (60, 290)          # 10-Q year-to-date durations (Q1..Q3)
YTD_START_SLACK_DAYS = 7      # YTD period starts right after the prior fiscal year end
PRIOR_YEAR_SLACK_DAYS = 10    # same-period-last-year match tolerance (52/53-week years)
DAYS_PER_YEAR = 365
SPLIT_BASIS_TODAY = date.max  # apply every known split after a fact's filing date


class Fact(NamedTuple):
    unit: str
    tag: str          # us-gaap name, or "dei:<name>" for cover-page facts
    start: date | None
    end: date
    value: float
    form: str
    fy: int | None
    fp: str | None
    filed: date


def _split_factor(splits: pd.Series | None, filed: date, as_of: date) -> float:
    """Product of split ratios taking effect after `filed` and no later than `as_of`
    (the split basis date)."""
    if splits is None or len(splits) == 0:
        return 1.0
    factor = 1.0
    for ts, ratio in splits.items():
        ratio = float(ratio)
        if ratio > 0 and filed < pd.Timestamp(ts).date() <= as_of:
            factor *= ratio
    return factor


class FactTable:
    def __init__(self, facts: list[Fact]):
        self.rows = facts
        self._by_tag: dict[str, list[Fact]] = {}
        for f in facts:
            self._by_tag.setdefault(f.tag, []).append(f)

    @classmethod
    def from_companyfacts(cls, data: dict) -> "FactTable":
        rows: list[Fact] = []
        for taxonomy, tags in data.get("facts", {}).items():
            prefix = "" if taxonomy == "us-gaap" else f"{taxonomy}:"
            for name, body in tags.items():
                for unit, entries in body.get("units", {}).items():
                    for e in entries:
                        if "end" not in e or "val" not in e or "filed" not in e:
                            continue
                        rows.append(Fact(
                            unit=unit, tag=prefix + name,
                            start=date.fromisoformat(e["start"]) if e.get("start") else None,
                            end=date.fromisoformat(e["end"]),
                            value=float(e["val"]),
                            form=str(e.get("form", "")),
                            fy=e.get("fy"), fp=e.get("fp"),
                            filed=date.fromisoformat(e["filed"]),
                        ))
        return cls(rows)

    # ---- helpers ----

    def _adjust(self, field: str, fact: Fact, as_of: date, splits: pd.Series | None,
                split_basis: date | None = None) -> float:
        """Put a per-share / share-count fact on the split basis of `split_basis`
        (default: `as_of`), i.e. apply every split after its filing up to that date."""
        basis = as_of if split_basis is None else split_basis
        if field in PER_SHARE_FIELDS:
            return fact.value / _split_factor(splits, fact.filed, basis)
        if field in SHARE_COUNT_FIELDS:
            return fact.value * _split_factor(splits, fact.filed, basis)
        return fact.value

    def _annual_facts(self, tag: str, as_of: date, unit: str) -> dict[date, Fact]:
        """Latest-filed visible 10-K value per fiscal period end."""
        best: dict[date, Fact] = {}
        for f in self._by_tag.get(tag, ()):
            if f.unit != unit or f.filed >= as_of or not f.form.startswith("10-K"):
                continue
            if f.start is not None and not ANNUAL_DAYS[0] <= (f.end - f.start).days <= ANNUAL_DAYS[1]:
                continue
            cur = best.get(f.end)
            if cur is None or f.filed >= cur.filed:
                best[f.end] = f
        return best

    def _annual_merged(self, field: str, as_of: date) -> dict[date, Fact]:
        """Per fiscal period end, the visible annual fact of the highest-priority tag."""
        merged: dict[date, Fact] = {}
        for tag in TAGS[field]:
            for end, fact in self._annual_facts(tag, as_of, unit_for(field)).items():
                merged.setdefault(end, fact)
        return merged

    def _annual_points(self, field: str, as_of: date, splits: pd.Series | None = None,
                       split_basis: date | None = None) -> list[tuple[date, float]]:
        merged = self._annual_merged(field, as_of)
        return [(end, self._adjust(field, merged[end], as_of, splits, split_basis))
                for end in sorted(merged)]

    def _latest_instant(self, tag: str, as_of: date, unit: str) -> Fact | None:
        best: Fact | None = None
        for f in self._by_tag.get(tag, ()):
            if (f.unit == unit and f.start is None and f.filed < as_of
                    and f.form.startswith(("10-K", "10-Q"))):
                if best is None or (f.end, f.filed) > (best.end, best.filed):
                    best = f
        return best

    def instant_tag(self, tag: str, as_of: date) -> float | None:
        """Latest visible balance-sheet value (USD) of one specific tag."""
        best = self._latest_instant(tag, as_of, USD)
        return None if best is None else best.value

    # ---- public queries ----

    def annual(self, field: str, as_of: date, splits: pd.Series | None = None,
               split_basis: date | None = None) -> list[float]:
        """Annual (10-K) values visible on `as_of`, oldest -> newest, at most 6."""
        pts = self._annual_points(field, as_of, splits, split_basis)
        return [v for _, v in pts[-MAX_ANNUAL_POINTS:]]

    def instant(self, field: str, as_of: date, splits: pd.Series | None = None,
                split_basis: date | None = None) -> float | None:
        """Latest visible point-in-time value; the tag with the newest period end wins,
        ties go to the higher-priority tag."""
        best: Fact | None = None
        for tag in TAGS[field]:
            f = self._latest_instant(tag, as_of, unit_for(field))
            if f is not None and (best is None or f.end > best.end):
                best = f
        return None if best is None else self._adjust(field, best, as_of, splits, split_basis)

    def shares_outstanding(self, as_of: date, splits: pd.Series | None = None,
                           split_basis: date | None = None) -> float | None:
        """Latest visible diluted weighted-average share count (total across classes, 10-K or
        10-Q); else the cover-page counts of the latest filing, summed over share classes."""
        wavg_tag, dei_tag = TAGS["shares"]
        best: Fact | None = None
        for f in self._by_tag.get(wavg_tag, ()):
            if (f.unit == SHARES and f.start is not None and f.filed < as_of
                    and f.form.startswith(("10-K", "10-Q"))):
                if best is None or (f.end, f.start, f.filed) > (best.end, best.start, best.filed):
                    best = f
        if best is not None:
            return self._adjust("shares", best, as_of, splits, split_basis)
        cover = [f for f in self._by_tag.get(dei_tag, ())
                 if f.unit == SHARES and f.start is None and f.filed < as_of
                 and f.form.startswith(("10-K", "10-Q"))]
        if not cover:
            return None
        end, filed = max((f.end, f.filed) for f in cover)
        return sum(self._adjust("shares", f, as_of, splits, split_basis)
                   for f in cover if f.end == end and f.filed == filed)

    def ttm(self, field: str, as_of: date, splits: pd.Series | None = None,
            split_basis: date | None = None) -> float | None:
        """Latest 10-K + current-year 10-Q YTD - prior-year same-period YTD; the latest
        annual value when no newer 10-Q (with its prior-year comparative) is visible."""
        merged = self._annual_merged(field, as_of)
        if not merged:
            return None
        fa = merged[max(merged)]
        base = self._adjust(field, fa, as_of, splits, split_basis)
        unit = unit_for(field)
        ytd = self._latest_ytd(fa.tag, fa.end, as_of, unit)
        prior = self._prior_ytd(fa.tag, ytd, as_of, unit) if ytd is not None else None
        if ytd is None or prior is None:
            return base
        return (base + self._adjust(field, ytd, as_of, splits, split_basis)
                - self._adjust(field, prior, as_of, splits, split_basis))

    def _latest_ytd(self, tag: str, annual_end: date, as_of: date, unit: str) -> Fact | None:
        best: Fact | None = None
        for f in self._by_tag.get(tag, ()):
            if f.unit != unit or f.start is None or f.filed >= as_of or not f.form.startswith("10-Q"):
                continue
            if not 0 <= (f.start - annual_end).days <= YTD_START_SLACK_DAYS:
                continue
            if not YTD_DAYS[0] <= (f.end - f.start).days <= YTD_DAYS[1]:
                continue
            if best is None or (f.end, f.filed) > (best.end, best.filed):
                best = f
        return best

    def _prior_ytd(self, tag: str, cur: Fact, as_of: date, unit: str) -> Fact | None:
        best: Fact | None = None
        best_key: tuple[int, date] | None = None
        for f in self._by_tag.get(tag, ()):
            if f.unit != unit or f.start is None or f.filed >= as_of or not f.form.startswith("10-Q"):
                continue
            d_start = abs((cur.start - f.start).days - DAYS_PER_YEAR)
            d_end = abs((cur.end - f.end).days - DAYS_PER_YEAR)
            if d_start > PRIOR_YEAR_SLACK_DAYS or d_end > PRIOR_YEAR_SLACK_DAYS:
                continue
            key = (-d_end, f.filed)  # closest period, then latest filing
            if best_key is None or key > best_key:
                best, best_key = f, key
        return best


def _total_debt(facts: FactTable, as_of: date) -> float:
    """LongTermDebt, else noncurrent + current, else DebtCurrent: whichever option has the
    newest balance-sheet date (ties to the earlier option). Noncurrent and current parts
    are only combined when they share that date."""
    options: list[tuple[date, float]] = []
    lt = facts._latest_instant("LongTermDebt", as_of, USD)
    if lt is not None:
        options.append((lt.end, lt.value))
    parts = [f for f in (facts._latest_instant("LongTermDebtNoncurrent", as_of, USD),
                         facts._latest_instant("LongTermDebtCurrent", as_of, USD)) if f is not None]
    if parts:
        end = max(f.end for f in parts)
        options.append((end, sum(f.value for f in parts if f.end == end)))
    dc = facts._latest_instant("DebtCurrent", as_of, USD)
    if dc is not None:
        options.append((dc.end, dc.value))
    best: tuple[date, float] | None = None
    for opt in options:
        if best is None or opt[0] > best[0]:
            best = opt
    return 0.0 if best is None else best[1]


def _tax_rate(facts: FactTable, as_of: date) -> float | None:
    tax = dict(facts._annual_points("tax", as_of))
    pretax = dict(facts._annual_points("pretax", as_of))
    common = sorted(set(tax) & set(pretax))
    if not common:
        return None
    end = common[-1]
    return tax[end] / pretax[end] if pretax[end] > 0 else None


def build_snapshot(ticker: str, as_of: date, facts: FactTable, sic: int | None,
                   price: float, beta: float, rf: float, aaa: float,
                   splits: pd.Series, extras: dict,
                   split_basis: date | None = None) -> CompanySnapshot | None:
    """Snapshot of `ticker` as known on `as_of`. None for REITs, for fewer than three
    annual revenue values, or when no share count can be found.

    Per-share facts and share counts are put on the split basis of `split_basis`
    (default `as_of`); it must match the basis of `price`. Prices that are back-adjusted
    for every split up to today (yfinance) need `split_basis=SPLIT_BASIS_TODAY`."""
    if is_reit(sic):
        return None
    revenue_pts = facts._annual_points("revenue", as_of)[-MAX_ANNUAL_POINTS:]
    if len(revenue_pts) < MIN_REVENUE_YEARS:
        return None
    revenue = tuple(v for _, v in revenue_pts)

    shares = extras.get("shares")
    if shares is None:
        shares = facts.shares_outstanding(as_of, splits, split_basis)
    if shares is None or shares <= 0:
        return None

    def series(field: str) -> tuple[float, ...]:
        return tuple(facts.annual(field, as_of, splits, split_basis))

    interest = dict(facts._annual_points("interest_expense", as_of))
    ebit_ttm = facts.ttm("ebit", as_of)
    da_ttm = facts.ttm("da", as_of)

    return CompanySnapshot(
        ticker=ticker, as_of=as_of,
        sector=sector_for_sic(sic) if sic is not None else "Unknown",
        industry=industry_for_sic(sic) if sic is not None else "Unknown",
        sic=sic, price=price, shares=float(shares),
        total_debt=_total_debt(facts, as_of),
        cash=facts.instant("cash", as_of) or 0.0,
        beta=beta, rf=rf, aaa_yield=aaa,
        tax_rate=_tax_rate(facts, as_of),
        revenue=revenue,
        cfo=series("cfo"),
        capex=tuple(abs(v) for v in series("capex")),
        ebit=series("ebit"), da=series("da"), net_income=series("net_income"),
        interest_expense=tuple(interest.get(end, 0.0) for end, _ in revenue_pts),
        eps=series("eps"), book_value=series("book_value"), dps=series("dps"),
        ttm_eps=facts.ttm("eps", as_of, splits, split_basis),
        ttm_revenue=facts.ttm("revenue", as_of),
        ttm_ebitda=None if ebit_ttm is None or da_ttm is None else ebit_ttm + da_ttm,
        forward_eps=extras.get("forward_eps"),
        analyst_target=extras.get("analyst_target"),
        revenue_growth_yoy=revenue[-1] / revenue[-2] - 1 if revenue[-2] else None,
    )
