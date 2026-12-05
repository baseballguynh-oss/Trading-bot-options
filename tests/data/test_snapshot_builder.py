import json
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from valbot.data.snapshot_builder import TAGS, FactTable, build_snapshot

FIXTURES = Path(__file__).parent.parent / "fixtures"
UNITS = {"EarningsPerShareDiluted": "USD/shares",
         "CommonStockDividendsPerShareDeclared": "USD/shares",
         "WeightedAverageNumberOfDilutedSharesOutstanding": "shares",
         "dei:EntityCommonStockSharesOutstanding": "shares"}


def row(end, val, filed, start=None, form="10-K"):
    d = {"end": end, "val": val, "fy": int(end[:4]), "fp": "FY", "form": form, "filed": filed}
    if start:
        d["start"] = start
    return d


def annual_row(year, val, filed=None, form="10-K"):
    return row(f"{year}-12-31", val, filed or f"{year + 1}-02-20",
               start=f"{year}-01-01", form=form)


def table(tags: dict) -> FactTable:
    us, dei = {}, {}
    for tag, rows in tags.items():
        target, name = (dei, tag[4:]) if tag.startswith("dei:") else (us, tag)
        target[name] = {"units": {UNITS.get(tag, "USD"): rows}}
    return FactTable.from_companyfacts({"facts": {"us-gaap": us, "dei": dei}})


def test_fact_invisible_before_filed():
    t = table({"Revenues": [annual_row(2015, 100.0, filed="2016-02-20")]})
    assert t.annual("revenue", date(2016, 2, 20)) == []
    assert t.annual("revenue", date(2016, 2, 21)) == [100.0]


def test_restatement_applies_after_its_filing():
    t = table({"Revenues": [annual_row(2015, 100.0, filed="2016-02-20"),
                            annual_row(2015, 90.0, filed="2017-02-20")]})
    assert t.annual("revenue", date(2016, 6, 1)) == [100.0]
    assert t.annual("revenue", date(2017, 6, 1)) == [90.0]


def test_tag_fallback():
    t = table({"SalesRevenueNet": [annual_row(2015, 55.0)]})
    assert t.annual("revenue", date(2017, 1, 1)) == [55.0]


def test_annual_series_merges_across_tags_by_period():
    t = table({"Revenues": [annual_row(y, 100.0 + y - 2015) for y in (2015, 2016, 2017)],
               "RevenueFromContractWithCustomerExcludingAssessedTax":
                   [annual_row(y, 200.0 + y - 2018) for y in (2018, 2019, 2020, 2021)]})
    assert t.annual("revenue", date(2022, 6, 1)) == [101.0, 102.0, 200.0, 201.0, 202.0, 203.0]  # last six of seven periods
    # on a period both cover, the higher-priority tag wins
    t2 = table({"Revenues": [annual_row(2018, 1.0)],
                "SalesRevenueNet": [annual_row(2018, 2.0), annual_row(2019, 3.0)]})
    assert t2.annual("revenue", date(2021, 1, 1)) == [1.0, 3.0]


def test_ttm_uses_newest_period_across_tags():
    t = table({"Revenues": [annual_row(2017, 103.0)],
               "RevenueFromContractWithCustomerExcludingAssessedTax": [
                   annual_row(2021, 500.0),
                   row("2022-03-31", 130.0, "2022-05-05", start="2022-01-01", form="10-Q"),
                   row("2021-03-31", 120.0, "2022-05-05", start="2021-01-01", form="10-Q")]})
    assert t.ttm("revenue", date(2022, 6, 1)) == 500.0 + 130.0 - 120.0


def test_instant_picks_newest_period_across_tags():
    t = table({"LongTermDebt": [row("2016-12-31", 5.0, "2017-02-20")],
               "LongTermDebtNoncurrent": [row("2021-12-31", 500.0, "2022-02-20")]})
    assert build(_debt_base(t), as_of=date(2022, 6, 1)).total_debt == 500.0


def _debt_base(t):
    rev = [annual_row(y, 100.0 + y) for y in (2019, 2020, 2021)]
    cover = [row("2022-01-31", 10.0, "2022-02-20")]
    return table({"Revenues": rev, "dei:EntityCommonStockSharesOutstanding": cover,
                  **{k: v for k, v in _tags_of(t).items()}})


def _tags_of(t):
    out = {}
    for f in t.rows:
        r = row(f.end.isoformat(), f.value, f.filed.isoformat(), form=f.form)
        out.setdefault(f.tag, []).append(r)
    return out


def test_total_debt_parts_must_share_an_end_date():
    t = table({"LongTermDebtNoncurrent": [row("2021-12-31", 40.0, "2022-02-20")],
               "LongTermDebtCurrent": [row("2020-12-31", 7.0, "2021-02-20")]})
    assert build(_debt_base(t), as_of=date(2022, 6, 1)).total_debt == 40.0


def test_units_are_not_mixed():
    t = FactTable.from_companyfacts({"facts": {"us-gaap": {"EarningsPerShareDiluted": {"units": {
        "USD/shares": [annual_row(2020, 0.9)],
        "EUR/shares": [annual_row(2020, 7.0, filed="2021-03-01")]}}}}})
    assert t.annual("eps", date(2022, 1, 1)) == [0.9]
    t = FactTable.from_companyfacts({"facts": {"us-gaap": {"Revenues": {"units": {
        "USD": [annual_row(2020, 5.0)], "EUR": [annual_row(2020, 9.0, filed="2021-03-01")]}}}}})
    assert t.annual("revenue", date(2022, 1, 1)) == [5.0]


def test_multi_class_cover_shares_are_summed():
    t = table({"dei:EntityCommonStockSharesOutstanding": [
        row("2021-07-25", 300.0, "2021-08-05"), row("2021-07-25", 50.0, "2021-08-05"),
        row("2021-01-25", 999.0, "2021-02-05")]})
    assert t.shares_outstanding(date(2021, 9, 1)) == 350.0


def test_weighted_average_preferred_over_cover_page():
    t = table({"WeightedAverageNumberOfDilutedSharesOutstanding": [
                   row("2021-06-30", 400.0, "2021-08-05", start="2021-04-01", form="10-Q")],
               "dei:EntityCommonStockSharesOutstanding": [row("2021-07-25", 300.0, "2021-08-05")]})
    assert t.shares_outstanding(date(2021, 9, 1)) == 400.0


def test_annual_only_takes_10k_with_annual_duration():
    t = table({"Revenues": [
        annual_row(2015, 100.0),
        row("2016-06-30", 40.0, "2016-08-01", start="2016-01-01", form="10-Q"),
        row("2016-12-31", 25.0, "2017-02-20", start="2016-10-01"),  # quarter in 10-K
        annual_row(2016, 120.0),
    ]})
    assert t.annual("revenue", date(2018, 1, 1)) == [100.0, 120.0]


def test_annual_returns_up_to_six_oldest_first():
    t = table({"Revenues": [annual_row(y, float(y)) for y in range(2012, 2021)]})
    assert t.annual("revenue", date(2022, 1, 1)) == [float(y) for y in range(2015, 2021)]


def test_ttm_from_quarters():
    t = table({"Revenues": [
        annual_row(2020, 1000.0),
        row("2021-06-30", 520.0, "2021-08-05", start="2021-01-01", form="10-Q"),
        row("2021-06-30", 260.0, "2021-08-05", start="2021-04-01", form="10-Q"),
        row("2020-06-30", 480.0, "2021-08-05", start="2020-01-01", form="10-Q"),
        row("2021-03-31", 250.0, "2021-05-05", start="2021-01-01", form="10-Q"),
        row("2020-03-31", 230.0, "2021-05-05", start="2020-01-01", form="10-Q"),
    ]})
    assert t.ttm("revenue", date(2021, 9, 1)) == 1000.0 + 520.0 - 480.0
    # between the two 10-Qs only Q1 is visible
    assert t.ttm("revenue", date(2021, 6, 1)) == 1000.0 + 250.0 - 230.0
    # before any 10-Q: latest annual
    assert t.ttm("revenue", date(2021, 4, 1)) == 1000.0


def test_ttm_falls_back_to_annual_without_prior_year_comparative():
    t = table({"Revenues": [
        annual_row(2020, 1000.0),
        row("2021-03-31", 250.0, "2021-05-05", start="2021-01-01", form="10-Q")]})
    assert t.ttm("revenue", date(2021, 9, 1)) == 1000.0


def test_ttm_none_when_no_data():
    assert table({}).ttm("revenue", date(2021, 9, 1)) is None


def test_instant_uses_latest_visible_balance():
    t = table({"CashAndCashEquivalentsAtCarryingValue": [
        row("2020-12-31", 10.0, "2021-02-20"),
        row("2021-03-31", 15.0, "2021-05-05", form="10-Q")]})
    assert t.instant("cash", date(2021, 4, 1)) == 10.0
    assert t.instant("cash", date(2021, 6, 1)) == 15.0
    assert t.instant("cash", date(2020, 1, 1)) is None


SPLIT = pd.Series([4.0], index=[pd.Timestamp("2020-08-31")])


def test_per_share_facts_split_adjusted():
    t = table({"EarningsPerShareDiluted": [annual_row(2019, 4.00, filed="2020-02-20")]})
    assert t.annual("eps", date(2021, 1, 1), splits=SPLIT) == [1.0]
    # not adjusted without the split, or before it happened
    assert t.annual("eps", date(2021, 1, 1)) == [4.0]
    assert t.annual("eps", date(2020, 6, 1), splits=SPLIT) == [4.0]


def test_already_adjusted_restatement_is_not_adjusted_twice():
    t = table({"EarningsPerShareDiluted": [
        annual_row(2019, 4.00, filed="2020-02-20"),
        annual_row(2019, 1.00, filed="2021-02-20")]})  # comparative in post-split 10-K
    assert t.annual("eps", date(2021, 6, 1), splits=SPLIT) == [1.0]


def test_cumulative_splits_and_share_counts():
    splits = pd.Series([2.0, 3.0], index=[pd.Timestamp("2020-08-31"), pd.Timestamp("2021-03-01")])
    t = table({
        "EarningsPerShareDiluted": [annual_row(2019, 6.0, filed="2020-02-20")],
        "dei:EntityCommonStockSharesOutstanding": [row("2020-02-10", 100.0, "2020-02-20")],
    })
    assert t.annual("eps", date(2021, 6, 1), splits=splits) == [1.0]
    assert t.shares_outstanding(date(2021, 6, 1), splits=splits) == 600.0
    assert t.shares_outstanding(date(2021, 1, 1), splits=splits) == 200.0  # 2nd split not yet


def test_ttm_eps_split_adjusted_across_filings():
    t = table({"EarningsPerShareDiluted": [
        annual_row(2020, 8.0, filed="2021-02-20"),
        row("2021-03-31", 1.0, "2021-05-05", start="2021-01-01", form="10-Q"),
        row("2020-03-31", 1.6, "2021-05-05", start="2020-01-01", form="10-Q")]})
    sp = pd.Series([2.0], index=[pd.Timestamp("2021-04-01")])
    # annual (filed before split) halves; both quarters filed after, untouched
    assert t.ttm("eps", date(2021, 6, 1), splits=sp) == pytest.approx(4.0 + 1.0 - 1.6)


# ---- build_snapshot ----

def sample_facts() -> FactTable:
    return FactTable.from_companyfacts(json.loads((FIXTURES / "companyfacts_sample.json").read_text()))


def build(facts=None, as_of=date(2021, 9, 1), **kw):
    args = dict(ticker="ACME", as_of=as_of, facts=facts or sample_facts(), sic=3571,
                price=50.0, beta=1.1, rf=0.04, aaa=0.05,
                splits=pd.Series(dtype=float), extras={})
    args.update(kw)
    return build_snapshot(**args)


def test_build_snapshot_from_fixture():
    s = build()
    assert s.ticker == "ACME" and s.sic == 3571
    assert s.sector == "Information Technology"
    assert s.industry == "Computer and Office Equipment"
    assert s.revenue == (800.0, 860.0, 920.0, 990.0, 1060.0, 1130.0)
    assert s.capex == (40.0, 42.0, 44.0, 46.0, 48.0, 50.0)  # positive
    assert s.cfo[-1] == 160.0 and s.ebit[-1] == 165.0 and s.da[-1] == 35.0
    assert s.net_income[-1] == 111.0 and s.eps[-1] == 1.11 and s.dps[-1] == 0.40
    assert s.book_value[-1] == 800.0
    assert s.interest_expense == (15.0,) * 6
    assert s.revenue_growth_yoy == pytest.approx(1130 / 1060 - 1)  # R1
    assert s.tax_rate == pytest.approx(30.0 / 141.0)
    # latest balance sheet is the Q2 2021 10-Q
    assert s.cash == 120.0 and s.total_debt == 310.0
    assert s.shares == 100.0  # dei cover-page count
    assert s.ttm_revenue == pytest.approx(1130 + 600 - 560)
    assert s.ttm_eps == pytest.approx(1.11 + 0.60 - 0.55)
    assert s.ttm_ebitda == pytest.approx((165 + 90 - 80) + (35 + 18 - 17))
    assert s.price == 50.0 and s.beta == 1.1 and s.rf == 0.04 and s.aaa_yield == 0.05


def test_build_snapshot_is_point_in_time():
    s = build(as_of=date(2019, 1, 1), extras={"shares": 100.0})  # FY2018 10-K (filed 2019-02-20) not yet visible
    assert s.revenue == (800.0, 860.0, 920.0)
    assert s.revenue_growth_yoy == pytest.approx(920 / 860 - 1)
    assert s.ttm_revenue == 920.0


def test_none_with_fewer_than_three_revenue_years():
    assert build(as_of=date(2018, 1, 1), extras={"shares": 100.0}) is None  # only FY2015, FY2016 visible


def test_none_for_reit():
    assert build(sic=6798) is None


def test_extras_override_and_forward_fields():
    s = build(extras={"shares": 250.0, "forward_eps": 1.5, "analyst_target": 70.0})
    assert s.shares == 250.0 and s.forward_eps == 1.5 and s.analyst_target == 70.0


def test_shares_fall_back_to_diluted_weighted_average():
    t = table({"Revenues": [annual_row(y, 100.0 + y) for y in (2018, 2019, 2020)],
               "WeightedAverageNumberOfDilutedSharesOutstanding": [
                   annual_row(2019, 70.0), annual_row(2020, 80.0)]})
    assert build(t).shares == 80.0


def test_none_without_any_share_count():
    t = table({"Revenues": [annual_row(y, 100.0 + y) for y in (2018, 2019, 2020)]})
    assert build(t) is None


def _base(**extra):
    tags = {"Revenues": [annual_row(y, 100.0 + y) for y in (2018, 2019, 2020)],
            "dei:EntityCommonStockSharesOutstanding": [row("2021-01-31", 10.0, "2021-02-20")]}
    tags.update(extra)
    return table(tags)


def test_missing_optional_series_are_empty_or_zero():
    s = build(_base())
    assert s.interest_expense == (0.0, 0.0, 0.0)
    assert s.cash == 0.0 and s.total_debt == 0.0
    assert s.tax_rate is None
    assert s.ttm_eps is None and s.ttm_ebitda is None
    assert s.cfo == () and s.eps == ()


def test_interest_expense_aligned_to_revenue_years():
    s = build(_base(InterestExpense=[annual_row(2019, 5.0)]))
    assert s.interest_expense == (0.0, 5.0, 0.0)


def test_capex_is_positive():
    s = build(_base(PaymentsToAcquirePropertyPlantAndEquipment=[annual_row(2020, -7.0)]))
    assert s.capex == (7.0,)


def test_total_debt_fallbacks():
    inst = lambda v: [row("2020-12-31", v, "2021-02-20")]
    assert build(_base(LongTermDebt=inst(50.0), DebtCurrent=inst(9.0))).total_debt == 50.0
    both = build(_base(LongTermDebtNoncurrent=inst(40.0), LongTermDebtCurrent=inst(5.0)))
    assert both.total_debt == 45.0
    assert build(_base(LongTermDebtNoncurrent=inst(40.0))).total_debt == 40.0
    assert build(_base(LongTermDebtCurrent=inst(5.0))).total_debt == 5.0
    assert build(_base(DebtCurrent=inst(9.0))).total_debt == 9.0


def test_tax_rate_none_when_pretax_not_positive():
    tags = dict(IncomeTaxExpenseBenefit=[annual_row(2020, 3.0)],
                IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest=[annual_row(2020, -10.0)])
    assert build(_base(**tags)).tax_rate is None


def test_snapshot_eps_split_adjusted_end_to_end():
    t = _base(EarningsPerShareDiluted=[annual_row(2019, 4.0, filed="2020-02-20")],
              CommonStockDividendsPerShareDeclared=[annual_row(2019, 2.0, filed="2020-02-20")])
    s = build(t, as_of=date(2021, 3, 1), splits=SPLIT)
    assert s.eps == (1.0,) and s.dps == (0.5,)


def test_tags_primary_entries():
    assert TAGS["revenue"][0] == "Revenues"
    assert TAGS["shares"][1] == "dei:EntityCommonStockSharesOutstanding"


# ---- split basis (R12) ----

def test_split_basis_default_is_as_of():
    t = table({"EarningsPerShareDiluted": [annual_row(2015, 4.0, filed="2016-02-20")]})
    sp = pd.Series([4.0], index=[pd.Timestamp("2017-06-01")])   # split after as_of
    assert t.annual("eps", date(2017, 1, 1), splits=sp) == [4.0]


def test_split_basis_applies_splits_after_as_of():
    t = table({"EarningsPerShareDiluted": [annual_row(2015, 4.0, filed="2016-02-20")],
               "WeightedAverageNumberOfDilutedSharesOutstanding": [annual_row(2015, 100.0, filed="2016-02-20")]})
    sp = pd.Series([4.0], index=[pd.Timestamp("2017-06-01")])
    assert t.annual("eps", date(2017, 1, 1), splits=sp, split_basis=date.max) == [1.0]
    assert t.ttm("eps", date(2017, 1, 1), splits=sp, split_basis=date.max) == 1.0
    assert t.shares_outstanding(date(2017, 1, 1), splits=sp, split_basis=date.max) == 400.0
    # a split before the fact was filed is already in the reported figure
    early = pd.Series([4.0], index=[pd.Timestamp("2016-01-01")])
    assert t.annual("eps", date(2017, 1, 1), splits=early, split_basis=date.max) == [4.0]


def test_build_snapshot_split_basis():
    sp = pd.Series([4.0], index=[pd.Timestamp("2022-06-01")])
    base = build()
    today = build(splits=sp, split_basis=date.max)
    assert today.eps[-1] == pytest.approx(base.eps[-1] / 4)
    assert today.ttm_eps == pytest.approx(base.ttm_eps / 4)
    assert today.shares == pytest.approx(base.shares * 4)
    assert build(splits=sp) == base   # default basis = as_of: later split ignored
