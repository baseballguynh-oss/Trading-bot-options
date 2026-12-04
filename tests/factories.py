"""Importable snapshot factories so tests can build variants of ACME."""
from dataclasses import replace
from datetime import date

from valbot.valuation.inputs import CompanySnapshot


def make_acme(**overrides) -> CompanySnapshot:
    snap = CompanySnapshot(
        ticker="ACME", as_of=date(2024, 12, 31), sector="Industrials",
        industry="Machinery", sic=3550, price=12.0, shares=100.0,
        total_debt=300.0, cash=100.0, beta=1.1, rf=0.04, aaa_yield=0.05,
        tax_rate=0.21,
        revenue=(800, 860, 920, 990, 1060, 1130),
        cfo=(110, 120, 130, 140, 150, 160),
        capex=(40, 42, 44, 46, 48, 50),
        ebit=(120, 130, 135, 145, 155, 165),
        da=(30, 31, 32, 33, 34, 35),
        net_income=(80, 86, 90, 97, 104, 111),
        interest_expense=(15,) * 6,
        eps=(0.80, 0.86, 0.90, 0.97, 1.04, 1.11),
        book_value=(600, 640, 680, 720, 760, 800),
        dps=(0.30, 0.32, 0.34, 0.36, 0.38, 0.40),
        ttm_eps=1.11, ttm_revenue=1130, ttm_ebitda=200,
        forward_eps=1.20, analyst_target=16.0,
    )
    return replace(snap, **overrides) if overrides else snap


def make_empty() -> CompanySnapshot:
    return CompanySnapshot(
        ticker="ACME", as_of=date(2024, 12, 31), sector="Industrials",
        industry="Machinery", sic=3550, price=12.0, shares=100.0,
        total_debt=300.0, cash=100.0, beta=1.1, rf=0.04, aaa_yield=0.05,
        tax_rate=None,
        revenue=(), cfo=(), capex=(), ebit=(), da=(), net_income=(),
        interest_expense=(), eps=(), book_value=(), dps=(),
        ttm_eps=None, ttm_revenue=None, ttm_ebitda=None,
    )
