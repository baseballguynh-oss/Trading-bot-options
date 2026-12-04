from collections import defaultdict
from collections.abc import Iterable
from statistics import median

import numpy as np

from valbot.config import ValuationConfig
from valbot.valuation.base import ModelResult
from valbot.valuation.growth import eps_cagr_3y
from valbot.valuation.inputs import CompanySnapshot

FAMILY = "comps"
MULTIPLES = ("pe", "fwd_pe", "ev_ebitda", "ps", "pb", "peg")
TRIM_LOW, TRIM_HIGH = 1, 99
MIN_FOR_TRIM = 3


def _ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0:
        return None
    return num / den


def _peg_denominator(snap: CompanySnapshot) -> float | None:
    g = eps_cagr_3y(snap)
    return g * 100.0 if g is not None and g > 0 else None


def company_multiples(snap: CompanySnapshot) -> dict[str, float | None]:
    ev = snap.market_cap + snap.total_debt - snap.cash
    pe = _ratio(snap.price, snap.ttm_eps)
    return {
        "pe": pe,
        "fwd_pe": _ratio(snap.price, snap.forward_eps),
        "ev_ebitda": _ratio(ev, snap.ttm_ebitda),
        "ps": _ratio(snap.market_cap, snap.ttm_revenue),
        "pb": _ratio(snap.price, snap.bvps),
        "peg": _ratio(pe, _peg_denominator(snap)),
    }


def _trimmed_median(values: list[float | None]) -> float | None:
    pos = [v for v in values if v is not None and v > 0]
    if not pos:
        return None
    if len(pos) >= MIN_FOR_TRIM:
        lo, hi = np.percentile(pos, [TRIM_LOW, TRIM_HIGH])
        pos = [v for v in pos if lo <= v <= hi]
    return float(median(pos)) if pos else None


class PeerTable:
    def __init__(self, snaps: list[CompanySnapshot], min_peers: int):
        self._min_peers = min_peers
        self._multiples = {s.ticker: company_multiples(s) for s in snaps}
        self._by_industry: dict[str, list[str]] = defaultdict(list)
        self._by_sector: dict[str, list[str]] = defaultdict(list)
        for s in snaps:
            self._by_industry[s.industry].append(s.ticker)
            self._by_sector[s.sector].append(s.ticker)

    @classmethod
    def from_snapshots(cls, snaps: Iterable[CompanySnapshot], cfg: ValuationConfig) -> "PeerTable":
        return cls(list(snaps), cfg.comps_min_peers)

    def medians_for(self, snap: CompanySnapshot) -> tuple[dict[str, float | None], str]:
        industry = [t for t in self._by_industry.get(snap.industry, []) if t != snap.ticker]
        if len(industry) >= self._min_peers:
            peers, group = industry, f"industry:{snap.industry} ({len(industry)} peers)"
        else:
            peers = [t for t in self._by_sector.get(snap.sector, []) if t != snap.ticker]
            group = f"sector:{snap.sector} (fallback)"
        medians = {m: _trimmed_median([self._multiples[t][m] for t in peers]) for m in MULTIPLES}
        return medians, group


def _fair_value(name: str, med: float, snap: CompanySnapshot) -> tuple[float | None, str]:
    """Returns (value, reason-if-impossible)."""
    if name == "pe":
        if snap.ttm_eps is None or snap.ttm_eps <= 0:
            return None, "TTM EPS missing or <= 0"
        return med * snap.ttm_eps, ""
    if name == "fwd_pe":
        if snap.forward_eps is None or snap.forward_eps <= 0:
            return None, "forward EPS missing or <= 0"
        return med * snap.forward_eps, ""
    if name == "ev_ebitda":
        if snap.ttm_ebitda is None or snap.ttm_ebitda <= 0 or snap.shares <= 0:
            return None, "TTM EBITDA missing or <= 0"
        return (med * snap.ttm_ebitda - snap.total_debt + snap.cash) / snap.shares, ""
    if name == "ps":
        if snap.ttm_revenue is None or snap.ttm_revenue <= 0 or snap.shares <= 0:
            return None, "TTM revenue missing or <= 0"
        return med * snap.ttm_revenue / snap.shares, ""
    if name == "pb":
        bvps = snap.bvps
        if bvps is None or bvps <= 0:
            return None, "book value per share missing or <= 0"
        return med * bvps, ""
    den = _peg_denominator(snap)
    if den is None:
        return None, "3y EPS CAGR missing or <= 0"
    if snap.ttm_eps is None or snap.ttm_eps <= 0:
        return None, "TTM EPS missing or <= 0"
    return med * den * snap.ttm_eps, ""


def comparables_values(
    snap: CompanySnapshot, medians: dict[str, float | None], group: str
) -> list[ModelResult]:
    out: list[ModelResult] = []
    for name in MULTIPLES:
        model = f"{FAMILY}_{name}"
        med = medians.get(name)
        if med is None:
            out.append(ModelResult.na(
                model, FAMILY, f"{name} comps N/A: no valid peer median in {group}"))
            continue
        value, why = _fair_value(name, med, snap)
        if value is None:
            out.append(ModelResult.na(model, FAMILY, f"{name} comps N/A: {why}"))
            continue
        out.append(ModelResult.ok(
            model, FAMILY, value,
            f"{name} comps: peer median {med:.2f} ({group}) -> {value:.2f}",
            median=med, group=group,
        ))
    return out
