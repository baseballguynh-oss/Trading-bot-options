"""Consensus value: profile classification, fit weights, MAD filter, confidence, trade gate."""
import math
import statistics
from dataclasses import dataclass
from typing import Literal

from valbot.config import ConsensusConfig
from valbot.valuation.base import ModelResult
from valbot.valuation.ddm import ddm_eligible
from valbot.valuation.inputs import CompanySnapshot
from valbot.valuation.registry import ValuationRun
from valbot.valuation.reverse_dcf import ReverseDcfResult

Profile = Literal["financial", "unprofitable_growth", "dividend", "standard"]

UNPROFITABLE_GROWTH_MIN = 0.15
MAD_SCALE = 0.6745

# Spec §8.1 base fit weights (0 = not used).
BASE_WEIGHTS: dict[str, dict[str, float]] = {
    "standard": {
        "dcf": 1.0, "ddm": 0.0, "residual_income": 0.8, "comps_pe": 0.6,
        "comps_fwd_pe": 0.6, "comps_ev_ebitda": 0.8, "comps_ps": 0.3,
        "comps_pb": 0.2, "comps_peg": 0.4, "graham_number": 0.5,
        "graham_growth": 0.4, "epv": 0.8,
    },
    "dividend": {
        "dcf": 1.0, "ddm": 1.0, "residual_income": 0.8, "comps_pe": 0.6,
        "comps_fwd_pe": 0.6, "comps_ev_ebitda": 0.8, "comps_ps": 0.3,
        "comps_pb": 0.2, "comps_peg": 0.4, "graham_number": 0.5,
        "graham_growth": 0.4, "epv": 0.8,
    },
    "financial": {
        "dcf": 0.0, "ddm": 1.0, "residual_income": 1.5, "comps_pe": 0.6,
        "comps_fwd_pe": 0.6, "comps_ev_ebitda": 0.0, "comps_ps": 0.0,
        "comps_pb": 1.5, "comps_peg": 0.3, "graham_number": 0.7,
        "graham_growth": 0.3, "epv": 0.0,
    },
    "unprofitable_growth": {
        "dcf": 0.5, "ddm": 0.0, "residual_income": 0.3, "comps_pe": 0.0,
        "comps_fwd_pe": 0.3, "comps_ev_ebitda": 0.5, "comps_ps": 1.5,
        "comps_pb": 0.0, "comps_peg": 0.0, "graham_number": 0.0,
        "graham_growth": 0.0, "epv": 0.0,
    },
}


@dataclass(frozen=True)
class ConsensusFailure:
    reason: str


@dataclass(frozen=True)
class Consensus:
    consensus: float
    spread_cv: float
    min_value: float
    max_value: float
    n_families: int
    confidence: float
    profile: str
    used: list[ModelResult]
    dropped: list[tuple[ModelResult, str]]
    weights: dict[str, float]
    reverse_dcf_score: float


@dataclass(frozen=True)
class GateResult:
    passed: bool
    margin_of_safety: float
    reason: str


def classify(snap: CompanySnapshot) -> Profile:
    if snap.is_financial:
        return "financial"
    if (snap.ttm_eps is not None and snap.ttm_eps < 0
            and snap.revenue_growth_yoy is not None
            and snap.revenue_growth_yoy > UNPROFITABLE_GROWTH_MIN):
        return "unprofitable_growth"
    if ddm_eligible(snap)[0]:
        return "dividend"
    return "standard"


def rdcf_score(rev: ReverseDcfResult, cfg: ConsensusConfig) -> float:
    if rev.implied_growth is None or rev.growth_input is None:
        return 0.5
    excess = rev.implied_growth - rev.growth_input
    if excess <= 0:
        return 1.0
    return max(0.0, 1.0 - excess / cfg.reverse_dcf_fade_pts)


def confidence_score(n_families: int, cv: float, rdcf: float, cfg: ConsensusConfig) -> float:
    return (cfg.w_count * min(n_families / cfg.full_count_families, 1.0)
            + cfg.w_dispersion * (1.0 - min(cv / cfg.cv_cap, 1.0))
            + cfg.w_reverse_dcf * rdcf)


def _mad_filter(
    items: list[tuple[ModelResult, float]], z_max: float
) -> tuple[list[tuple[ModelResult, float]], list[tuple[ModelResult, str]]]:
    values = [r.value for r, _ in items]
    median = statistics.median(values)
    mad = statistics.median(abs(v - median) for v in values)
    if mad == 0:
        return items, []
    kept, dropped = [], []
    for r, w in items:
        z = MAD_SCALE * abs(r.value - median) / mad
        if z > z_max:
            dropped.append((r, f"outlier: modified z={z:.1f} > {z_max}"))
        else:
            kept.append((r, w))
    return kept, dropped


def build_consensus(
    snap: CompanySnapshot,
    run: ValuationRun,
    cfg: ConsensusConfig,
    multipliers: dict[str, float],
) -> Consensus | ConsensusFailure:
    profile = classify(snap)
    base = BASE_WEIGHTS[profile]
    items: list[tuple[ModelResult, float]] = []
    for r in run.results:
        if r.value is None:
            continue
        w = base.get(r.model, 0.0) * multipliers.get(r.model, 1.0)
        if w > 0:
            items.append((r, w))
    if not items:
        return ConsensusFailure(f"no valid model with positive weight for profile {profile}")

    kept, dropped = _mad_filter(items, cfg.mad_z_max)
    total_w = sum(w for _, w in kept)
    mean = sum(r.value * w for r, w in kept) / total_w
    if mean <= 0:
        return ConsensusFailure(f"non-positive weighted consensus ({mean:.2f})")
    std = math.sqrt(sum(w * (r.value - mean) ** 2 for r, w in kept) / total_w)
    cv = std / mean
    n_fam = len({r.family for r, _ in kept})
    rdcf = rdcf_score(run.reverse, cfg)
    values = [r.value for r, _ in kept]
    return Consensus(
        consensus=mean, spread_cv=cv, min_value=min(values), max_value=max(values),
        n_families=n_fam, confidence=confidence_score(n_fam, cv, rdcf, cfg),
        profile=profile, used=[r for r, _ in kept], dropped=dropped,
        weights={r.model: w for r, w in kept}, reverse_dcf_score=rdcf,
    )


def trade_gate(price: float, c: Consensus, cfg: ConsensusConfig) -> GateResult:
    bad = [f"{name} {v} is not finite" for name, v in (("price", price),
                                                         ("consensus", c.consensus))
           if not math.isfinite(v)]
    if bad:
        return GateResult(False, math.nan, "; ".join(bad))
    mos = (c.consensus - price) / c.consensus
    fails = []
    if c.n_families < cfg.min_families:
        fails.append(f"only {c.n_families} valid model families (< {cfg.min_families} models required)")
    if c.confidence < cfg.min_confidence:
        fails.append(f"confidence {c.confidence:.2f} < {cfg.min_confidence:.2f}")
    if mos < cfg.min_margin_of_safety:
        fails.append(f"margin of safety {mos:.1%} < {cfg.min_margin_of_safety:.0%}")
    if fails:
        return GateResult(False, mos, "; ".join(fails))
    return GateResult(True, mos, f"passed: {c.n_families} families, confidence "
                                 f"{c.confidence:.2f}, margin of safety {mos:.1%}")
