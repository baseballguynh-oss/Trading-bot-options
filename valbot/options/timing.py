"""Gap-close timing estimate and expiration choice (spec 9.1-9.2). Pure, no I/O."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

from valbot.options.chain import DEFAULT_MAX_HOLD_DAYS as _DEFAULT_MAX_DTE

_BUCKET_LOW = 0.40
_BUCKET_HIGH = 0.60
_EARNINGS_PAD_DAYS = 7


@dataclass(frozen=True)
class TimingEstimate:
    days: float
    base_days: float
    adjustments: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ExpiryChoice:
    expiry: date | None
    target_dte: int
    leaps: bool
    reason: str


def gap_bucket(mos: float) -> str:
    if mos < _BUCKET_LOW:
        return "25-40"
    if mos < _BUCKET_HIGH:
        return "40-60"
    return ">60"


def default_kappa(cfg) -> float:
    gap = math.log(1.0 / (1.0 - cfg.default_close_gap_mos))
    return math.log(gap / cfg.close_band) / cfg.default_close_days


def kappa_for(sector: str, mos: float, calibration: dict | None, cfg) -> tuple[float, str]:
    table = (calibration or {}).get("kappa") or {}
    bucket = gap_bucket(mos)
    for key in (f"{sector}|{bucket}", f"*|{bucket}", "*|*"):
        if key in table:
            return float(table[key]), f"calibrated {key}"
    return default_kappa(cfg), "default"


def estimate_close_days(
    price: float,
    consensus: float,
    kappa: float,
    momentum_12_1: float | None,
    rv60: float | None,
    sector_median_rv60: float | None,
    cfg,
) -> TimingEstimate:
    gap0 = math.log(consensus / price)
    if gap0 <= cfg.close_band:
        return TimingEstimate(
            0.0, 0.0, [f"gap {gap0:.3f} already within {cfg.close_band:.0%} band, T=0"]
        )
    base = math.log(gap0 / cfg.close_band) / kappa
    days = base
    adj: list[str] = []
    if momentum_12_1 is not None and momentum_12_1 != 0:
        m = cfg.mom_pos_mult if momentum_12_1 > 0 else cfg.mom_neg_mult
        days *= m
        sign = "positive" if momentum_12_1 > 0 else "negative"
        adj.append(f"{sign} 12-1 momentum x{m}")
    if rv60 is not None and sector_median_rv60 is not None and rv60 != sector_median_rv60:
        if rv60 > sector_median_rv60:
            m, side = cfg.vol_high_mult, "above"
        else:
            m, side = cfg.vol_low_mult, "below"
        days *= m
        adj.append(f"60d vol {side} sector median x{m}")
    return TimingEstimate(days, base, adj)


def choose_expiry(
    as_of: date,
    expiries: list[date],
    est: TimingEstimate,
    mos: float,
    next_earnings: date | None,
    cfg,
    dte_multiplier: float,
    max_dte: int = _DEFAULT_MAX_DTE,
) -> ExpiryChoice:
    parts = [f"T={est.days:.0f}d (base {est.base_days:.0f}d)"]
    parts.append("adjustments: " + ("; ".join(est.adjustments) or "none"))
    target = max(dte_multiplier * est.days, cfg.min_dte)
    parts.append(f"target {dte_multiplier}xT floor {cfg.min_dte} = {target:.0f}d")

    leaps = mos >= cfg.leaps_gap or est.days >= cfg.leaps_t_days
    if leaps:
        target = max(target, cfg.leaps_min_dte)
        parts.append(
            f"LEAPS rule (mos {mos:.2f} >= {cfg.leaps_gap} or T >= {cfg.leaps_t_days}d): "
            f"target >= {cfg.leaps_min_dte}d"
        )
    if next_earnings is not None and next_earnings > as_of and (next_earnings - as_of).days > target:
        target = (next_earnings - as_of).days + _EARNINGS_PAD_DAYS
        parts.append(f"earnings extension: next earnings {next_earnings}, target {target:.0f}d")
    if target > max_dte:
        target = max_dte
        parts.append(f"capped at {max_dte}d")
    target_dte = int(math.ceil(target))

    ordered = sorted(d for d in expiries if d > as_of)
    chosen = next((d for d in ordered if (d - as_of).days >= target_dte), None)
    if chosen is None and ordered and (ordered[-1] - as_of).days >= cfg.min_dte:
        chosen = ordered[-1]
        parts.append(f"no expiry >= {target_dte}d, using longest available")
    if chosen is None:
        parts.append(f"no expiry ≥ {cfg.min_dte} days")
        return ExpiryChoice(None, target_dte, leaps, "; ".join(parts))
    parts.append(f"chose {chosen} ({(chosen - as_of).days} DTE)")
    return ExpiryChoice(chosen, target_dte, leaps, "; ".join(parts))
