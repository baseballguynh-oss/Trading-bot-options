"""Strike selection by Monte Carlo expected value of the option position."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from valbot.options.chain import OptionChain, OptionQuote
from valbot.options.pricing import bs_call

_ITM_FALLBACK_PCT = 0.075  # fallback depth when no strike has delta in the ITM band
_DT = 1 / 365


@dataclass(frozen=True)
class StrikeEval:
    label: str
    strike: float
    ev: float | None
    p_hit_consensus: float | None
    entry_cost: float
    exit_mean: float | None
    reason: str


@dataclass(frozen=True)
class StrikeChoice:
    quote: OptionQuote | None
    evals: list[StrikeEval] = field(default_factory=list)
    reason: str = ""


def candidate_strikes(
    chain: OptionChain, expiry: date, spot: float, consensus: float, cfg
) -> dict[str, OptionQuote]:
    """Candidate quotes keyed by label; duplicate strikes keep the first label."""
    qs = chain.for_expiry(expiry)
    if not qs:
        return {}
    cands: list[tuple[str, OptionQuote]] = [("atm", chain.nearest_strike(expiry, spot))]

    mid_delta = (cfg.itm_delta_lo + cfg.itm_delta_hi) / 2
    in_band = [
        q for q in qs
        if q.contract.strike < spot and q.delta is not None
        and cfg.itm_delta_lo <= q.delta <= cfg.itm_delta_hi
    ]
    if in_band:
        itm = min(in_band, key=lambda q: (abs(q.delta - mid_delta), q.contract.strike))
    else:
        itm = chain.nearest_strike(expiry, spot * (1 - _ITM_FALLBACK_PCT))
    cands.append(("itm", itm))
    cands.append(("consensus", chain.nearest_strike(expiry, consensus)))

    out: dict[str, OptionQuote] = {}
    seen: set[float] = set()
    for label, q in cands:
        if q.contract.strike in seen:
            continue
        seen.add(q.contract.strike)
        out[label] = q
    return out


def _skipped(label: str, quote: OptionQuote, why: str) -> StrikeEval:
    return StrikeEval(
        label, quote.contract.strike, None, None, float(quote.ask), None,
        f"{label} K={quote.contract.strike:g} skipped: {why}",
    )


def simulate_ev(
    quote: OptionQuote, spot: float, consensus: float, kappa: float, confidence: float,
    r: float, as_of: date, cfg_options, cfg_exits, rng: np.random.Generator,
    label: str = "",
) -> StrikeEval:
    strike = quote.contract.strike
    sigma = quote.iv
    if sigma is None or not math.isfinite(sigma) or sigma <= 0:
        return _skipped(label, quote, f"invalid iv {sigma}")
    if not math.isfinite(quote.ask) or quote.ask <= 0:
        return _skipped(label, quote, f"invalid ask {quote.ask}")
    days = (quote.contract.expiry - as_of).days
    if days <= 0:
        return _skipped(label, quote, "expired")

    n = cfg_options.mc_paths
    entry = float(quote.ask)
    half = (quote.ask - quote.bid) / 2
    revert = rng.random(n) < confidence
    x = np.full(n, math.log(spot))
    xc = math.log(consensus)
    drift_fixed = -0.5 * sigma**2 * _DT
    vol_step = sigma * math.sqrt(_DT)

    alive = np.ones(n, dtype=bool)
    proceeds = np.zeros(n)
    hit = np.zeros(n, dtype=bool)
    for d in range(1, days + 1):
        idx = np.flatnonzero(alive)
        if idx.size == 0:
            break
        z = rng.standard_normal(idx.size)
        xi = x[idx]
        xi = xi + np.where(revert[idx], kappa * (xc - xi), 0.0) + drift_fixed + vol_step * z
        x[idx] = xi
        s = np.exp(xi)
        t_rem = days - d
        v = np.asarray(bs_call(s, strike, t_rem / 365, r, sigma))
        target = s >= consensus
        stop = ~target & (v <= cfg_exits.premium_stop * entry)
        if t_rem <= cfg_exits.roll_dte:
            roll = ~target & ~stop
        else:
            roll = np.zeros(idx.size, dtype=bool)
        exits = target | stop | roll
        # expiry (reached only if roll_dte < 0): intrinsic at expiry
        if t_rem == 0:
            exits = np.ones(idx.size, dtype=bool)
            v = np.where(target | stop | roll, v, np.maximum(s - strike, 0.0))
        done = idx[exits]
        proceeds[done] = np.maximum(v[exits] - half, 0.0)
        hit[done] = target[exits]
        alive[done] = False

    exit_mean = float(proceeds.mean())
    ev = exit_mean / entry - 1
    p_hit = float(hit.mean())
    return StrikeEval(
        label, strike, ev, p_hit, entry, exit_mean,
        f"{label} K={strike:g} EV={ev:+.2f} p_hit={p_hit:.2f} "
        f"entry={entry:.2f} spread={quote.ask - quote.bid:.2f}",
    )


def choose_strike(
    chain: OptionChain, expiry: date, spot: float, consensus: float, kappa: float,
    confidence: float, r: float, as_of: date, cfg_options, cfg_exits,
    rng: np.random.Generator,
) -> StrikeChoice:
    cands = candidate_strikes(chain, expiry, spot, consensus, cfg_options)
    evals: list[StrikeEval] = []
    quotes: dict[str, OptionQuote] = {}
    for label, q in cands.items():
        evals.append(simulate_ev(
            q, spot, consensus, kappa, confidence, r, as_of, cfg_options, cfg_exits, rng,
            label=label,
        ))
        quotes[label] = q
    listing = "; ".join(e.reason for e in evals) or "no candidates"
    valid = [e for e in evals if e.ev is not None]
    if not valid:
        return StrikeChoice(None, evals, f"no tradable strike: {listing}")
    best = max(valid, key=lambda e: e.ev)
    if best.ev < cfg_options.min_ev:
        return StrikeChoice(
            None, evals,
            f"no strike: best EV {best.ev:+.2f} < min_ev {cfg_options.min_ev:.2f}; {listing}",
        )
    return StrikeChoice(
        quotes[best.label], evals,
        f"chose {best.label} K={best.strike:g} (EV {best.ev:+.2f} >= min_ev "
        f"{cfg_options.min_ev:.2f}); {listing}",
    )
