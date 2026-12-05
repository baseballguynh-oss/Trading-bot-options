"""Option chain model and synthetic (Black-Scholes) chain builder."""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np

from valbot.options.pricing import bs_call, bs_delta

DEFAULT_MAX_HOLD_DAYS = 548   # config exits.max_hold_days (tests guard the match)
LEAPS_EXTRA_DAYS = 365         # one more year of expiries: the next January LEAPS


def expiry_horizon_days(max_hold_days: int) -> int:
    """Longest DTE an offered expiry may have: choose_expiry caps its target at
    max_hold_days and takes the first expiry on or after it (often the next January
    LEAPS), so chains, synthetic and live alike, reach one LEAPS year further."""
    return max_hold_days + LEAPS_EXTRA_DAYS


_HORIZON_DAYS = expiry_horizon_days(DEFAULT_MAX_HOLD_DAYS)
_MONTHLY_COUNT = 6
_JANUARY_YEARS = 3
_MIN_BID = 0.01
_SYNTHETIC_OPEN_INTEREST = 1000
_SYNTHETIC_VOLUME = 100


@dataclass(frozen=True)
class OptionContract:
    underlying: str
    expiry: date
    strike: float
    right: str = "C"

    @property
    def symbol(self) -> str:
        return (
            f"{self.underlying}{self.expiry:%y%m%d}{self.right}"
            f"{int(round(self.strike * 1000)):08d}"
        )


@dataclass(frozen=True)
class OptionQuote:
    contract: OptionContract
    bid: float
    ask: float
    iv: float | None = None
    delta: float | None = None
    open_interest: int | None = None
    volume: int | None = None

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2

    @property
    def spread_pct(self) -> float:
        return (self.ask - self.bid) / self.mid


@dataclass
class OptionChain:
    underlying: str
    as_of: date
    spot: float
    quotes: list[OptionQuote]

    def expiries(self) -> list[date]:
        return sorted({q.contract.expiry for q in self.quotes})

    def for_expiry(self, d: date) -> list[OptionQuote]:
        return [q for q in self.quotes if q.contract.expiry == d]

    def nearest_strike(self, expiry: date, target: float) -> OptionQuote:
        qs = self.for_expiry(expiry)
        if not qs:
            raise ValueError(f"no quotes for expiry {expiry}")
        return min(qs, key=lambda q: (abs(q.contract.strike - target), q.contract.strike))

    def atm_iv(self, target_dte_days: float) -> float | None:
        exps = self.expiries()
        if not exps:
            return None
        exp = min(exps, key=lambda d: abs((d - self.as_of).days - target_dte_days))
        return self.nearest_strike(exp, self.spot).iv


def _third_friday(year: int, month: int) -> date:
    first = date(year, month, 1)
    first_friday = first + timedelta(days=(4 - first.weekday()) % 7)
    return first_friday + timedelta(days=14)


def synthetic_expiries(as_of: date, horizon_days: int = _HORIZON_DAYS) -> list[date]:
    limit = as_of + timedelta(days=horizon_days)
    cands: list[date] = []
    y, m = as_of.year, as_of.month
    for _ in range(_MONTHLY_COUNT):
        cands.append(_third_friday(y, m))
        m += 1
        if m > 12:
            y, m = y + 1, 1
    for yr in range(as_of.year, as_of.year + _JANUARY_YEARS + 1):
        cands.append(_third_friday(yr, 1))
    return sorted({d for d in cands if as_of < d <= limit})


def strike_step(spot: float) -> float:
    if spot < 25:
        return 1.0
    if spot < 100:
        return 2.5
    return 5.0


def _quote_from_mid(contract: OptionContract, mid: float, delta: float, iv: float,
                    cfg_backtest) -> OptionQuote:
    """Synthetic bid/ask around a model mid: spread = max(spread_min, spread_pct * mid)."""
    spread = max(cfg_backtest.spread_min, cfg_backtest.spread_pct * mid)
    return OptionQuote(
        contract=contract,
        bid=max(mid - spread / 2, _MIN_BID),
        ask=mid + spread / 2,
        iv=iv,
        delta=delta,
        open_interest=_SYNTHETIC_OPEN_INTEREST,
        volume=_SYNTHETIC_VOLUME,
    )


def synthetic_quote(
    contract: OptionContract, as_of: date, spot: float, iv: float, r: float, cfg_backtest
) -> OptionQuote | None:
    """Black-Scholes quote for one contract, priced exactly like a synthetic chain entry.
    None on or after expiry."""
    days = (contract.expiry - as_of).days
    if days <= 0:
        return None
    T = days / 365
    mid = float(bs_call(spot, contract.strike, T, r, iv))
    delta = float(bs_delta(spot, contract.strike, T, r, iv))
    return _quote_from_mid(contract, mid, delta, iv, cfg_backtest)


def build_synthetic_chain(
    underlying: str, as_of: date, spot: float, iv: float, r: float, cfg_backtest,
    horizon_days: int = _HORIZON_DAYS,
) -> OptionChain:
    step = strike_step(spot)
    lo = math.ceil(0.5 * spot / step - 1e-9)
    hi = math.floor(1.5 * spot / step + 1e-9)
    strikes = np.arange(lo, hi + 1) * step
    quotes: list[OptionQuote] = []
    for exp in synthetic_expiries(as_of, horizon_days):
        T = (exp - as_of).days / 365
        mids = np.asarray(bs_call(spot, strikes, T, r, iv))
        deltas = np.asarray(bs_delta(spot, strikes, T, r, iv))
        for k, mid, dl in zip(strikes, mids, deltas):
            quotes.append(_quote_from_mid(OptionContract(underlying, exp, float(k)),
                                          float(mid), float(dl), iv, cfg_backtest))
    return OptionChain(underlying, as_of, spot, quotes)
