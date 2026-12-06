"""Contract selection pipeline shared by new entries and roll-ins (spec §9, §11).

timing -> chain -> expiry -> strike (Monte Carlo EV) -> filters -> sizing -> risk.
Pure apart from the provider/store passed in: no network of its own, no clock."""
from __future__ import annotations

import math
import statistics
from dataclasses import asdict, dataclass, field
from datetime import date

import numpy as np
import pandas as pd

from valbot.broker.base import Account, limit_price, round_to_tick
from valbot.config import Settings
from valbot.consensus import Consensus
from valbot.data.base import DataProvider
from valbot.options.chain import OptionQuote
from valbot.options.filters import iv_rank, passes_filters
from valbot.options.strike import choose_strike
from valbot.options.timing import choose_expiry, estimate_close_days, kappa_for
from valbot.risk import PortfolioState, check_new_trade, size_trade
from valbot.store import Store

CLOSES_LOOKBACK = 300   # daily closes fetched per ticker (covers the 252-day windows)
TRADING_DAYS = 252      # annualisation and the 12-month momentum / rank window
MOMENTUM_SKIP = 21      # 12-1 momentum skips the most recent month
RV_SHORT = 30           # realized-vol window used for the IV rank proxy
RV_LONG = 60            # realized-vol window used in the timing adjustment
ATM_IV_DTE = 30         # ATM IV stored daily for IV rank
CONTRACT_MULTIPLIER = 100


def _log_returns(closes: pd.Series) -> pd.Series:
    c = closes.astype(float)
    c = c[c > 0]
    return np.log(c).diff().dropna()


class MarketStats:
    """Per-day cache of closes and the price statistics derived from them."""

    def __init__(self, provider: DataProvider, as_of: date, sectors: dict[str, str]):
        self._provider = provider
        self._as_of = as_of
        self._sectors = sectors
        self._closes: dict[str, pd.Series] = {}
        self.errors: dict[str, str] = {}

    def closes(self, ticker: str) -> pd.Series:
        if ticker not in self._closes:
            try:
                s = self._provider.closes(ticker, self._as_of, CLOSES_LOOKBACK)
            except Exception as exc:  # missing prices only remove adjustments
                self.errors[ticker] = f"closes unavailable: {exc}"
                s = pd.Series(dtype=float)
            self._closes[ticker] = s.dropna()
        return self._closes[ticker]

    def momentum_12_1(self, ticker: str) -> float | None:
        c = self.closes(ticker)
        if len(c) < TRADING_DAYS + 1:
            return None
        past = float(c.iloc[-1 - TRADING_DAYS])
        return float(c.iloc[-1 - MOMENTUM_SKIP]) / past - 1 if past > 0 else None

    def rv60(self, ticker: str) -> float | None:
        r = _log_returns(self.closes(ticker))
        if len(r) < RV_LONG:
            return None
        return float(r.iloc[-RV_LONG:].std() * math.sqrt(TRADING_DAYS))

    def rv30_history(self, ticker: str) -> list[float]:
        r = _log_returns(self.closes(ticker))
        rv = (r.rolling(RV_SHORT).std() * math.sqrt(TRADING_DAYS)).dropna()
        return [float(x) for x in rv.iloc[-TRADING_DAYS:]]

    def sector_median_rv60(self, sector: str) -> float | None:
        vals = [v for t, s in self._sectors.items() if s == sector
                for v in [self.rv60(t)] if v is not None]
        return statistics.median(vals) if vals else None


@dataclass
class ContractPick:
    """Outcome of the pipeline. quote is None when a step rejected the trade."""
    quote: OptionQuote | None
    qty: int
    limit: float
    reason: str
    details: dict = field(default_factory=dict)
    blocked: bool = False  # True when the risk check (not a market step) refused it

    @property
    def cost(self) -> float:
        return self.quote.ask * self.qty * CONTRACT_MULTIPLIER if self.quote else 0.0


def _reject(reason: str, details: dict, blocked: bool = False) -> ContractPick:
    return ContractPick(None, 0, 0.0, reason, details, blocked)


def select_contract(
    as_of: date, ticker: str, sector: str, spot: float, c: Consensus, mos: float,
    provider: DataProvider, store: Store, settings: Settings, calib, rng: np.random.Generator,
    account: Account, state: PortfolioState, stats: MarketStats, *,
    max_dte: int, is_roll: bool = False, kill: bool = False,
    outgoing_position_id: int | None = None,
) -> ContractPick:
    """Run the §9 contract choice and §11 checks. For a roll, expiries beyond `max_dte`
    are excluded so total holding stays within exits.max_hold_days."""
    opt, ex, risk = settings.options, settings.exits, settings.risk
    d: dict = {"sector": sector, "spot": spot, "consensus": c.consensus,
               "confidence": c.confidence, "margin_of_safety": mos}

    kappa, ksrc = kappa_for(sector, mos, {"kappa": calib.kappa} if calib.kappa else None, opt)
    mom, rv60 = stats.momentum_12_1(ticker), stats.rv60(ticker)
    sector_rv60 = stats.sector_median_rv60(sector)
    est = estimate_close_days(spot, c.consensus, kappa, mom, rv60, sector_rv60, opt)
    d["timing"] = {"kappa": kappa, "kappa_source": ksrc, "momentum_12_1": mom, "rv60": rv60,
                   "sector_median_rv60": sector_rv60, "days": est.days,
                   "adjustments": est.adjustments}
    if ticker in stats.errors:
        d["timing"]["closes_error"] = stats.errors[ticker]

    chain = provider.option_chain(ticker, as_of)
    if chain is None or not chain.quotes:
        return _reject("no option chain available", d)
    atm_iv = chain.atm_iv(ATM_IV_DTE)
    if atm_iv is not None and math.isfinite(atm_iv) and atm_iv > 0:
        store.save_iv(ticker, as_of, atm_iv)
    else:
        atm_iv = None

    expiries = chain.expiries()
    if is_roll:
        expiries = [e for e in expiries if (e - as_of).days <= max_dte]
    exp = choose_expiry(as_of, expiries, est, mos, provider.next_earnings(ticker, as_of), opt,
                        dte_multiplier=calib.dte_multiplier, max_dte=max_dte)
    d["expiry"] = {"expiry": exp.expiry, "target_dte": exp.target_dte, "leaps": exp.leaps,
                   "reason": exp.reason}
    if exp.expiry is None:
        return _reject(f"no expiry: {exp.reason}", d)

    sc = choose_strike(chain, exp.expiry, spot, c.consensus, kappa, c.confidence,
                       provider.risk_free(as_of), as_of, opt, ex, rng)
    d["strike"] = {"reason": sc.reason, "evals": [asdict(e) for e in sc.evals]}
    if sc.quote is None:
        return _reject(sc.reason, d)
    q = sc.quote

    if atm_iv is None:
        rank, kind = None, "unavailable (no ATM IV)"
    else:
        rank, kind = iv_rank(atm_iv, store.iv_history(ticker, as_of), stats.rv30_history(ticker))
    ok, notes = passes_filters(q, rank, opt)
    d["filters"] = {"atm_iv": atm_iv, "iv_rank": rank, "iv_rank_kind": kind, "passed": ok,
                    "notes": notes}
    if not ok:
        return _reject(f"skip filters on {q.contract.symbol}: " + "; ".join(notes), d)

    qty, size_reason = size_trade(q.ask, account.equity, risk)
    d["sizing"] = {"ask": q.ask, "qty": qty, "reason": size_reason}
    if qty < 1:
        return _reject(f"sizing: {size_reason}", d)

    cost = q.ask * qty * CONTRACT_MULTIPLIER
    allowed, risk_reason = check_new_trade(
        ticker, sector, cost, state, risk, is_roll, kill=kill,
        outgoing_position_id=outgoing_position_id if is_roll else None)
    d["risk"] = {"allowed": allowed, "premium_cost": cost, "reason": risk_reason}
    if not allowed:
        return _reject(f"risk: {risk_reason}", d, blocked=True)

    limit = round_to_tick(limit_price(q, "buy", opt), "buy")
    d["limit"] = limit
    return ContractPick(q, qty, limit, f"{size_reason}; {sc.reason.split(';')[0]}", d)
