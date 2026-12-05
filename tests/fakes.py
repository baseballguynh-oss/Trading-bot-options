"""In-memory DataProvider for strategy/backtest tests (no network, deterministic)."""
from __future__ import annotations

from dataclasses import replace
from datetime import date

import numpy as np
import pandas as pd

from tests.factories import make_acme
from valbot.options.chain import OptionChain, OptionContract, OptionQuote, build_synthetic_chain
from valbot.options.pricing import bs_call, bs_delta
from valbot.valuation.inputs import CompanySnapshot


def make_closes(last: float, end: date, n: int = 320, vol: float = 0.45,
                seed: int = 0) -> pd.Series:
    """Business-day geometric random walk ending exactly at `last` on `end`."""
    idx = pd.bdate_range(end=pd.Timestamp(end), periods=n)
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0, vol / np.sqrt(252), n - 1)
    path = np.concatenate([[0.0], np.cumsum(rets)])
    prices = last * np.exp(path - path[-1])
    return pd.Series(prices, index=[d.date() for d in idx], dtype=float)


SCALE = 10.0  # per-share x10 so option premiums are large enough for the spread filter


def _scaled(snap: CompanySnapshot) -> CompanySnapshot:
    """Same company with 1/SCALE the shares: every per-share figure is SCALE times larger."""
    return replace(
        snap, shares=snap.shares / SCALE, eps=tuple(e * SCALE for e in snap.eps),
        dps=tuple(d * SCALE for d in snap.dps), ttm_eps=snap.ttm_eps * SCALE,
        forward_eps=snap.forward_eps * SCALE, analyst_target=snap.analyst_target * SCALE)


def peer_snapshots() -> dict[str, CompanySnapshot]:
    """Five fairly priced Machinery peers plus CHEAP (price set by its closes)."""
    snaps = {}
    for i, t in enumerate("PQRST"):
        snaps[t] = _scaled(make_acme(ticker=t, forward_eps=1.20 * (1.1 - 0.05 * i),
                                     ttm_ebitda=200 * (0.9 + 0.05 * i)))
    snaps["CHEAP"] = _scaled(make_acme(ticker="CHEAP", forward_eps=1.6, ttm_ebitda=280,
                                       book_value=(600, 640, 680, 720, 760, 1000), dps=()))
    return snaps


# Prices: peers near their consensus (~110-120), CHEAP at ~60% of its ~154 consensus.
PRICES = {"P": 102.0, "Q": 111.0, "R": 120.0, "S": 129.0, "T": 138.0, "CHEAP": 93.0}


class FakeProvider:
    def __init__(self, as_of: date, cfg_backtest, *, iv: float = 0.30, r: float = 0.04,
                 snaps: dict[str, CompanySnapshot] | None = None,
                 prices: dict[str, float] | None = None,
                 closes: dict[str, pd.Series] | None = None,
                 opens: dict[str, pd.Series] | None = None,
                 earnings: dict[str, date] | None = None,
                 raise_on: dict[str, set[str]] | None = None):
        self.snaps = snaps if snaps is not None else peer_snapshots()
        prices = prices if prices is not None else PRICES
        self._closes = closes if closes is not None else {
            t: make_closes(prices[t], as_of, seed=i) for i, t in enumerate(sorted(self.snaps))
        }
        self._opens = opens or {}  # ticker -> open prices; missing ticker: open = close
        self.iv, self.r = iv, r
        self.bt = cfg_backtest
        self.earnings = earnings or {}
        self.raise_on = raise_on or {}  # method name -> tickers that raise
        self.quote_calls: list[tuple[OptionContract, date]] = []

    def _maybe_raise(self, method: str, ticker: str) -> None:
        if ticker in self.raise_on.get(method, set()):
            raise RuntimeError(f"fake {method} failure for {ticker}")

    def universe(self, as_of: date) -> list[str]:
        return sorted(self.snaps)

    def snapshot(self, ticker: str, as_of: date) -> CompanySnapshot | None:
        self._maybe_raise("snapshot", ticker)
        spot = self.spot(ticker, as_of)
        if spot is None:
            return None
        return replace(self.snaps[ticker], as_of=as_of, price=spot)

    def spot(self, ticker: str, as_of: date) -> float | None:
        v = self._closes[ticker].get(as_of)
        return None if v is None else float(v)

    def closes(self, ticker: str, end: date, days: int) -> pd.Series:
        self._maybe_raise("closes", ticker)
        s = self._closes[ticker]
        return s[[d <= end for d in s.index]].tail(days)

    def option_chain(self, ticker: str, as_of: date) -> OptionChain | None:
        self._maybe_raise("option_chain", ticker)
        spot = self.spot(ticker, as_of)
        if spot is None:
            return None
        return build_synthetic_chain(ticker, as_of, spot, self.iv, self.r, self.bt)

    def open(self, ticker: str, as_of: date) -> float | None:
        series = self._opens.get(ticker)
        if series is None:
            return self.spot(ticker, as_of)
        v = series.get(as_of)
        return None if v is None else float(v)

    def _price(self, contract: OptionContract, as_of: date,
               spot: float | None) -> OptionQuote | None:
        days = (contract.expiry - as_of).days
        if spot is None or days <= 0:
            return None
        T = days / 365
        mid = float(bs_call(spot, contract.strike, T, self.r, self.iv))
        spread = max(self.bt.spread_min, self.bt.spread_pct * mid)
        return OptionQuote(contract, max(mid - spread / 2, 0.01), mid + spread / 2,
                           iv=self.iv, delta=float(bs_delta(spot, contract.strike, T,
                                                            self.r, self.iv)),
                           open_interest=1000, volume=100)

    def quote(self, contract: OptionContract, as_of: date) -> OptionQuote | None:
        self.quote_calls.append((contract, as_of))
        return self._price(contract, as_of, self.spot(contract.underlying, as_of))

    def open_quote(self, contract: OptionContract, as_of: date) -> OptionQuote | None:
        """Priced from the scripted open (the close when no opens were given)."""
        return self._price(contract, as_of, self.open(contract.underlying, as_of))

    def next_earnings(self, ticker: str, as_of: date) -> date | None:
        return self.earnings.get(ticker)

    def risk_free(self, as_of: date) -> float:
        return self.r
