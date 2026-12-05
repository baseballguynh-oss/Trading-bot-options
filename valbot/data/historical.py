"""HistoricalProvider: the DataProvider seen "as of" a past date, for the backtest.

Point-in-time rules: prices, rates and EDGAR facts are only read up to the as-of date
(rates forward-fill, never look ahead). The single exception is next_earnings, which
reads the dates of later 10-Q/10-K filings as an approximate earnings calendar (never
their contents)."""
from __future__ import annotations

import logging
import math
from datetime import date, timedelta
from typing import Callable, Mapping

import numpy as np
import pandas as pd

from valbot.config import Settings
from valbot.data import prices as prices_mod
from valbot.data.edgar import EdgarClient
from valbot.data.rates import RateHistory, value_asof
from valbot.data.sic_map import is_reit
from valbot.data.snapshot_builder import FactTable, build_snapshot
from valbot.options.chain import OptionChain, OptionContract, OptionQuote, build_synthetic_chain
from valbot.options.pricing import bs_call, bs_delta
from valbot.valuation.inputs import CompanySnapshot
from valbot.valuation.wacc import regress_beta

log = logging.getLogger(__name__)

BENCHMARK = "SPY"
BETA_MONTHS = 60
RV_WINDOW = 30
TRADING_DAYS = 252
DAYS_PER_YEAR = 365          # calendar-day option time
EARNINGS_FORMS = ("10-Q", "10-K")
SYNTHETIC_OPEN_INTEREST = 1000
SYNTHETIC_VOLUME = 100
MIN_BID = 0.01


def _normalize(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.normalize()
    return df.sort_index()


def _monthly_returns(close: pd.Series) -> pd.Series:
    """Month-end simple returns, keyed by month period."""
    month_end = close.groupby(close.index.to_period("M")).last()
    return month_end.pct_change().dropna()


class HistoricalProvider:
    def __init__(self, settings: Settings, edgar: EdgarClient, prices: Mapping[str, pd.DataFrame],
                 rates: RateHistory, universe_df: pd.DataFrame, sic_by_ticker: Mapping[str, int],
                 iv_multiplier: float,
                 splits: Callable[[str], pd.Series] = prices_mod.splits):
        self.settings = settings
        self.edgar = edgar
        self.prices = {t: _normalize(df) for t, df in prices.items()}
        self.rates = rates
        self.universe_df = universe_df
        self.sic_by_ticker = dict(sic_by_ticker)
        self.iv_multiplier = iv_multiplier
        self._splits_fn = splits
        self._cik_by_ticker = {str(t): int(c) for t, c in zip(universe_df["ticker"], universe_df["cik"])}
        self._edgar_ciks: dict[str, int] | None = None
        self._facts: dict[str, FactTable] = {}
        self._subs: dict[str, dict] = {}
        self._splits: dict[str, pd.Series] = {}

    # ---- lookups (cached per ticker) ----

    def _cik(self, ticker: str) -> int | None:
        cik = self._cik_by_ticker.get(ticker)
        if cik is None:
            if self._edgar_ciks is None:
                self._edgar_ciks = self.edgar.ticker_to_cik()
            cik = self._edgar_ciks.get(ticker) or self._edgar_ciks.get(ticker.replace("-", "."))
        return cik

    def _submissions(self, ticker: str) -> dict | None:
        if ticker not in self._subs:
            cik = self._cik(ticker)
            self._subs[ticker] = self.edgar.submissions(cik) if cik is not None else None
        return self._subs[ticker]

    def _facts_for(self, ticker: str) -> FactTable | None:
        if ticker not in self._facts:
            cik = self._cik(ticker)
            if cik is None:
                return None
            # One table per ticker; FactTable filters by filed date for every as_of itself.
            self._facts[ticker] = FactTable.from_companyfacts(self.edgar.companyfacts(cik))
        return self._facts[ticker]

    def _sic(self, ticker: str) -> int | None:
        if ticker not in self.sic_by_ticker:
            subs = self._submissions(ticker) or {}
            raw = subs.get("sic")
            self.sic_by_ticker[ticker] = int(raw) if raw not in (None, "") else None
        return self.sic_by_ticker[ticker]

    def _ticker_splits(self, ticker: str) -> pd.Series:
        if ticker not in self._splits:
            self._splits[ticker] = self._splits_fn(ticker)
        return self._splits[ticker]

    def _close_series(self, ticker: str, end: date, inclusive: bool = True) -> pd.Series:
        df = self.prices.get(ticker)
        if df is None:
            return pd.Series(dtype=float)
        ts = pd.Timestamp(end)
        mask = df.index <= ts if inclusive else df.index < ts
        return df.loc[mask, "close"].dropna()

    def _price_on(self, ticker: str, as_of: date, column: str) -> float | None:
        df = self.prices.get(ticker)
        if df is None:
            return None
        ts = pd.Timestamp(as_of)
        if ts not in df.index:
            return None
        v = df.at[ts, column]
        return None if pd.isna(v) else float(v)

    def _rv30(self, ticker: str, end: date, inclusive: bool = True) -> float | None:
        c = self._close_series(ticker, end, inclusive)
        c = c[c > 0].iloc[-(RV_WINDOW + 1):]
        if len(c) < RV_WINDOW + 1:
            return None
        return float(np.log(c).diff().dropna().std() * math.sqrt(TRADING_DAYS))

    def _beta(self, ticker: str, as_of: date) -> float:
        stock = _monthly_returns(self._close_series(ticker, as_of))
        market = _monthly_returns(self._close_series(BENCHMARK, as_of))
        joined = pd.concat([stock, market], axis=1, join="inner").dropna().iloc[-BETA_MONTHS:]
        if len(joined) < BETA_MONTHS:
            log.info("%s: only %d monthly returns for beta on %s (want %d)",
                     ticker, len(joined), as_of, BETA_MONTHS)
        return regress_beta(joined.iloc[:, 0].tolist(), joined.iloc[:, 1].tolist(),
                            self.settings.valuation)

    def _aaa(self, as_of: date) -> float:
        v = value_asof(self.rates.aaa, as_of)
        return self.settings.valuation.aaa_fallback if v is None else v

    def _price_quote(self, contract: OptionContract, as_of: date, spot: float | None,
                     iv: float | None, r: float) -> OptionQuote | None:
        days = (contract.expiry - as_of).days
        if spot is None or iv is None or days <= 0:
            return None
        bt = self.settings.backtest
        T = days / DAYS_PER_YEAR
        mid = float(bs_call(spot, contract.strike, T, r, iv))
        spread = max(bt.spread_min, bt.spread_pct * mid)
        return OptionQuote(contract, bid=max(mid - spread / 2, MIN_BID), ask=mid + spread / 2,
                           iv=iv, delta=float(bs_delta(spot, contract.strike, T, r, iv)),
                           open_interest=SYNTHETIC_OPEN_INTEREST, volume=SYNTHETIC_VOLUME)

    # ---- DataProvider ----

    def universe(self, as_of: date) -> list[str]:
        """Index members with price history by `as_of`, minus REITs."""
        out = []
        for t in self.universe_df["ticker"]:
            if self._close_series(t, as_of).empty or is_reit(self._sic(t)):
                continue
            out.append(t)
        return sorted(out)

    def snapshot(self, ticker: str, as_of: date) -> CompanySnapshot | None:
        price = self.spot(ticker, as_of)
        if price is None:
            return None
        facts = self._facts_for(ticker)
        if facts is None:
            log.info("%s: no CIK, no snapshot", ticker)
            return None
        # extras stay empty: live-only figures (current shares, forward EPS, analyst
        # target) would leak the future into the backtest.
        return build_snapshot(ticker, as_of, facts, self._sic(ticker), price,
                              self._beta(ticker, as_of), self.risk_free(as_of), self._aaa(as_of),
                              self._ticker_splits(ticker), extras={})

    def spot(self, ticker: str, as_of: date) -> float | None:
        return self._price_on(ticker, as_of, "close")

    def closes(self, ticker: str, end: date, days: int) -> pd.Series:
        c = self._close_series(ticker, end).tail(days)
        return pd.Series(c.values, index=[ts.date() for ts in c.index], dtype=float)

    def option_chain(self, ticker: str, as_of: date) -> OptionChain | None:
        spot = self.spot(ticker, as_of)
        rv = self._rv30(ticker, as_of)
        if spot is None or rv is None:
            return None
        return build_synthetic_chain(ticker, as_of, spot, rv * self.iv_multiplier,
                                     self.risk_free(as_of), self.settings.backtest)

    def quote(self, contract: OptionContract, as_of: date) -> OptionQuote | None:
        """Priced from the day's close, with rv30 and rates through that close."""
        rv = self._rv30(contract.underlying, as_of)
        return self._price_quote(contract, as_of, self.spot(contract.underlying, as_of),
                                 None if rv is None else rv * self.iv_multiplier,
                                 self.risk_free(as_of))

    def open_quote(self, contract: OptionContract, as_of: date) -> OptionQuote | None:
        """Priced from the day's open, for executions. Volatility and the rate come from
        data before that day, since the day's close is not known at the open."""
        rv = self._rv30(contract.underlying, as_of, inclusive=False)
        return self._price_quote(contract, as_of, self._price_on(contract.underlying, as_of, "open"),
                                 None if rv is None else rv * self.iv_multiplier,
                                 self.risk_free(as_of - timedelta(days=1)))

    def next_earnings(self, ticker: str, as_of: date) -> date | None:
        """Next 10-Q/10-K filing date strictly after `as_of`, as an earnings-date proxy.

        This is the only allowed look-forward in the backtest: future filing DATES are
        used as an approximate calendar (companies announce dates ahead of time); their
        contents are never read. None when unknown."""
        subs = self._submissions(ticker)
        if not subs:
            return None
        filings = subs.get("filings", {})
        recent = filings.get("recent", {})
        dates = [date.fromisoformat(d) for d in recent.get("filingDate", [])]
        if filings.get("files") and dates and as_of < min(dates):
            return None  # older filings live in pages we do not read; next date unknown
        later = [d for d, f in zip(dates, recent.get("form", []))
                 if f in EARNINGS_FORMS and d > as_of]
        return min(later) if later else None

    def risk_free(self, as_of: date) -> float:
        v = value_asof(self.rates.treasury_10y, as_of)
        if v is None:
            raise LookupError(f"no 10y Treasury yield on or before {as_of}")
        return v
