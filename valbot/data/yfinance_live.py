"""LiveProvider: the DataProvider for today, from yfinance, EDGAR and Alpaca.

Fundamentals come from the same EDGAR pipeline as the backtest (build_snapshot "as of
today"); yfinance adds price history, splits, ^TNX and the live-only extras (forward
EPS, analyst target, current shares). Option chains and quotes come from Alpaca.

Split basis (ruling R12): live snapshots use the default basis (= as_of, today), so
the yfinance price is the price actually traded today.

Alpaca clients are built lazily from settings.secrets. The trading client (used here
only to read open interest) goes through the broker's gated make_trading_client, so it
is a paper client unless the live gate passed. The data client is built with
raw_data=True because alpaca-py's typed OptionsSnapshot drops the daily bar (volume)."""
from __future__ import annotations

import logging
import math
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Mapping

import pandas as pd
from alpaca.data.historical.option import OptionHistoricalDataClient
from alpaca.data.requests import OptionChainRequest, OptionSnapshotRequest
from alpaca.trading.enums import AssetStatus, ContractType
from alpaca.trading.requests import GetOptionContractsRequest

from valbot.broker.alpaca_broker import alpaca_keys, make_trading_client
from valbot.config import Settings
from valbot.data.edgar import EdgarClient
from valbot.data.historical import BENCHMARK, beta_from_closes
from valbot.data.prices import _frame_from_history, _naive_index
from valbot.data.rates import PERCENT, TNX_SYMBOL, aaa_yield, value_asof
from valbot.data.sic_map import is_reit
from valbot.data.snapshot_builder import FactTable, build_snapshot
from valbot.data.universe import current_sp500
from valbot.options.chain import OptionChain, OptionContract, OptionQuote, expiry_horizon_days
from valbot.store import Store
from valbot.strategy_entries import ATM_IV_DTE
from valbot.valuation.inputs import CompanySnapshot

log = logging.getLogger(__name__)

HISTORY_DAYS = 6 * 366       # covers the 60 monthly returns of the beta regression
RATE_HISTORY_DAYS = 31
CACHE_SUBDIR = "cache"
OCC_TAIL = 15                # yymmdd + C/P + strike*1000 (8 digits)
STRIKE_SCALE = 1000
EARNINGS_KEY = "Earnings Date"
OPTION_CONTRACTS_PAGE_LIMIT = 10_000   # Alpaca's maximum page size


def _finite(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _positive(v: Any) -> float | None:
    f = _finite(v)
    return f if f is not None and f > 0 else None


def parse_occ(symbol: str) -> OptionContract | None:
    """OptionContract from an OCC symbol (ROOT + yymmdd + C/P + strike*1000)."""
    if len(symbol) <= OCC_TAIL:
        return None
    root, tail = symbol[:-OCC_TAIL], symbol[-OCC_TAIL:]
    try:
        expiry = datetime.strptime(tail[:6], "%y%m%d").date()
        strike = int(tail[7:]) / STRIKE_SCALE
    except ValueError:
        return None
    if tail[6] not in ("C", "P"):
        return None
    return OptionContract(root, expiry, strike, tail[6])


def _quote_from_raw(contract: OptionContract, raw: Mapping | None,
                    open_interest: int | None = None) -> OptionQuote | None:
    """OptionQuote from a raw Alpaca options snapshot; None without a usable bid/ask."""
    raw = raw or {}
    q = raw.get("latestQuote") or {}
    bid, ask = _finite(q.get("bp")), _positive(q.get("ap"))
    if bid is None or ask is None or bid < 0 or bid > ask:
        return None
    greeks = raw.get("greeks") or {}
    bar = raw.get("dailyBar") or {}
    vol = _finite(bar.get("v"))
    return OptionQuote(contract, bid, ask, iv=_positive(raw.get("impliedVolatility")),
                       delta=_finite(greeks.get("delta")), open_interest=open_interest,
                       volume=None if vol is None else int(vol))


class LiveProvider:
    def __init__(self, settings: Settings, edgar: EdgarClient, store: Store, yf_module=None,
                 alpaca_data=None, alpaca_trading=None, universe_df: pd.DataFrame | None = None):
        if yf_module is None:
            import yfinance as yf_module
        self.settings = settings
        self.edgar = edgar
        self.store = store
        self.yf = yf_module
        self._data = alpaca_data
        self._trading = alpaca_trading
        self._universe_df = universe_df
        self._edgar_ciks: dict[str, int] | None = None
        self._subs: dict[int, dict] = {}
        self._facts: dict[int, FactTable] = {}
        self._history: dict[tuple[str, date], pd.DataFrame] = {}
        self._aaa: pd.Series | None = None

    # ---- clients and lookups ----

    def _alpaca(self) -> tuple[Any, Any]:
        """(data client, trading client); default ones are built on first use."""
        if self._data is None or self._trading is None:
            key, secret = alpaca_keys(self.settings)
            if self._trading is None:
                self._trading = make_trading_client(self.settings)
            if self._data is None:
                self._data = OptionHistoricalDataClient(key, secret, raw_data=True)
        return self._data, self._trading

    def _universe(self) -> pd.DataFrame:
        if self._universe_df is None:
            self._universe_df = current_sp500(Path(self.settings.paths.data_dir) / CACHE_SUBDIR)
        return self._universe_df

    def _cik(self, ticker: str) -> int | None:
        df = self._universe()
        hit = df.loc[df["ticker"] == ticker, "cik"]
        if len(hit):
            return int(hit.iloc[0])
        if self._edgar_ciks is None:
            self._edgar_ciks = self.edgar.ticker_to_cik()
        return self._edgar_ciks.get(ticker) or self._edgar_ciks.get(ticker.replace("-", "."))

    def _sic(self, cik: int) -> int | None:
        if cik not in self._subs:
            self._subs[cik] = self.edgar.submissions(cik) or {}
        raw = self._subs[cik].get("sic")
        return int(raw) if raw not in (None, "") else None

    def _fact_table(self, cik: int) -> FactTable:
        if cik not in self._facts:
            self._facts[cik] = FactTable.from_companyfacts(self.edgar.companyfacts(cik))
        return self._facts[cik]

    def _prices(self, ticker: str, end: date, days: int = HISTORY_DAYS) -> pd.DataFrame:
        """Daily [open, close] from yfinance up to and including `end` (cached)."""
        key = (ticker, end)
        if key not in self._history:
            hist = self.yf.Ticker(ticker).history(start=end - timedelta(days=days),
                                                  end=end + timedelta(days=1), auto_adjust=False)
            if hist is None or hist.empty:
                df = pd.DataFrame(columns=["open", "close"], dtype=float)
            else:
                df = _frame_from_history(hist)
                df = df[df.index <= pd.Timestamp(end)].sort_index()
            self._history[key] = df
        return self._history[key]

    def _close_series(self, ticker: str, end: date) -> pd.Series:
        return self._prices(ticker, end)["close"].dropna()

    def _splits(self, ticker: str) -> pd.Series:
        s = self.yf.Ticker(ticker).splits
        if s is None or len(s) == 0:
            return pd.Series(dtype=float)
        s = s[s > 0].astype(float)
        s.index = _naive_index(s.index)
        return s

    def _extras(self, ticker: str) -> dict:
        """Live-only figures from yfinance info (missing or NaN values are left out)."""
        try:
            info = self.yf.Ticker(ticker).info or {}
        except Exception as exc:  # yfinance raises on many transient errors
            log.warning("%s: yfinance info failed: %s", ticker, exc)
            return {}
        return {"forward_eps": _finite(info.get("forwardEps")),
                "analyst_target": _positive(info.get("targetMeanPrice")),
                "shares": _positive(info.get("sharesOutstanding"))}

    def _aaa_yield(self, as_of: date) -> float:
        if self._aaa is None:
            fb = self.settings.valuation.aaa_fallback
            self._aaa = aaa_yield(as_of - timedelta(days=RATE_HISTORY_DAYS), as_of, fb)
        v = value_asof(self._aaa, as_of)
        return self.settings.valuation.aaa_fallback if v is None else v

    def _expiry_window(self, as_of: date) -> tuple[date, date]:
        """Expiries the strategy can choose: today up to the shared chain horizon
        (max_hold_days plus one LEAPS year, as for the synthetic backtest chain)."""
        hold = self.settings.exits.max_hold_days
        return as_of, as_of + timedelta(days=expiry_horizon_days(hold))

    def _open_interest(self, trading, ticker: str, as_of: date) -> dict[str, int | None]:
        """Open interest per OCC symbol over the expiry window, every page."""
        lo, hi = self._expiry_window(as_of)
        out: dict[str, int | None] = {}
        token = None
        while True:
            resp = trading.get_option_contracts(GetOptionContractsRequest(
                underlying_symbols=[ticker], status=AssetStatus.ACTIVE,
                type=ContractType.CALL, expiration_date_gte=lo, expiration_date_lte=hi,
                limit=OPTION_CONTRACTS_PAGE_LIMIT, page_token=token))
            for c in resp.option_contracts or []:
                oi = _finite(c.open_interest)
                out[c.symbol] = None if oi is None else int(oi)
            token = resp.next_page_token
            if not token:
                return out

    # ---- DataProvider ----

    def universe(self, as_of: date) -> list[str]:
        """Today's S&P 500 members minus REITs (by EDGAR SIC). A member whose EDGAR
        lookup fails is logged and dropped for this run (its SIC is unknown, so it might
        be a REIT); one failure never aborts the scan."""
        out = []
        for t, cik in zip(self._universe()["ticker"], self._universe()["cik"]):
            try:
                sic = self._sic(int(cik))
            except Exception as exc:
                log.warning("%s (CIK %s): EDGAR submissions failed, left out of today's "
                            "universe: %s: %s", t, cik, type(exc).__name__, exc)
                continue
            if is_reit(sic):
                continue
            out.append(str(t))
        return sorted(out)

    def snapshot(self, ticker: str, as_of: date) -> CompanySnapshot | None:
        price = self.spot(ticker, as_of)
        if price is None:
            return None
        cik = self._cik(ticker)
        if cik is None:
            log.info("%s: no CIK, no snapshot", ticker)
            return None
        beta = beta_from_closes(ticker, as_of, self._close_series(ticker, as_of),
                                self._close_series(BENCHMARK, as_of), self.settings)
        return build_snapshot(ticker, as_of, self._fact_table(cik), self._sic(cik), price, beta,
                              self.risk_free(as_of), self._aaa_yield(as_of),
                              self._splits(ticker), extras=self._extras(ticker))

    def spot(self, ticker: str, as_of: date) -> float | None:
        """Latest close on or before `as_of`; None when that bar is more than
        trading.max_spot_age_days calendar days old (stale data never prices a trade)."""
        c = self._close_series(ticker, as_of)
        if c.empty:
            return None
        age = (as_of - c.index[-1].date()).days
        if age > self.settings.trading.max_spot_age_days:
            log.warning("%s: last close is %d days old on %s; no spot", ticker, age, as_of)
            return None
        return float(c.iloc[-1])

    def closes(self, ticker: str, end: date, days: int) -> pd.Series:
        c = self._close_series(ticker, end).tail(days)
        return pd.Series(c.values, index=[ts.date() for ts in c.index], dtype=float)

    def option_chain(self, ticker: str, as_of: date) -> OptionChain | None:
        """Calls from Alpaca's chain snapshot (quotes, IV, delta, daily volume) merged
        with open interest from the contracts list. Saves the day's ATM IV."""
        data, trading = self._alpaca()
        spot = self.spot(ticker, as_of)
        if spot is None:
            return None
        lo, hi = self._expiry_window(as_of)
        # Same window as the open-interest list, so every quote can carry its OI.
        snaps = data.get_option_chain(OptionChainRequest(
            underlying_symbol=ticker, type=ContractType.CALL,
            expiration_date_gte=lo, expiration_date_lte=hi)) or {}
        if not snaps:
            return None
        oi = self._open_interest(trading, ticker, as_of)
        quotes = []
        for symbol, raw in snaps.items():
            contract = parse_occ(symbol)
            if contract is None or contract.underlying != ticker or contract.right != "C":
                continue  # adjusted / non-standard roots are not tradable by symbol here
            q = _quote_from_raw(contract, raw, oi.get(symbol))
            if q is not None:
                quotes.append(q)
        if not quotes:
            return None
        chain = OptionChain(ticker, as_of, spot, quotes)
        atm_iv = chain.atm_iv(ATM_IV_DTE)
        if atm_iv is not None:
            self.store.save_iv(ticker, as_of, atm_iv)
        return chain

    def quote(self, contract: OptionContract, as_of: date) -> OptionQuote | None:
        """The current Alpaca quote (live data is always 'now'; `as_of` is today)."""
        data, _ = self._alpaca()
        snaps = data.get_option_snapshot(OptionSnapshotRequest(
            symbol_or_symbols=contract.symbol)) or {}
        return _quote_from_raw(contract, snaps.get(contract.symbol)) if snaps else None

    def open_quote(self, contract: OptionContract, as_of: date) -> OptionQuote | None:
        """Execution quote (ruling R3): live, the same current quote as `quote`."""
        return self.quote(contract, as_of)

    def next_earnings(self, ticker: str, as_of: date) -> date | None:
        """Next earnings date strictly after `as_of` from yfinance's calendar."""
        try:
            cal = self.yf.Ticker(ticker).calendar or {}
        except Exception as exc:
            log.warning("%s: yfinance calendar failed: %s", ticker, exc)
            return None
        raw = cal.get(EARNINGS_KEY) if isinstance(cal, Mapping) else None
        if raw is None:
            return None
        values = raw if isinstance(raw, (list, tuple)) else [raw]
        dates = []
        for v in values:
            try:
                dates.append(pd.Timestamp(v).date())
            except (TypeError, ValueError):
                continue
        later = [d for d in dates if d > as_of]
        return min(later) if later else None

    def risk_free(self, as_of: date) -> float:
        """10y Treasury (^TNX) close on or before `as_of`, as a decimal."""
        closes = self._prices(TNX_SYMBOL, as_of, RATE_HISTORY_DAYS)["close"] / PERCENT
        v = value_asof(closes, as_of)
        if v is None:
            raise LookupError(f"no 10y Treasury yield on or before {as_of}")
        return v
