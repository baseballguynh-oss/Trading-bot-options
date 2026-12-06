"""LiveProvider with a fake yfinance module and mocked Alpaca clients (no network)."""
from dataclasses import replace
from datetime import date, timedelta
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import pytest
from alpaca.data.requests import OptionChainRequest, OptionSnapshotRequest
from alpaca.trading.enums import AssetStatus
from alpaca.trading.requests import GetOptionContractsRequest

from tests.data.test_historical import (AS_OF, FakeEdgar, _index, make_provider, market_pair,
                                       universe_df)
from valbot.broker import alpaca_broker as ab
from valbot.broker.alpaca_broker import MissingAlpacaKeys
from valbot.config import load_settings
from valbot.data import yfinance_live as live_mod
from valbot.data.sic_map import industry_for_sic, sector_for_sic
from valbot.data.yfinance_live import LiveProvider
from valbot.options.chain import OptionContract, expiry_horizon_days
from valbot.store import Store

TODAY = date(2026, 12, 4)
EXP_NEAR = date(2027, 1, 15)
EXP_FAR = date(2027, 6, 18)


class FakeTicker:
    def __init__(self, frame: pd.DataFrame | None = None, info: dict | None = None,
                 calendar=None, splits: pd.Series | None = None):
        self._frame = frame
        self.info = info or {}
        self._calendar = calendar
        self.splits = splits if splits is not None else pd.Series(dtype=float)

    @property
    def calendar(self):
        if isinstance(self._calendar, Exception):
            raise self._calendar
        return self._calendar

    def history(self, start=None, end=None, auto_adjust=True, **_):
        assert auto_adjust is False, "raw split-adjusted Open/Close only"
        f = self._frame
        if f is None:
            return pd.DataFrame(columns=["Open", "Close"])
        idx = f.index.tz_localize("America/New_York")
        out = pd.DataFrame({"Open": f["open"].values, "Close": f["close"].values}, index=idx)
        if start is not None:
            out = out[out.index.tz_localize(None) >= pd.Timestamp(start)]
        if end is not None:
            out = out[out.index.tz_localize(None) < pd.Timestamp(end)]
        return out


class FakeYF:
    def __init__(self, tickers: dict[str, FakeTicker]):
        self.tickers = tickers

    def Ticker(self, symbol):  # noqa: N802 (yfinance API name)
        return self.tickers.get(symbol, FakeTicker())


def tnx_frame(idx, pct=4.0):
    return pd.DataFrame({"open": pct, "close": pct}, index=idx)


@pytest.fixture
def flat_aaa(monkeypatch):
    calls = []

    def aaa(start, end, fallback):
        calls.append((start, end))
        return pd.Series(0.05, index=pd.bdate_range("2010-01-01", "2027-12-31"))
    monkeypatch.setattr(live_mod, "aaa_yield", aaa)
    return calls


def provider(yf, store=None, edgar=None, data=None, trading=None, settings=None,
             universe=None):
    return LiveProvider(settings or load_settings(env={}), edgar or FakeEdgar(),
                        store or mock.Mock(), yf_module=yf, alpaca_data=data,
                        alpaca_trading=trading,
                        universe_df=universe if universe is not None else universe_df())


# ---- snapshot -----------------------------------------------------------------

def test_live_snapshot_uses_edgar_and_yf_extras(flat_aaa):
    idx = _index()
    spy, acme = market_pair(idx)
    info = {"forwardEps": 7.5, "targetMeanPrice": 123.0, "sharesOutstanding": 1.234e9}
    yf = FakeYF({"SPY": FakeTicker(spy), "ACME": FakeTicker(acme, info=info),
                 "^TNX": FakeTicker(tnx_frame(idx))})
    snap = provider(yf).snapshot("ACME", AS_OF)
    assert snap is not None
    assert snap.forward_eps == 7.5
    assert snap.analyst_target == 123.0
    assert snap.shares == 1.234e9
    assert snap.sector == sector_for_sic(3571) and snap.industry == industry_for_sic(3571)
    assert snap.price == pytest.approx(float(acme.loc[pd.Timestamp(AS_OF), "close"]))
    assert snap.rf == pytest.approx(0.04) and snap.aaa_yield == pytest.approx(0.05)


def test_live_snapshot_matches_backtest_pipeline(flat_aaa):
    """Same EDGAR facts and prices -> same snapshot as the HistoricalProvider, apart
    from the live-only extras."""
    idx = _index()
    spy, acme = market_pair(idx)
    yf = FakeYF({"SPY": FakeTicker(spy), "ACME": FakeTicker(acme),
                 "^TNX": FakeTicker(tnx_frame(idx))})
    live = provider(yf).snapshot("ACME", AS_OF)
    hist = make_provider().snapshot("ACME", AS_OF)
    assert live.beta == pytest.approx(hist.beta)
    assert replace(live, beta=hist.beta) == hist


def test_live_snapshot_ignores_nan_or_missing_extras(flat_aaa):
    idx = _index()
    spy, acme = market_pair(idx)
    info = {"forwardEps": float("nan"), "sharesOutstanding": None}
    yf = FakeYF({"SPY": FakeTicker(spy), "ACME": FakeTicker(acme, info=info),
                 "^TNX": FakeTicker(tnx_frame(idx))})
    snap = provider(yf).snapshot("ACME", AS_OF)
    hist = make_provider().snapshot("ACME", AS_OF)
    assert snap.forward_eps is None and snap.analyst_target is None
    assert snap.shares == hist.shares   # EDGAR count


def test_live_snapshot_none_without_price(flat_aaa):
    yf = FakeYF({"^TNX": FakeTicker(tnx_frame(_index()))})
    assert provider(yf).snapshot("ACME", AS_OF) is None


def test_universe_drops_reits():
    class Edgar(FakeEdgar):
        def submissions(self, cik):
            return {"sic": "6798"} if cik == 5678 else {"sic": "3571"}
    uni = pd.DataFrame({"ticker": ["ACME", "REIT"], "name": ["a", "r"], "cik": [1234, 5678]})
    assert provider(FakeYF({}), edgar=Edgar(), universe=uni).universe(TODAY) == ["ACME"]


def test_universe_drops_a_ticker_whose_edgar_lookup_fails(caplog):
    """One EDGAR failure must not abort the scan: the ticker is dropped (its SIC is
    unknown, so it could be a REIT) and logged; the others stay."""
    class Edgar(FakeEdgar):
        def submissions(self, cik):
            if cik == 5678:
                raise ConnectionError("EDGAR 503")
            return {"sic": "3571"}
    uni = pd.DataFrame({"ticker": ["ACME", "BAD", "ZED"], "name": ["a", "b", "z"],
                        "cik": [1234, 5678, 9999]})
    with caplog.at_level("WARNING"):
        got = provider(FakeYF({}), edgar=Edgar(), universe=uni).universe(TODAY)
    assert got == ["ACME", "ZED"]
    assert "BAD" in caplog.text and "EDGAR 503" in caplog.text


# ---- rates / calendar ---------------------------------------------------------

def test_risk_free_from_tnx():
    idx = pd.bdate_range("2026-11-02", "2026-12-04")
    yf = FakeYF({"^TNX": FakeTicker(tnx_frame(idx, pct=4.25))})
    assert provider(yf).risk_free(TODAY) == pytest.approx(0.0425)
    with pytest.raises(LookupError):
        provider(FakeYF({})).risk_free(TODAY)


def test_next_earnings_from_calendar():
    cal = {"Earnings Date": [date(2026, 12, 3), date(2027, 1, 28), date(2027, 1, 30)]}
    yf = FakeYF({"ACME": FakeTicker(calendar=cal), "BAD": FakeTicker(calendar=RuntimeError("x")),
                 "NONE": FakeTicker(calendar={})})
    p = provider(yf)
    assert p.next_earnings("ACME", TODAY) == date(2027, 1, 28)
    assert p.next_earnings("BAD", TODAY) is None
    assert p.next_earnings("NONE", TODAY) is None


def test_spot_none_when_last_bar_is_stale():
    s = load_settings(env={})
    assert s.trading.max_spot_age_days == 5
    idx = pd.bdate_range("2026-01-02", "2026-11-27")   # last bar Fri 2026-11-27
    frame = pd.DataFrame({"open": 1.0, "close": 2.0}, index=idx)
    p = provider(FakeYF({"ACME": FakeTicker(frame)}), settings=s)
    assert p.spot("ACME", date(2026, 12, 2)) == 2.0     # 5 calendar days old: ok
    assert p.spot("ACME", date(2026, 12, 3)) is None    # 6 days old: stale
    s.trading.max_spot_age_days = 10
    p = provider(FakeYF({"ACME": FakeTicker(frame)}), settings=s)
    assert p.spot("ACME", date(2026, 12, 3)) == 2.0


def test_closes_and_spot():
    idx = pd.bdate_range("2026-01-02", "2026-12-04")
    frame = pd.DataFrame({"open": range(len(idx)), "close": [float(i) for i in range(len(idx))]},
                         index=idx)
    p = provider(FakeYF({"ACME": FakeTicker(frame)}))
    c = p.closes("ACME", date(2026, 12, 3), 5)
    assert len(c) == 5 and c.index[-1] == date(2026, 12, 3)
    assert p.spot("ACME", TODAY) == float(len(idx) - 1)
    assert p.spot("NOPE", TODAY) is None


# ---- options ------------------------------------------------------------------

def raw_snapshot(bid, ask, iv=None, delta=None, volume=None):
    s = {"latestQuote": {"bp": bid, "ap": ask, "bs": 1, "as": 1, "t": "2026-12-04T20:59:59Z"}}
    if iv is not None:
        s["impliedVolatility"] = iv
    if delta is not None:
        s["greeks"] = {"delta": delta, "gamma": 0.0, "rho": 0.0, "theta": 0.0, "vega": 0.0}
    if volume is not None:
        s["dailyBar"] = {"o": 1, "h": 1, "l": 1, "c": 1, "v": volume, "t": "2026-12-04T05:00:00Z"}
    return s


def contracts_page(items, token=None):
    return SimpleNamespace(
        option_contracts=[SimpleNamespace(symbol=s, open_interest=oi) for s, oi in items],
        next_page_token=token)


def chain_mocks():
    near_atm = OptionContract("ACME", EXP_NEAR, 100.0)
    near_otm = OptionContract("ACME", EXP_NEAR, 110.0)
    far_atm = OptionContract("ACME", EXP_FAR, 100.0)
    data = mock.Mock()
    data.get_option_chain.return_value = {
        near_atm.symbol: raw_snapshot(4.0, 4.2, iv=0.31, delta=0.55, volume=120),
        near_otm.symbol: raw_snapshot(1.0, 1.1, iv=0.33, delta=0.25),
        far_atm.symbol: raw_snapshot(9.0, 9.5, iv=0.29, delta=0.6, volume=7),
        "ACME1270115C00100000": raw_snapshot(4.0, 4.2),     # adjusted root: skipped
        OptionContract("ACME", EXP_NEAR, 120.0).symbol: {},  # no quote: skipped
    }
    trading = mock.Mock()
    trading.get_option_contracts.side_effect = [
        contracts_page([(near_atm.symbol, "1234"), (near_otm.symbol, None)], token="p2"),
        contracts_page([(far_atm.symbol, "55")]),
    ]
    return data, trading, near_atm, near_otm, far_atm


def test_chain_merge_open_interest(tmp_path):
    idx = pd.bdate_range("2026-11-02", "2026-12-04")
    frame = pd.DataFrame({"open": 100.0, "close": 100.0}, index=idx)
    data, trading, near_atm, near_otm, far_atm = chain_mocks()
    store = Store(tmp_path / "db.sqlite")
    p = provider(FakeYF({"ACME": FakeTicker(frame)}), store=store, data=data, trading=trading)
    chain = p.option_chain("ACME", TODAY)

    (req,), _ = data.get_option_chain.call_args
    assert isinstance(req, OptionChainRequest) and req.underlying_symbol == "ACME"
    reqs = [c.args[0] for c in trading.get_option_contracts.call_args_list]
    assert all(isinstance(r, GetOptionContractsRequest) for r in reqs)
    assert reqs[0].underlying_symbols == ["ACME"] and reqs[0].status == AssetStatus.ACTIVE
    assert reqs[1].page_token == "p2"
    # Window: today .. the longest hold plus one LEAPS year (the synthetic chain horizon),
    # identical for the chain and the open-interest list; pages are large.
    hold = load_settings(env={}).exits.max_hold_days
    horizon = TODAY + timedelta(days=expiry_horizon_days(hold))
    assert horizon == TODAY + timedelta(days=913)   # same horizon as the synthetic chain
    for r in reqs:
        assert r.expiration_date_gte == TODAY and r.expiration_date_lte == horizon
        assert r.limit == live_mod.OPTION_CONTRACTS_PAGE_LIMIT >= 1000
    assert (req.expiration_date_gte, req.expiration_date_lte) == (TODAY, horizon)

    assert chain.underlying == "ACME" and chain.as_of == TODAY and chain.spot == 100.0
    by = {q.contract: q for q in chain.quotes}
    assert set(by) == {near_atm, near_otm, far_atm}
    q = by[near_atm]
    assert (q.bid, q.ask, q.iv, q.delta, q.open_interest, q.volume) == (4.0, 4.2, 0.31, 0.55, 1234, 120)
    assert by[near_otm].open_interest is None and by[near_otm].volume is None
    assert by[far_atm].open_interest == 55 and by[far_atm].volume == 7
    assert store.iv_history("ACME", TODAY) == [0.31]   # ATM IV of the ~30-day expiry


def test_january_leaps_beyond_max_hold_is_in_window():
    """choose_expiry caps the target at max_hold_days and takes the first expiry on or
    after it, often the next January LEAPS: that expiry must be quoted live too."""
    leaps = date(2029, 1, 19)
    assert (leaps - TODAY).days > load_settings(env={}).exits.max_hold_days
    lo, hi = provider(FakeYF({}))._expiry_window(TODAY)
    assert lo <= leaps <= hi


def test_chain_none_without_spot_or_quotes():
    data, trading, *_ = chain_mocks()
    assert provider(FakeYF({}), data=data, trading=trading).option_chain("ACME", TODAY) is None
    idx = pd.bdate_range("2026-11-02", "2026-12-04")
    frame = pd.DataFrame({"open": 100.0, "close": 100.0}, index=idx)
    data.get_option_chain.return_value = {}
    p = provider(FakeYF({"ACME": FakeTicker(frame)}), data=data, trading=trading)
    assert p.option_chain("ACME", TODAY) is None


def test_quote_and_open_quote_use_current_snapshot():
    c = OptionContract("ACME", EXP_NEAR, 100.0)
    data = mock.Mock()
    data.get_option_snapshot.return_value = {c.symbol: raw_snapshot(4.0, 4.2, iv=0.3, delta=0.5)}
    p = provider(FakeYF({}), data=data, trading=mock.Mock())
    q = p.quote(c, TODAY)
    (req,), _ = data.get_option_snapshot.call_args
    assert isinstance(req, OptionSnapshotRequest) and req.symbol_or_symbols == c.symbol
    assert (q.contract, q.bid, q.ask, q.iv, q.delta) == (c, 4.0, 4.2, 0.3, 0.5)
    assert p.open_quote(c, TODAY) == q
    data.get_option_snapshot.return_value = {}
    assert p.quote(c, TODAY) is None


def test_default_alpaca_clients_are_paper_and_need_keys(monkeypatch):
    """Without injected clients the provider builds them from settings.secrets, through
    the broker's gated factory: paper mode never yields paper=False."""
    s = load_settings(env={"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s",
                           "ALPACA_PAPER": "false"})
    idx = pd.bdate_range("2026-11-02", "2026-12-04")
    frame = pd.DataFrame({"open": 100.0, "close": 100.0}, index=idx)
    with mock.patch.object(ab, "TradingClient") as tc, \
            mock.patch.object(live_mod, "OptionHistoricalDataClient") as dc:
        dc.return_value.get_option_chain.return_value = {}
        provider(FakeYF({"ACME": FakeTicker(frame)}), settings=s).option_chain("ACME", TODAY)
        tc.assert_called_once_with("k", "s", paper=True)
        dc.assert_called_once_with("k", "s", raw_data=True)

    with mock.patch.object(ab, "TradingClient") as tc, \
            mock.patch.object(live_mod, "OptionHistoricalDataClient") as dc:
        p = provider(FakeYF({"ACME": FakeTicker(frame)}), settings=load_settings(env={}))
        with pytest.raises(MissingAlpacaKeys):
            p.option_chain("ACME", TODAY)
        tc.assert_not_called()
        dc.assert_not_called()
