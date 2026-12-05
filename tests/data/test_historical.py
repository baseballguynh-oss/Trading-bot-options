import json
import math
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from valbot.config import load_settings
from valbot.data import rates as rates_mod
from valbot.data.cache import disk_cache
from valbot.data.historical import HistoricalProvider
from valbot.data.rates import RateHistory, value_asof
from valbot.data.universe import current_sp500, parse_sp500_html
from valbot.options.chain import OptionContract
from valbot.options.pricing import bs_call

FIXTURES = Path(__file__).parent.parent / "fixtures"
HOLIDAY = date(2021, 7, 5)          # Monday, Independence Day observed
AS_OF = date(2021, 9, 1)            # Wednesday; fixture facts give a full snapshot here
RV_TARGET = 0.20


class FakeEdgar:
    def __init__(self, subs: dict | None = None):
        self.facts = json.loads((FIXTURES / "companyfacts_sample.json").read_text())
        self.subs = subs if subs is not None else json.loads(
            (FIXTURES / "submissions_sample.json").read_text())
        self.calls: list[tuple[str, int]] = []

    def ticker_to_cik(self) -> dict[str, int]:
        return {"ACME": 1234, "REIT": 5678}

    def companyfacts(self, cik: int) -> dict:
        self.calls.append(("facts", cik))
        return self.facts

    def submissions(self, cik: int) -> dict:
        self.calls.append(("subs", cik))
        return self.subs


def _index(start="2015-01-02", end="2021-12-31") -> pd.DatetimeIndex:
    idx = pd.bdate_range(start, end)
    return idx[idx != pd.Timestamp(HOLIDAY)]


def alternating_frame(idx: pd.DatetimeIndex, rv: float = RV_TARGET, start: float = 50.0,
                      gap: float = 0.01) -> pd.DataFrame:
    """Daily log returns alternate +a/-a, so any 30-return window has sample stdev
    rv / sqrt(252) exactly. Opens sit `gap` below the close."""
    n_window = 30
    a = rv / math.sqrt(252) / math.sqrt(n_window / (n_window - 1))
    steps = np.where(np.arange(len(idx)) % 2 == 0, a, -a)
    steps[0] = 0.0
    close = start * np.exp(np.cumsum(steps))
    return pd.DataFrame({"open": close * (1 - gap), "close": close}, index=idx)


def market_pair(idx: pd.DatetimeIndex, beta: float = 1.5, seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    m = rng.normal(0.0004, 0.01, len(idx))
    m[0] = 0.0
    spy = 300 * np.exp(np.cumsum(m))
    stock = 50 * np.exp(np.cumsum(beta * m))
    return (pd.DataFrame({"open": spy, "close": spy}, index=idx),
            pd.DataFrame({"open": stock, "close": stock}, index=idx))


def flat_rates(rf: float = 0.04, aaa: float = 0.05) -> RateHistory:
    idx = pd.bdate_range("2010-01-01", "2021-12-31")
    return RateHistory(treasury_10y=pd.Series(rf, index=idx), aaa=pd.Series(aaa, index=idx))


def universe_df() -> pd.DataFrame:
    return pd.DataFrame({"ticker": ["ACME", "REIT", "LATE"], "name": ["Acme", "Reit", "Late"],
                         "cik": [1234, 5678, 9999]})


def make_provider(prices: dict[str, pd.DataFrame] | None = None, rates=None, edgar=None,
                  sic=None) -> HistoricalProvider:
    idx = _index()
    if prices is None:
        spy, acme = market_pair(idx)
        prices = {"SPY": spy, "ACME": acme}
    return HistoricalProvider(
        load_settings(env={}), edgar or FakeEdgar(), prices, rates or flat_rates(), universe_df(),
        sic if sic is not None else {"ACME": 3571, "REIT": 6798},
        iv_multiplier=1.1, splits=lambda t: pd.Series(dtype=float))


# ---- rates ----

def test_rates_no_lookahead():
    s = pd.Series([0.02, 0.03], index=pd.to_datetime(["2015-01-02", "2015-06-01"]))
    assert value_asof(s, date(2015, 5, 31)) == 0.02
    assert value_asof(s, date(2015, 6, 1)) == 0.03
    assert value_asof(s, date(2015, 6, 20)) == 0.03   # forward-filled
    assert value_asof(s, date(2014, 12, 31)) is None  # never back-filled from the future
    p = make_provider(rates=RateHistory(treasury_10y=s, aaa=s))
    assert p.risk_free(date(2015, 5, 31)) == 0.02


def test_aaa_yield_falls_back_to_constant_on_failure(monkeypatch, caplog):
    def boom(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(rates_mod.requests, "get", boom)
    s = rates_mod.aaa_yield(date(2020, 1, 1), date(2020, 1, 31), fallback=0.05)
    assert len(s) > 0 and (s == 0.05).all()
    assert "AAA" in caplog.text


def test_aaa_yield_parses_fred_csv(monkeypatch):
    class Resp:
        text = "observation_date,AAA\n2020-01-01,3.50\n2020-02-01,.\n2020-03-01,3.25\n"
        def raise_for_status(self):
            pass
    monkeypatch.setattr(rates_mod.requests, "get", lambda *a, **k: Resp())
    s = rates_mod.aaa_yield(date(2020, 1, 1), date(2020, 12, 31), fallback=0.05)
    assert list(s.round(6)) == [0.035, 0.0325]


# ---- prices / spot ----

def test_spot_none_on_holiday():
    p = make_provider()
    assert p.spot("ACME", HOLIDAY) is None
    assert p.spot("ACME", date(2021, 7, 3)) is None   # Saturday
    assert p.spot("ACME", date(2021, 7, 6)) is not None
    assert p.spot("NOPE", date(2021, 7, 6)) is None


def test_closes_end_inclusive_and_never_after_end():
    p = make_provider()
    c = p.closes("ACME", date(2021, 7, 6), 5)
    assert len(c) == 5 and c.index[-1] == date(2021, 7, 6)
    assert date(2021, 7, 5) not in c.index
    assert p.closes("NOPE", date(2021, 7, 6), 5).empty


# ---- snapshot ----

def test_snapshot_uses_only_past_prices_for_beta():
    idx = _index()
    spy, acme = market_pair(idx)
    base = make_provider(prices={"SPY": spy, "ACME": acme}).snapshot("ACME", AS_OF)
    assert base is not None
    assert base.beta == pytest.approx(1.5, abs=0.15)
    after = idx > pd.Timestamp(AS_OF)
    spy2, acme2 = spy.copy(), acme.copy()
    spy2.loc[after] *= 1.7
    acme2.loc[after] *= np.linspace(0.3, 3.0, after.sum())[:, None]
    moved = make_provider(prices={"SPY": spy2, "ACME": acme2}).snapshot("ACME", AS_OF)
    assert moved.beta == base.beta


def test_snapshot_fields_point_in_time():
    p = make_provider()
    s = p.snapshot("ACME", AS_OF)
    assert s.price == pytest.approx(p.spot("ACME", AS_OF))
    assert s.rf == 0.04 and s.aaa_yield == 0.05
    assert s.forward_eps is None and s.analyst_target is None
    assert s.shares == 100.0        # EDGAR cover-page count, not a live figure
    assert s.sic == 3571
    assert p.snapshot("ACME", HOLIDAY) is None


def test_snapshot_short_history_still_builds():
    idx = _index(start="2021-06-01")
    spy, acme = market_pair(idx)
    s = make_provider(prices={"SPY": spy, "ACME": acme}).snapshot("ACME", AS_OF)
    assert s is not None and 0.5 <= s.beta <= 2.5


def test_companyfacts_fetched_once_per_ticker():
    edgar = FakeEdgar()
    p = make_provider(edgar=edgar)
    p.snapshot("ACME", AS_OF)
    p.snapshot("ACME", date(2021, 9, 2))
    assert edgar.calls.count(("facts", 1234)) == 1


def test_sic_falls_back_to_submissions():
    p = make_provider(sic={})
    assert p.snapshot("ACME", AS_OF).sic == 3571     # submissions fixture "sic": "3571"


# ---- universe ----

def test_universe_parse():
    df = parse_sp500_html((FIXTURES / "sp500_wiki.html").read_text())
    assert list(df.columns) == ["ticker", "name", "cik"]
    assert len(df) == 5
    assert df["ticker"].tolist() == ["MMM", "AAPL", "BRK-B", "O", "MSFT"]
    assert df.loc[df.ticker == "BRK-B", "name"].item() == "Berkshire Hathaway"
    assert df.loc[df.ticker == "AAPL", "cik"].item() == 320193


def test_current_sp500_uses_cache(tmp_path, monkeypatch):
    html = (FIXTURES / "sp500_wiki.html").read_text()
    calls = []

    class Resp:
        text = html
        def raise_for_status(self):
            pass

    def fake_get(url, headers=None, timeout=None):
        calls.append(headers)
        return Resp()

    import valbot.data.universe as uni
    monkeypatch.setattr(uni.requests, "get", fake_get)
    a = current_sp500(tmp_path)
    b = current_sp500(tmp_path)
    assert len(calls) == 1 and "User-Agent" in calls[0]
    pd.testing.assert_frame_equal(a, b)


def test_provider_universe_drops_reits_and_unpriced():
    idx = _index()
    spy, acme = market_pair(idx)
    reit = acme.copy()
    late = acme.loc[acme.index >= pd.Timestamp("2022-01-01")]
    p = make_provider(prices={"SPY": spy, "ACME": acme, "REIT": reit, "LATE": late})
    assert p.universe(AS_OF) == ["ACME"]


# ---- options ----

def test_option_chain_iv_multiplier():
    idx = _index()
    spy, _ = market_pair(idx)
    p = make_provider(prices={"SPY": spy, "ACME": alternating_frame(idx)})
    chain = p.option_chain("ACME", AS_OF)
    assert chain is not None and chain.quotes
    assert chain.spot == pytest.approx(p.spot("ACME", AS_OF))
    assert all(q.iv == pytest.approx(RV_TARGET * 1.1) for q in chain.quotes)
    assert p.option_chain("ACME", HOLIDAY) is None


def test_option_chain_horizon_follows_max_hold_days():
    p = make_provider()
    full = max(p.option_chain("ACME", AS_OF).expiries())
    assert (full - AS_OF).days <= 548 + 365
    p.settings.exits.max_hold_days = 200
    short = max(p.option_chain("ACME", AS_OF).expiries())
    assert (short - AS_OF).days <= 200 + 365 < (full - AS_OF).days


def test_option_chain_none_with_too_little_history():
    idx = _index(start="2021-08-20")
    spy, _ = market_pair(idx)
    p = make_provider(prices={"SPY": spy, "ACME": alternating_frame(idx)})
    assert p.option_chain("ACME", AS_OF) is None


def test_quote_from_close_and_open_quote_from_open():
    idx = _index()
    spy, _ = market_pair(idx)
    frame = alternating_frame(idx)
    p = make_provider(prices={"SPY": spy, "ACME": frame})
    c = OptionContract("ACME", date(2022, 1, 21), 50.0)
    T = (c.expiry - AS_OF).days / 365
    iv = RV_TARGET * 1.1
    close = float(frame.loc[pd.Timestamp(AS_OF), "close"])
    open_ = float(frame.loc[pd.Timestamp(AS_OF), "open"])
    q = p.quote(c, AS_OF)
    o = p.open_quote(c, AS_OF)
    assert q.mid == pytest.approx(bs_call(close, 50.0, T, 0.04, iv))
    assert o.mid == pytest.approx(bs_call(open_, 50.0, T, 0.04, iv))
    assert o.mid < q.mid
    assert q.ask - q.bid == pytest.approx(max(0.05, 0.05 * q.mid))
    assert p.quote(c, HOLIDAY) is None and p.open_quote(c, HOLIDAY) is None
    assert p.quote(OptionContract("ACME", AS_OF, 50.0), AS_OF) is None  # expired


# ---- earnings calendar ----

def test_next_earnings_is_next_periodic_filing_after_as_of():
    p = make_provider()
    assert p.next_earnings("ACME", date(2021, 5, 4)) == date(2021, 5, 5)
    assert p.next_earnings("ACME", date(2021, 5, 5)) == date(2021, 8, 5)   # strictly after
    assert p.next_earnings("ACME", date(2021, 8, 5)) is None


def test_next_earnings_none_before_recent_window_when_older_pages_exist():
    subs = json.loads((FIXTURES / "submissions_sample.json").read_text())
    subs["filings"]["files"] = [{"name": "CIK0000001234-submissions-001.json"}]
    p = make_provider(edgar=FakeEdgar(subs=subs))
    assert p.next_earnings("ACME", date(2020, 6, 1)) is None
    assert p.next_earnings("ACME", date(2021, 3, 1)) == date(2021, 5, 5)


# ---- disk cache ----

def test_disk_cache_roundtrip_and_expiry(tmp_path):
    calls = []

    def frame_loader():
        calls.append(1)
        return pd.DataFrame({"close": [1.0, 2.0]}, index=pd.to_datetime(["2020-01-02", "2020-01-03"]))

    a = disk_cache(tmp_path, "px", 1, frame_loader)
    b = disk_cache(tmp_path, "px", 1, frame_loader)
    assert len(calls) == 1
    pd.testing.assert_frame_equal(a, b, check_freq=False)
    disk_cache(tmp_path, "px", 0, frame_loader)
    assert len(calls) == 2
    assert disk_cache(tmp_path, "obj", 1, lambda: {"x": [1, 2]}) == {"x": [1, 2]}
    assert disk_cache(tmp_path, "obj", 1, lambda: {"x": "fresh"}) == {"x": [1, 2]}


# ---- live network (skipped by default) ----

@pytest.mark.network
def test_live_wikipedia_and_fred(tmp_path):
    df = current_sp500(tmp_path)
    assert len(df) > 400 and {"ticker", "name", "cik"} <= set(df.columns)
    assert "BRK-B" in set(df.ticker)
    aaa = rates_mod.aaa_yield(date(2020, 1, 1), date(2020, 12, 31), fallback=-1.0)
    assert (aaa > 0).all() and (aaa < 0.2).all()


# ---- split basis (R12) and price adjustment (I1) ----

def test_split_after_as_of_leaves_valuation_unchanged():
    """yfinance back-adjusts pre-split prices; EDGAR per-share facts must be put on the
    same (today's) basis, so P/E and market cap do not move."""
    idx = _index()
    spy, acme = market_pair(idx)
    split_day = pd.Timestamp("2021-10-01")
    adjusted = acme.copy()
    adjusted.loc[adjusted.index < split_day] /= 4.0
    plain = make_provider(prices={"SPY": spy, "ACME": acme}).snapshot("ACME", AS_OF)
    p = HistoricalProvider(
        load_settings(env={}), FakeEdgar(), {"SPY": spy, "ACME": adjusted}, flat_rates(),
        universe_df(), {"ACME": 3571}, iv_multiplier=1.1,
        splits=lambda t: pd.Series([4.0], index=[split_day]))
    split = p.snapshot("ACME", AS_OF)
    assert split.price == pytest.approx(plain.price / 4)
    assert split.price / split.eps[-1] == pytest.approx(plain.price / plain.eps[-1])
    assert split.price / split.ttm_eps == pytest.approx(plain.price / plain.ttm_eps)
    assert split.market_cap == pytest.approx(plain.market_cap)
    assert split.beta == pytest.approx(plain.beta)


def test_load_history_is_split_adjusted_not_dividend_adjusted(tmp_path, monkeypatch):
    import yfinance

    from valbot.data import prices as prices_mod
    seen = {}

    class FakeTicker:
        def __init__(self, symbol):
            seen["symbol"] = symbol

        def history(self, start, end, auto_adjust):
            seen["auto_adjust"] = auto_adjust
            idx = pd.DatetimeIndex(["2020-01-02", "2020-01-03"]).tz_localize("America/New_York")
            return pd.DataFrame({"Open": [10.0, 11.0], "High": [12.0, 12.0], "Low": [9.0, 9.0],
                                 "Close": [11.0, 11.5], "Adj Close": [10.5, 11.0],
                                 "Volume": [1, 1]}, index=idx)

    monkeypatch.setattr(yfinance, "Ticker", FakeTicker)
    out = prices_mod.load_history(["ACME"], date(2020, 1, 1), date(2020, 1, 3), tmp_path)
    df = out["ACME"]
    assert seen["auto_adjust"] is False
    assert list(df.columns) == ["open", "close"]
    assert df["close"].tolist() == [11.0, 11.5]        # Close, not Adj Close
    assert df["open"].tolist() == [10.0, 11.0]
    assert df.index.tz is None and df.index[0] == pd.Timestamp("2020-01-02")
