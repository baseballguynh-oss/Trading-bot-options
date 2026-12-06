from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from tests.fakes import FakeProvider, make_closes, peer_snapshots
from valbot.backtest.engine import BacktestResult, compute_metrics, run_backtest
from valbot.broker.base import limit_price, round_to_tick
from valbot.config import load_settings
from valbot.store import Store
from valbot.strategy import Calibration

START = date(2025, 1, 6)  # a Monday
N_DAYS = 60
TICKERS = ("P", "Q", "CHEAP")


@pytest.fixture
def settings():
    s = load_settings(env={})
    s.options.mc_paths = 500
    return s


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def _days(n=N_DAYS):
    return [d.date() for d in pd.bdate_range(START, periods=n)]


def _scripted(hist_last: float, path: list[float], seed: int) -> pd.Series:
    """~300 days of random-walk history ending the business day before START, then
    the scripted daily closes (a tiny alternating wiggle keeps realized vol non-zero)."""
    hist = make_closes(hist_last, START - timedelta(days=3), n=300, vol=0.60, seed=seed)
    wiggle = [1.0 + (0.002 if i % 2 else -0.002) for i in range(len(path))]
    tail = pd.Series([p * w for p, w in zip(path, wiggle)], index=_days(len(path)))
    return pd.concat([hist, tail])


def market(open_mult: float = 1.0) -> tuple[dict, dict, dict]:
    """P and Q stay near fair value; CHEAP (consensus ~148) sits at 93 for 10 days,
    climbs to 165 by day 40 and stays there. SPY defines the trading days."""
    snaps = {t: s for t, s in peer_snapshots().items() if t in TICKERS}
    rise = [93.0] * 10 + list(np.linspace(93.0, 165.0, 31))[1:] + [165.0] * 20
    closes = {
        "P": _scripted(102.0, [102.0] * N_DAYS, 1),
        "Q": _scripted(111.0, [111.0] * N_DAYS, 2),
        "CHEAP": _scripted(93.0, rise, 3),
        "SPY": pd.Series([500.0] * N_DAYS, index=_days()),
    }
    opens = {t: s * open_mult for t, s in closes.items()}
    return snaps, closes, opens


def provider(settings, open_mult: float = 1.0) -> FakeProvider:
    snaps, closes, opens = market(open_mult)
    return FakeProvider(START, settings.backtest, snaps=snaps, closes=closes, opens=opens)


def run(settings, store, p=None, seed=42, n=N_DAYS) -> BacktestResult:
    p = p or provider(settings)
    days = _days(n)
    return run_backtest(p, settings, Calibration.default(), days[0], days[-1], store, seed=seed)


# ---- metrics --------------------------------------------------------------

def _leg(ticker, first, entry, exit_, premium, qty, exit_price, reason, rolls=0, fees=0.0):
    return {"ticker": ticker, "first_entry_date": first.isoformat(),
            "entry_date": entry.isoformat(), "exit_date": exit_.isoformat(),
            "entry_premium": premium, "qty": qty, "exit_price": exit_price,
            "return_pct": exit_price / premium - 1,
            "pnl": (exit_price - premium) * qty * 100, "fees": fees,
            "exit_reason": reason, "rolls": rolls}


def test_metrics_hand_example():
    d0 = date(2024, 1, 1)
    trades = pd.DataFrame([
        _leg("A", d0, d0, d0 + timedelta(days=10), 1.0, 1, 1.5, "target"),
        _leg("B", d0, d0, d0 + timedelta(days=20), 1.0, 1, 0.5, "premium_stop"),
        _leg("C", d0, d0, d0 + timedelta(days=30), 1.0, 1, 2.0, "target"),
        _leg("D", d0, d0, d0 + timedelta(days=40), 1.0, 1, 0.8, "backtest_end"),
    ])
    idx = [date(2024, 1, 1), date(2024, 7, 1), date(2025, 1, 1), date(2026, 1, 1)]
    equity = pd.Series([100.0, 120.0, 90.0, 135.0], index=idx)
    m = compute_metrics(trades, equity)
    assert m["n_trades"] == 4
    assert m["win_rate"] == pytest.approx(0.5)
    assert m["avg_return"] == pytest.approx(0.2)
    assert m["median_return"] == pytest.approx(0.15)
    assert m["max_drawdown"] == pytest.approx(0.25)
    assert m["total_return"] == pytest.approx(0.35)
    years = (idx[-1] - idx[0]).days / 365.25
    assert m["cagr"] == pytest.approx(1.35 ** (1 / years) - 1)
    assert m["avg_days_held"] == pytest.approx(25.0)
    assert m["exits_by_reason"] == {"target": 2, "premium_stop": 1, "backtest_end": 1}
    assert m["rolls"] == 0
    assert m["roll_win_rate"] is None


def test_metrics_rolled_chain_is_one_trade_net_of_fees():
    first, roll_day, end = date(2024, 1, 1), date(2024, 6, 1), date(2024, 9, 1)
    trades = pd.DataFrame([
        # leg 1: 2 contracts at 2.00 sold at 1.50 on the roll (pnl -100, fees 2.60)
        _leg("A", first, first, roll_day, 2.0, 2, 1.5, "roll", fees=2.6),
        # leg 2: 3 contracts at 1.00 sold at 2.00 on target (pnl +300, fees 3.90)
        _leg("A", first, roll_day, end, 1.0, 3, 2.0, "target", rolls=1, fees=3.9),
        _leg("B", first, first, first + timedelta(days=10), 1.0, 1, 0.5, "premium_stop",
             fees=1.3),
    ])
    m = compute_metrics(trades, pd.Series(dtype=float))
    assert m["n_trades"] == 2
    a = (200 - 6.5) / 700  # net pnl / premium paid across both legs
    b = (-50 - 1.3) / 100
    assert m["avg_return"] == pytest.approx((a + b) / 2)
    assert m["win_rate"] == pytest.approx(0.5)
    assert m["avg_days_held"] == pytest.approx(((end - first).days + 10) / 2)
    assert m["exits_by_reason"] == {"target": 1, "premium_stop": 1}
    assert m["rolls"] == 1
    assert m["roll_win_rate"] == pytest.approx(1.0)


def test_metrics_empty():
    m = compute_metrics(pd.DataFrame(), pd.Series(dtype=float))
    assert m["n_trades"] == 0 and m["exits_by_reason"] == {} and m["rolls"] == 0
    assert m["roll_win_rate"] is None


# ---- engine ---------------------------------------------------------------

def test_engine_end_to_end_tiny(settings, store):
    res = run(settings, store)
    assert isinstance(res.run_id, int)
    assert len(res.trades) == 1
    t = res.trades.iloc[0]
    assert t["ticker"] == "CHEAP"
    assert t["exit_reason"] == "target"
    assert t["return_pct"] > 0
    assert res.metrics["n_trades"] == 1
    assert res.metrics["exits_by_reason"] == {"target": 1}
    assert res.metrics["avg_return"] > 0
    curve = store.equity_curve()
    assert list(curve.index) == _days()
    assert list(res.equity.index) == _days()
    assert store.open_positions() == []
    assert res.equity.iloc[-1] > settings.backtest.initial_equity


def test_next_day_execution(settings, store):
    # Opens are 3% above closes, so open- and close-priced quotes differ.
    p = provider(settings, open_mult=1.03)
    run(settings, store, p=p, n=5)
    pos = store.get_position(1)
    assert pos is not None
    d0, d1 = _days(2)
    intent = store.get_intent(1)
    assert intent.as_of == d0 and intent.kind == "entry"
    assert pos.entry_date == d1
    def tick_limit(q):  # execution re-prices, then rounds a buy up to the exchange tick
        return round_to_tick(limit_price(q, "buy", settings.options), "buy")
    assert pos.entry_premium == pytest.approx(tick_limit(p.open_quote(pos.contract, d1)))
    for wrong in (p.quote(pos.contract, d1), p.quote(pos.contract, d0),
                  p.open_quote(pos.contract, d0)):
        assert pos.entry_premium != pytest.approx(tick_limit(wrong))


def test_open_positions_closed_at_end(settings, store):
    res = run(settings, store, n=5)
    assert store.open_positions() == []
    assert len(res.trades) == 1
    assert res.trades.iloc[0]["exit_reason"] == "backtest_end"
    assert res.metrics["exits_by_reason"] == {"backtest_end": 1}
    last = _days(5)[-1]
    assert res.trades.iloc[0]["exit_date"] == last.isoformat()


def test_engine_deterministic(settings):
    a, b = Store(":memory:"), Store(":memory:")
    try:
        m1 = run(settings, a, n=15).metrics
        m2 = run(settings, b, n=15).metrics
    finally:
        a.close()
        b.close()
    assert m1 == m2


def test_requires_fresh_store(settings, store):
    run(settings, store, n=3)  # leaves a closed trade behind
    with pytest.raises(ValueError, match="fresh store"):
        run(settings, store, n=3)


def test_requires_store_without_open_positions(settings, store):
    from valbot.exits import OpenPosition
    from valbot.options.chain import OptionContract
    d = _days(1)[0]
    store.open_position(OpenPosition(None, "P", "Industrials",
                                     OptionContract("P", date(2026, 1, 16), 100.0),
                                     1, 5.0, 100.0, d, d, 0))
    with pytest.raises(ValueError, match="fresh store"):
        run(settings, store, n=3)


class NoFinalQuote(FakeProvider):
    """Close quotes vanish on `last` (e.g. a halt); opens still quote."""

    def __init__(self, *a, last, **kw):
        super().__init__(*a, **kw)
        self.last = last

    def quote(self, contract, as_of):
        return None if as_of == self.last else super().quote(contract, as_of)


def test_end_without_quote_closes_at_last_mark(settings, store):
    days = _days(5)
    snaps, closes, opens = market()
    p = NoFinalQuote(START, settings.backtest, snaps=snaps, closes=closes, opens=opens,
                     last=days[-1])
    res = run(settings, store, p=p, n=5)
    assert store.open_positions() == []
    (t,) = res.trades.itertuples()
    assert t.exit_reason == "backtest_end" and "last mark" in t.exit_text
    assert t.exit_date == days[-1].isoformat()
    pos = store.get_position(t.id)
    # the last mark seen is the final day's open quote (used at the open execution)
    assert t.exit_price == pytest.approx(p.open_quote(pos.contract, days[-1]).mid)


def test_final_close_never_buys_a_released_roll_in(settings, store):
    """A roll_out filling at the final day's open releases its roll_in dated that day;
    the closing step must not buy it (no new position on the last day)."""
    from valbot.backtest.engine import _close_all, _Pricing
    from valbot.broker.sim_broker import SimBroker
    from valbot.options.chain import OptionContract
    from valbot.orders import OrderIntent
    p = provider(settings)
    day = _days(5)[-1]
    c = OptionContract("CHEAP", date(2026, 1, 16), 90.0)
    iid = store.save_intent(day, OrderIntent(day, "CHEAP", "buy", c, 1, 5.0, "roll",
                                             "roll_in", position_id=1))
    pricing = _Pricing(p)
    pricing.day = day
    broker = SimBroker(pricing.quote, 0.65, 100_000.0)
    _close_all(day, p, broker, store, settings, pricing)
    assert store.open_positions() == [] and store.closed_trades().empty
    assert store.intent_status(iid) == "cancelled"
