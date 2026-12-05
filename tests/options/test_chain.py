from datetime import date

from valbot.config import load_settings
from valbot.options.chain import (
    OptionContract,
    build_synthetic_chain,
    strike_step,
    synthetic_expiries,
    synthetic_quote,
)
from valbot.options.pricing import bs_call


def test_occ_symbol():
    assert OptionContract("AAPL", date(2025, 1, 17), 150).symbol == "AAPL250117C00150000"
    assert OptionContract("AAPL", date(2025, 1, 17), 72.5).symbol == "AAPL250117C00072500"


def test_third_fridays():
    as_of = date(2026, 12, 4)
    ex = synthetic_expiries(as_of)
    assert ex[0] == date(2026, 12, 18)
    for d in (date(2027, 1, 15), date(2028, 1, 21), date(2029, 1, 19)):
        assert d in ex
    assert max(ex) <= date(2029, 6, 5)
    assert ex == sorted(set(ex))


def test_synthetic_chain_prices():
    bt = load_settings(env={}).backtest
    as_of = date(2026, 12, 4)
    chain = build_synthetic_chain("AAPL", as_of, 100.0, 0.2, 0.05, bt)
    exp = min(chain.expiries(), key=lambda d: abs((d - as_of).days - 365))
    q = chain.nearest_strike(exp, 100.0)
    assert q.contract.strike == 100.0
    T = (exp - as_of).days / 365
    ref = bs_call(100.0, 100.0, T, 0.05, 0.2)
    assert abs(q.mid - ref) / ref < 0.01
    assert abs((q.ask - q.bid) - max(0.05, 0.05 * q.mid)) < 1e-9
    assert chain.atm_iv(365) == 0.2


def test_strike_grid():
    assert strike_step(40) == 2.5
    bt = load_settings(env={}).backtest
    chain = build_synthetic_chain("X", date(2026, 12, 4), 40.0, 0.3, 0.05, bt)
    strikes = sorted({q.contract.strike for q in chain.quotes})
    assert strikes[0] == 20.0 and strikes[-1] == 60.0
    assert all(abs(b - a - 2.5) < 1e-9 for a, b in zip(strikes, strikes[1:]))


def test_synthetic_quote_matches_chain_entry():
    bt = load_settings(env={}).backtest
    as_of = date(2026, 12, 4)
    chain = build_synthetic_chain("AAPL", as_of, 100.0, 0.2, 0.05, bt)
    for q in chain.quotes[::7]:
        assert synthetic_quote(q.contract, as_of, 100.0, 0.2, 0.05, bt) == q


def test_synthetic_quote_none_at_or_after_expiry():
    bt = load_settings(env={}).backtest
    c = OptionContract("AAPL", date(2026, 12, 4), 100.0)
    assert synthetic_quote(c, date(2026, 12, 4), 100.0, 0.2, 0.05, bt) is None
