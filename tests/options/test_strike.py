from dataclasses import replace
from datetime import date

import numpy as np

from valbot.config import load_settings
from valbot.options.chain import OptionQuote, build_synthetic_chain
from valbot.options.strike import candidate_strikes, choose_strike, simulate_ev

AS_OF = date(2026, 12, 4)
SPOT = 100.0
R = 0.04


def _setup(iv=0.25):
    s = load_settings(env={})
    opts = s.options.model_copy(update={"mc_paths": 2000})
    chain = build_synthetic_chain("ACME", AS_OF, SPOT, iv, R, s.backtest)
    expiry = min(chain.expiries(), key=lambda d: abs((d - AS_OF).days - 365))
    return chain, expiry, opts, s.exits


def _rng():
    return np.random.default_rng(7)


def test_candidates_labels():
    chain, expiry, opts, _ = _setup()
    c = candidate_strikes(chain, expiry, SPOT, 140.0, opts)
    assert set(c) == {"atm", "itm", "consensus"}
    assert c["atm"].contract.strike == 100.0
    assert c["itm"].contract.strike < 100.0
    assert c["consensus"].contract.strike == 140.0


def test_deterministic_with_seed():
    chain, expiry, opts, ex = _setup()
    q = chain.nearest_strike(expiry, 100.0)
    a = simulate_ev(q, SPOT, 140.0, 0.02, 0.7, R, AS_OF, opts, ex, _rng())
    b = simulate_ev(q, SPOT, 140.0, 0.02, 0.7, R, AS_OF, opts, ex, _rng())
    assert a.ev == b.ev


def test_no_edge_no_trade():
    chain, expiry, opts, ex = _setup()
    ch = choose_strike(chain, expiry, SPOT, 140.0, 0.02, 0.0, R, AS_OF, opts, ex, _rng())
    assert len(ch.evals) == 3
    assert all(e.ev < 0.20 for e in ch.evals)
    assert ch.quote is None
    assert all(f"{e.ev:.2f}" in ch.reason for e in ch.evals)


def test_strong_edge_trades():
    chain, expiry, opts, ex = _setup(0.25)
    ch = choose_strike(chain, expiry, SPOT, 140.0, 0.02, 1.0, R, AS_OF, opts, ex, _rng())
    assert ch.quote is not None
    best = max(ch.evals, key=lambda e: e.ev)
    assert best.ev >= 0.20
    assert best.p_hit_consensus > 0.8


def test_wide_spread_lowers_ev():
    chain, expiry, opts, ex = _setup()
    q = chain.nearest_strike(expiry, 100.0)
    wide = replace(q, bid=q.ask - 4 * (q.ask - q.bid))
    a = simulate_ev(q, SPOT, 140.0, 0.02, 1.0, R, AS_OF, opts, ex, _rng())
    b = simulate_ev(wide, SPOT, 140.0, 0.02, 1.0, R, AS_OF, opts, ex, _rng())
    assert b.ev < a.ev


def test_bad_iv_candidate_skipped():
    chain, expiry, opts, ex = _setup()
    q = chain.nearest_strike(expiry, 100.0)
    bad = replace(q, iv=float("nan"))
    r = simulate_ev(bad, SPOT, 140.0, 0.02, 1.0, R, AS_OF, opts, ex, _rng())
    assert r.ev is None and "skipped" in r.reason


def test_skipped_candidate_label_and_strike_in_choice_reason():
    chain, expiry, opts, ex = _setup()
    atm = chain.nearest_strike(expiry, 100.0)
    chain.quotes[chain.quotes.index(atm)] = replace(atm, iv=float("nan"))
    ch = choose_strike(chain, expiry, SPOT, 140.0, 0.02, 1.0, R, AS_OF, opts, ex, _rng())
    assert "atm K=100 skipped" in ch.reason
