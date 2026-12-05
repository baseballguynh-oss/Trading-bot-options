from datetime import date

import numpy as np
import pytest

from valbot.config import load_settings
from valbot.options.chain import OptionContract, OptionQuote
from valbot.options.filters import iv_rank, liquidity_ok, passes_filters


@pytest.fixture
def ocfg():
    return load_settings(env={}).options


def make_quote(bid=4.9, ask=5.1, oi=500, vol=50):
    return OptionQuote(
        OptionContract("ACME", date(2027, 1, 15), 100.0),
        bid=bid, ask=ask, iv=0.3, delta=0.7, open_interest=oi, volume=vol,
    )


def test_true_rank():
    hist = np.linspace(0.2, 0.4, 252)
    rank, kind = iv_rank(0.35, hist, [])
    assert rank == pytest.approx(75.0)
    assert kind == "true"


def test_proxy_rank_when_short_history():
    rank, kind = iv_rank(0.25, [0.3] * 10, np.linspace(0.1, 0.3, 252))
    assert rank == pytest.approx(75.0)
    assert kind == "proxy"


def test_rank_clamped_and_none_cases():
    hist = np.linspace(0.2, 0.4, 252)
    assert iv_rank(0.9, hist, [])[0] == 100.0
    assert iv_rank(0.1, hist, [])[0] == 0.0
    assert iv_rank(0.3, [0.2] * 252, [])[0] is None
    assert iv_rank(0.3, [], [])[0] is None


def test_liquidity_ok_passes(ocfg):
    ok, reason = liquidity_ok(make_quote(), ocfg)
    assert ok, reason


def test_liquidity_fail_reasons(ocfg):
    ok, reason = liquidity_ok(make_quote(oi=50), ocfg)
    assert not ok and "open interest" in reason
    ok, reason = liquidity_ok(make_quote(bid=4.6, ask=5.4), ocfg)
    assert not ok and "spread" in reason
    ok, reason = liquidity_ok(make_quote(vol=5), ocfg)
    assert not ok and "volume" in reason
    ok, reason = liquidity_ok(make_quote(oi=None), ocfg)
    assert not ok and "open interest" in reason
    ok, reason = liquidity_ok(make_quote(vol=None), ocfg)
    assert not ok and "volume" in reason
    ok, reason = liquidity_ok(make_quote(bid=0.0, ask=0.0), ocfg)
    assert not ok and "no valid mid" in reason


def test_iv_rank_blocks(ocfg):
    ok, reasons = passes_filters(make_quote(), 60.0, ocfg)
    assert not ok and any("IV rank" in r for r in reasons)


def test_passes_filters_ok_and_rank_unavailable(ocfg):
    assert passes_filters(make_quote(), 40.0, ocfg) == (True, [])
    ok, reasons = passes_filters(make_quote(), None, ocfg)
    assert ok and any("IV rank unavailable" in r for r in reasons)
