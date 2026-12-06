from datetime import date
from types import SimpleNamespace

import pytest

from valbot.broker.base import Account
from valbot.broker.sim_broker import SimBroker, limit_price
from valbot.options.chain import OptionContract, OptionQuote
from valbot.orders import OrderIntent

C = OptionContract("ACME", date(2027, 1, 15), 100.0)


def quote(bid=4.0, ask=4.2):
    return OptionQuote(C, bid, ask)


def intent(side="buy", qty=2, limit=4.10, id=1):
    return OrderIntent(date(2026, 12, 4), "ACME", side, C, qty, limit, "t", "entry", id=id)


def broker(q=None, ratio=None, cash=10_000.0):
    return SimBroker(lambda c: q, 0.65, cash, fill_ratio_fn=ratio)


def test_buy_fills_at_limit_and_debits_cash():
    b = broker(quote())
    b.submit(intent())
    fills = b.poll_fills()
    assert [(f.intent_id, f.filled_qty, f.price) for f in fills] == [(1, 2, 4.10)]
    assert b.account().cash == pytest.approx(10_000 - (820 + 1.30))
    assert b.poll_fills() == []


def test_no_quote_no_fill():
    b = broker(None)
    assert isinstance(b.submit(intent()), str)
    assert b.poll_fills() == []
    assert b.account().cash == 10_000


def test_limit_price_buy_sell():
    cfg = SimpleNamespace(limit_spread_frac=0.25)
    q = quote(4.0, 4.4)
    assert limit_price(q, "buy", cfg) == pytest.approx(4.30)
    assert limit_price(q, "sell", cfg) == pytest.approx(4.10)


def test_partial_fill_records_filled_qty_only():
    b = broker(quote(), ratio=lambda i: 0.5)
    b.submit(intent(qty=4))
    fills = b.poll_fills()
    assert [f.filled_qty for f in fills] == [2]
    b.cancel_open()
    assert b.poll_fills() == []


def test_limit_below_mid_buy_does_not_fill():
    b = broker(quote(4.0, 4.4))
    b.submit(intent(limit=4.0))
    assert b.poll_fills() == []


def test_sell_credits_cash_reduces_holding_and_equity_marks_mid():
    b = broker(quote())
    b.submit(intent(qty=3, id=1))
    b.poll_fills()
    assert b.account().equity == pytest.approx(10_000 - 3 * 410 - 1.95 + 3 * 100 * 4.1)
    b.submit(intent("sell", qty=2, limit=4.0, id=2))
    f = b.poll_fills()
    assert f[0].filled_qty == 2 and f[0].price == 4.0
    acct = b.account()
    assert isinstance(acct, Account)
    assert acct.cash == pytest.approx(10_000 - 1230 - 1.95 + 800 - 1.30)
    assert acct.equity == pytest.approx(acct.cash + 100 * 4.1)


def test_missing_quote_marks_last_known_mid():
    qs = [quote()]
    b = SimBroker(lambda c: qs[0], 0.0, 1000.0)
    b.submit(intent(qty=1))
    b.poll_fills()
    qs[0] = None
    assert b.account().equity == pytest.approx(1000 - 410 + 410)


def test_submit_requires_intent_id():
    with pytest.raises(ValueError):
        broker(quote()).submit(intent(id=None))


def test_sell_more_than_held_fills_only_held_qty():
    b = broker(quote())
    b.submit(intent(qty=2, id=1))
    b.poll_fills()
    b.submit(intent("sell", qty=5, limit=4.0, id=2))
    f = b.poll_fills()
    assert [(x.intent_id, x.filled_qty) for x in f] == [(2, 2)]
    acct = b.account()
    assert acct.cash == pytest.approx(10_000 - 820 - 1.30 + 800 - 1.30)
    assert acct.equity == pytest.approx(acct.cash)


def test_sell_with_nothing_held_does_not_fill():
    b = broker(quote())
    b.submit(intent("sell", qty=1, limit=4.0))
    assert b.poll_fills() == []
    assert b.account().cash == 10_000


# ---- final review I5: option tick sizes ------------------------------------------

@pytest.mark.parametrize("price, side, expected", [
    (2.343, "buy", 2.35), (2.343, "sell", 2.34),     # below $3: $0.01 ticks
    (2.35, "buy", 2.35), (2.35, "sell", 2.35),       # already on the grid (float noise)
    (2.991, "buy", 3.00),
    (3.12, "buy", 3.15), (3.12, "sell", 3.10),       # $3 and above: $0.05 ticks
    (3.00, "buy", 3.00), (3.00, "sell", 3.00),
    (4.10, "buy", 4.10), (4.1049, "buy", 4.15), (3.996, "sell", 3.95),
    (12.30, "sell", 12.30), (0.004, "sell", 0.01),  # a sell never goes below one tick
])
def test_round_to_tick(price, side, expected):
    from valbot.broker.base import round_to_tick
    assert round_to_tick(price, side) == expected
