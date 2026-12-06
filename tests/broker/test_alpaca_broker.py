"""AlpacaBroker with a mocked TradingClient (no network). Safety first: the client is
only ever built with paper=False after the live gate passed."""
from datetime import date
from types import SimpleNamespace
from unittest import mock

import pytest
from alpaca.trading.enums import OrderSide, PositionIntent, QueryOrderStatus, TimeInForce
from alpaca.trading.requests import LimitOrderRequest

from valbot.broker import alpaca_broker as ab
from valbot.broker.alpaca_broker import AlpacaBroker, MissingAlpacaKeys
from valbot.broker.base import Account
from valbot.config import load_settings
from valbot.options.chain import OptionContract
from valbot.orders import OrderIntent
from valbot.risk import LIVE_PHRASE, LiveTradingRefused
from valbot.store import Store

KEYS = {"ALPACA_API_KEY": "k-test", "ALPACA_SECRET_KEY": "s-test"}
C = OptionContract("ACME", date(2027, 1, 15), 100.0)


def settings(mode="paper", paper="true", keys=True):
    env = dict(KEYS) if keys else {}
    env["ALPACA_PAPER"] = paper
    s = load_settings(env=env)
    s.trading.mode = mode
    return s


def NONE_RECORDED(_intent_id):  # noqa: N802
    return 0


def never_prompted(_prompt):
    raise AssertionError("must not prompt")


@pytest.fixture
def client_cls():
    with mock.patch.object(ab, "TradingClient") as cls:
        yield cls


def intent(side="buy", qty=3, limit=4.1049, id=7):
    return OrderIntent(date(2026, 12, 4), "ACME", side, C, qty, limit, "t", "entry", id=id)


def order(client_order_id, filled_qty, avg, symbol=None):
    return SimpleNamespace(client_order_id=client_order_id, symbol=symbol or C.symbol,
                           filled_qty=None if filled_qty is None else str(filled_qty),
                           filled_avg_price=None if avg is None else str(avg))


# ---- paper/live gate ----------------------------------------------------------

def test_alpaca_paper_flag(client_cls):
    AlpacaBroker(settings(), input_fn=never_prompted, recorded_qty=NONE_RECORDED)
    client_cls.assert_called_once_with("k-test", "s-test", paper=True)


def test_paper_mode_with_alpaca_paper_false_stays_paper(client_cls):
    """mode paper + ALPACA_PAPER=false is a mismatch: fail closed to paper=True."""
    AlpacaBroker(settings(mode="paper", paper="false"), input_fn=never_prompted,
                 recorded_qty=NONE_RECORDED)
    client_cls.assert_called_once_with("k-test", "s-test", paper=True)
    for call in client_cls.call_args_list:
        assert call.kwargs.get("paper") is True


def test_alpaca_live_requires_confirmation(client_cls):
    with pytest.raises(LiveTradingRefused):
        AlpacaBroker(settings(mode="live", paper="false"), input_fn=lambda _: "yes",
                     recorded_qty=NONE_RECORDED)
    client_cls.assert_not_called()


def test_live_mode_with_alpaca_paper_true_refused(client_cls):
    with pytest.raises(LiveTradingRefused):
        AlpacaBroker(settings(mode="live", paper="true"), input_fn=never_prompted,
                     recorded_qty=NONE_RECORDED)
    client_cls.assert_not_called()


def test_live_client_built_only_after_confirmation(client_cls):
    order_of_events = []

    def confirm(_prompt):
        order_of_events.append("prompt")
        assert not client_cls.called
        return LIVE_PHRASE

    client_cls.side_effect = lambda *a, **k: order_of_events.append("client") or mock.Mock()
    AlpacaBroker(settings(mode="live", paper="false"), input_fn=confirm, recorded_qty=NONE_RECORDED)
    assert order_of_events == ["prompt", "client"]
    client_cls.assert_called_once_with("k-test", "s-test", paper=False)


@pytest.mark.parametrize("mode,paper", [("paper", "true"), ("live", "false")])
def test_missing_keys_raise_before_any_client(client_cls, mode, paper):
    with pytest.raises(MissingAlpacaKeys, match="ALPACA_API_KEY"):
        AlpacaBroker(settings(mode=mode, paper=paper, keys=False), input_fn=never_prompted,
                     recorded_qty=NONE_RECORDED)
    client_cls.assert_not_called()


def test_one_blank_key_is_missing(client_cls):
    s = load_settings(env={"ALPACA_API_KEY": "k-test", "ALPACA_SECRET_KEY": ""})
    with pytest.raises(MissingAlpacaKeys, match="ALPACA_SECRET_KEY"):
        AlpacaBroker(s, input_fn=never_prompted, recorded_qty=NONE_RECORDED)
    client_cls.assert_not_called()


# ---- orders -------------------------------------------------------------------

def test_submit_builds_limit_day_order(client_cls):
    client = client_cls.return_value
    client.submit_order.return_value = SimpleNamespace(id="ord-1")
    b = AlpacaBroker(settings(), input_fn=never_prompted, recorded_qty=NONE_RECORDED)
    assert b.submit(intent()) == "ord-1"
    (req,), _ = client.submit_order.call_args
    assert isinstance(req, LimitOrderRequest)
    assert req.symbol == C.symbol == "ACME270115C00100000"
    assert req.qty == 3
    assert req.side == OrderSide.BUY
    assert req.time_in_force == TimeInForce.DAY
    assert req.limit_price == 4.15  # buy >= $3: rounded UP to the $0.05 tick
    assert req.client_order_id == "valbot-20261204-7"
    assert req.position_intent == PositionIntent.BUY_TO_OPEN


def test_submit_sell_side_and_requires_intent_id(client_cls):
    client = client_cls.return_value
    client.submit_order.return_value = SimpleNamespace(id="ord-2")
    b = AlpacaBroker(settings(), input_fn=never_prompted, recorded_qty=NONE_RECORDED)
    b.submit(intent(side="sell", limit=3.996))
    (req,), _ = client.submit_order.call_args
    assert req.side == OrderSide.SELL
    assert req.position_intent == PositionIntent.SELL_TO_CLOSE
    assert req.limit_price == 3.95  # sell >= $3: rounded DOWN to the $0.05 tick
    with pytest.raises(ValueError, match="intent.id"):
        b.submit(intent(id=None))


def test_poll_fills_maps_intents_and_never_double_reports(client_cls):
    client = client_cls.return_value
    b = AlpacaBroker(settings(), input_fn=never_prompted, recorded_qty=NONE_RECORDED)
    client.get_orders.return_value = [order("valbot-20261204-7", 1, 4.0),
                                      order("someone-else", 5, 1.0),
                                      order("valbot-20261204-8", 0, None)]
    assert [(f.intent_id, f.filled_qty, f.price) for f in b.poll_fills()] == [(7, 1, 4.0)]
    # same state again: nothing new
    assert b.poll_fills() == []
    # partial grows from 1 @ 4.00 to 3 @ avg 4.10 -> 2 more at (3*4.10 - 4.00)/2 = 4.15
    client.get_orders.return_value = [order("valbot-20261204-7", 3, 4.10)]
    (f,) = b.poll_fills()
    assert (f.intent_id, f.filled_qty) == (7, 2)
    assert f.price == pytest.approx(4.15)
    assert b.poll_fills() == []


def test_recorded_qty_is_required(client_cls):
    with pytest.raises(TypeError):
        AlpacaBroker(settings(), input_fn=never_prompted)


def test_fresh_broker_reports_only_increment_over_store(client_cls, tmp_path):
    """A restarted process with the real store: 2 of 3 already recorded -> reports 1."""
    store = Store(tmp_path / "db.sqlite")
    iid = store.save_intent(date(2026, 12, 4), intent(id=None))
    store.record_fill(iid, 2, 4.10, date(2026, 12, 4))
    client = client_cls.return_value
    client.get_orders.return_value = [order(f"valbot-20261204-{iid}", 3, 4.10)]
    b = AlpacaBroker(settings(), input_fn=never_prompted, recorded_qty=store.filled_qty)
    assert [(f.intent_id, f.filled_qty) for f in b.poll_fills()] == [(iid, 1)]


def test_poll_fills_skips_qty_already_recorded(client_cls):
    """After a restart, fills the store already holds are not reported again."""
    client = client_cls.return_value
    recorded = {7: 2}
    b = AlpacaBroker(settings(), input_fn=never_prompted,
                     recorded_qty=lambda iid: recorded.get(iid, 0))
    client.get_orders.return_value = [order("valbot-20261204-7", 3, 4.10)]
    (f,) = b.poll_fills()
    assert (f.intent_id, f.filled_qty, f.price) == (7, 1, pytest.approx(4.10))
    assert b.poll_fills() == []


def test_cancel_open_cancels_only_bot_orders(client_cls):
    client = client_cls.return_value
    mine = SimpleNamespace(id="o-1", client_order_id="valbot-20261204-7")
    theirs = SimpleNamespace(id="o-2", client_order_id="my-own-order")
    blank = SimpleNamespace(id="o-3", client_order_id=None)
    client.get_orders.return_value = [mine, theirs, blank]
    b = AlpacaBroker(settings(), input_fn=never_prompted, recorded_qty=NONE_RECORDED)
    b.cancel_open()
    (req,), _ = client.get_orders.call_args
    assert req.status == QueryOrderStatus.OPEN
    client.cancel_order_by_id.assert_called_once_with("o-1")
    client.cancel_orders.assert_not_called()


def test_cancel_open_continues_after_a_failed_cancel(client_cls, caplog):
    client = client_cls.return_value
    client.get_orders.return_value = [
        SimpleNamespace(id="o-1", client_order_id="valbot-20261204-7"),
        SimpleNamespace(id="o-2", client_order_id="valbot-20261204-8")]
    client.cancel_order_by_id.side_effect = [RuntimeError("already filled"), None]
    b = AlpacaBroker(settings(), input_fn=never_prompted, recorded_qty=NONE_RECORDED)
    b.cancel_open()
    assert [c.args[0] for c in client.cancel_order_by_id.call_args_list] == ["o-1", "o-2"]
    assert "o-1" in caplog.text


def test_account(client_cls):
    client = client_cls.return_value
    client.get_account.return_value = SimpleNamespace(equity="101000.5", cash="90000",
                                                      last_equity="100000")
    b = AlpacaBroker(settings(), input_fn=never_prompted, recorded_qty=NONE_RECORDED)
    assert b.account() == Account(equity=101000.5, cash=90000.0, open_equity=100000.0)


@pytest.mark.network
def test_paper_account_reachable():
    s = load_settings()
    if not (s.secrets.alpaca_key and s.secrets.alpaca_secret):
        pytest.skip("no Alpaca paper keys in the environment")
    s.trading.mode = "paper"
    acct = AlpacaBroker(s, input_fn=never_prompted, recorded_qty=NONE_RECORDED).account()
    assert acct.equity > 0
