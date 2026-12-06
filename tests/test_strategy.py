import json
from datetime import date

import numpy as np
import pytest

from tests.fakes import FakeProvider
from valbot.broker.base import Account
from valbot.broker.sim_broker import SimBroker
from valbot.config import load_settings
from valbot.exits import OpenPosition
from valbot.options.chain import OptionContract
from valbot.orders import OrderIntent
from valbot.store import Store
from valbot.strategy import (
    Calibration,
    CalibrationError,
    execute,
    manage_positions,
    run_decisions,
    scan,
    value_universe,
)

AS_OF = date(2025, 3, 3)  # a Monday
MARCH_EXPIRY = date(2025, 3, 21)  # third Friday, 18 DTE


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


@pytest.fixture
def provider(settings):
    return FakeProvider(AS_OF, settings.backtest)


def account():
    return Account(equity=100_000.0, cash=100_000.0, open_equity=100_000.0)


def rng():
    return np.random.default_rng(7)


def _decisions(store):
    return store.decisions_for(AS_OF)


# ---- calibration --------------------------------------------------------

def test_calibration_default():
    c = Calibration.default()
    assert c.multipliers == {} and c.kappa == {}
    assert c.dte_multiplier == 1.75 and c.gate_passed is False


def test_calibration_load(tmp_path):
    p = tmp_path / "calibration.json"
    p.write_text(json.dumps({"multipliers": {"dcf": 1.5}, "kappa": {"*|*": 0.01},
                             "dte_multiplier": 2.0, "gate_passed": True, "meta": {"x": 1}}))
    c = Calibration.load(p)
    assert c.multipliers == {"dcf": 1.5} and c.kappa == {"*|*": 0.01}
    assert c.dte_multiplier == 2.0 and c.gate_passed is True and c.meta == {"x": 1}


@pytest.mark.parametrize("text", ["{not json", "[1, 2]", '{"gate_passed": "yes"}',
                                  '{"multipliers": {"dcf": "big"}}'])
def test_calibration_load_malformed_raises(tmp_path, text):
    p = tmp_path / "calibration.json"
    p.write_text(text)
    with pytest.raises(CalibrationError):
        Calibration.load(p)


# ---- scan ---------------------------------------------------------------

def test_scan_creates_entry_with_reasons(provider, store, settings):
    intents = scan(AS_OF, provider, store, settings, Calibration.default(), rng(), account())
    assert [(i.ticker, i.side, i.kind) for i in intents] == [("CHEAP", "buy", "entry")]
    it = intents[0]
    assert it.id is not None and it.qty >= 1 and it.limit_price > 0
    assert store.pending_intents(AS_OF)[0].id == it.id
    dec = _decisions(store)
    assert set(dec.ticker) == set(provider.universe(AS_OF))
    assert (dec.reason.str.len() > 0).all()
    buy = dec[dec.action == "buy"]
    assert list(buy.ticker) == ["CHEAP"]
    details = json.loads(buy.details.iloc[0])
    for key in ("expiry", "strike", "filters", "sizing", "risk", "sector", "spot"):
        assert key in details
    assert len(details["strike"]["evals"]) >= 1
    # every ticker has valuations and a consensus row; IV saved for the fetched chain
    assert set(store.consensus_for(AS_OF).ticker) == set(provider.universe(AS_OF))
    assert len(store.valuations_for(AS_OF, "P")) > 0
    assert len(store.iv_history("CHEAP", AS_OF)) == 1


def test_scan_survives_provider_exception(settings, store):
    p = FakeProvider(AS_OF, settings.backtest, raise_on={"snapshot": {"Q"}})
    intents = scan(AS_OF, p, store, settings, Calibration.default(), rng(), account())
    dec = _decisions(store)
    q = dec[dec.ticker == "Q"]
    assert list(q.action) == ["error"] and "fake snapshot failure" in q.reason.iloc[0]
    others = set(p.universe(AS_OF)) - {"Q"}
    assert others <= set(dec.ticker)
    assert set(store.consensus_for(AS_OF).ticker) == others
    assert all(i.ticker != "Q" for i in intents)


def test_scan_records_error_when_chain_fails(settings, store):
    p = FakeProvider(AS_OF, settings.backtest, raise_on={"option_chain": {"CHEAP"}})
    intents = scan(AS_OF, p, store, settings, Calibration.default(), rng(), account())
    assert intents == []
    dec = _decisions(store)
    assert list(dec[dec.ticker == "CHEAP"].action) == ["error"]


def test_scan_kill_blocks_entries(provider, store, settings):
    intents = scan(AS_OF, provider, store, settings, Calibration.default(), rng(), account(),
                   kill=True)
    assert intents == [] and store.pending_intents(AS_OF) == []
    dec = _decisions(store)
    row = dec[dec.ticker == "CHEAP"]
    assert list(row.action) == ["blocked"] and row.reason.iloc[0] == "kill switch active"


def test_scan_skips_held_ticker(provider, store, settings):
    store.open_position(_position("CHEAP", date(2025, 9, 19), 90.0))
    intents = scan(AS_OF, provider, store, settings, Calibration.default(), rng(), account())
    assert intents == []
    dec = _decisions(store)
    row = dec[dec.ticker == "CHEAP"]
    assert list(row.action) == ["skip"] and "already hold" in row.reason.iloc[0]


# ---- manage_positions ---------------------------------------------------

def _position(ticker, expiry, strike, *, entry_premium=5.0, entry_spot=90.0,
              first_entry=date(2024, 9, 3), rolls=0, sector="Industrials", qty=3):
    return OpenPosition(None, ticker, sector, OptionContract(ticker, expiry, strike), qty,
                        entry_premium, entry_spot, first_entry, first_entry, rolls)


def test_manage_positions_target_sells(provider, store, settings):
    # T trades at 138, above its ~120 consensus -> target reached.
    pid = store.open_position(_position("T", date(2025, 8, 15), 125.0, entry_premium=1.0,
                                         entry_spot=110.0))
    intents = manage_positions(AS_OF, provider, store, settings, Calibration.default(), rng(),
                               account())
    assert [(i.ticker, i.side, i.kind, i.position_id, i.qty) for i in intents] == [
        ("T", "sell", "exit", pid, 3)]
    assert intents[0].reason.startswith("target reached")
    assert intents[0].id is not None
    dec = _decisions(store)
    assert list(dec[dec.ticker == "T"].action) == ["sell"]


def test_manage_positions_holds_without_quote(provider, store, settings):
    store.open_position(_position("CHEAP", date(2025, 9, 19), 90.0))
    provider.quote = lambda contract, as_of: None
    intents = manage_positions(AS_OF, provider, store, settings, Calibration.default(), rng(),
                               account())
    assert intents == []
    dec = _decisions(store)
    assert list(dec[dec.ticker == "CHEAP"].action) == ["hold"]


def test_manage_positions_roll_creates_two_intents(provider, store, settings):
    pid = store.open_position(_position("CHEAP", MARCH_EXPIRY, 90.0))
    intents = manage_positions(AS_OF, provider, store, settings, Calibration.default(), rng(),
                               account())
    assert [(i.side, i.kind) for i in intents] == [("sell", "roll_out"), ("buy", "roll_in")]
    out, new = intents
    assert out.contract.expiry == MARCH_EXPIRY and out.position_id == pid and out.qty == 3
    assert new.position_id == pid and new.ticker == "CHEAP" and new.qty >= 1
    # new expiry keeps total holding within max_hold_days of the first entry
    assert (new.contract.expiry - date(2024, 9, 3)).days <= settings.exits.max_hold_days
    assert new.contract.expiry > MARCH_EXPIRY
    dec = _decisions(store)
    assert list(dec[dec.ticker == "CHEAP"].action) == ["roll"]


def test_manage_positions_roll_impossible_sells(provider, store, settings):
    settings.options.min_ev = 50.0  # no strike can qualify
    pid = store.open_position(_position("CHEAP", MARCH_EXPIRY, 90.0))
    intents = manage_positions(AS_OF, provider, store, settings, Calibration.default(), rng(),
                               account())
    assert [(i.side, i.kind, i.position_id) for i in intents] == [("sell", "exit", pid)]
    assert intents[0].reason.startswith("roll not possible: ")


def test_run_decisions_values_once_and_manages_then_scans(provider, store, settings):
    store.open_position(_position("T", date(2025, 8, 15), 125.0, entry_premium=1.0,
                                  entry_spot=110.0))
    intents = run_decisions(AS_OF, provider, store, settings, Calibration.default(), rng(),
                            account(), kill=False, run_id=1)
    assert [(i.ticker, i.kind) for i in intents] == [("T", "exit"), ("CHEAP", "entry")]
    cons = store.consensus_for(AS_OF)
    assert len(cons) == len(provider.universe(AS_OF))  # valued once


def test_value_universe_returns_per_ticker(provider, store, settings):
    vals = value_universe(AS_OF, provider, store, settings, Calibration.default(), run_id=None)
    assert set(vals) == set(provider.universe(AS_OF))
    assert vals["CHEAP"].gate is not None and vals["CHEAP"].gate.passed
    assert not vals["P"].gate.passed


# ---- execute ------------------------------------------------------------

class CountingBroker:
    def __init__(self, inner):
        self.inner = inner
        self.submitted: list[int] = []

    def account(self):
        return self.inner.account()

    def submit(self, intent):
        self.submitted.append(intent.id)
        return self.inner.submit(intent)

    def poll_fills(self):
        return self.inner.poll_fills()

    def cancel_open(self):
        self.inner.cancel_open()


# Execution re-checks the per-trade budget (2% of equity): brokers in the execute tests
# report enough equity that the few-contract test orders are not capped.
EXEC_EQUITY = 1_000_000.0


def _broker(provider, settings, fill_ratio=None, store=None):
    """A SimBroker that holds the store's open positions (sells are capped at holdings)."""
    held = {p.contract: p.qty for p in store.open_positions()} if store is not None else None
    return CountingBroker(SimBroker(lambda c: provider.quote(c, AS_OF),
                                    settings.backtest.fee_per_contract, EXEC_EQUITY,
                                    fill_ratio_fn=fill_ratio, held=held))


def _save(store, **kw):
    base = dict(as_of=AS_OF, ticker="CHEAP", side="buy",
                contract=OptionContract("CHEAP", date(2026, 1, 16), 90.0), qty=4,
                limit_price=0.01, reason="cheap", kind="entry")
    base.update(kw)
    it = OrderIntent(**base)
    it.id = store.save_intent(AS_OF, it)
    return it


def _status(store, intent_id):
    return store.conn.execute("SELECT status FROM intents WHERE id=?",
                              (intent_id,)).fetchone()["status"]


def test_execute_is_idempotent_per_day(provider, store, settings):
    it = _save(store)
    broker = _broker(provider, settings)
    fills1 = execute(AS_OF, provider, broker, store, settings, allow_orders=True)
    fills2 = execute(AS_OF, provider, broker, store, settings, allow_orders=True)
    assert broker.submitted == [it.id]
    assert [(f.intent_id, f.filled_qty) for f in fills1] == [(it.id, 4)] and fills2 == []
    assert _status(store, it.id) == "filled"
    (pos,) = store.open_positions()
    assert pos.ticker == "CHEAP" and pos.qty == 4 and pos.sector == "Industrials"
    assert pos.entry_date == AS_OF and pos.first_entry_date == AS_OF and pos.rolls == 0
    assert pos.entry_spot == pytest.approx(93.0)
    # limit was recomputed from the fresh quote (mid + 25% of spread), not the stale 0.01
    q = provider.quote(it.contract, AS_OF)
    from valbot.broker.base import round_to_tick
    limit = round_to_tick(q.mid + 0.25 * (q.ask - q.bid), "buy")  # on the exchange tick
    assert limit >= q.mid + 0.25 * (q.ask - q.bid)
    assert pos.entry_premium == limit
    assert store.get_intent(it.id).limit_price == limit  # the store records what was sent


def test_rerun_decisions_same_day_creates_no_duplicate(provider, store, settings):
    cal = Calibration.default()
    a = run_decisions(AS_OF, provider, store, settings, cal, rng(), account(), kill=False)
    b = run_decisions(AS_OF, provider, store, settings, cal, rng(), account(), kill=False)
    assert [i.id for i in a] == [i.id for i in b]
    assert len(store.pending_intents(AS_OF)) == 1


def test_execute_blocked_without_gate(provider, store, settings):
    it = _save(store)
    broker = _broker(provider, settings)
    assert execute(AS_OF, provider, broker, store, settings, allow_orders=False) == []
    assert broker.submitted == []
    assert _status(store, it.id) == "blocked"
    dec = _decisions(store)
    assert "backtest gate not passed" in list(dec.reason)


def test_execute_kill_blocks_everything_and_flatten_sells_only(provider, store, settings):
    pid = store.open_position(_position("T", date(2025, 8, 15), 125.0))
    buy = _save(store)
    sell = _save(store, ticker="T", side="sell", kind="exit", qty=3, position_id=pid,
                 contract=OptionContract("T", date(2025, 8, 15), 125.0), reason="flatten")
    broker = _broker(provider, settings, store=store)
    execute(AS_OF, provider, broker, store, settings, allow_orders=True, kill=True)
    assert broker.submitted == []
    assert _status(store, buy.id) == "blocked" and _status(store, sell.id) == "blocked"

    store.mark_intent(buy.id, "pending")
    store.mark_intent(sell.id, "pending")
    execute(AS_OF, provider, broker, store, settings, allow_orders=True, kill=True,
            flatten=True)
    assert broker.submitted == [sell.id]
    assert _status(store, buy.id) == "blocked"
    assert store.open_positions() == []


def test_execute_no_quote_cancels(provider, store, settings):
    it = _save(store)
    broker = _broker(provider, settings)
    execute(AS_OF, provider, broker, store, settings, allow_orders=True,
            quote_fn=lambda c, d: None)
    assert broker.submitted == [] and _status(store, it.id) == "cancelled"
    assert "no quote at execution" in list(_decisions(store).reason)


def test_execute_sells_before_buys(provider, store, settings):
    pid = store.open_position(_position("T", date(2025, 8, 15), 125.0))
    buy = _save(store)
    sell = _save(store, ticker="T", side="sell", kind="exit", qty=3, position_id=pid,
                 contract=OptionContract("T", date(2025, 8, 15), 125.0), reason="target")
    broker = _broker(provider, settings, store=store)
    execute(AS_OF, provider, broker, store, settings, allow_orders=True)
    assert broker.submitted == [sell.id, buy.id]
    closed = store.closed_trades()
    assert list(closed.reason) == ["target"]


def test_execute_partial_fill_records_filled_qty(provider, store, settings):
    it = _save(store)
    broker = _broker(provider, settings, fill_ratio=lambda i: 0.5)
    execute(AS_OF, provider, broker, store, settings, allow_orders=True)
    assert _status(store, it.id) == "partial"
    (pos,) = store.open_positions()
    assert pos.qty == 2


def test_execute_partial_sell_reduces_position(provider, store, settings):
    pid = store.open_position(_position("T", date(2025, 8, 15), 125.0, qty=4))
    sell = _save(store, ticker="T", side="sell", kind="exit", qty=4, position_id=pid,
                 contract=OptionContract("T", date(2025, 8, 15), 125.0), reason="target")
    broker = _broker(provider, settings, fill_ratio=lambda i: 0.5, store=store)
    execute(AS_OF, provider, broker, store, settings, allow_orders=True)
    assert _status(store, sell.id) == "partial"
    (pos,) = store.open_positions()
    assert pos.id == pid and pos.qty == 2
    assert store.closed_trades().empty


def test_execute_roll_in_blocked_while_old_position_still_open(provider, store, settings):
    """roll_out and roll_in in one session (the roll_in already released): the buy is
    re-checked after the sell is submitted but before its fill is applied, so the
    still-open old position blocks it (no second position in the ticker). The roll
    path itself (deferred roll_in, next-session buy, first_entry_date carried) is
    covered by test_roll_in_released_when_roll_out_fills_and_executes_next_session."""
    first = date(2024, 9, 3)
    pid = store.open_position(_position("CHEAP", MARCH_EXPIRY, 90.0, first_entry=first,
                                        rolls=0))
    out = _save(store, side="sell", kind="roll_out", qty=3, position_id=pid,
                contract=OptionContract("CHEAP", MARCH_EXPIRY, 90.0), reason="roll")
    new_c = OptionContract("CHEAP", date(2026, 1, 16), 90.0)
    rin = _save(store, side="buy", kind="roll_in", qty=2, position_id=pid, contract=new_c,
                reason="roll")
    broker = _broker(provider, settings, store=store)
    execute(AS_OF, provider, broker, store, settings, allow_orders=True)
    assert broker.submitted == [out.id]
    assert _status(store, rin.id) == "cancelled"
    assert store.open_positions() == []
    assert store.get_position(pid).id == pid  # closed position still retrievable


# ---- fix round 1 --------------------------------------------------------

def test_manage_holds_when_valuation_raised(settings, store):
    p = FakeProvider(AS_OF, settings.backtest, raise_on={"snapshot": {"T"}})
    store.open_position(_position("T", date(2025, 8, 15), 125.0, entry_premium=1.0,
                                  entry_spot=110.0))
    intents = run_decisions(AS_OF, p, store, settings, Calibration.default(), rng(),
                            account(), kill=False)
    assert all(i.ticker != "T" for i in intents)
    dec = _decisions(store)
    t = dec[dec.ticker == "T"]
    assert list(t.action) == ["error", "hold"]
    assert t.reason.iloc[1].startswith("no valuation today")


def test_manage_holds_when_snapshot_missing(provider, store, settings):
    real = provider.snapshot
    provider.snapshot = lambda t, d: None if t == "T" else real(t, d)
    store.open_position(_position("T", date(2025, 8, 15), 125.0, entry_premium=1.0,
                                  entry_spot=110.0))
    intents = manage_positions(AS_OF, provider, store, settings, Calibration.default(), rng(),
                               account())
    assert intents == []
    dec = _decisions(store)
    t = dec[(dec.ticker == "T") & (dec.action == "hold")]
    assert len(t) == 1 and t.reason.iloc[0].startswith("no valuation today")


def test_kill_blocks_roll(provider, store, settings):
    store.open_position(_position("CHEAP", MARCH_EXPIRY, 90.0))
    intents = run_decisions(AS_OF, provider, store, settings, Calibration.default(), rng(),
                            account(), kill=True)
    assert intents == [] and store.pending_intents(AS_OF) == []
    dec = _decisions(store)
    cheap = dec[dec.ticker == "CHEAP"]
    assert "blocked" in list(cheap.action)
    assert cheap[cheap.action == "blocked"].reason.iloc[0] == "kill switch active"


class ScriptedBroker:
    """Fills nothing at submit; each poll releases the next scripted batch of fills."""

    def __init__(self, batches, fail_ids=()):
        self.batches = list(batches)
        self.fail_ids = set(fail_ids)
        self.submitted: list[int] = []

    def account(self):
        return Account(EXEC_EQUITY, EXEC_EQUITY, EXEC_EQUITY)

    def submit(self, intent):
        if intent.id in self.fail_ids:
            raise RuntimeError("broker rejected request")
        self.submitted.append(intent.id)
        return f"o-{intent.id}"

    def poll_fills(self):
        return self.batches.pop(0) if self.batches else []

    def cancel_open(self):
        pass


def test_fill_arriving_on_later_execute_opens_position(provider, store, settings):
    from valbot.orders import Fill
    it = _save(store)
    broker = ScriptedBroker([[], [Fill(it.id, 4, 2.5)]])
    assert execute(AS_OF, provider, broker, store, settings, allow_orders=True) == []
    assert _status(store, it.id) == "submitted" and store.open_positions() == []
    fills = execute(AS_OF, provider, broker, store, settings, allow_orders=True)
    assert [(f.intent_id, f.filled_qty) for f in fills] == [(it.id, 4)]
    assert broker.submitted == [it.id]
    assert _status(store, it.id) == "filled"
    (pos,) = store.open_positions()
    assert pos.qty == 4 and pos.entry_premium == 2.5


def test_partial_fills_across_calls_accumulate(provider, store, settings):
    from valbot.orders import Fill
    it = _save(store)
    broker = ScriptedBroker([[Fill(it.id, 1, 2.0)], [Fill(it.id, 3, 3.0)]])
    execute(AS_OF, provider, broker, store, settings, allow_orders=True)
    assert _status(store, it.id) == "partial"
    execute(AS_OF, provider, broker, store, settings, allow_orders=True)
    assert _status(store, it.id) == "filled"
    (pos,) = store.open_positions()
    assert pos.qty == 4 and pos.entry_premium == pytest.approx(2.75)


def test_submit_exception_does_not_stop_others(provider, store, settings):
    from valbot.orders import Fill
    pid = store.open_position(_position("T", date(2025, 8, 15), 125.0))
    sell = _save(store, ticker="T", side="sell", kind="exit", qty=3, position_id=pid,
                 contract=OptionContract("T", date(2025, 8, 15), 125.0), reason="target")
    buy = _save(store)
    broker = ScriptedBroker([[Fill(buy.id, 4, 2.5)]], fail_ids={sell.id})
    fills = execute(AS_OF, provider, broker, store, settings, allow_orders=True)
    assert broker.submitted == [buy.id] and len(fills) == 1
    assert _status(store, sell.id) == "cancelled" and _status(store, buy.id) == "filled"
    dec = _decisions(store)
    err = dec[(dec.ticker == "T") & (dec.action == "error")]
    assert "broker rejected request" in err.reason.iloc[0]
    tickers = sorted(p.ticker for p in store.open_positions())
    assert tickers == ["CHEAP", "T"]


# ---- fix round 2: checks that need no valuation still run ----------------

def _no_valuation_provider(provider, ticker="T"):
    real = provider.snapshot
    provider.snapshot = lambda t, d: None if t == ticker else real(t, d)
    return provider


def test_no_valuation_premium_stop_sells(provider, store, settings):
    _no_valuation_provider(provider)
    # mid of the 125 Aug call is ~15; entry 40 puts it below the 50% stop
    pid = store.open_position(_position("T", date(2025, 8, 15), 125.0, entry_premium=40.0,
                                        entry_spot=110.0))
    intents = manage_positions(AS_OF, provider, store, settings, Calibration.default(), rng(),
                               account())
    assert [(i.ticker, i.side, i.kind, i.position_id) for i in intents] == [
        ("T", "sell", "exit", pid)]
    assert intents[0].reason.startswith("premium stop")


def test_no_valuation_near_expiry_sells(provider, store, settings):
    _no_valuation_provider(provider)
    pid = store.open_position(_position("T", MARCH_EXPIRY, 125.0, entry_premium=1.0,
                                        entry_spot=110.0))
    intents = manage_positions(AS_OF, provider, store, settings, Calibration.default(), rng(),
                               account())
    assert [(i.side, i.kind, i.position_id) for i in intents] == [("sell", "exit", pid)]
    assert intents[0].reason == "DTE 18 <= 21 and no valuation today; cannot roll"


def test_no_valuation_otherwise_holds(provider, store, settings):
    _no_valuation_provider(provider)
    store.open_position(_position("T", date(2025, 8, 15), 125.0, entry_premium=1.0,
                                  entry_spot=110.0))
    intents = manage_positions(AS_OF, provider, store, settings, Calibration.default(), rng(),
                               account())
    assert intents == []
    dec = _decisions(store)
    t = dec[(dec.ticker == "T") & (dec.action == "hold")]
    assert t.reason.iloc[0].startswith("no valuation today")


# ---- sell reconciliation (ruling R18b) ------------------------------------

class RecordingBroker(ScriptedBroker):
    """Records the intents (with the qty actually sent) instead of ids."""

    def __init__(self):
        super().__init__([])
        self.sent: list[OrderIntent] = []

    def submit(self, intent):
        self.sent.append(OrderIntent(**{**intent.__dict__}))
        return super().submit(intent)


def _sell(store, pid, kind="exit", qty=3):
    return _save(store, ticker="T", side="sell", kind=kind, qty=qty, position_id=pid,
                 contract=OptionContract("T", date(2025, 8, 15), 125.0), reason=kind)


def test_execute_drops_sell_for_closed_position(provider, store, settings):
    pid = store.open_position(_position("T", date(2025, 8, 15), 125.0))
    store.close_position(pid, AS_OF, 6.0, "sold earlier")
    sell = _sell(store, pid)
    broker = RecordingBroker()
    execute(AS_OF, provider, broker, store, settings, allow_orders=True)
    assert broker.sent == []
    assert _status(store, sell.id) == "cancelled"
    dec = _decisions(store)
    assert "no longer open" in dec[dec.ticker == "T"].reason.iloc[-1]


def test_execute_caps_sell_at_open_qty_minus_working_sells(provider, store, settings):
    pid = store.open_position(_position("T", date(2025, 8, 15), 125.0, qty=3))
    working = _sell(store, pid, kind="roll_out", qty=2)
    store.mark_intent(working.id, "submitted", "o-w")
    sell = _sell(store, pid, kind="exit", qty=3)
    broker = RecordingBroker()
    execute(AS_OF, provider, broker, store, settings, allow_orders=True,
            open_intent_ids={working.id})
    assert [(i.id, i.qty) for i in broker.sent] == [(sell.id, 1)]
    assert store.get_intent(sell.id).qty == 1
    dec = _decisions(store)
    assert any("capped" in r for r in dec.reason)


def test_execute_drops_sell_when_working_orders_cover_the_position(provider, store,
                                                                   settings):
    pid = store.open_position(_position("T", date(2025, 8, 15), 125.0, qty=3))
    working = _sell(store, pid, kind="roll_out", qty=3)
    store.mark_intent(working.id, "submitted", "o-w")
    sell = _sell(store, pid, kind="exit", qty=3)
    broker = RecordingBroker()
    execute(AS_OF, provider, broker, store, settings, allow_orders=True,
            open_intent_ids={working.id})
    assert broker.sent == []
    assert _status(store, sell.id) == "cancelled"


def test_execute_never_sells_a_position_twice_in_one_call(provider, store, settings):
    pid = store.open_position(_position("T", date(2025, 8, 15), 125.0, qty=3))
    first = _sell(store, pid, kind="exit", qty=3)
    second = _sell(store, pid, kind="roll_out", qty=3)
    broker = RecordingBroker()
    execute(AS_OF, provider, broker, store, settings, allow_orders=True)
    assert [i.id for i in broker.sent] == [first.id]
    assert _status(store, second.id) == "cancelled"


# ---- final review C1: roll_in only after its roll_out fully filled --------------

class BuysOnlyBroker:
    """Fills every buy in full at its limit and never fills a sell (ported from the
    final review's roll reproduction)."""

    def __init__(self):
        self.fills: list = []
        self.submitted: list[OrderIntent] = []

    def account(self):
        return account()

    def submit(self, it):
        from valbot.orders import Fill
        self.submitted.append(OrderIntent(**{**it.__dict__}))
        if it.side == "buy":
            self.fills.append(Fill(it.id, it.qty, it.limit_price))
        return f"o{it.id}"

    def poll_fills(self):
        f, self.fills = self.fills, []
        return f

    def cancel_open(self):
        pass


class SellFillBroker(BuysOnlyBroker):
    """Fills sells at `sell_ratio` of their qty (0 = never) and buys in full."""

    def __init__(self, sell_ratio):
        super().__init__()
        self.sell_ratio = sell_ratio

    def submit(self, it):
        from valbot.orders import Fill
        order_id = super().submit(it)
        if it.side == "sell" and int(it.qty * self.sell_ratio) > 0:
            self.fills.append(Fill(it.id, int(it.qty * self.sell_ratio), it.limit_price))
        return order_id


def _day(n):
    from datetime import timedelta
    return AS_OF + timedelta(days=n)


def test_roll_repro_buys_only_broker_opens_no_extra_positions(settings):
    """Ported reproduction: the sell of a roll never fills, the buy always would. Before
    the fix every scan rolled the same position again and opened a new one."""
    settings.options.mc_paths = 300
    st = Store(":memory:")
    pid = st.open_position(_position("CHEAP", MARCH_EXPIRY, 90.0))
    b = BuysOnlyBroker()
    for day in range(3):
        d = _day(day)
        p = FakeProvider(d, settings.backtest)
        manage_positions(d, p, st, settings, Calibration.default(),
                         np.random.default_rng(day), account())
        execute(d, p, b, st, settings, allow_orders=True, intents_from=d)
    assert [(x.id, x.qty, x.rolls) for x in st.open_positions()] == [(pid, 3, 0)]
    assert all(i.kind != "roll_in" for i in b.submitted)
    st.close()


@pytest.mark.parametrize("ratio", [0.0, 0.34])  # unfilled; partial (1 of 3)
def test_roll_in_never_submitted_unless_roll_out_fully_fills(settings, ratio):
    st = Store(":memory:")
    pid = st.open_position(_position("CHEAP", MARCH_EXPIRY, 90.0))
    p0 = FakeProvider(AS_OF, settings.backtest)
    out, rin = manage_positions(AS_OF, p0, st, settings, Calibration.default(), rng(),
                                account())
    assert (out.kind, rin.kind) == ("roll_out", "roll_in")
    assert st.intent_status(rin.id) == "deferred"
    b = SellFillBroker(ratio)
    p1 = FakeProvider(_day(1), settings.backtest)
    execute(_day(1), p1, b, st, settings, allow_orders=True, intents_from=AS_OF)
    assert [i.id for i in b.submitted] == [out.id]
    (pos,) = st.open_positions()
    assert pos.id == pid and pos.qty == 3 - int(3 * ratio)
    assert st.intent_status(rin.id) == "deferred"
    # the next session executes nothing for the roll_in
    execute(_day(2), p1, b, st, settings, allow_orders=True, intents_from=_day(1))
    assert [i.id for i in b.submitted] == [out.id]
    # the next scan cancels the stale roll_in and re-evaluates the position cleanly
    intents = manage_positions(_day(1), p1, st, settings, Calibration.default(), rng(),
                               account())
    assert st.intent_status(rin.id) == "cancelled"
    assert [(i.kind, i.position_id) for i in intents] == [("roll_out", pid), ("roll_in", pid)]
    assert intents[0].qty == pos.qty
    assert [p.id for p in st.open_positions()] == [pid]


def test_roll_in_released_when_roll_out_fills_and_executes_next_session(settings):
    first = date(2024, 9, 3)
    st = Store(":memory:")
    pid = st.open_position(_position("CHEAP", MARCH_EXPIRY, 90.0, entry_spot=77.0,
                                     first_entry=first))
    p0 = FakeProvider(AS_OF, settings.backtest)
    out, rin = manage_positions(AS_OF, p0, st, settings, Calibration.default(), rng(),
                                account())
    b = SellFillBroker(1.0)
    p1 = FakeProvider(_day(1), settings.backtest)
    execute(_day(1), p1, b, st, settings, allow_orders=True, intents_from=AS_OF)
    assert st.open_positions() == [] and [i.id for i in b.submitted] == [out.id]
    # released for the next session, dated the fill day
    assert st.intent_status(rin.id) == "pending"
    assert [i.id for i in st.pending_intents(_day(1))] == [rin.id]
    # the scan on the fill day treats the ticker as held (no second entry)
    entries = scan(_day(1), p1, st, settings, Calibration.default(), rng(), account())
    assert all(i.ticker != "CHEAP" for i in entries)
    p2 = FakeProvider(_day(2), settings.backtest)
    execute(_day(2), p2, b, st, settings, allow_orders=True, intents_from=_day(1))
    assert [i.id for i in b.submitted] == [out.id, rin.id]
    (pos,) = st.open_positions()
    assert pos.contract == rin.contract and pos.rolls == 1
    assert pos.first_entry_date == first and pos.entry_date == _day(2)
    assert pos.entry_spot == 77.0  # minor #5: the thesis reference stays the original entry


def test_no_roll_when_ticker_has_a_newer_rolled_position(provider, store, settings):
    old = store.open_position(_position("CHEAP", MARCH_EXPIRY, 90.0, rolls=0))
    store.open_position(_position("CHEAP", date(2026, 1, 16), 90.0, rolls=1))
    intents = manage_positions(AS_OF, provider, store, settings, Calibration.default(), rng(),
                               account())
    mine = [i for i in intents if i.position_id == old]
    assert [(i.side, i.kind) for i in mine] == [("sell", "exit")]
    assert "newer rolled position" in mine[0].reason


# ---- final review I1: per-trade budget and risk re-checked at execution ----------

class EquityBroker(RecordingBroker):
    def __init__(self, equity=100_000.0):
        super().__init__()
        self.equity = equity

    def account(self):
        return Account(equity=self.equity, cash=self.equity, open_equity=self.equity)


def test_execute_caps_buy_qty_at_the_per_trade_budget(provider, store, settings):
    it = _save(store, qty=50, sector="Industrials")
    broker = EquityBroker()
    execute(AS_OF, provider, broker, store, settings, allow_orders=True)
    (sent,) = broker.sent
    budget = settings.risk.max_trade_pct * 100_000.0
    expected = int(budget // (sent.limit_price * 100))
    assert 1 <= sent.qty == expected < 50
    assert store.get_intent(it.id).qty == expected
    dec = _decisions(store)
    assert any("per-trade budget" in r for r in dec[dec.action == "capped"].reason)


def test_execute_drops_buy_when_one_contract_exceeds_the_budget(provider, store, settings):
    it = _save(store, sector="Industrials")
    broker = EquityBroker(equity=1_000.0)
    execute(AS_OF, provider, broker, store, settings, allow_orders=True)
    assert broker.sent == []
    assert _status(store, it.id) == "cancelled"
    assert "per-trade budget" in _decisions(store).reason.iloc[-1]


def test_execute_drops_buy_failing_the_risk_check(provider, store, settings):
    store.open_position(_position("CHEAP", date(2025, 9, 19), 90.0, qty=1))
    it = _save(store, qty=1, sector="Industrials")
    broker = EquityBroker()
    execute(AS_OF, provider, broker, store, settings, allow_orders=True)
    assert broker.sent == []
    assert _status(store, it.id) == "cancelled"
    assert "already hold a position in ticker CHEAP" in _decisions(store).reason.iloc[-1]


def test_execute_risk_check_counts_buys_sent_earlier_in_the_call(provider, store, settings):
    # equity 150k: per-trade budget 3000, Industrials sector cap 9% -> 9000; 6000 held.
    # CHEAP (~1350) fits; T (~2000) alone would fit, but not on top of CHEAP.
    store.open_position(_position("Q", date(2025, 9, 19), 90.0, qty=12, entry_premium=5.0))
    first = _save(store, qty=1, sector="Industrials")
    second = _save(store, ticker="T", qty=1, sector="Industrials",
                   contract=OptionContract("T", date(2025, 8, 15), 125.0))
    broker = EquityBroker(equity=150_000.0)
    execute(AS_OF, provider, broker, store, settings, allow_orders=True)
    assert [i.id for i in broker.sent] == [first.id]
    assert _status(store, second.id) == "cancelled"
    assert "sector cap" in _decisions(store).reason.iloc[-1]


# ---- final review I2: a failing roll selection still exits near expiry -----------

def test_roll_selection_exception_sells_instead_of_stranding(settings, store):
    p = FakeProvider(AS_OF, settings.backtest, raise_on={"option_chain": {"CHEAP"}})
    pid = store.open_position(_position("CHEAP", MARCH_EXPIRY, 90.0))
    intents = manage_positions(AS_OF, p, store, settings, Calibration.default(), rng(),
                               account())
    assert [(i.side, i.kind, i.position_id) for i in intents] == [("sell", "exit", pid)]
    assert intents[0].reason.startswith("roll not possible: ")
    assert "fake option_chain failure" in intents[0].reason


def test_roll_risk_free_lookup_exception_sells(provider, store, settings):
    def boom(as_of):
        raise LookupError("no rate")
    provider.risk_free = boom
    pid = store.open_position(_position("CHEAP", MARCH_EXPIRY, 90.0))
    intents = manage_positions(AS_OF, provider, store, settings, Calibration.default(), rng(),
                               account())
    assert [(i.side, i.kind, i.position_id) for i in intents] == [("sell", "exit", pid)]
    assert "no rate" in intents[0].reason


# ---- final review I3: a universe failure still manages open positions ------------

def test_universe_failure_still_manages_positions(provider, store, settings):
    def boom(as_of):
        raise ConnectionError("EDGAR down")
    provider.universe = boom
    pid = store.open_position(_position("T", MARCH_EXPIRY, 125.0, entry_premium=1.0,
                                        entry_spot=110.0))
    assert value_universe(AS_OF, provider, store, settings, Calibration.default(), None) == {}
    intents = run_decisions(AS_OF, provider, store, settings, Calibration.default(), rng(),
                            account(), kill=False)
    assert [(i.side, i.kind, i.position_id) for i in intents] == [("sell", "exit", pid)]
    dec = _decisions(store)
    assert any("universe failed" in r and "EDGAR down" in r for r in dec.reason)


# ---- final review minor #4: a failed gate blocks buys only -----------------------

def test_execute_failed_gate_still_sells_but_blocks_buys(provider, store, settings):
    pid = store.open_position(_position("T", date(2025, 8, 15), 125.0))
    buy = _save(store)
    sell = _save(store, ticker="T", side="sell", kind="exit", qty=3, position_id=pid,
                 contract=OptionContract("T", date(2025, 8, 15), 125.0), reason="target")
    broker = _broker(provider, settings, store=store)
    execute(AS_OF, provider, broker, store, settings, allow_orders=False)
    assert broker.submitted == [sell.id]
    assert _status(store, sell.id) == "filled" and _status(store, buy.id) == "blocked"
    assert store.open_positions() == []


# ---- final review minor #9: non-finite calibration values are rejected ----------

@pytest.mark.parametrize("text", ['{"multipliers": {"dcf": NaN}}',
                                  '{"kappa": {"*|*": Infinity}}',
                                  '{"kappa": {"*|*": -Infinity}}',
                                  '{"dte_multiplier": NaN}',
                                  '{"dte_multiplier": Infinity}'])
def test_calibration_load_rejects_non_finite(tmp_path, text):
    p = tmp_path / "calibration.json"
    p.write_text(text)
    with pytest.raises(CalibrationError):
        Calibration.load(p)


def test_stale_released_roll_in_does_not_hold_the_ticker_forever(provider, store, settings):
    old = date(2025, 2, 20)
    stale = OrderIntent(old, "CHEAP", "buy", OptionContract("CHEAP", date(2026, 1, 16), 90.0),
                        1, 5.0, "roll", "roll_in", position_id=99, sector="Industrials")
    store.save_intent(old, stale)  # released, but its session passed: never executed
    intents = scan(AS_OF, provider, store, settings, Calibration.default(), rng(), account())
    assert [(i.ticker, i.kind) for i in intents] == [("CHEAP", "entry")]



def test_roll_in_released_today_holds_the_ticker(provider, store, settings):
    rin = OrderIntent(AS_OF, "CHEAP", "buy", OptionContract("CHEAP", date(2026, 1, 16), 90.0),
                      1, 5.0, "roll", "roll_in", position_id=99, sector="Industrials")
    store.save_intent(AS_OF, rin)
    assert scan(AS_OF, provider, store, settings, Calibration.default(), rng(),
                account()) == []
