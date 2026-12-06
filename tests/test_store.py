from datetime import date

import pandas as pd
import pytest

from valbot.consensus import Consensus, ConsensusFailure, GateResult
from valbot.exits import OpenPosition
from valbot.options.chain import OptionContract
from valbot.orders import OrderIntent
from valbot.store import Store
from valbot.valuation.base import ModelResult

D = date(2026, 12, 4)
C = OptionContract("ACME", date(2028, 1, 21), 100.0, "C")


def _intent(**kw):
    base = dict(as_of=D, ticker="ACME", side="buy", contract=C, qty=2,
                limit_price=5.5, reason="cheap", kind="entry")
    base.update(kw)
    return OrderIntent(**base)


def _pos():
    return OpenPosition(None, "ACME", "Tech", C, 2, 5.0, 90.0, D, D, 0)


@pytest.fixture
def store():
    s = Store(":memory:")
    yield s
    s.close()


def test_roundtrip_position(store):
    pid = store.open_position(_pos())
    ps = store.open_positions()
    assert len(ps) == 1 and ps[0].id == pid and ps[0].contract == C
    assert ps[0].qty == 2 and ps[0].entry_date == D
    store.close_position(pid, date(2026, 12, 20), 7.5, "target")
    assert store.open_positions() == []
    t = store.closed_trades()
    assert len(t) == 1
    row = t.iloc[0]
    assert row["return_pct"] == pytest.approx(0.5)
    assert row["pnl"] == pytest.approx(2.5 * 2 * 100)
    assert row["symbol"] == C.symbol and row["reason"] == "target"
    assert row["exit_date"] == "2026-12-20"


def test_intent_unique_per_day(store):
    a = store.save_intent(D, _intent())
    b = store.save_intent(D, _intent(qty=9))
    assert a == b
    assert len(store.pending_intents(D)) == 1
    other = store.save_intent(D, _intent(kind="roll_in"))
    assert other != a


def test_intent_lifecycle(store):
    i = store.save_intent(D, _intent(position_id=3))
    p = store.pending_intents(D)[0]
    assert p.id == i and p.contract == C and p.position_id == 3 and p.as_of == D
    store.mark_intent(i, "submitted", order_id="abc")
    assert store.pending_intents(D) == []
    store.record_fill(i, 1, 5.4, D)
    with pytest.raises(ValueError):
        store.mark_intent(i, "bogus")


def test_iv_history_order_and_limit(store):
    for d in range(1, 6):
        store.save_iv("ACME", date(2026, 11, d), 0.2 + d / 100)
    store.save_iv("ACME", date(2026, 11, 5), 0.5)  # upsert
    store.save_iv("OTHER", date(2026, 11, 3), 0.9)
    h = store.iv_history("ACME", date(2026, 11, 4), n=2)
    assert h == pytest.approx([0.23, 0.24])
    assert len(store.iv_history("ACME", date(2026, 12, 1))) == 5


def test_valuations_persist_na_reason(store):
    rid = store.start_run("paper", "scan", False, "n")
    store.save_valuations(rid, D, "ACME", [
        ModelResult.ok("dcf", "intrinsic", 120.0, "ok", g=0.05),
        ModelResult.na("ddm", "intrinsic", "no dividends"),
    ])
    df = store.valuations_for(D, "ACME")
    assert len(df) == 2
    na = df[df["model"] == "ddm"].iloc[0]
    assert pd.isna(na["value"]) and na["reason"] == "no dividends"


def test_consensus_and_decisions(store):
    rid = store.start_run("paper", "scan", True, "forced", as_of=D)
    r = ModelResult.ok("dcf", "intrinsic", 120.0, "ok")
    c = Consensus(120.0, 0.1, 100.0, 130.0, 3, 0.8, "standard", [r],
                  [(ModelResult.na("x", "f", "bad"), "outlier")], {"dcf": 1.0}, 0.5)
    store.save_consensus(rid, D, "ACME", 90.0, c, GateResult(True, 0.25, "ok"))
    store.save_consensus(rid, D, "FAIL", 50.0, ConsensusFailure("too few"), None)
    store.save_consensus(rid, D, "NONE", 50.0, None, None)
    df = store.consensus_for(D)
    assert set(df["ticker"]) == {"ACME", "FAIL", "NONE"}
    assert df[df["ticker"] == "ACME"].iloc[0]["consensus"] == 120.0
    assert df[df["ticker"] == "FAIL"].iloc[0]["reason"] == "too few"
    store.save_decision(rid, D, "ACME", "buy", "cheap", {"x": 1})
    d = store.decisions_for(D)
    assert d.iloc[0]["action"] == "buy" and '"x": 1' in d.iloc[0]["details"]
    runs = store.runs_for(D)
    assert len(runs) == 1 and bool(runs.iloc[0]["forced"]) is True


def test_equity_upsert_and_curve(store):
    store.save_equity(date(2026, 12, 1), 100.0, 10.0)
    store.save_equity(date(2026, 12, 2), 105.0, 12.0)
    store.save_equity(date(2026, 12, 1), 101.0, 10.0)
    s = store.equity_curve()
    assert list(s.values) == [101.0, 105.0]
    assert s.index[0] == date(2026, 12, 1)


def test_file_store(tmp_path):
    p = tmp_path / "v.db"
    s = Store(p)
    s.open_position(_pos())
    s.close()
    s2 = Store(p)
    assert len(s2.open_positions()) == 1
    s2.close()


def test_get_position_open_and_closed(store):
    pid = store.open_position(_pos())
    assert store.get_position(pid).qty == 2
    store.close_position(pid, date(2026, 12, 20), 7.5, "target")
    closed = store.get_position(pid)
    assert closed is not None and closed.id == pid and closed.contract == C
    assert store.get_position(999) is None


def test_reduce_position_qty(store):
    pid = store.open_position(OpenPosition(None, "ACME", "Tech", C, 5, 5.0, 90.0, D, D, 0))
    assert store.reduce_position_qty(pid, 2) == 3
    assert store.open_positions()[0].qty == 3
    with pytest.raises(ValueError):
        store.reduce_position_qty(pid, 3)  # would reach 0: use close_position
    with pytest.raises(ValueError):
        store.reduce_position_qty(pid, 0)
    store.close_position(pid, date(2026, 12, 20), 7.5, "target")
    with pytest.raises(KeyError):
        store.reduce_position_qty(pid, 1)


def test_get_intent_any_status(store):
    iid = store.save_intent(D, _intent())
    store.mark_intent(iid, "submitted", "o-1")
    it = store.get_intent(iid)
    assert it.id == iid and it.contract == C and it.qty == 2 and it.kind == "entry"
    assert store.get_intent(999) is None


def test_filled_qty_sums_fills(store):
    iid = store.save_intent(D, _intent(qty=5))
    assert store.filled_qty(iid) == 0
    store.record_fill(iid, 2, 5.0, D)
    store.record_fill(iid, 1, 5.1, date(2026, 12, 5))
    assert store.filled_qty(iid) == 3


def test_add_to_position_averages_premium(store):
    pid = store.open_position(_pos())  # 2 @ 5.0
    assert store.add_to_position(pid, 2, 7.0) == 4
    (p,) = store.open_positions()
    assert p.qty == 4 and p.entry_premium == pytest.approx(6.0)
    with pytest.raises(ValueError):
        store.add_to_position(pid, 0, 7.0)


def test_save_intent_force_new_supersedes_same_key_row():
    from datetime import date as _date

    from valbot.options.chain import OptionContract as _C
    from valbot.orders import OrderIntent as _I
    s = Store(":memory:")
    d = _date(2025, 3, 3)
    it = _I(d, "CHEAP", "sell", _C("CHEAP", _date(2025, 9, 19), 90.0), 3, 5.0, "flatten",
            "exit", position_id=1)
    old = s.save_intent(d, it)
    s.mark_intent(old, "submitted", "o-old")
    new = s.save_intent(d, it, force_new=True)
    assert new != old
    assert s.intent_status(old) == "cancelled" and s.intent_status(new) == "pending"
    assert s.get_intent(old).kind == "exit"  # the stored tag never leaks out
    assert [i.id for i in s.pending_intents(d)] == [new]
    assert s.save_intent(d, it) == new  # normal dedupe unchanged, finds the live row
    third = s.save_intent(d, it, force_new=True)  # a second retry also works
    assert third not in (old, new) and s.intent_status(new) == "cancelled"
    s.close()


# ---- final review I4: trading mode stored on intents and positions --------------

def _mode(store, table, row_id):
    return store.conn.execute(f"SELECT mode FROM {table} WHERE id=?", (row_id,)).fetchone()[0]


def test_mode_recorded_on_intents_and_positions():
    s = Store(":memory:", mode="live")
    iid = s.save_intent(D, _intent())
    pid = s.open_position(_pos())
    assert _mode(s, "intents", iid) == "live" and _mode(s, "positions", pid) == "live"
    s.close()


def test_old_database_is_migrated(tmp_path):
    """A database made before the mode/sector columns existed gets them; its rows are
    taken as paper (the only mode ever traded before)."""
    import sqlite3
    from pathlib import Path
    db = tmp_path / "old.sqlite"
    conn = sqlite3.connect(db)
    conn.executescript((Path(__file__).parent / "fixtures" / "schema_v1.sql").read_text())
    conn.execute("INSERT INTO intents(as_of, ticker, side, kind, underlying, expiry, strike,"
                 " right, qty, limit_price, reason) VALUES ('2026-12-04','ACME','buy','entry',"
                 "'ACME','2028-01-21',100,'C',2,5.5,'old')")
    conn.execute("INSERT INTO positions(ticker, sector, underlying, expiry, strike, right,"
                 " symbol, qty, entry_premium, entry_spot, entry_date, first_entry_date, rolls)"
                 " VALUES ('ACME','Tech','ACME','2028-01-21',100,'C','X',2,5,90,"
                 "'2026-12-04','2026-12-04',0)")
    conn.commit()
    conn.close()
    s = Store(db, mode="paper")
    assert _mode(s, "intents", 1) == "paper" and _mode(s, "positions", 1) == "paper"
    assert s.get_intent(1).sector is None
    assert s.mode_conflicts("live") and not s.mode_conflicts("paper")
    s.close()
    Store(db).close()  # migrating twice is a no-op


def test_mode_conflicts_counts_open_positions_and_unsent_intents():
    s = Store(":memory:", mode="paper")
    assert s.mode_conflicts("live") == []
    pid = s.open_position(_pos())
    iid = s.save_intent(D, _intent())
    got = s.mode_conflicts("live")
    assert len(got) == 2 and all("paper" in g for g in got)
    s.close_position(pid, D, 6.0, "done")
    s.mark_intent(iid, "cancelled")
    assert s.mode_conflicts("live") == []
    s.close()
