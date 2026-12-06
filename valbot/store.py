"""SQLite persistence (spec §13). Dates are ISO TEXT, dicts are JSON TEXT."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path

import pandas as pd

from valbot.consensus import Consensus, ConsensusFailure, GateResult
from valbot.exits import OpenPosition
from valbot.options.chain import OptionContract
from valbot.orders import OrderIntent
from valbot.valuation.base import ModelResult

_SCHEMA = Path(__file__).with_name("schema.sql")
# (table, column, declaration) added after the first schema; _migrate adds them.
_ADDED_COLUMNS = (
    ("intents", "sector", "TEXT"),
    # rows from before the column existed were paper (live had never run)
    ("intents", "mode", "TEXT NOT NULL DEFAULT 'paper'"),
    ("positions", "mode", "TEXT NOT NULL DEFAULT 'paper'"),
)
# intent statuses that may still lead to an order (a 'submitted' order is cancelled
# at the end of its day, so it does not count)
_UNSENT = ("pending", "deferred")
_SUPERSEDED_TAG = ":superseded:"  # kind suffix of a row retired by save_intent(force_new)
# 'deferred': a roll_in waiting for its roll_out to fill in full (never submitted
# while deferred; release_roll_in makes it 'pending').
_STATUSES = {"pending", "deferred", "submitted", "filled", "partial", "cancelled", "blocked"}


def _iso(d: date) -> str:
    return d.isoformat()


def _res(r: ModelResult) -> dict:
    return asdict(r)


class Store:
    def __init__(self, path: Path | str, mode: str = "paper"):
        """`mode` (trading.mode) is written on every new intent and position."""
        self.mode = mode
        self.conn = sqlite3.connect(str(path))
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(_SCHEMA.read_text())
        self._migrate()
        self.conn.commit()

    def _migrate(self) -> None:
        """Add columns introduced after a database was created (CREATE TABLE IF NOT
        EXISTS leaves an existing table as it is)."""
        for table, column, decl in _ADDED_COLUMNS:
            have = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            if column not in have:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

    def close(self) -> None:
        self.conn.close()

    def _df(self, sql: str, params: tuple = ()) -> pd.DataFrame:
        return pd.read_sql_query(sql, self.conn, params=params)

    # runs -------------------------------------------------------------
    def start_run(self, mode: str, kind: str, forced: bool, note: str,
                  as_of: date | None = None) -> int:
        now = datetime.now()  # run timestamp only; engine modules never read the clock
        cur = self.conn.execute(
            "INSERT INTO runs(started, as_of, mode, kind, forced, note) VALUES (?,?,?,?,?,?)",
            (now.isoformat(timespec="seconds"), _iso(as_of or now.date()), mode, kind, int(forced), note),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def runs_for(self, as_of: date) -> pd.DataFrame:
        return self._df("SELECT * FROM runs WHERE as_of=? ORDER BY id", (_iso(as_of),))

    # valuations / consensus / decisions -------------------------------
    def save_valuations(self, run_id: int, as_of: date, ticker: str,
                        results: list[ModelResult]) -> None:
        self.conn.executemany(
            "INSERT INTO valuations(run_id, as_of, ticker, model, family, value, reason, inputs)"
            " VALUES (?,?,?,?,?,?,?,?)",
            [(run_id, _iso(as_of), ticker, r.model, r.family, r.value, r.reason,
              json.dumps(r.inputs, default=str)) for r in results],
        )
        self.conn.commit()

    def valuations_for(self, as_of: date, ticker: str) -> pd.DataFrame:
        return self._df(
            "SELECT * FROM valuations WHERE as_of=? AND ticker=? ORDER BY id",
            (_iso(as_of), ticker))

    def save_consensus(self, run_id: int, as_of: date, ticker: str, price: float | None,
                       c: Consensus | ConsensusFailure | None,
                       gate: GateResult | None) -> None:
        reason = ""
        cols: dict = {}
        if isinstance(c, Consensus):
            cols = dict(
                consensus=c.consensus, spread_cv=c.spread_cv, min_value=c.min_value,
                max_value=c.max_value, n_families=c.n_families, confidence=c.confidence,
                profile=c.profile, reverse_dcf_score=c.reverse_dcf_score,
                weights=json.dumps(c.weights),
                used=json.dumps([_res(r) for r in c.used], default=str),
                dropped=json.dumps([[_res(r), why] for r, why in c.dropped], default=str),
            )
        elif isinstance(c, ConsensusFailure):
            reason = c.reason
        else:
            reason = "no consensus"
        if gate is not None:
            cols.update(gate_passed=int(gate.passed), margin_of_safety=gate.margin_of_safety)
            reason = gate.reason if not reason else f"{reason}; {gate.reason}"
        cols.update(run_id=run_id, as_of=_iso(as_of), ticker=ticker, price=price, reason=reason)
        names = ", ".join(cols)
        marks = ", ".join("?" for _ in cols)
        self.conn.execute(f"INSERT INTO consensus({names}) VALUES ({marks})", tuple(cols.values()))
        self.conn.commit()

    def consensus_for(self, as_of: date) -> pd.DataFrame:
        return self._df("SELECT * FROM consensus WHERE as_of=? ORDER BY id", (_iso(as_of),))

    def all_valuations(self) -> pd.DataFrame:
        """Every stored model value (as_of, ticker, model, value), oldest first."""
        return self._df("SELECT as_of, ticker, model, value FROM valuations ORDER BY as_of, id")

    def all_consensus(self) -> pd.DataFrame:
        """Every stored consensus row (as_of, ticker, price, consensus, gate_passed,
        margin_of_safety), oldest first."""
        return self._df("SELECT as_of, ticker, price, consensus, gate_passed, margin_of_safety"
                        " FROM consensus ORDER BY as_of, id")

    def save_decision(self, run_id: int, as_of: date, ticker: str, action: str,
                      reason: str, details: dict) -> None:
        self.conn.execute(
            "INSERT INTO decisions(run_id, as_of, ticker, action, reason, details)"
            " VALUES (?,?,?,?,?,?)",
            (run_id, _iso(as_of), ticker, action, reason, json.dumps(details, default=str)))
        self.conn.commit()

    def decisions_for(self, as_of: date) -> pd.DataFrame:
        return self._df("SELECT * FROM decisions WHERE as_of=? ORDER BY id", (_iso(as_of),))

    # intents / fills --------------------------------------------------
    def save_intent(self, as_of: date, intent: OrderIntent, force_new: bool = False,
                    status: str = "pending") -> int:
        """Insert the intent, or return the id of the same-day row with the same
        (ticker, side, kind): a rerun never duplicates. `force_new` (kill --flatten retry
        only) retires that row instead: it becomes 'cancelled' (unless it has fills) and
        its stored kind is tagged ':superseded:<id>' to free the key, so the new row gets
        a new id and thus a new broker client_order_id. Reads strip the tag. `status`
        is the status of a newly inserted row ('pending' or 'deferred')."""
        if status not in ("pending", "deferred"):
            raise ValueError(f"a new intent is pending or deferred, not {status!r}")
        k = (_iso(as_of), intent.ticker, intent.side, intent.kind)
        row = self.conn.execute(
            "SELECT id, status FROM intents WHERE as_of=? AND ticker=? AND side=? AND kind=?", k
        ).fetchone()
        if row and not force_new:
            return int(row["id"])
        if row:
            keep = row["status"] in ("filled", "partial")
            self.conn.execute(
                "UPDATE intents SET kind = kind || ? || id, status = ? WHERE id = ?",
                (_SUPERSEDED_TAG, row["status"] if keep else "cancelled", row["id"]))
        c = intent.contract
        cur = self.conn.execute(
            "INSERT INTO intents(as_of, ticker, side, kind, underlying, expiry, strike, right,"
            " qty, limit_price, reason, position_id, status, sector, mode)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (*k, c.underlying, _iso(c.expiry), c.strike, c.right, intent.qty,
             intent.limit_price, intent.reason, intent.position_id, status, intent.sector,
             self.mode))
        self.conn.commit()
        return int(cur.lastrowid)

    @staticmethod
    def _intent(r: sqlite3.Row) -> OrderIntent:
        return OrderIntent(
            as_of=date.fromisoformat(r["as_of"]), ticker=r["ticker"], side=r["side"],
            contract=OptionContract(r["underlying"], date.fromisoformat(r["expiry"]),
                                    r["strike"], r["right"]),
            qty=r["qty"], limit_price=r["limit_price"], reason=r["reason"],
            kind=r["kind"].split(_SUPERSEDED_TAG)[0],
            position_id=r["position_id"], id=r["id"], sector=r["sector"])

    def pending_intents(self, as_of: date) -> list[OrderIntent]:
        rows = self.conn.execute(
            "SELECT * FROM intents WHERE as_of=? AND status='pending' ORDER BY id",
            (_iso(as_of),)).fetchall()
        return [self._intent(r) for r in rows]

    def all_pending_intents(self) -> list[OrderIntent]:
        """Pending intents of every day (the kill switch's flatten supersedes them)."""
        rows = self.conn.execute(
            "SELECT * FROM intents WHERE status='pending' ORDER BY as_of, id").fetchall()
        return [self._intent(r) for r in rows]

    def roll_ins(self, statuses: tuple[str, ...]) -> list[OrderIntent]:
        """roll_in intents (any day) whose status is one of `statuses`."""
        marks = ",".join("?" * len(statuses))
        rows = self.conn.execute(
            f"SELECT * FROM intents WHERE kind='roll_in' AND status IN ({marks})"
            " ORDER BY as_of, id", statuses).fetchall()
        return [self._intent(r) for r in rows]

    def release_roll_in(self, position_id: int, decided: date, as_of: date) -> int | None:
        """The deferred roll_in decided on `decided` for `position_id` becomes a pending
        intent dated `as_of` (executed at the next session). Returns its id, or None
        when there is none or the move would collide with a same-day intent of the same
        key (that roll_in is cancelled instead)."""
        row = self.conn.execute(
            "SELECT id FROM intents WHERE kind='roll_in' AND status='deferred'"
            " AND position_id=? AND as_of=? ORDER BY id DESC LIMIT 1",
            (position_id, _iso(decided))).fetchone()
        if row is None:
            return None
        try:
            self.conn.execute("UPDATE intents SET as_of=?, status='pending' WHERE id=?",
                              (_iso(as_of), row["id"]))
        except sqlite3.IntegrityError:
            self.conn.execute("UPDATE intents SET status='cancelled' WHERE id=?", (row["id"],))
            self.conn.commit()
            return None
        self.conn.commit()
        return int(row["id"])

    def get_intent(self, intent_id: int) -> OrderIntent | None:
        """The intent with this id, whatever its status."""
        row = self.conn.execute("SELECT * FROM intents WHERE id=?", (intent_id,)).fetchone()
        return None if row is None else self._intent(row)

    def intent_status(self, intent_id: int) -> str | None:
        row = self.conn.execute("SELECT status FROM intents WHERE id=?", (intent_id,)).fetchone()
        return None if row is None else row["status"]

    def set_intent_qty(self, intent_id: int, qty: int) -> None:
        self.conn.execute("UPDATE intents SET qty=? WHERE id=?", (qty, intent_id))
        self.conn.commit()

    def set_intent_limit(self, intent_id: int, limit_price: float) -> None:
        """The limit actually sent (re-priced and tick-rounded at execution)."""
        self.conn.execute("UPDATE intents SET limit_price=? WHERE id=?",
                          (limit_price, intent_id))
        self.conn.commit()

    def mark_intent(self, intent_id: int, status: str, order_id: str | None = None) -> None:
        if status not in _STATUSES:
            raise ValueError(f"unknown intent status {status!r}")
        self.conn.execute(
            "UPDATE intents SET status=?, order_id=COALESCE(?, order_id) WHERE id=?",
            (status, order_id, intent_id))
        self.conn.commit()

    def record_fill(self, intent_id: int, filled_qty: int, price: float, as_of: date) -> None:
        self.conn.execute(
            "INSERT INTO fills(intent_id, as_of, filled_qty, price) VALUES (?,?,?,?)",
            (intent_id, _iso(as_of), filled_qty, price))
        self.conn.commit()

    def filled_qty(self, intent_id: int) -> int:
        """Total quantity recorded in fills for this intent, across all days."""
        row = self.conn.execute(
            "SELECT COALESCE(SUM(filled_qty), 0) AS q FROM fills WHERE intent_id=?",
            (intent_id,)).fetchone()
        return int(row["q"])

    # positions --------------------------------------------------------
    def open_position(self, pos: OpenPosition) -> int:
        c = pos.contract
        cur = self.conn.execute(
            "INSERT INTO positions(ticker, sector, underlying, expiry, strike, right, symbol,"
            " qty, entry_premium, entry_spot, entry_date, first_entry_date, rolls, mode)"
            " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (pos.ticker, pos.sector, c.underlying, _iso(c.expiry), c.strike, c.right, c.symbol,
             pos.qty, pos.entry_premium, pos.entry_spot, _iso(pos.entry_date),
             _iso(pos.first_entry_date), pos.rolls, self.mode))
        self.conn.commit()
        return int(cur.lastrowid)

    def mode_conflicts(self, mode: str) -> list[str]:
        """Open positions and unsent (pending/deferred) intents recorded under a trading
        mode other than `mode`, one description each; empty when there are none."""
        out = [f"open {r['mode']} position {r['id']} ({r['symbol']} x{r['qty']})"
               for r in self.conn.execute(
                   "SELECT id, symbol, qty, mode FROM positions WHERE status='open'"
                   " AND mode<>? ORDER BY id", (mode,))]
        marks = ",".join("?" * len(_UNSENT))
        out += [f"{r['status']} {r['mode']} intent {r['id']} ({r['side']} {r['ticker']})"
                for r in self.conn.execute(
                    f"SELECT id, side, ticker, status, mode FROM intents WHERE status IN"
                    f" ({marks}) AND mode<>? ORDER BY id", (*_UNSENT, mode))]
        return out

    def close_position(self, position_id: int, as_of: date, exit_price: float,
                       reason: str) -> None:
        row = self.conn.execute(
            "SELECT entry_premium, qty FROM positions WHERE id=? AND status='open'",
            (position_id,)).fetchone()
        if row is None:
            raise KeyError(f"no open position {position_id}")
        prem, qty = row["entry_premium"], row["qty"]
        self.conn.execute(
            "UPDATE positions SET status='closed', exit_date=?, exit_price=?, return_pct=?,"
            " pnl=?, exit_reason=? WHERE id=?",
            (_iso(as_of), exit_price, exit_price / prem - 1, (exit_price - prem) * qty * 100,
             reason, position_id))
        self.conn.commit()

    def reduce_position_qty(self, position_id: int, qty: int) -> int:
        """Partial close: subtract `qty` contracts from an open position and return the
        remaining quantity. Use close_position for a full close."""
        row = self.conn.execute(
            "SELECT qty FROM positions WHERE id=? AND status='open'", (position_id,)).fetchone()
        if row is None:
            raise KeyError(f"no open position {position_id}")
        if qty <= 0 or qty >= row["qty"]:
            raise ValueError(f"reduce by {qty} must be between 1 and {row['qty'] - 1}")
        remaining = row["qty"] - qty
        self.conn.execute("UPDATE positions SET qty=? WHERE id=?", (remaining, position_id))
        self.conn.commit()
        return remaining

    def add_to_position(self, position_id: int, qty: int, price: float) -> int:
        """A later fill of the same buy: add `qty` at `price`, averaging the entry premium.
        Returns the new quantity."""
        row = self.conn.execute(
            "SELECT qty, entry_premium FROM positions WHERE id=? AND status='open'",
            (position_id,)).fetchone()
        if row is None:
            raise KeyError(f"no open position {position_id}")
        if qty <= 0:
            raise ValueError(f"add qty must be positive, got {qty}")
        total = row["qty"] + qty
        prem = (row["entry_premium"] * row["qty"] + price * qty) / total
        self.conn.execute("UPDATE positions SET qty=?, entry_premium=? WHERE id=?",
                          (total, prem, position_id))
        self.conn.commit()
        return total

    @staticmethod
    def _position(r: sqlite3.Row) -> OpenPosition:
        return OpenPosition(
            id=r["id"], ticker=r["ticker"], sector=r["sector"],
            contract=OptionContract(r["underlying"], date.fromisoformat(r["expiry"]),
                                    r["strike"], r["right"]),
            qty=r["qty"], entry_premium=r["entry_premium"], entry_spot=r["entry_spot"],
            entry_date=date.fromisoformat(r["entry_date"]),
            first_entry_date=date.fromisoformat(r["first_entry_date"]),
            rolls=r["rolls"])

    def open_positions(self) -> list[OpenPosition]:
        rows = self.conn.execute(
            "SELECT * FROM positions WHERE status='open' ORDER BY id").fetchall()
        return [self._position(r) for r in rows]

    def get_position(self, position_id: int) -> OpenPosition | None:
        """The position with this id, open or closed."""
        row = self.conn.execute(
            "SELECT * FROM positions WHERE id=?", (position_id,)).fetchone()
        return None if row is None else self._position(row)

    def closed_trades(self) -> pd.DataFrame:
        return self._df(
            "SELECT id, ticker, sector, symbol, qty, entry_date, first_entry_date, exit_date,"
            " entry_premium, exit_price, return_pct, pnl, exit_reason AS reason, rolls"
            " FROM positions WHERE status='closed' ORDER BY exit_date, id")

    # iv / equity ------------------------------------------------------
    def save_iv(self, ticker: str, as_of: date, atm_iv: float) -> None:
        self.conn.execute(
            "INSERT INTO iv_history(ticker, as_of, atm_iv) VALUES (?,?,?)"
            " ON CONFLICT(ticker, as_of) DO UPDATE SET atm_iv=excluded.atm_iv",
            (ticker, _iso(as_of), atm_iv))
        self.conn.commit()

    def iv_history(self, ticker: str, end: date, n: int = 252) -> list[float]:
        rows = self.conn.execute(
            "SELECT atm_iv FROM iv_history WHERE ticker=? AND as_of<=?"
            " ORDER BY as_of DESC LIMIT ?", (ticker, _iso(end), n)).fetchall()
        return [r["atm_iv"] for r in reversed(rows)]

    def save_equity(self, as_of: date, equity: float, open_equity: float) -> None:
        self.conn.execute(
            "INSERT INTO daily_equity(as_of, equity, open_equity) VALUES (?,?,?)"
            " ON CONFLICT(as_of) DO UPDATE SET equity=excluded.equity,"
            " open_equity=excluded.open_equity",
            (_iso(as_of), equity, open_equity))
        self.conn.commit()

    def equity_curve(self) -> pd.Series:
        rows = self.conn.execute("SELECT as_of, equity FROM daily_equity ORDER BY as_of").fetchall()
        return pd.Series([r["equity"] for r in rows],
                         index=[date.fromisoformat(r["as_of"]) for r in rows],
                         dtype=float, name="equity")
