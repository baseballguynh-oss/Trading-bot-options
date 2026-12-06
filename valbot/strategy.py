"""Daily strategy step (spec §5, §9-§11): value the universe once, manage open
positions, scan for entries, and execute pending intents.

No network calls of its own and no clock reads: the provider, store, broker and date
are passed in, so the backtest runs exactly this code."""
from __future__ import annotations

import json
import math
from collections.abc import Callable, Collection
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

from valbot.broker.base import Account, Broker, limit_price, round_to_tick
from valbot.config import Settings
from valbot.consensus import (
    Consensus,
    ConsensusFailure,
    GateResult,
    build_consensus,
    trade_gate,
)
from valbot.data.base import DataProvider
from valbot.exits import OpenPosition, decide_exit
from valbot.options.chain import OptionContract, OptionQuote
from valbot.orders import Fill, OrderIntent
from valbot.risk import PortfolioState, PositionView, check_new_trade
from valbot.store import Store
from valbot.strategy_entries import MarketStats, select_contract
from valbot.valuation.analyst import AnalystCheck, analyst_check
from valbot.valuation.comparables import PeerTable
from valbot.valuation.inputs import CompanySnapshot
from valbot.valuation.registry import ValuationRun, run_all_models
from valbot.valuation.wacc import Rates, compute_rates

DEFAULT_DTE_MULTIPLIER = 1.75
GATE_BLOCK_REASON = "backtest gate not passed"
KILL_REASON = "kill switch active"
CONTRACT_MULTIPLIER = 100
UNIVERSE_TICKER = "*"  # decision row ticker for a failure that is not about one ticker


# ---- calibration ------------------------------------------------------------

class CalibrationError(Exception):
    pass


@dataclass
class Calibration:
    multipliers: dict[str, float]
    kappa: dict[str, float]
    dte_multiplier: float
    gate_passed: bool
    meta: dict = field(default_factory=dict)

    @classmethod
    def default(cls) -> Calibration:
        """Every model multiplier 1.0 (an empty map), default kappa, gate not passed."""
        return cls({}, {}, DEFAULT_DTE_MULTIPLIER, False, {})

    @classmethod
    def load(cls, path: Path | str) -> Calibration:
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CalibrationError(f"{path}: invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise CalibrationError(f"{path}: top level must be an object")

        def num_map(key: str) -> dict[str, float]:
            m = data.get(key, {})
            if not isinstance(m, dict) or not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v) for v in m.values()):
                raise CalibrationError(f"{path}: {key} must map names to finite numbers")
            return {str(k): float(v) for k, v in m.items()}

        dte = data.get("dte_multiplier", DEFAULT_DTE_MULTIPLIER)
        gate = data.get("gate_passed", False)
        meta = data.get("meta", {})
        if (not isinstance(dte, (int, float)) or isinstance(dte, bool)
                or not math.isfinite(dte) or dte <= 0):
            raise CalibrationError(f"{path}: dte_multiplier must be a positive finite number")
        if not isinstance(gate, bool):
            raise CalibrationError(f"{path}: gate_passed must be true or false")
        if not isinstance(meta, dict):
            raise CalibrationError(f"{path}: meta must be an object")
        return cls(num_map("multipliers"), num_map("kappa"), float(dte), gate, meta)

    def save(self, path: Path | str) -> None:
        """Write the calibration as JSON (the format `load` reads)."""
        data = {"multipliers": self.multipliers, "kappa": self.kappa,
                "dte_multiplier": self.dte_multiplier, "gate_passed": self.gate_passed,
                "meta": self.meta}
        Path(path).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n",
                              encoding="utf-8")


# ---- valuation ----------------------------------------------------------------

@dataclass
class TickerValuation:
    snap: CompanySnapshot
    rates: Rates
    run: ValuationRun
    consensus: Consensus | ConsensusFailure
    gate: GateResult | None
    analyst: AnalystCheck | None


def _error(store: Store, run_id, as_of: date, ticker: str, stage: str, exc: Exception) -> None:
    store.save_decision(run_id, as_of, ticker, "error", f"{stage} failed: "
                        f"{type(exc).__name__}: {exc}", {"stage": stage})


def value_universe(as_of: date, provider: DataProvider, store: Store, settings: Settings,
                   calib: Calibration, run_id: int | None) -> dict[str, TickerValuation]:
    """Value every ticker once. A failure for one ticker is recorded and skipped; a
    failure to list the universe is recorded (ticker "*") and yields no valuations, so
    open positions are still managed (no-valuation rules, ruling R10b)."""
    snaps: dict[str, CompanySnapshot] = {}
    try:
        tickers = provider.universe(as_of)
    except Exception as exc:
        _error(store, run_id, as_of, UNIVERSE_TICKER, "universe", exc)
        return {}
    for t in tickers:
        try:
            snap = provider.snapshot(t, as_of)
        except Exception as exc:
            _error(store, run_id, as_of, t, "snapshot", exc)
            continue
        if snap is None:
            store.save_decision(run_id, as_of, t, "skip", f"no snapshot data as of {as_of}", {})
            continue
        snaps[t] = snap

    peers = PeerTable.from_snapshots(snaps.values(), settings.valuation)
    out: dict[str, TickerValuation] = {}
    for t, snap in snaps.items():
        try:
            rates = compute_rates(snap, settings.valuation)
            medians, group = peers.medians_for(snap)
            run = run_all_models(snap, rates, medians, group, settings.valuation)
            c = build_consensus(snap, run, settings.consensus, calib.multipliers)
            ok = isinstance(c, Consensus)
            gate = trade_gate(snap.price, c, settings.consensus) if ok else None
            analyst = analyst_check(snap, c.consensus if ok else None, settings.consensus)
            store.save_valuations(run_id, as_of, t, run.results)
            store.save_consensus(run_id, as_of, t, snap.price, c, gate)
        except Exception as exc:
            _error(store, run_id, as_of, t, "valuation", exc)
            continue
        out[t] = TickerValuation(snap, rates, run, c, gate, analyst)
    return out


def _portfolio(positions: list[OpenPosition], account: Account) -> PortfolioState:
    views = [PositionView(p.ticker, p.sector, p.entry_premium * p.qty * CONTRACT_MULTIPLIER,
                          p.id) for p in positions]
    open_eq = account.open_equity if account.open_equity is not None else account.equity
    return PortfolioState(account.equity, open_eq, views)


def _stats(provider: DataProvider, as_of: date,
           valuations: dict[str, TickerValuation]) -> MarketStats:
    return MarketStats(provider, as_of, {t: v.snap.sector for t, v in valuations.items()})


def _save(store: Store, intent: OrderIntent) -> OrderIntent:
    intent.id = store.save_intent(intent.as_of, intent)
    return intent


# ---- entries ------------------------------------------------------------------

def scan(as_of: date, provider: DataProvider, store: Store, settings: Settings,
         calib: Calibration, rng: np.random.Generator, account: Account,
         valuations: dict[str, TickerValuation] | None = None, kill: bool = False,
         run_id: int | None = None) -> list[OrderIntent]:
    """Entry intents for gate passers. Writes one decision row per valued ticker."""
    if valuations is None:
        valuations = value_universe(as_of, provider, store, settings, calib, run_id)
    positions = store.open_positions()
    held = {p.ticker for p in positions}
    state = _portfolio(positions, account)
    # A roll in flight (roll_in released today, to be bought at the next session)
    # holds its ticker: its old position is sold, but the new leg is still to come.
    # An older pending roll_in is past its session and will never execute.
    for r in store.roll_ins(("pending", "deferred")):
        if r.as_of != as_of:
            continue
        if r.ticker not in held:
            state.positions.append(PositionView(r.ticker, r.sector or "Unknown",
                                                r.limit_price * r.qty * CONTRACT_MULTIPLIER))
        held.add(r.ticker)
    stats = _stats(provider, as_of, valuations)
    intents: list[OrderIntent] = []
    for t in sorted(valuations):
        tv = valuations[t]
        c, gate = tv.consensus, tv.gate
        base = {"analyst": tv.analyst.reason if tv.analyst else None}
        if t in held:
            store.save_decision(run_id, as_of, t, "skip",
                                f"already hold a position in {t}; managed by exit rules", base)
            continue
        if not isinstance(c, Consensus) or gate is None:
            why = c.reason if isinstance(c, ConsensusFailure) else "no consensus"
            store.save_decision(run_id, as_of, t, "skip", f"consensus N/A: {why}", base)
            continue
        if not gate.passed:
            store.save_decision(run_id, as_of, t, "skip", f"trade gate failed: {gate.reason}",
                                base)
            continue
        try:
            pick = select_contract(
                as_of, t, tv.snap.sector, tv.snap.price, c, gate.margin_of_safety, provider,
                store, settings, calib, rng, account, state, stats,
                max_dte=settings.exits.max_hold_days, kill=kill)
        except Exception as exc:
            _error(store, run_id, as_of, t, "entry selection", exc)
            continue
        details = {**base, **pick.details}
        if pick.quote is None:
            action = "blocked" if pick.blocked else "skip"
            reason = KILL_REASON if pick.blocked and kill else pick.reason
            store.save_decision(run_id, as_of, t, action, reason, details)
            continue
        reason = (f"buy {pick.qty} {pick.quote.contract.symbol} limit {pick.limit:.2f}: "
                  f"{gate.reason}; {pick.reason}")
        intents.append(_save(store, OrderIntent(as_of, t, "buy", pick.quote.contract,
                                                pick.qty, pick.limit, reason, "entry",
                                                sector=tv.snap.sector)))
        state.positions.append(PositionView(t, tv.snap.sector, pick.cost))
        store.save_decision(run_id, as_of, t, "buy", reason, details)
    return intents


# ---- exits and rolls ----------------------------------------------------------

def manage_positions(as_of: date, provider: DataProvider, store: Store, settings: Settings,
                     calib: Calibration, rng: np.random.Generator, account: Account,
                     valuations: dict[str, TickerValuation] | None = None,
                     flatten: bool = False, run_id: int | None = None,
                     kill: bool = False) -> list[OrderIntent]:
    """Apply decide_exit to each open position; a roll yields roll_out + roll_in.
    A held ticker without today's valuation is carried ("no valuation today"); with the
    kill switch on, a would-be roll is blocked (exits still run).

    The roll_in is saved 'deferred': it is never submitted until its roll_out has
    filled in full (apply_fills then releases it for the next session). A roll_in
    still deferred from an earlier day means its roll_out did not fully fill: it is
    cancelled here and the position is re-evaluated from scratch."""
    for stale in store.roll_ins(("deferred",)):
        if stale.as_of < as_of:
            store.mark_intent(stale.id, "cancelled")
            store.save_decision(run_id, as_of, stale.ticker, "cancelled",
                                f"roll_in {stale.contract.symbol} dropped: its roll_out did "
                                "not fully fill; the position is re-evaluated",
                                {"intent_id": stale.id, "position_id": stale.position_id})
    positions = store.open_positions()
    if not positions:
        return []
    if valuations is None:
        valuations = value_universe(as_of, provider, store, settings, calib, run_id)
    state = _portfolio(positions, account)
    stats = _stats(provider, as_of, valuations)
    intents: list[OrderIntent] = []
    for pos in positions:
        try:
            intents += _manage_one(pos, as_of, provider, store, settings, calib, rng, account,
                                   valuations, state, stats, flatten, run_id, kill, positions)
        except Exception as exc:
            _error(store, run_id, as_of, pos.ticker, "position management", exc)
    return intents


def _manage_one(pos, as_of, provider, store, settings, calib, rng, account, valuations,
                state, stats, flatten, run_id, kill, positions) -> list[OrderIntent]:
    t = pos.ticker
    spot = provider.spot(t, as_of)
    quote = provider.quote(pos.contract, as_of)
    mid = quote.mid if quote is not None else None
    tv = valuations.get(t)
    c = tv.consensus if tv is not None and isinstance(tv.consensus, Consensus) else None
    gate_ok = bool(tv is not None and tv.gate is not None and tv.gate.passed)
    # No valuation today (snapshot missing or valuation raised) is a data gap, not a
    # broken thesis: decide_exit skips target/thesis but keeps the stop and DTE checks.
    dec = decide_exit(pos, as_of, spot, mid, c.consensus if c else None, gate_ok, flatten,
                      settings.exits, min_new_dte=settings.options.min_dte,
                      consensus_known=tv is not None)
    details = {"position_id": pos.id, "symbol": pos.contract.symbol, "spot": spot, "mid": mid,
               "consensus": c.consensus if c else None, "sector": pos.sector,
               "dte": (pos.contract.expiry - as_of).days, "rolls": pos.rolls}
    if dec.action == "hold":
        store.save_decision(run_id, as_of, t, "hold", dec.reason, details)
        return []

    # Placeholder limit when unquoted (flatten); execute re-quotes before submitting.
    sell_limit = (round_to_tick(limit_price(quote, "sell", settings.options), "sell")
                  if quote is not None else 0.0)

    def sell(kind: str, reason: str) -> OrderIntent:
        return _save(store, OrderIntent(as_of, t, "sell", pos.contract, pos.qty, sell_limit,
                                        reason, kind, position_id=pos.id))

    if dec.action == "sell":
        store.save_decision(run_id, as_of, t, "sell", dec.reason, details)
        return [sell("exit", dec.reason)]

    newer = [p.id for p in positions
             if p.ticker == t and p.id != pos.id and p.rolls > pos.rolls]
    if newer:
        reason = (f"{dec.reason}; roll skipped: newer rolled position(s) "
                  f"{', '.join(map(str, newer))} in {t}; selling instead")
        store.save_decision(run_id, as_of, t, "sell", reason, details)
        return [sell("exit", reason)]

    held_days = (as_of - pos.first_entry_date).days
    try:  # chain, rates, kappa, MC: any failure must still let the position exit
        pick = select_contract(
            as_of, t, pos.sector, spot, c, tv.gate.margin_of_safety, provider, store,
            settings, calib, rng, account, state, stats,
            max_dte=settings.exits.max_hold_days - held_days, is_roll=True, kill=kill,
            outgoing_position_id=pos.id)
    except Exception as err:
        reason = f"roll not possible: {type(err).__name__}: {err}"
        store.save_decision(run_id, as_of, t, "sell", reason, details)
        return [sell("exit", reason)]
    details["roll"] = pick.details
    if pick.quote is None and pick.blocked and kill:
        store.save_decision(run_id, as_of, t, "blocked", KILL_REASON, details)
        return []
    if pick.quote is None:
        reason = f"roll not possible: {pick.reason}"
        store.save_decision(run_id, as_of, t, "sell", reason, details)
        return [sell("exit", reason)]
    new = pick.quote.contract
    reason = f"{dec.reason}; roll to {pick.qty} {new.symbol} limit {pick.limit:.2f}"
    out = sell("roll_out", reason)
    roll_in = OrderIntent(as_of, t, "buy", new, pick.qty, pick.limit, reason, "roll_in",
                          position_id=pos.id, sector=pos.sector)
    roll_in.id = store.save_intent(as_of, roll_in, status="deferred")
    state.positions = [v for v in state.positions if v.position_id != pos.id]
    state.positions.append(PositionView(t, pos.sector, pick.cost))
    store.save_decision(run_id, as_of, t, "roll", reason, details)
    return [out, roll_in]


def run_decisions(as_of: date, provider: DataProvider, store: Store, settings: Settings,
                  calib: Calibration, rng: np.random.Generator, account: Account, kill: bool,
                  flatten: bool = False, run_id: int | None = None) -> list[OrderIntent]:
    """One valuation pass, then exits/rolls, then entries."""
    vals = value_universe(as_of, provider, store, settings, calib, run_id)
    out = manage_positions(as_of, provider, store, settings, calib, rng, account,
                           valuations=vals, flatten=flatten, run_id=run_id, kill=kill)
    return out + scan(as_of, provider, store, settings, calib, rng, account,
                      valuations=vals, kill=kill, run_id=run_id)


# ---- execution ----------------------------------------------------------------

def execute(as_of: date, provider: DataProvider, broker: Broker, store: Store,
            settings: Settings, allow_orders: bool,
            quote_fn: Callable[[OptionContract, date], OptionQuote | None] | None = None,
            kill: bool = False, flatten: bool = False,
            intents_from: date | None = None,
            open_intent_ids: Collection[int] | None = None) -> list[Fill]:
    """Submit the day's pending intents (sells first) and apply the resulting fills.

    `allow_orders` is the backtest gate: False blocks buys only; exit, roll_out and
    flatten sells always go (closing risk is never gated). The kill switch (`kill`
    without `flatten`) blocks every new order.

    `intents_from` picks the pending intents of an earlier day (decided after that
    day's close) to execute on `as_of`; quotes, fills and positions are dated `as_of`.
    Only intents still 'pending' are processed, so a rerun never resubmits. Unfilled
    orders are left open; the caller cancels them at day end. A submit that raises
    cancels that intent (no retry, so no duplicate) and records an "error" decision.

    Sells are reconciled against the store first (callers apply fills before calling):
    a sell for a position that is no longer open is dropped, and its qty is capped at
    the open qty minus the unfilled qty of other working sells for that position (the
    broker's `open_intent_ids` plus sells submitted in this call).

    Buys are re-checked at the execution limit: qty is capped at the per-trade budget
    (risk.max_trade_pct of the broker's current equity) and check_new_trade runs
    against the open positions plus the buys already submitted in this call; a buy
    that fails either is cancelled with the reason recorded."""
    quote_fn = quote_fn or provider.quote
    pending = sorted(store.pending_intents(intents_from or as_of),
                     key=lambda i: i.side != "sell")
    submitted: dict[int, OrderIntent] = {}
    acct: list[Account] = []  # fetched once, at the first buy

    def refuse(it: OrderIntent, status: str, reason: str) -> None:
        store.mark_intent(it.id, status)
        store.save_decision(None, as_of, it.ticker, status, reason,
                            {"intent_id": it.id, "kind": it.kind, "side": it.side})

    for it in pending:
        if kill and not flatten:
            refuse(it, "blocked", KILL_REASON)
        elif flatten and it.side == "buy":
            refuse(it, "blocked", f"{KILL_REASON}: flatten submits sells only")
        elif not allow_orders and it.side == "buy":
            refuse(it, "blocked", GATE_BLOCK_REASON)
        elif it.side == "sell" and (dropped := _reconcile_sell(
                it, store, as_of, set(open_intent_ids or ()) | set(submitted))) is not None:
            refuse(it, "cancelled", dropped)
        elif (q := quote_fn(it.contract, as_of)) is None:
            refuse(it, "cancelled", "no quote at execution")
        else:
            it.limit_price = round_to_tick(limit_price(q, it.side, settings.options), it.side)
            store.set_intent_limit(it.id, it.limit_price)
            if it.side == "buy":
                if not acct:
                    acct.append(broker.account())
                dropped = _recheck_buy(it, store, settings, acct[0], submitted, as_of, kill)
                if dropped is not None:
                    refuse(it, "cancelled", dropped)
                    continue
            try:
                order_id = broker.submit(it)
            except Exception as exc:  # one rejected order must not stop the others
                store.mark_intent(it.id, "cancelled")
                store.save_decision(None, as_of, it.ticker, "error",
                                    f"submit failed: {type(exc).__name__}: {exc}",
                                    {"intent_id": it.id, "kind": it.kind, "side": it.side})
                continue
            store.mark_intent(it.id, "submitted", order_id)
            submitted[it.id] = it
    # Always poll: fills of orders submitted earlier (async brokers) arrive here too.
    fills = broker.poll_fills()
    apply_fills(fills, store, as_of, submitted, provider)
    return fills


def _recheck_buy(it: OrderIntent, store: Store, settings: Settings, account: Account,
                 submitted: dict[int, OrderIntent], as_of: date, kill: bool) -> str | None:
    """None when the buy may go (qty possibly capped, with a "capped" decision);
    otherwise why it is dropped."""
    risk = settings.risk
    budget = risk.max_trade_pct * account.equity
    per_contract = it.limit_price * CONTRACT_MULTIPLIER
    fit = math.floor(budget / per_contract) if per_contract > 0 else 0
    if fit < 1:
        return (f"per-trade budget: one contract at limit {it.limit_price:.2f} costs "
                f"${per_contract:,.0f}, above the {risk.max_trade_pct:.0%} budget of "
                f"${budget:,.0f}; buy dropped")
    if it.qty > fit:
        reason = (f"buy qty capped from {it.qty} to {fit}: per-trade budget ${budget:,.0f} "
                  f"at limit {it.limit_price:.2f}")
        it.qty = fit
        store.set_intent_qty(it.id, fit)
        store.save_decision(None, as_of, it.ticker, "capped", reason,
                            {"intent_id": it.id, "kind": it.kind})
    old = store.get_position(it.position_id) if it.position_id is not None else None
    sector = it.sector or (old.sector if old else None) or "Unknown"
    state = _portfolio(store.open_positions(), account)
    state.positions += [PositionView(b.ticker, b.sector or "Unknown",
                                     b.limit_price * b.qty * CONTRACT_MULTIPLIER)
                        for b in submitted.values() if b.side == "buy"]
    ok, why = check_new_trade(it.ticker, sector, per_contract * it.qty, state, risk,
                              is_roll=it.kind == "roll_in", kill=kill)
    return None if ok else f"risk at execution: {why}; buy dropped"


def _reconcile_sell(it: OrderIntent, store: Store, as_of: date,
                    working_ids: set[int]) -> str | None:
    """None when the sell may go (its qty possibly capped, with a "capped" decision);
    otherwise why it is dropped. A sell without a position id is left as it is."""
    if it.position_id is None:
        return None
    pos = next((p for p in store.open_positions() if p.id == it.position_id), None)
    if pos is None:
        return f"position {it.position_id} is no longer open; sell dropped"
    working = 0
    for wid in working_ids - {it.id}:
        w = store.get_intent(wid)
        if w is not None and w.side == "sell" and w.position_id == it.position_id:
            working += max(w.qty - store.filled_qty(wid), 0)
    cap = pos.qty - working
    if cap <= 0:
        return (f"position {pos.id} ({pos.qty} contracts) is covered by working sell orders "
                f"({working}); sell dropped")
    if it.qty > cap:
        reason = (f"sell qty capped from {it.qty} to {cap}: position holds {pos.qty}, "
                  f"working sells {working}")
        it.qty = cap
        store.set_intent_qty(it.id, cap)
        store.save_decision(None, as_of, it.ticker, "capped", reason,
                            {"intent_id": it.id, "kind": it.kind, "position_id": pos.id})
    return None


def _entry_spot(provider: DataProvider, ticker: str, as_of: date) -> tuple[float, str | None]:
    """(spot, sector) for a newly opened position, tolerating missing data."""
    spot = provider.spot(ticker, as_of)
    try:
        snap = provider.snapshot(ticker, as_of)
    except Exception:
        snap = None
    if spot is None and snap is not None:
        spot = snap.price
    return (math.nan if spot is None else spot), (snap.sector if snap else None)


def apply_fills(fills: list[Fill], store: Store, as_of: date,
                intents_by_id: dict[int, OrderIntent], provider: DataProvider) -> None:
    """Record fills and update positions with the filled quantity only.

    Intents not in `intents_by_id` (submitted on an earlier call) are read from the
    store. Status is filled/partial on the cumulative filled quantity across fills."""
    for f in fills:
        store.record_fill(f.intent_id, f.filled_qty, f.price, as_of)
        it = intents_by_id.get(f.intent_id) or store.get_intent(f.intent_id)
        if it is None or f.filled_qty <= 0:
            continue
        total = store.filled_qty(it.id)
        store.mark_intent(it.id, "filled" if total >= it.qty else "partial")
        if it.side == "buy":
            _apply_buy(it, f, total - f.filled_qty, store, as_of, provider)
            continue
        pos = next((p for p in store.open_positions() if p.id == it.position_id), None)
        if pos is None:
            continue
        if f.filled_qty < pos.qty:
            store.reduce_position_qty(pos.id, f.filled_qty)
            continue
        store.close_position(pos.id, as_of, f.price, it.reason)
        if it.kind == "roll_out":  # sold in full: the new leg may go at the next session
            rid = store.release_roll_in(pos.id, it.as_of, as_of)
            if rid is not None:
                store.save_decision(None, as_of, it.ticker, "roll",
                                    f"roll_out filled in full; roll_in (intent {rid}) "
                                    "released for the next session",
                                    {"intent_id": rid, "position_id": pos.id})


def _apply_buy(it: OrderIntent, f: Fill, prior_qty: int, store: Store, as_of: date,
               provider: DataProvider) -> None:
    if prior_qty > 0:  # a later fill of the same order adds to the position it opened
        same = next((p for p in store.open_positions()
                     if p.ticker == it.ticker and p.contract == it.contract), None)
        if same is not None:
            store.add_to_position(same.id, f.filled_qty, f.price)
            return
    old = store.get_position(it.position_id) if it.kind == "roll_in" \
        and it.position_id is not None else None
    if old is not None:  # a roll keeps the original entry spot (thesis-broken reference)
        spot, sector = old.entry_spot, old.sector
    else:
        spot, sector = _entry_spot(provider, it.ticker, as_of)
    store.open_position(OpenPosition(
        None, it.ticker, sector or "Unknown", it.contract,
        f.filled_qty, f.price, spot, as_of,
        old.first_entry_date if old else as_of, old.rolls + 1 if old else 0))
