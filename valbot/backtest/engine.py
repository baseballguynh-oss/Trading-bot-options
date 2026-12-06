"""Event-driven daily backtest (spec §12) running the live strategy code.

Each trading day D (a day SPY has a close):
  1. execute the intents decided after D-1's close, priced at D's open;
  2. mark the account to D's close and save the equity row;
  3. manage open positions and (every scan_every_n_days) scan for entries on D's close.
A roll's buy leg (roll_in) is released only when its sell leg fills in full, so it
executes at the session after that fill (D+1 open here, the next 09:45 live).
On the last day no new decisions are made; every open position is sold at the close
with exit reason "backtest_end".

The broker is always a SimBroker: the backtest never touches a live broker."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

import numpy as np
import pandas as pd

from valbot.broker.base import Account
from valbot.broker.sim_broker import SimBroker
from valbot.config import Settings
from valbot.options.chain import OptionContract, OptionQuote
from valbot.orders import OrderIntent
from valbot.store import Store
from valbot.strategy import (
    CONTRACT_MULTIPLIER,
    Calibration,
    execute,
    manage_positions,
    run_decisions,
)

MARKET_TICKER = "SPY"
END_REASON = "backtest_end"
DAYS_PER_YEAR = 365.25

# Exit-reason categories, matched against the stored reason text (first match wins).
_ROLL_MARK = "; roll to "
_PREFIXES = (
    ("target reached", "target"),
    ("thesis broken", "thesis_broken"),
    ("premium stop", "premium_stop"),
    ("kill switch", "kill"),
    ("roll not possible", "time"),
    ("DTE ", "time"),
)


@dataclass
class BacktestResult:
    run_id: int
    metrics: dict
    trades: pd.DataFrame
    equity: pd.Series


def exit_category(reason: str) -> str:
    """Short category for a stored exit reason (target, premium_stop, roll, ...)."""
    if reason.startswith(END_REASON):
        return END_REASON
    if _ROLL_MARK in reason:
        return "roll"
    for prefix, category in _PREFIXES:
        if reason.startswith(prefix):
            return category
    return "other"


def trading_days(provider, start: date, end: date) -> list[date]:
    """Days in [start, end] on which the market proxy has a close."""
    days, d = [], start
    while d <= end:
        if provider.spot(MARKET_TICKER, d) is not None:
            days.append(d)
        d += timedelta(days=1)
    return days


class _Pricing:
    """Quotes for the SimBroker: the current day's open or close, switched by the loop.
    Remembers the last mark per contract for positions closed without a quote."""

    def __init__(self, provider):
        self.provider = provider
        self.day: date | None = None
        self.at_open = False
        self.last_mid: dict[OptionContract, float] = {}

    def quote(self, contract: OptionContract) -> OptionQuote | None:
        fn = self.provider.open_quote if self.at_open else self.provider.quote
        q = fn(contract, self.day)
        if q is not None:
            self.last_mid[contract] = q.mid
        return q


def run_backtest(provider, settings: Settings, calib: Calibration, start: date, end: date,
                 store: Store, seed: int = 42) -> BacktestResult:
    """Run the strategy day by day over [start, end] on `provider` (historical data with
    an `open_quote` extra) and return trades, equity curve and metrics."""
    days = trading_days(provider, start, end)
    if not days:
        raise ValueError(f"no trading days ({MARKET_TICKER} closes) in {start}..{end}")
    if store.open_positions() or not store.closed_trades().empty:
        raise ValueError("run_backtest needs a fresh store: positions and trades are not "
                         "scoped to a run, so leftovers would mix into this run's results")
    bt = settings.backtest
    run_id = store.start_run("backtest", "backtest", False,
                             f"backtest {start}..{end} seed {seed}", as_of=start)
    rng = np.random.default_rng(seed)
    pricing = _Pricing(provider)
    broker = SimBroker(pricing.quote, bt.fee_per_contract, bt.initial_equity)
    every = max(1, bt.scan_every_n_days)

    prev: date | None = None
    for i, day in enumerate(days):
        pricing.day = day
        # 1. yesterday's decisions fill at today's open
        pricing.at_open = True
        open_equity = broker.account().equity
        if prev is not None:
            execute(day, provider, broker, store, settings, allow_orders=True,
                    quote_fn=provider.open_quote, intents_from=prev)
        broker.cancel_open()  # unfilled orders die; tomorrow's scan re-evaluates
        # 2. mark to market at the close
        pricing.at_open = False
        acct = broker.account()
        store.save_equity(day, acct.equity, open_equity)
        account = Account(acct.equity, acct.cash, open_equity)
        # 3. decide on today's close (nothing new on the final day)
        if day == days[-1]:
            break
        if i % every == 0:
            run_decisions(day, provider, store, settings, calib, rng, account, kill=False,
                          run_id=run_id)
        else:
            manage_positions(day, provider, store, settings, calib, rng, account,
                             run_id=run_id)
        prev = day

    _close_all(days[-1], provider, broker, store, settings, pricing)
    acct = broker.account()
    store.save_equity(days[-1], acct.equity, open_equity)  # after the closing sales

    trades = _trades(store, bt.fee_per_contract)
    equity = store.equity_curve()
    equity = equity[[start <= d <= end for d in equity.index]]
    return BacktestResult(run_id, compute_metrics(trades, equity), trades, equity)


def _close_all(day: date, provider, broker: SimBroker, store: Store, settings: Settings,
               pricing: _Pricing) -> None:
    """Sell every open position at `day`'s close; one with no quote (or no fill) is
    closed at its last known mark (0 if it was never marked). A buy still pending for
    `day` (a roll_in released by a roll_out that filled at today's open) is cancelled:
    no position is opened on the final day."""
    for it in store.pending_intents(day):
        if it.side == "buy":
            store.mark_intent(it.id, "cancelled")
            store.save_decision(None, day, it.ticker, "cancelled",
                                f"{END_REASON}: no new position on the final day",
                                {"intent_id": it.id, "kind": it.kind})
    for pos in store.open_positions():
        q = provider.quote(pos.contract, day)
        # limit is a placeholder: execute re-prices from the close quote
        limit = q.mid if q is not None else 0.0
        store.save_intent(day, OrderIntent(day, pos.ticker, "sell", pos.contract, pos.qty,
                                           limit, f"{END_REASON}: sold at the final close",
                                           "exit", position_id=pos.id))
    execute(day, provider, broker, store, settings, allow_orders=True)
    broker.cancel_open()
    for pos in store.open_positions():  # unquoted (or unfilled): book at the last mark
        store.close_position(pos.id, day, pricing.last_mid.get(pos.contract, 0.0),
                             f"{END_REASON}: no fill, closed at last mark")


def _trades(store: Store, fee_per_contract: float) -> pd.DataFrame:
    """Closed position legs with a reason category, calendar days held and the
    commissions of the leg (one fee per contract on the buy and on the sell)."""
    t = store.closed_trades().rename(columns={"reason": "exit_text"})
    t["exit_reason"] = [exit_category(r or "") for r in t["exit_text"]]
    held = pd.to_datetime(t["exit_date"]) - pd.to_datetime(t["entry_date"])
    t["days_held"] = held.dt.days
    t["fees"] = fee_per_contract * t["qty"] * 2
    return t


def chains(trades: pd.DataFrame) -> pd.DataFrame:
    """One row per trade: a position and its roll legs, keyed by (ticker,
    first_entry_date). return = net pnl (after fees) / premium paid over all legs;
    days_held = first entry to final exit; exit_reason = the final leg's."""
    cols = ["ticker", "first_entry_date", "exit_date", "net_pnl", "premium_paid",
            "return_pct", "days_held", "exit_reason", "rolled"]
    if trades.empty:
        return pd.DataFrame(columns=cols)
    t = trades.copy()
    fees = t["fees"] if "fees" in t else 0.0
    t["_net"] = t["pnl"].astype(float) - fees
    t["_paid"] = t["entry_premium"].astype(float) * t["qty"] * CONTRACT_MULTIPLIER
    t["_rolled"] = t["rolls"] > 0 if "rolls" in t else False
    t["_order"] = range(len(t))
    rows = []
    for (ticker, first), g in t.groupby(["ticker", "first_entry_date"], sort=False):
        last = g.sort_values(["exit_date", "_order"]).iloc[-1]
        net, paid = float(g["_net"].sum()), float(g["_paid"].sum())
        rows.append({
            "ticker": ticker, "first_entry_date": first, "exit_date": last["exit_date"],
            "net_pnl": net, "premium_paid": paid, "return_pct": net / paid,
            "days_held": (pd.Timestamp(last["exit_date"]) - pd.Timestamp(first)).days,
            "exit_reason": last["exit_reason"], "rolled": bool(g["_rolled"].any()),
        })
    return pd.DataFrame(rows, columns=cols)


def compute_metrics(trades: pd.DataFrame, equity: pd.Series) -> dict:
    """Per-trade and equity-curve statistics (ruling R13). `trades` holds closed legs
    (columns ticker, first_entry_date, exit_date, entry_premium, qty, pnl, exit_reason,
    rolls, optional fees); legs are grouped into chains by `chains`, and each chain
    is one trade. `rolls` = chains with a roll; `roll_win_rate` = share of those with
    net pnl > 0."""
    c = chains(trades)
    n = len(c)
    r = c["return_pct"].astype(float)
    rolled = c[c["rolled"]]
    eq = equity.astype(float)
    total = cagr = max_dd = None
    if len(eq) >= 2:
        total = float(eq.iloc[-1] / eq.iloc[0] - 1)
        years = (pd.Timestamp(eq.index[-1]) - pd.Timestamp(eq.index[0])).days / DAYS_PER_YEAR
        cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1 / years) - 1) if years > 0 else None
    if len(eq):
        max_dd = float((1 - eq / eq.cummax()).max())
    return {
        "n_trades": n,
        "win_rate": float((r > 0).mean()) if n else None,
        "avg_return": float(r.mean()) if n else None,
        "median_return": float(r.median()) if n else None,
        "total_return": total,
        "cagr": cagr,
        "max_drawdown": max_dd,
        "avg_days_held": float(c["days_held"].mean()) if n else None,
        "exits_by_reason": {str(k): int(v) for k, v in c["exit_reason"].value_counts().items()},
        "rolls": len(rolled),
        "roll_win_rate": float((rolled["net_pnl"] > 0).mean()) if len(rolled) else None,
    }
