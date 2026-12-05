"""Simulated broker: evaluates each order against the current quote at submit."""
from __future__ import annotations

import math
from typing import Callable

from valbot.broker.base import Account, limit_price  # noqa: F401  (re-exported)
from valbot.options.chain import OptionContract, OptionQuote
from valbot.orders import Fill, OrderIntent

MULTIPLIER = 100
_EPS = 1e-9


class SimBroker:
    def __init__(
        self,
        quote_fn: Callable[[OptionContract], OptionQuote | None],
        fee_per_contract: float,
        starting_cash: float,
        fill_ratio_fn: Callable[[OrderIntent], float] | None = None,
        held: dict[OptionContract, int] | None = None,
    ):
        """`held` seeds contracts already owned (e.g. positions opened elsewhere);
        sells are filled only up to the held quantity."""
        self._quote_fn = quote_fn
        self._fee = fee_per_contract
        self._cash = starting_cash
        self._fill_ratio_fn = fill_ratio_fn
        self._held: dict[OptionContract, int] = {c: q for c, q in (held or {}).items() if q > 0}
        self._last_mid: dict[OptionContract, float] = {}
        self._fills: list[Fill] = []
        self._open: dict[str, tuple[OrderIntent, int]] = {}
        self._seq = 0

    def submit(self, intent: OrderIntent) -> str:
        if intent.id is None:
            raise ValueError("intent.id is required so fills link to an intent")
        self._seq += 1
        order_id = f"sim-{self._seq}"
        quote = self._quote_fn(intent.contract)
        if quote is None:
            self._open[order_id] = (intent, intent.qty)
            return order_id
        self._last_mid[intent.contract] = quote.mid
        crosses = (
            intent.limit_price >= quote.mid - _EPS
            if intent.side == "buy"
            else intent.limit_price <= quote.mid + _EPS
        )
        qty = 0
        if crosses:
            ratio = 1.0 if self._fill_ratio_fn is None else self._fill_ratio_fn(intent)
            qty = math.floor(intent.qty * min(max(ratio, 0.0), 1.0))
            if intent.side == "sell":  # never sell what is not held (no unbacked cash)
                qty = min(qty, self._held.get(intent.contract, 0))
        if qty > 0:
            notional = intent.limit_price * MULTIPLIER * qty
            fees = self._fee * qty
            sign = 1 if intent.side == "buy" else -1
            self._cash += -sign * notional - fees
            held = self._held.get(intent.contract, 0) + sign * qty
            if held > 0:
                self._held[intent.contract] = held
            else:
                self._held.pop(intent.contract, None)
            self._fills.append(Fill(intent.id, qty, intent.limit_price))
        if intent.qty - qty > 0:
            self._open[order_id] = (intent, intent.qty - qty)
        return order_id

    def poll_fills(self) -> list[Fill]:
        fills, self._fills = self._fills, []
        return fills

    def cancel_open(self) -> None:
        self._open.clear()

    def account(self) -> Account:
        value = 0.0
        for contract, qty in self._held.items():
            quote = self._quote_fn(contract)
            if quote is not None:
                self._last_mid[contract] = quote.mid
            value += qty * MULTIPLIER * self._last_mid.get(contract, 0.0)
        return Account(equity=self._cash + value, cash=self._cash)
