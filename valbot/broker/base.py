"""Broker protocol, account snapshot and limit-price helper."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Protocol

from valbot.options.chain import OptionQuote
from valbot.orders import Fill, OrderIntent


@dataclass
class Account:
    equity: float
    cash: float
    open_equity: float | None = None


class Broker(Protocol):
    def account(self) -> Account: ...

    def submit(self, intent: OrderIntent) -> str: ...

    def poll_fills(self) -> list[Fill]: ...

    def cancel_open(self) -> None: ...


def limit_price(quote: OptionQuote, side: Literal["buy", "sell"], cfg) -> float:
    """Mid +/- limit_spread_frac of the quoted spread (buy above, sell below)."""
    offset = cfg.limit_spread_frac * (quote.ask - quote.bid)
    return quote.mid + offset if side == "buy" else quote.mid - offset


# Option price increments (exchange rule, not a strategy threshold): $0.01 below $3.00,
# $0.05 at $3.00 and above.
TICK_BREAK = 3.00
TICK_BELOW = 0.01
TICK_ABOVE = 0.05
_TICK_EPS = 1e-6  # float noise: 4.10 stays 4.10, not 4.15


def round_to_tick(price: float, side: Literal["buy", "sell"]) -> float:
    """Round a limit price to a valid tick, keeping the order marketable: buys round
    UP, sells round DOWN (never below one tick)."""
    tick = TICK_ABOVE if price >= TICK_BREAK - _TICK_EPS else TICK_BELOW
    if side == "buy":
        n = math.ceil(price / tick - _TICK_EPS)
    else:
        n = max(math.floor(price / tick + _TICK_EPS), 1)
    return round(n * tick, 2)
