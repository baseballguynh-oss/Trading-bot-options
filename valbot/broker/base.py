"""Broker protocol, account snapshot and limit-price helper."""
from __future__ import annotations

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
