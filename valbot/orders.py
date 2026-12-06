"""Order intents and fills (plain data)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

from valbot.options.chain import OptionContract


@dataclass
class OrderIntent:
    as_of: date
    ticker: str
    side: Literal["buy", "sell"]
    contract: OptionContract
    qty: int
    limit_price: float
    reason: str
    kind: Literal["entry", "exit", "roll_out", "roll_in"]
    position_id: int | None = None
    id: int | None = None
    sector: str | None = None  # for the risk re-check at execution


@dataclass
class Fill:
    intent_id: int
    filled_qty: int
    price: float
