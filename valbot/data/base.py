"""DataProvider protocol: everything the strategy reads, always "as of" a date.

Live and historical providers implement the same methods, which is what makes the
backtest run the same code path as live trading."""
from __future__ import annotations

from datetime import date
from typing import Protocol

import pandas as pd

from valbot.options.chain import OptionChain, OptionContract, OptionQuote
from valbot.valuation.inputs import CompanySnapshot


class DataProvider(Protocol):
    def universe(self, as_of: date) -> list[str]: ...

    def snapshot(self, ticker: str, as_of: date) -> CompanySnapshot | None: ...

    def spot(self, ticker: str, as_of: date) -> float | None: ...

    def closes(self, ticker: str, end: date, days: int) -> pd.Series:
        """Daily closes up to and including `end` (oldest -> newest), at most `days`."""
        ...

    def option_chain(self, ticker: str, as_of: date) -> OptionChain | None: ...

    def quote(self, contract: OptionContract, as_of: date) -> OptionQuote | None: ...

    def next_earnings(self, ticker: str, as_of: date) -> date | None: ...

    def risk_free(self, as_of: date) -> float: ...
