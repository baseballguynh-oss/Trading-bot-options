"""Compare synthetic backtest option prices with real Alpaca daily option bars."""
from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date, datetime, timedelta

import pandas as pd

log = logging.getLogger(__name__)

# Alpaca's historical option bars start in early 2024.
REAL_DATA_START = date(2024, 2, 1)

BarsFn = Callable[[str, date], "float | None"]  # (OCC symbol, day) -> daily close

COLUMNS = ["symbol", "entry_date", "synthetic", "real", "abs_pct_error"]


def make_alpaca_bars_fn(secrets) -> BarsFn | None:
    """Real daily-bar lookup over alpaca-py's OptionHistoricalDataClient.

    Keys come only from `secrets` (settings/env); returns None when either is absent.
    alpaca-py is imported lazily, and the client is built once, only when keys exist."""
    if not secrets.alpaca_key or not secrets.alpaca_secret:
        return None
    from alpaca.data.historical.option import OptionHistoricalDataClient
    from alpaca.data.requests import OptionBarsRequest
    from alpaca.data.timeframe import TimeFrame

    client = OptionHistoricalDataClient(secrets.alpaca_key, secrets.alpaca_secret)

    def bars(symbol: str, day: date) -> float | None:
        start = datetime.combine(day, datetime.min.time())
        req = OptionBarsRequest(symbol_or_symbols=symbol, timeframe=TimeFrame.Day,
                                start=start, end=start + timedelta(days=1))
        got = client.get_option_bars(req).data.get(symbol) or []
        for b in got:
            if b.timestamp.date() == day:
                return float(b.close)
        return None

    return bars


def synthetic_vs_real(trades: pd.DataFrame, provider, alpaca_bars_fn: BarsFn | None
                      ) -> pd.DataFrame | None:
    """Per-leg abs % error = |synthetic - real| / real at entry, for legs entered on or
    after 2024-02-01. `trades` needs symbol, entry_date, entry_premium (the synthetic
    price paid). `provider` is accepted for interface symmetry and is not used.
    Returns None without a bars function, or when no leg has a real price."""
    if alpaca_bars_fn is None or trades is None or trades.empty:
        return None
    rows = []
    for t in trades.itertuples(index=False):
        day = date.fromisoformat(str(t.entry_date)[:10])
        if day < REAL_DATA_START:
            continue
        try:
            real = alpaca_bars_fn(t.symbol, day)
        except Exception as exc:  # one bad leg must not abort the validation
            log.warning("real option bar fetch failed for %s on %s: %s", t.symbol, day, exc)
            continue
        if real is None or real <= 0:
            continue
        synth = float(t.entry_premium)
        rows.append({"symbol": t.symbol, "entry_date": day.isoformat(), "synthetic": synth,
                     "real": float(real), "abs_pct_error": abs(synth - real) / real})
    return pd.DataFrame(rows, columns=COLUMNS) if rows else None
