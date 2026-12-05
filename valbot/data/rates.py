"""Rate histories: 10y Treasury (^TNX via yfinance) and Moody's AAA (FRED CSV), as decimals.

Lookups are "as of" a date: the latest value on or before it (forward-fill), never later."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date, timedelta
from io import StringIO

import pandas as pd
import requests

log = logging.getLogger(__name__)

TNX_SYMBOL = "^TNX"
FRED_AAA_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=AAA"
PERCENT = 100.0
REQUEST_TIMEOUT_S = 30


@dataclass(frozen=True)
class RateHistory:
    treasury_10y: pd.Series
    aaa: pd.Series


def value_asof(series: pd.Series, as_of: date) -> float | None:
    """Latest non-missing value dated on or before `as_of`; None if there is none."""
    if series is None or series.empty:
        return None
    s = series.dropna()
    s = s[s.index <= pd.Timestamp(as_of)]
    return None if s.empty else float(s.iloc[-1])


def treasury_10y(start: date, end: date) -> pd.Series:
    import yfinance as yf

    hist = yf.Ticker(TNX_SYMBOL).history(start=start, end=end + timedelta(days=1), auto_adjust=False)
    s = hist["Close"].dropna() / PERCENT
    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
    return s.rename("treasury_10y")


def aaa_yield(start: date, end: date, fallback: float) -> pd.Series:
    """Moody's AAA corporate yield; a constant series at `fallback` if the download fails."""
    try:
        resp = requests.get(FRED_AAA_URL, timeout=REQUEST_TIMEOUT_S)
        resp.raise_for_status()
        df = pd.read_csv(StringIO(resp.text))
        s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values,
                      index=pd.to_datetime(df.iloc[:, 0])).dropna() / PERCENT
        s = s[(s.index >= pd.Timestamp(start)) & (s.index <= pd.Timestamp(end))]
        if s.empty:
            raise ValueError("no AAA observations in range")
        return s.rename("aaa")
    except Exception as exc:  # network, HTTP or parse failure
        log.warning("AAA yield download failed (%s); using constant aaa_fallback=%s", exc, fallback)
        return pd.Series(fallback, index=pd.bdate_range(start, end), name="aaa")
