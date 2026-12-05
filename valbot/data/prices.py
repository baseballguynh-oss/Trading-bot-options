"""Daily price history (split/dividend-adjusted open and close) and split events from yfinance."""
from __future__ import annotations

import logging
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from valbot.data.cache import disk_cache

log = logging.getLogger(__name__)

PRICES_MAX_AGE_DAYS = 1


def _naive_index(idx) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(idx)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def _download(ticker: str, start: date, end: date) -> pd.DataFrame:
    import yfinance as yf

    hist = yf.Ticker(ticker).history(start=start, end=end + timedelta(days=1), auto_adjust=True)
    df = hist[["Open", "Close"]].rename(columns={"Open": "open", "Close": "close"}).dropna()
    df.index = _naive_index(df.index)
    return df


def load_history(tickers, start: date, end: date, cache_dir: Path | str) -> dict[str, pd.DataFrame]:
    """{ticker: DataFrame[open, close]} indexed by trading day; tickers with no data are left out."""
    out: dict[str, pd.DataFrame] = {}
    for t in tickers:
        try:
            df = disk_cache(cache_dir, f"prices_{t}_{start}_{end}", PRICES_MAX_AGE_DAYS,
                            lambda t=t: _download(t, start, end))
        except Exception as exc:
            log.warning("price history for %s failed: %s", t, exc)
            continue
        if df.empty:
            log.warning("no price history for %s", t)
            continue
        out[t] = df
    return out


def splits(ticker: str) -> pd.Series:
    """Split ratios (e.g. 4.0 for 4-for-1) indexed by effective date."""
    import yfinance as yf

    s = yf.Ticker(ticker).splits
    s = s[s > 0].astype(float)
    s.index = _naive_index(s.index)
    return s
