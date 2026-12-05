"""Current S&P 500 members from Wikipedia. REITs are dropped later via the EDGAR SIC code."""
from __future__ import annotations

from io import StringIO
from pathlib import Path

import pandas as pd
import requests

from valbot.data.cache import disk_cache

SP500_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
USER_AGENT = "valbot/0.1 (S&P 500 universe reader)"
UNIVERSE_MAX_AGE_DAYS = 7
REQUEST_TIMEOUT_S = 30


def parse_sp500_html(html: str) -> pd.DataFrame:
    """[ticker, name, cik] from the constituents table; "." in tickers becomes "-"
    (yfinance spelling, e.g. BRK.B -> BRK-B)."""
    for t in pd.read_html(StringIO(html), match="Symbol"):
        if {"Symbol", "Security", "CIK"} <= set(t.columns):
            return pd.DataFrame({
                "ticker": t["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False),
                "name": t["Security"].astype(str).str.strip(),
                "cik": t["CIK"].astype(int),
            }).reset_index(drop=True)
    raise ValueError("S&P 500 constituents table (Symbol, Security, CIK) not found")


def _download() -> pd.DataFrame:
    resp = requests.get(SP500_URL, headers={"User-Agent": USER_AGENT}, timeout=REQUEST_TIMEOUT_S)
    resp.raise_for_status()
    return parse_sp500_html(resp.text)


def current_sp500(cache_dir: Path | str) -> pd.DataFrame:
    """Today's S&P 500 members (cached on disk for a week)."""
    return disk_cache(cache_dir, "sp500_members", UNIVERSE_MAX_AGE_DAYS, _download)
