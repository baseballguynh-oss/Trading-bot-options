"""Per-model standalone accuracy (spec §12, §12.1).

A model's "signal" is a (ticker, date) where its value is at least `mos` above the
price: (value - price) / value >= mos. The signal is a hit when a later close reaches
the model's value within `horizon_days` calendar days."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

SIGNAL_COLUMNS = ["model", "ticker", "as_of", "hit", "days_to_hit"]
SCORECARD_COLUMNS = ["model", "n_signals", "hit_rate", "median_days"]
CONSENSUS_MODEL = "consensus"


def _as_dates(values) -> list[date]:
    return [d if isinstance(d, date) else pd.Timestamp(d).date() for d in values]


def _sparse_max(v: np.ndarray) -> list[np.ndarray]:
    """Sparse table: level k holds max(v[i : i + 2**k]) for every valid i."""
    table = [v]
    k = 1
    while (1 << k) <= len(v):
        prev, half = table[-1], 1 << (k - 1)
        table.append(np.maximum(prev[:-half], prev[half:]))
        k += 1
    return table


def _range_max(table: list[np.ndarray], lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """max(v[lo:hi]) for each pair (hi > lo required)."""
    k = np.floor(np.log2(hi - lo)).astype(int)
    out = np.empty(len(lo))
    for level in np.unique(k):
        sel = k == level
        row = table[level]
        out[sel] = np.maximum(row[lo[sel]], row[hi[sel] - (1 << level)])
    return out


def model_signals(valuations: pd.DataFrame, closes: dict[str, pd.Series], mos: float,
                  horizon_days: int) -> pd.DataFrame:
    """One row per signal (columns model, ticker, as_of, hit, days_to_hit).

    `valuations` has columns as_of, ticker, model, value, price. Rows with no value,
    a value <= 0, or a ticker without closes are ignored. The forward window of a
    signal on day D is the closes on (D, D + horizon_days]; days_to_hit is the calendar
    days to the first close >= value (NaN when not hit). A signal whose window runs
    past the ticker's last close (D + horizon_days > last close date) is dropped: its
    outcome is not known yet, and scoring it as a miss would bias the hit rate."""
    out = []
    v = valuations.dropna(subset=["value", "price"])
    v = v[(v["value"] > 0)]
    v = v[(v["value"] - v["price"]) / v["value"] >= mos]
    for ticker, g in v.groupby("ticker", sort=True):
        s = closes.get(ticker)
        if s is None or s.empty:
            continue
        s = s.dropna()
        s = s.groupby(level=0).last().sort_index()
        t = np.array([d.toordinal() for d in _as_dates(s.index)], dtype=np.int64)
        px = s.to_numpy(dtype=float)
        table = _sparse_max(px)
        sig_t = np.array([d.toordinal() for d in _as_dates(g["as_of"])], dtype=np.int64)
        complete = sig_t + horizon_days <= t[-1]
        g, sig_t = g[complete], sig_t[complete]
        if g.empty:
            continue
        value = g["value"].to_numpy(dtype=float)
        lo = np.searchsorted(t, sig_t, side="right")
        hi = np.searchsorted(t, sig_t + horizon_days, side="right")
        has = hi > lo
        fwd_max = np.full(len(g), -np.inf)
        if has.any():
            fwd_max[has] = _range_max(table, lo[has], hi[has])
        hit = fwd_max >= value
        days = np.full(len(g), np.nan)
        for i in np.flatnonzero(hit):  # first crossing, only for hits
            j = lo[i] + int(np.argmax(px[lo[i]:hi[i]] >= value[i]))
            days[i] = float(t[j] - sig_t[i])
        out.append(pd.DataFrame({
            "model": g["model"].to_numpy(), "ticker": ticker,
            "as_of": _as_dates(g["as_of"]), "hit": hit, "days_to_hit": days}))
    if not out:
        return pd.DataFrame(columns=SIGNAL_COLUMNS)
    return pd.concat(out, ignore_index=True)[SIGNAL_COLUMNS]


def model_scorecard(signals: pd.DataFrame, consensus_signals: pd.DataFrame) -> pd.DataFrame:
    """Per model: n_signals, hit_rate and median days to hit (hits only), plus a
    "consensus" row from `consensus_signals` (same columns as `signals`)."""
    rows = []
    cons = consensus_signals.assign(model=CONSENSUS_MODEL)
    for frame in (signals, cons):
        for model, g in frame.groupby("model", sort=True):
            hits = g["hit"].astype(bool)
            rows.append({
                "model": model, "n_signals": len(g), "hit_rate": float(hits.mean()),
                "median_days": float(g.loc[hits, "days_to_hit"].median())
                if hits.any() else float("nan")})
    return pd.DataFrame(rows, columns=SCORECARD_COLUMNS)
