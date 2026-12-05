"""Calibration from backtest output and the walk-forward gate (spec §12.1, §12.2).

kappa: Kaplan-Meier median time for price to reach the consensus after a gate event,
per sector|gap bucket, with across-sector and global fallbacks.
Model multipliers: each model's standalone hit rate relative to the median model.
walk_forward: pass 1 (train window, default calibration) -> fit; pass 2 (test window,
pass-1 fit, every DTE multiplier choice) -> out-of-sample metrics and the gate; a
final fit over both passes is what live trading uses."""
from __future__ import annotations

import math
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from valbot.backtest.attribution import CONSENSUS_MODEL, model_scorecard, model_signals
from valbot.backtest.engine import BacktestResult, run_backtest
from valbot.config import Settings
from valbot.options.timing import gap_bucket
from valbot.store import Store
from valbot.strategy import Calibration

EVENT_COLUMNS = ["ticker", "sector", "as_of", "mos", "gap0", "duration", "observed"]
ALL = "*"
UNKNOWN_SECTOR = "Unknown"
_REPO = Path(__file__).resolve().parents[2]


def _as_date(d) -> date:
    return d if isinstance(d, date) and not isinstance(d, datetime) else pd.Timestamp(d).date()


def _sorted_closes(s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    s = s.dropna()
    s = s.groupby(level=0).last()
    idx = [_as_date(d) for d in s.index]
    order = np.argsort([d.toordinal() for d in idx])
    t = np.array([idx[i].toordinal() for i in order], dtype=np.int64)
    return t, s.to_numpy(dtype=float)[order]


# ---- gate events and kappa ----------------------------------------------------

def gate_events(consensus_rows: pd.DataFrame, closes: dict[str, pd.Series],
                cooldown_days: int = 30, horizon_days: int = 548) -> pd.DataFrame:
    """One event per ticker per `cooldown_days` among rows whose trade gate passed.

    `consensus_rows` columns: ticker, sector, as_of, price, consensus, gate_passed,
    margin_of_safety. duration = calendar days until the first later close >= the
    event's consensus (observed=1); otherwise censored (observed=0) at horizon_days or
    at the last available close, whichever comes first."""
    rows = []
    c = consensus_rows[consensus_rows["gate_passed"].fillna(0).astype(int) == 1]
    c = c.dropna(subset=["price", "consensus"])
    c = c[(c["price"] > 0) & (c["consensus"] > 0)]
    for ticker, g in c.groupby("ticker", sort=True):
        s = closes.get(ticker)
        if s is None or s.dropna().empty:
            continue
        t, px = _sorted_closes(s)
        g = g.assign(event_date=[_as_date(d) for d in g["as_of"]])
        g = g.sort_values("event_date", kind="stable")
        last: date | None = None
        for r in g.itertuples(index=False):
            d = r.event_date
            if last is not None and (d - last).days < cooldown_days:
                continue
            last = d
            d0 = d.toordinal()
            lo = np.searchsorted(t, d0, side="right")
            hi = np.searchsorted(t, d0 + horizon_days, side="right")
            reached = np.flatnonzero(px[lo:hi] >= r.consensus)
            if reached.size:
                duration, observed = int(t[lo + reached[0]] - d0), 1
            else:
                duration, observed = int(min(horizon_days, max(t[-1] - d0, 0))), 0
            rows.append({"ticker": ticker, "sector": r.sector, "as_of": d,
                         "mos": float(r.margin_of_safety),
                         "gap0": math.log(r.consensus / r.price),
                         "duration": duration, "observed": observed})
    return pd.DataFrame(rows, columns=EVENT_COLUMNS)


def kaplan_meier_median(durations, observed) -> float | None:
    """Smallest event time at which the Kaplan-Meier survival is <= 0.5, else None.
    Censored subjects stay at risk at their own censoring time."""
    d = np.asarray(durations, dtype=float)
    e = np.asarray(observed, dtype=int).astype(bool)
    surv = 1.0
    for time in np.unique(d[e]):
        at_risk = int((d >= time).sum())
        deaths = int(((d == time) & e).sum())
        surv *= 1.0 - deaths / at_risk
        if surv <= 0.5:
            return float(time)
    return None


def fit_kappa(events: pd.DataFrame, min_events: int = 30,
              close_band: float = 0.05) -> dict[str, float]:
    """kappa = ln(median gap0 / close_band) / T_half per "{sector}|{bucket}", then
    "*|{bucket}" and "*|*". A group is skipped with fewer than `min_events` events,
    no KM median, or a kappa that is not finite and > 0 (e.g. median gap0 <= band)."""
    out: dict[str, float] = {}
    if events.empty:
        return out
    ev = events.assign(_bucket=[gap_bucket(m) for m in events["mos"]])

    def fit(key: str, g: pd.DataFrame) -> None:
        if len(g) < min_events:
            return
        t_half = kaplan_meier_median(g["duration"], g["observed"])
        gap = float(g["gap0"].median())
        if t_half is None or t_half <= 0 or gap <= 0:
            return
        kappa = math.log(gap / close_band) / t_half
        if math.isfinite(kappa) and kappa > 0:
            out[key] = kappa

    for (sector, bucket), g in ev.groupby(["sector", "_bucket"], sort=True):
        fit(f"{sector}|{bucket}", g)
    for bucket, g in ev.groupby("_bucket", sort=True):
        fit(f"{ALL}|{bucket}", g)
    fit(f"{ALL}|{ALL}", ev)
    return out


# ---- model multipliers ----------------------------------------------------------

def fit_multipliers(scorecard: pd.DataFrame, min_signals: int = 50,
                    clamp: tuple[float, float] = (0.5, 2.0)) -> dict[str, float]:
    """hit_rate / median hit_rate of the models with >= min_signals, clamped; models
    with fewer signals get 1.0. The "consensus" row is not a model."""
    card = scorecard[scorecard["model"] != CONSENSUS_MODEL]
    eligible = card[card["n_signals"] >= min_signals]
    median = float(eligible["hit_rate"].median()) if len(eligible) else float("nan")
    lo, hi = clamp
    out: dict[str, float] = {}
    for r in card.itertuples(index=False):
        if r.n_signals < min_signals or not (median > 0):
            out[str(r.model)] = 1.0
        else:
            out[str(r.model)] = float(min(max(r.hit_rate / median, lo), hi))
    return out


# ---- gate ---------------------------------------------------------------------

def gate_check(metrics: dict, cfg_gate) -> tuple[bool, list[str]]:
    """The §12.2 bar on out-of-sample metrics. Every check yields one line starting
    with "PASS" or "FAIL"; missing metrics fail."""
    n = metrics.get("n_trades")
    avg = metrics.get("avg_return")
    dd = metrics.get("max_drawdown")
    checks = [
        (n is not None and n >= cfg_gate.min_trades,
         f"{n} trades (minimum {cfg_gate.min_trades})"),
        (avg is not None and avg > cfg_gate.min_avg_return,
         f"average return per trade {_fmt(avg)} (must be > {cfg_gate.min_avg_return:.2%})"),
        (dd is not None and dd < cfg_gate.max_drawdown,
         f"max drawdown {_fmt(dd)} (must be < {cfg_gate.max_drawdown:.2%})"),
    ]
    reasons = [f"{'PASS' if ok else 'FAIL'}: {text}" for ok, text in checks]
    return all(ok for ok, _ in checks), reasons


def _fmt(x) -> str:
    return "n/a" if x is None else f"{x:.2%}"


# ---- walk-forward --------------------------------------------------------------

def git_commit() -> str:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=_REPO, capture_output=True,
                           text=True, timeout=10, check=True)
        return r.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


@dataclass
class PassData:
    """What one backtest pass produced, for fitting and reporting."""
    result: BacktestResult
    events: pd.DataFrame
    signals: pd.DataFrame
    consensus_signals: pd.DataFrame


@dataclass
class WalkForwardResult:
    calibration: Calibration
    in_sample: PassData
    out_of_sample: dict[float, PassData]  # dte multiplier -> pass-2 run
    events: pd.DataFrame                  # both passes (final fit input)
    scorecard: pd.DataFrame               # both passes (final fit input)


def _sector(provider, ticker: str, as_of: date) -> str:
    try:
        snap = provider.snapshot(ticker, as_of)
    except Exception:
        return UNKNOWN_SECTOR
    return getattr(snap, "sector", None) or UNKNOWN_SECTOR


def _closes(provider, tickers, start: date, end: date) -> dict[str, pd.Series]:
    """Closes from `start` through `end` (outcomes are not observed past `end`)."""
    n = (end - start).days + 1
    out = {}
    for t in tickers:
        try:
            s = provider.closes(t, end, n)
        except Exception:
            continue
        if s is not None and not s.empty:
            out[t] = s
    return out


def _pass_data(result: BacktestResult, store: Store, provider, settings: Settings,
               start: date, end: date) -> PassData:
    bt, mos = settings.backtest, settings.consensus.min_margin_of_safety
    cons = store.all_consensus()
    vals = store.all_valuations()
    tickers = sorted(set(cons["ticker"]) | set(vals["ticker"]))
    closes = _closes(provider, tickers, start, end)
    last_seen = cons.groupby("ticker")["as_of"].max().to_dict() if len(cons) else {}
    sectors = {t: _sector(provider, t, _as_date(last_seen[t])) for t in last_seen}
    cons = cons.assign(sector=[sectors.get(t, UNKNOWN_SECTOR) for t in cons["ticker"]])
    events = gate_events(cons, closes, bt.event_cooldown_days, bt.horizon_days)
    prices = cons[["as_of", "ticker", "price"]].drop_duplicates(["as_of", "ticker"],
                                                                keep="last")
    v = vals.drop_duplicates(["as_of", "ticker", "model"], keep="last")
    v = v.merge(prices, on=["as_of", "ticker"], how="inner")
    signals = model_signals(v, closes, mos, bt.horizon_days)
    c = cons.drop_duplicates(["as_of", "ticker"], keep="last")
    c = c.assign(model=CONSENSUS_MODEL, value=c["consensus"])
    cons_sig = model_signals(c[["as_of", "ticker", "model", "value", "price"]], closes, mos,
                             bt.horizon_days)
    return PassData(result, events, signals, cons_sig)


def _fit(events: pd.DataFrame, signals: pd.DataFrame, cons_sig: pd.DataFrame,
         settings: Settings) -> tuple[dict, dict, pd.DataFrame]:
    bt = settings.backtest
    card = model_scorecard(signals, cons_sig)
    kappa = fit_kappa(events, bt.min_bucket_events, settings.options.close_band)
    mults = fit_multipliers(card, bt.min_model_signals, tuple(bt.mult_clamp))
    return kappa, mults, card


def _run(provider_factory, settings, calib, start, end, store_factory, seed):
    provider = provider_factory()
    store = store_factory()  # run_backtest needs a fresh store for every pass
    try:
        result = run_backtest(provider, settings, calib, start, end, store, seed=seed)
        return _pass_data(result, store, provider, settings, start, end)
    finally:
        store.close()


def walk_forward_detail(provider_factory: Callable[[], object], settings: Settings,
                        store: Store, end: date | None = None,
                        store_factory: Callable[[], Store] | None = None,
                        seed: int = 42) -> WalkForwardResult:
    """Run the walk-forward (spec §12.1) and keep every pass's output for the report.

    Each backtest runs in its own fresh store from `store_factory` (default: in-memory
    SQLite). `store` (the caller's store) only gets a "walk_forward" run row. `end`
    defaults to today; run_backtest only uses days with market data."""
    bt = settings.backtest
    store_factory = store_factory or (lambda: Store(":memory:"))
    start, train_end = date.fromisoformat(bt.start), date.fromisoformat(bt.train_end)
    end = end or date.today()
    test_start = train_end + timedelta(days=1)

    # pass 1: train window, every multiplier 1.0, default kappa
    p1 = _run(provider_factory, settings, Calibration.default(), start, train_end,
              store_factory, seed)
    kappa1, mults1, _ = _fit(p1.events, p1.signals, p1.consensus_signals, settings)

    # pass 2: test window with the pass-1 fit, once per DTE multiplier choice
    p2: dict[float, PassData] = {}
    for m in bt.dte_multiplier_choices:
        calib = Calibration(dict(mults1), dict(kappa1), float(m), False, {})
        p2[float(m)] = _run(provider_factory, settings, calib, test_start, end,
                            store_factory, seed)

    def score(m: float) -> float:
        avg = p2[m].result.metrics.get("avg_return")
        return -math.inf if avg is None else avg

    best = max(p2, key=score)  # first choice wins ties
    oos = p2[best].result.metrics
    passed, reasons = gate_check(oos, settings.gate)

    # final fit over both passes (pass 2 valuations do not depend on the DTE choice)
    events = pd.concat([p1.events, p2[best].events], ignore_index=True)
    signals = pd.concat([p1.signals, p2[best].signals], ignore_index=True)
    cons_sig = pd.concat([p1.consensus_signals, p2[best].consensus_signals],
                         ignore_index=True)
    kappa, mults, card = _fit(events, signals, cons_sig, settings)

    meta = {
        "train": {"start": start.isoformat(), "end": train_end.isoformat()},
        "test": {"start": test_start.isoformat(), "end": end.isoformat()},
        "oos_metrics": oos,
        "in_sample_metrics": p1.result.metrics,
        "dte_choice_avg_return": {str(m): p2[m].result.metrics.get("avg_return") for m in p2},
        "gate_reasons": reasons,
        "pass1_kappa": kappa1,
        "pass1_multipliers": mults1,
        "git_commit": git_commit(),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    calib = Calibration(mults, kappa, best, passed, meta)
    verdict = "PASS" if passed else "FAIL"
    store.start_run("backtest", "walk_forward", False,
                    f"walk-forward {start}..{end} (train to {train_end}): gate {verdict}; "
                    + "; ".join(reasons), as_of=end)
    return WalkForwardResult(calib, p1, p2, events, card)


def walk_forward(provider_factory: Callable[[], object], settings: Settings, store: Store,
                 end: date | None = None, store_factory: Callable[[], Store] | None = None,
                 seed: int = 42) -> Calibration:
    """The calibration for live use (see walk_forward_detail)."""
    return walk_forward_detail(provider_factory, settings, store, end, store_factory,
                               seed).calibration
