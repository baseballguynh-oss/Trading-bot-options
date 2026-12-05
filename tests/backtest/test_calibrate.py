import math
import subprocess
from datetime import date, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from valbot.backtest import calibrate
from valbot.backtest.attribution import model_scorecard, model_signals
from valbot.backtest.calibrate import (
    fit_kappa,
    fit_multipliers,
    gate_check,
    gate_events,
    git_commit,
    kaplan_meier_median,
    walk_forward,
)
from valbot.backtest.engine import BacktestResult
from valbot.config import load_settings
from valbot.options.timing import kappa_for
from valbot.store import Store
from valbot.strategy import Calibration


@pytest.fixture
def settings():
    return load_settings(env={})


def _daily(start: date, values) -> pd.Series:
    """Calendar-daily closes starting at `start`."""
    return pd.Series([float(v) for v in values],
                     index=[start + timedelta(days=i) for i in range(len(values))])


# ---- Kaplan-Meier ----------------------------------------------------------

def test_km_median_with_censoring():
    # S(30)=0.8, S(60)=0.6, S(90)=0.4 (the censored 120 only leaves the risk set)
    assert kaplan_meier_median([30, 60, 90, 120, 150], [1, 1, 1, 0, 1]) == 90


def test_km_none_when_never_below_half():
    # S(10)=0.75 then everyone else is censored: the curve never reaches 0.5
    assert kaplan_meier_median([10, 20, 30, 40], [1, 0, 0, 0]) is None
    assert kaplan_meier_median([], []) is None


# ---- kappa -----------------------------------------------------------------

def _events(sector: str, n: int, gap0: float, duration: float, mos: float = 0.30,
            observed: int = 1) -> pd.DataFrame:
    return pd.DataFrame({
        "ticker": [f"{sector[:3]}{i}" for i in range(n)], "sector": sector,
        "as_of": date(2015, 1, 1), "mos": mos, "gap0": gap0,
        "duration": float(duration), "observed": observed})


def test_fit_kappa_formula_and_fallback(settings):
    ev = pd.concat([_events("Industrials", 40, 0.3567, 273),
                    _events("Energy", 10, 0.3567, 273)])
    k = fit_kappa(ev, min_events=30)
    # ln(0.3567 / 0.05) / 273
    assert k["Industrials|25-40"] == pytest.approx(0.0071970, rel=1e-3)
    assert "Energy|25-40" not in k
    assert k["*|25-40"] == pytest.approx(0.0071970, rel=1e-3)
    assert k["*|*"] == pytest.approx(0.0071970, rel=1e-3)
    assert not any(key.endswith("|40-60") or key.endswith("|>60") for key in k)
    # the keys are the ones timing.kappa_for looks up (ruling R2)
    kappa, src = kappa_for("Energy", 0.30, {"kappa": k}, settings.options)
    assert src == "calibrated *|25-40"
    assert kappa == k["*|25-40"]


def test_fit_kappa_uses_close_band():
    ev = _events("Industrials", 40, 0.3567, 273)
    k = fit_kappa(ev, min_events=30, close_band=0.10)
    assert k["Industrials|25-40"] == pytest.approx(math.log(0.3567 / 0.10) / 273)


def test_fit_kappa_skips_non_positive_kappa():
    # median gap0 at or below the 5% band -> ln(gap0/0.05) <= 0 -> no kappa at all
    ev = pd.concat([_events("Industrials", 40, 0.05, 100),
                    _events("Energy", 40, 0.04, 100)])
    assert fit_kappa(ev, min_events=30) == {}


def test_fit_kappa_skips_bucket_without_median():
    # only censored durations -> T1/2 None -> bucket skipped
    ev = _events("Industrials", 40, 0.3567, 548, observed=0)
    assert fit_kappa(ev, min_events=30) == {}


def test_fit_kappa_empty():
    assert fit_kappa(pd.DataFrame(columns=["ticker", "sector", "as_of", "mos", "gap0",
                                           "duration", "observed"])) == {}


# ---- multipliers -----------------------------------------------------------

def test_multipliers_clamped():
    card = pd.DataFrame({
        "model": ["a", "b", "c", "d", "e", "consensus"],
        "n_signals": [100, 100, 100, 100, 20, 100],
        "hit_rate": [0.9, 0.3, 0.6, 0.6, 0.05, 0.99],
        "median_days": [100.0] * 6})
    m = fit_multipliers(card, min_signals=50, clamp=(0.5, 2.0))
    assert m["a"] == pytest.approx(1.5)
    assert m["b"] == pytest.approx(0.5)
    assert m["c"] == pytest.approx(1.0)
    assert m["d"] == pytest.approx(1.0)
    assert m["e"] == 1.0  # too few signals
    assert "consensus" not in m


def test_multipliers_upper_clamp():
    card = pd.DataFrame({"model": ["a", "b", "c"], "n_signals": [60, 60, 60],
                         "hit_rate": [0.9, 0.2, 0.2], "median_days": [1.0] * 3})
    assert fit_multipliers(card, min_signals=50, clamp=(0.5, 2.0))["a"] == 2.0


# ---- attribution -----------------------------------------------------------

def test_model_signals_hit_and_days():
    start = date(2020, 1, 1)
    # 70 for 40 days, reaches 100 on day 40 (calendar days after the signal)
    closes = {"X": _daily(start, [70.0] * 40 + [100.0] * 30)}
    vals = pd.DataFrame({
        "as_of": [start, start, start],
        "ticker": ["X", "X", "X"],
        "model": ["dcf", "graham", "pe"],
        "value": [100.0, 200.0, 80.0],   # pe: (80-70)/80 = 12.5% -> not a signal
        "price": [70.0, 70.0, 70.0]})
    sig = model_signals(vals, closes, mos=0.25, horizon_days=60)  # data covers 69 days
    assert list(sig.columns) == ["model", "ticker", "as_of", "hit", "days_to_hit"]
    assert set(sig["model"]) == {"dcf", "graham"}
    dcf = sig[sig["model"] == "dcf"].iloc[0]
    assert bool(dcf["hit"]) is True
    assert dcf["days_to_hit"] == 40
    graham = sig[sig["model"] == "graham"].iloc[0]
    assert bool(graham["hit"]) is False
    assert np.isnan(graham["days_to_hit"])


def test_model_signals_horizon_limit():
    start = date(2020, 1, 1)
    closes = {"X": _daily(start, [70.0] * 40 + [100.0] * 30)}
    vals = pd.DataFrame({"as_of": [start], "ticker": ["X"], "model": ["dcf"],
                         "value": [100.0], "price": [70.0]})
    sig = model_signals(vals, closes, mos=0.25, horizon_days=39)
    assert bool(sig.iloc[0]["hit"]) is False


def test_model_signals_drops_incomplete_forward_window():
    start = date(2020, 1, 1)
    closes = {"X": _daily(start, [70.0] * 40 + [100.0] * 30)}  # last close: day 69
    vals = pd.DataFrame({
        "as_of": [start, start + timedelta(days=9), start + timedelta(days=10)],
        "ticker": ["X", "X", "X"], "model": ["dcf", "dcf", "dcf"],
        "value": [100.0, 100.0, 100.0], "price": [70.0, 70.0, 70.0]})
    sig = model_signals(vals, closes, mos=0.25, horizon_days=60)
    # day 10 + 60 = day 70 > last close: dropped even though it would hit on day 40;
    # day 9 + 60 = day 69 is complete and kept
    assert list(sig["as_of"]) == [start, start + timedelta(days=9)]
    assert list(sig["days_to_hit"]) == [40.0, 31.0]


def test_model_signals_ignores_missing_and_non_positive_values():
    start = date(2020, 1, 1)
    closes = {"X": _daily(start, [70.0] * 10)}
    vals = pd.DataFrame({"as_of": [start] * 3, "ticker": ["X", "X", "NOPRICE"],
                         "model": ["dcf", "ddm", "dcf"], "value": [None, -5.0, 200.0],
                         "price": [70.0, 70.0, 70.0]})
    sig = model_signals(vals, closes, mos=0.25, horizon_days=548)
    assert sig.empty
    assert list(sig.columns) == ["model", "ticker", "as_of", "hit", "days_to_hit"]


def test_model_scorecard():
    sig = pd.DataFrame({"model": ["a", "a", "a", "b"], "ticker": "X",
                        "as_of": date(2020, 1, 1), "hit": [True, True, False, False],
                        "days_to_hit": [10.0, 30.0, np.nan, np.nan]})
    cons = pd.DataFrame({"model": ["consensus"], "ticker": "X", "as_of": date(2020, 1, 1),
                         "hit": [True], "days_to_hit": [20.0]})
    card = model_scorecard(sig, cons).set_index("model")
    assert card.loc["a", "n_signals"] == 3
    assert card.loc["a", "hit_rate"] == pytest.approx(2 / 3)
    assert card.loc["a", "median_days"] == 20.0
    assert card.loc["b", "hit_rate"] == 0.0
    assert np.isnan(card.loc["b", "median_days"])
    assert card.loc["consensus", "n_signals"] == 1


# ---- gate events -----------------------------------------------------------

def _cons_rows(rows):
    return pd.DataFrame(rows, columns=["ticker", "sector", "as_of", "price", "consensus",
                                       "gate_passed", "margin_of_safety"])


def test_gate_events_cooldown_and_censoring():
    start = date(2020, 1, 1)
    closes = {
        "X": _daily(start, [70.0] * 50 + [100.0] * 10),   # hits 100 on day 50
        "Y": _daily(start, [50.0] * 100),                 # never hits, data ends day 99
    }
    rows = _cons_rows([
        ("X", "Industrials", start, 70.0, 100.0, 1, 0.30),
        ("X", "Industrials", start + timedelta(days=10), 70.0, 100.0, 1, 0.30),  # cooldown
        ("X", "Industrials", start + timedelta(days=30), 70.0, 100.0, 1, 0.30),
        ("Y", "Energy", start.isoformat(), 50.0, 100.0, 1, 0.50),  # ISO text as stored
        ("Y", "Energy", start + timedelta(days=5), 50.0, 100.0, 0, 0.50),  # gate failed
    ])
    ev = gate_events(rows, closes, cooldown_days=30, horizon_days=548)
    assert list(ev.columns) == ["ticker", "sector", "as_of", "mos", "gap0", "duration",
                                "observed"]
    x = ev[ev["ticker"] == "X"].reset_index(drop=True)
    assert list(x["as_of"]) == [start, start + timedelta(days=30)]
    assert list(x["duration"]) == [50, 20]
    assert list(x["observed"]) == [1, 1]
    assert x.loc[0, "gap0"] == pytest.approx(math.log(100 / 70))
    assert x.loc[0, "mos"] == pytest.approx(0.30)
    y = ev[ev["ticker"] == "Y"].reset_index(drop=True)
    assert len(y) == 1
    assert y.loc[0, "duration"] == 99   # censored at data end
    assert y.loc[0, "observed"] == 0
    assert y.loc[0, "sector"] == "Energy"
    # censored at the horizon when the data runs longer
    ev2 = gate_events(rows, closes, cooldown_days=30, horizon_days=20)
    y2 = ev2[ev2["ticker"] == "Y"].iloc[0]
    assert (y2["duration"], y2["observed"]) == (20, 0)


# ---- gate check ------------------------------------------------------------

def test_gate_check(settings):
    g = settings.gate
    ok, reasons = gate_check({"n_trades": 40, "avg_return": 0.05, "max_drawdown": 0.2}, g)
    assert ok is True
    assert not any(r.startswith("FAIL") for r in reasons)
    ok, reasons = gate_check({"n_trades": 20, "avg_return": 0.05, "max_drawdown": 0.2}, g)
    assert ok is False
    assert any(r.startswith("FAIL") and "trades" in r for r in reasons)
    ok, reasons = gate_check({"n_trades": 40, "avg_return": 0.05, "max_drawdown": 0.4}, g)
    assert ok is False
    assert any(r.startswith("FAIL") and "drawdown" in r for r in reasons)
    ok, _ = gate_check({"n_trades": 40, "avg_return": 0.0, "max_drawdown": 0.2}, g)
    assert ok is False  # average return must be strictly > 0
    ok, _ = gate_check({"n_trades": 0, "avg_return": None, "max_drawdown": None}, g)
    assert ok is False


# ---- calibration file ------------------------------------------------------

def test_calibration_json_roundtrip(tmp_path):
    c = Calibration({"dcf": 1.5, "ddm": 0.5}, {"Industrials|25-40": 0.0072, "*|*": 0.006},
                    2.0, True, {"git_commit": "abc", "oos_metrics": {"n_trades": 40},
                                "created": "2026-12-05T10:00:00"})
    p = tmp_path / "calibration.json"
    c.save(p)
    assert Calibration.load(p) == c


def test_git_commit_falls_back_to_unknown(monkeypatch):
    def boom(*a, **k):
        raise OSError("no git")
    monkeypatch.setattr(subprocess, "run", boom)
    assert git_commit() == "unknown"


# ---- walk-forward ----------------------------------------------------------

D = date.fromisoformat
P1_START, TRAIN_END, END = D("2020-01-01"), D("2020-06-30"), D("2021-06-30")
P1_DATES = [D("2020-01-02"), D("2020-02-01"), D("2020-03-02")]  # +120d <= train_end
LATE_DATES = [D("2020-04-01"), D("2020-05-01")]  # CCC: closes 100 only on 2020-07-20
P2_DATES = [D("2020-08-03"), D("2020-09-02")]


class StubProvider:
    """Closes and sectors only; run_backtest is replaced in these tests."""

    def __init__(self):
        days = pd.date_range(P1_START, END + timedelta(days=30))
        aaa = [70.0 if d.date() < D("2020-04-15") else 100.0 for d in days]
        bbb = [50.0 if d.date() < D("2020-10-01") else 100.0 for d in days]
        ccc = [50.0 if d.date() < D("2020-07-20") else 100.0 for d in days]
        idx = [d.date() for d in days]
        self._closes = {"AAA": pd.Series(aaa, index=idx), "BBB": pd.Series(bbb, index=idx),
                        "CCC": pd.Series(ccc, index=idx)}
        self.sectors = {"AAA": "Industrials", "BBB": "Energy", "CCC": "Tech"}

    def closes(self, ticker, end, days):
        if ticker == "BROKEN":
            raise RuntimeError("no prices")
        s = self._closes[ticker]
        return s[[d <= end for d in s.index]].tail(days)

    def snapshot(self, ticker, as_of):
        return SimpleNamespace(sector=self.sectors[ticker])


def _write_rows(store: Store, run_id: int, as_of: date, ticker: str, price: float,
                consensus: float, mos: float, models: dict[str, float]) -> None:
    for model, value in models.items():
        store.conn.execute(
            "INSERT INTO valuations(run_id, as_of, ticker, model, family, value, reason)"
            " VALUES (?,?,?,?,?,?,?)", (run_id, as_of.isoformat(), ticker, model, model,
                                        value, "test"))
    store.conn.execute(
        "INSERT INTO consensus(run_id, as_of, ticker, price, consensus, gate_passed,"
        " margin_of_safety, reason) VALUES (?,?,?,?,?,?,?,?)",
        (run_id, as_of.isoformat(), ticker, price, consensus, 1, mos, "test"))
    store.conn.commit()


PASS2_METRICS = {
    1.5: {"n_trades": 40, "avg_return": 0.01, "max_drawdown": 0.10},
    1.75: {"n_trades": 40, "avg_return": 0.10, "max_drawdown": 0.10},
    2.0: {"n_trades": 0, "avg_return": None, "max_drawdown": 0.0},
}


@pytest.fixture
def wf_settings(settings):
    s = settings
    s.backtest.start = P1_START.isoformat()
    s.backtest.train_end = TRAIN_END.isoformat()
    s.backtest.min_bucket_events = 2
    s.backtest.min_model_signals = 2
    s.backtest.horizon_days = 120
    return s


def test_walk_forward_pass2_uses_pass1_fit_and_oos_metrics(wf_settings, monkeypatch):
    calls = []
    stores = []

    def fake_run_backtest(provider, settings, calib, start, end, store, seed=42):
        # run_backtest needs a fresh store: every pass must get its own
        assert store.conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 0
        assert all(store is not s for s in stores)
        stores.append(store)
        calls.append(SimpleNamespace(calib=calib, start=start, end=end))
        run_id = store.start_run("backtest", "backtest", False, "fake", as_of=start)
        if start == P1_START:
            # AAA: consensus 100 at price 70 (mos 0.30); closes reach 100 on 2020-04-15
            for d in P1_DATES:
                _write_rows(store, run_id, d, "AAA", 70.0, 100.0, 0.30,
                            {"dcf": 100.0, "graham": 200.0})
            # CCC: gate events and "late" signals that only resolve after train_end
            for d in LATE_DATES:
                _write_rows(store, run_id, d, "CCC", 50.0, 100.0, 0.50, {"late": 100.0})
            _write_rows(store, run_id, P1_DATES[0], "BROKEN", 50.0, 100.0, 0.50,
                        {"dcf": 100.0})
            metrics = {"n_trades": 5, "avg_return": 0.99, "max_drawdown": 0.01}
        else:
            # BBB: consensus 100 at price 50 (mos 0.50); closes reach 100 on 2020-10-01
            for d in P2_DATES:
                _write_rows(store, run_id, d, "BBB", 50.0, 100.0, 0.50,
                            {"dcf": 100.0, "graham": 300.0})
            metrics = PASS2_METRICS[calib.dte_multiplier]
        last = end - timedelta(days=2) if start != P1_START else end  # data ends early
        eq = pd.Series([1.0, 1.0], index=[start, last])
        return BacktestResult(run_id, metrics, pd.DataFrame(), eq)

    monkeypatch.setattr(calibrate, "run_backtest", fake_run_backtest)
    main_store = Store(":memory:")
    calib = walk_forward(StubProvider, wf_settings, main_store, end=END)

    # pass 1: train window, default calibration
    p1 = calls[0]
    assert (p1.start, p1.end) == (P1_START, TRAIN_END)
    assert p1.calib == Calibration.default()

    # pass 2: test window, once per dte choice, each with the pass-1 fit
    p2 = calls[1:]
    assert [c.calib.dte_multiplier for c in p2] == [1.5, 1.75, 2.0]
    assert all((c.start, c.end) == (TRAIN_END + timedelta(days=1), END) for c in p2)
    # AAA events: 2020-01-02, 02-01, 03-02 -> hit 2020-04-15 -> durations 104, 74, 44
    k1 = math.log(math.log(100 / 70) / 0.05) / 74
    for c in p2:
        assert c.calib.kappa["Industrials|25-40"] == pytest.approx(k1)
        assert "Energy|40-60" not in c.calib.kappa  # pass-2 data is not in the pass-1 fit
        # CCC events are censored at train_end in the pass-1 fit -> no median
        assert "Tech|40-60" not in c.calib.kappa
        # dcf hit 3/3, graham 0/3 -> median 0.5 -> 2.0 and 0.5; the "late" signals'
        # 120-day windows run past train_end, so the pass-1 fit drops them
        assert c.calib.multipliers == {"dcf": 2.0, "graham": 0.5}
        assert c.calib.gate_passed is False

    # OOS = best pass-2 choice by average return (1.75), never pass 1
    assert calib.dte_multiplier == 1.75
    assert calib.meta["oos_metrics"] == PASS2_METRICS[1.75]
    assert calib.gate_passed is True  # 40 trades, +10%, 10% drawdown
    assert calib.meta["dte_choice_avg_return"] == {"1.5": 0.01, "1.75": 0.10, "2.0": None}
    assert calib.meta["dte_chosen_on"] == "test window 2020-07-01..2021-06-30"
    assert calib.meta["last_data_date"] == (END - timedelta(days=2)).isoformat()
    assert calib.meta["skipped_tickers"] == ["BROKEN"]
    assert calib.meta["train"] == {"start": "2020-01-01", "end": "2020-06-30"}
    assert calib.meta["test"] == {"start": "2020-07-01", "end": "2021-06-30"}
    assert isinstance(calib.meta["git_commit"], str) and calib.meta["git_commit"]
    assert "created" in calib.meta
    assert isinstance(calib.meta["gate_reasons"], list) and calib.meta["gate_reasons"]

    # final fit covers both passes: BBB's pass-2 events now give an Energy|40-60 kappa
    # (events 2020-08-03, 09-02 -> hit 2020-10-01 -> durations 59, 29 -> median 29)
    assert calib.kappa["Energy|40-60"] == pytest.approx(math.log(math.log(2) / 0.05) / 29)
    assert calib.kappa["Industrials|25-40"] == pytest.approx(k1)
    # re-scored through END: CCC's events (2020-04-01, 05-01) close on 2020-07-20,
    # after train_end -> observed, durations 110 and 80 -> median 80
    assert calib.kappa["Tech|40-60"] == pytest.approx(math.log(math.log(2) / 0.05) / 80)
    # the "late" signals now have full windows and hit; dcf 5/5, graham 0/5, late 2/2
    # -> median 1.0 -> dcf 1.0, graham 0.5 (clamped), late 1.0
    assert calib.multipliers == {"dcf": 1.0, "graham": 0.5, "late": 1.0}
    wf = calibrate.walk_forward_detail(StubProvider, wf_settings, Store(":memory:"), end=END)
    card = wf.scorecard.set_index("model")
    assert (card.loc["late", "n_signals"], card.loc["late", "hit_rate"]) == (2, 1.0)
    # the caller's store only gets a log row; no backtest ran in it
    assert stores and all(s is not main_store for s in stores)
    runs = main_store.conn.execute("SELECT kind FROM runs").fetchall()
    assert [r[0] for r in runs] == ["walk_forward"]


def test_walk_forward_gate_fails_on_weak_oos(wf_settings, monkeypatch):
    def fake_run_backtest(provider, settings, calib, start, end, store, seed=42):
        run_id = store.start_run("backtest", "backtest", False, "fake", as_of=start)
        good = start == P1_START  # strong in-sample, weak out-of-sample
        m = {"n_trades": 100 if good else 10, "avg_return": 0.5 if good else -0.1,
             "max_drawdown": 0.05 if good else 0.5}
        return BacktestResult(run_id, m, pd.DataFrame(), pd.Series(dtype=float))

    monkeypatch.setattr(calibrate, "run_backtest", fake_run_backtest)
    calib = walk_forward(StubProvider, wf_settings, Store(":memory:"), end=END)
    assert calib.gate_passed is False
    assert calib.meta["oos_metrics"]["n_trades"] == 10
    fails = [r for r in calib.meta["gate_reasons"] if r.startswith("FAIL")]
    assert len(fails) == 3
    assert calib.kappa == {} and calib.multipliers == {}


def test_walk_forward_end_to_end_with_fake_provider(settings, tmp_path):
    """Real run_backtest on the engine tests' scripted market: CHEAP passes the trade
    gate early, so pass 1 yields events and signals and the result saves and loads."""
    from tests.backtest.test_engine import START, _days, provider

    settings.options.mc_paths = 500
    days = _days()
    settings.backtest.start = days[0].isoformat()
    settings.backtest.train_end = days[29].isoformat()
    settings.backtest.dte_multiplier_choices = [1.5, 2.0]
    settings.backtest.horizon_days = 10  # short enough for complete signal windows
    detail = calibrate.walk_forward_detail(lambda: provider(settings), settings,
                                           Store(":memory:"), end=days[-1])
    assert not detail.in_sample.events.empty
    assert set(detail.in_sample.events["ticker"]) == {"CHEAP"}
    assert not detail.in_sample.signals.empty
    assert set(detail.out_of_sample) == {1.5, 2.0}
    calib = detail.calibration
    assert calib.meta["train"]["start"] == START.isoformat()
    assert calib.dte_multiplier in (1.5, 2.0)
    p = tmp_path / "calibration.json"
    calib.save(p)
    assert Calibration.load(p) == calib
