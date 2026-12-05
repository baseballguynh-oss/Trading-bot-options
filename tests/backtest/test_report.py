import math
import re
from datetime import date

import pandas as pd
import pytest

from valbot.backtest.engine import BacktestResult
from valbot.backtest.report import SURVIVORSHIP_NOTE, write_backtest_report
from valbot.backtest.validate import make_alpaca_bars_fn, synthetic_vs_real
from valbot.config import Secrets, load_settings
from valbot.strategy import Calibration

SURVIVORSHIP = ("Universe = today's index members; companies that failed or left the index "
                "are absent, so results are optimistic.")


def _metrics(avg=0.1, n=40):
    return {"n_trades": n, "win_rate": 0.55, "avg_return": avg, "median_return": 0.05,
            "total_return": 0.2, "cagr": 0.08, "max_drawdown": -0.12, "avg_days_held": 90.0,
            "exits_by_reason": {"target": 20, "premium_stop": 10, "roll": 5}, "rolls": 5,
            "roll_win_rate": 0.6}


def _result(avg=0.1):
    idx = pd.date_range("2024-01-01", periods=30, freq="D")
    eq = pd.Series([100000 + 100 * i for i in range(30)], index=[d.date() for d in idx])
    return BacktestResult(1, _metrics(avg), pd.DataFrame(), eq)


def _calib(passed=True):
    meta = {
        "train": {"start": "2010-01-01", "end": "2018-12-31"},
        "test": {"start": "2019-01-01", "end": "2024-06-30"},
        "oos_metrics": _metrics(), "gate_reasons": [] if passed else ["avg_return too low"],
        "dte_choice_avg_return": {"1.5": 0.08, "1.75": 0.1, "2.0": 0.09},
        "dte_chosen_on": "test window 2019-01-01..2024-06-30",
        "last_data_date": "2024-06-28", "skipped_tickers": ["ZZZ", "YYY"],
        "git_commit": "abc1234", "pass1_kappa": {"*|25-40": 0.002},
    }
    return Calibration({"dcf": 1.2}, {"*|25-40": 0.01, "*|40-60": 0.01, "*|>60": 0.01}, 1.75, passed, meta)


def _events():
    return pd.DataFrame({
        "ticker": [f"T{i}" for i in range(6)], "sector": "Tech", "as_of": date(2020, 1, 1),
        "mos": [0.3, 0.3, 0.3, 0.5, 0.5, 0.7], "gap0": [0.4, 0.4, 0.4, 0.8, 0.8, 1.2],
        "duration": [100.0, 200, 300, 150, 250, 120], "observed": [1, 1, 0, 1, 1, 1]})


def _card():
    return pd.DataFrame({"model": ["dcf", "consensus"], "n_signals": [100, 80],
                         "hit_rate": [0.5, 0.6], "median_days": [200.0, 150.0]})


def test_report_contains_sections(tmp_path):
    results = {"in_sample": _result(), "out_of_sample": _result()}
    path = write_backtest_report(
        tmp_path, results, _calib(False), _card(), _events(), None,
        {0.9: _metrics(0.2), 1.3: _metrics(0.0)}, as_of=date(2025, 1, 2))
    assert path == tmp_path / "2025-01-02" / "report.md"
    text = path.read_text()
    assert SURVIVORSHIP in text and SURVIVORSHIP_NOTE == SURVIVORSHIP
    assert "FAIL" in text and "avg_return too low" in text
    for s in ("Model scorecard", "Sensitivity", "Known limitations", "Calibration",
              "Gap-close", "ZZZ", "2024-06-28"):
        assert s in text
    for row in ("| 1.5 | 8.0% |", "| 1.75 | 10.0% |", "| 2.0 | 9.0% |"):
        assert row in text
    horizon = load_settings(env={}).backtest.horizon_days
    assert f"last {horizon} days of the train window" in text
    assert "incomplete forward windows" in text and "censored" in text
    assert "next-open" in text and "daily-bar close" in text
    heads = re.findall(r"^## (.+)$", text, re.M)
    prefixes = ["Summary", "Survivorship", "Out-of-sample metrics", "In-sample metrics",
                "Equity curve", "Exits by reason", "Gap-close times", "Model scorecard",
                "Calibration values", "Sensitivity", "Synthetic vs. real", "Known limitations"]
    assert len(heads) == 12 and all(h.startswith(p) for h, p in zip(heads, prefixes))
    assert "mildly optimistic" in text
    assert (path.parent / "equity.png").stat().st_size > 0
    assert (path.parent / "gap_close.png").stat().st_size > 0


def test_report_handles_missing_pieces(tmp_path):
    path = write_backtest_report(tmp_path, {}, _calib(True), pd.DataFrame(),
                                 pd.DataFrame(), None, {}, as_of=date(2025, 1, 2))
    text = path.read_text()
    assert "PASS" in text and SURVIVORSHIP in text and "not available" in text
    assert (path.parent / "equity.png").exists() and (path.parent / "gap_close.png").exists()


def test_validation_error_pct():
    trades = pd.DataFrame({"symbol": ["ACME250117C00100000"], "entry_date": ["2024-03-04"],
                           "entry_premium": [2.0]})
    out = synthetic_vs_real(trades, None, lambda sym, day: 2.5)
    assert out.iloc[0]["abs_pct_error"] == pytest.approx(0.2)
    assert out.iloc[0]["synthetic"] == 2.0 and out.iloc[0]["real"] == 2.5


def test_validation_skips_pre_2024_and_missing():
    trades = pd.DataFrame({"symbol": ["A", "B", "C"],
                           "entry_date": ["2023-12-01", "2024-02-01", "2024-03-01"],
                           "entry_premium": [1.0, 1.0, 1.0]})
    seen = []

    def bars(sym, day):
        seen.append(sym)
        return None if sym == "B" else 1.0
    out = synthetic_vs_real(trades, None, bars)
    assert seen == ["B", "C"] and list(out["symbol"]) == ["C"]
    assert synthetic_vs_real(trades, None, lambda s, d: None) is None
    assert synthetic_vs_real(pd.DataFrame(), None, lambda s, d: 1.0) is None
    assert synthetic_vs_real(trades, None, None) is None


def test_real_bars_fn_none_without_keys():
    assert make_alpaca_bars_fn(Secrets()) is None


def test_gap_close_uses_pass1_kappa_and_test_events_only(tmp_path):
    cfg = load_settings(env={})
    ev = pd.DataFrame({
        "ticker": list("ABCD"), "sector": "Tech",
        "as_of": [date(2015, 1, 1), date(2020, 1, 1), date(2020, 2, 1), date(2020, 3, 1)],
        "mos": 0.3, "gap0": 0.4, "duration": [10.0, 100.0, 200.0, 300.0], "observed": 1})
    # all four: KM median 100; test events only (as_of >= 2019-01-01): 200
    calib = _calib(True)
    path = write_backtest_report(tmp_path, {}, calib, pd.DataFrame(), ev, None, {},
                                 as_of=date(2025, 1, 2), settings=cfg)
    text = path.read_text()
    est = math.log(0.4 / cfg.options.close_band) / 0.002   # pass-1 kappa, not 0.01
    row = next(line for line in text.splitlines() if line.startswith("| 25-40 |"))
    cells = [c.strip() for c in row.strip("|").split("|")]
    assert cells[1] == "3" and cells[2] == "200" and cells[3] == f"{est:.0f}"
    assert "out-of-sample" in text.lower() and "momentum" in text and "volatility" in text


def test_gap_close_none_median_is_annotated_not_zero(tmp_path):
    ev = _events().assign(observed=0)
    path = write_backtest_report(tmp_path, {}, _calib(True), pd.DataFrame(), ev, None, {},
                                 as_of=date(2025, 1, 2))
    assert "none" in path.read_text().split("## Gap-close times")[1].split("## Model")[0]


def test_validation_skips_failing_leg():
    trades = pd.DataFrame({"symbol": ["A", "B"], "entry_date": ["2024-03-01"] * 2,
                           "entry_premium": [1.0, 1.0]})

    def bars(sym, day):
        if sym == "A":
            raise RuntimeError("boom")
        return 2.0
    out = synthetic_vs_real(trades, None, bars)
    assert list(out["symbol"]) == ["B"]


def test_real_bars_fn_builds_client_once(monkeypatch):
    import alpaca.data.historical.option as opt
    made = []

    class FakeBar:
        timestamp = pd.Timestamp("2024-03-01", tz="UTC")
        close = 2.0

    class FakeClient:
        def __init__(self, key, secret):
            made.append((key, secret))

        def get_option_bars(self, req):
            return type("R", (), {"data": {"A": [FakeBar()]}})()
    monkeypatch.setattr(opt, "OptionHistoricalDataClient", FakeClient)
    fn = make_alpaca_bars_fn(Secrets(alpaca_key="k", alpaca_secret="s"))
    assert fn("A", date(2024, 3, 1)) == 2.0 and fn("A", date(2024, 3, 1)) == 2.0
    assert fn("Z", date(2024, 3, 1)) is None
    assert made == [("k", "s")]
