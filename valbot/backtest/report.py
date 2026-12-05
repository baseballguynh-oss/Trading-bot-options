"""Markdown backtest report (spec 12): metrics, calibration, scorecard, sensitivity."""
from __future__ import annotations

from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from valbot.backtest.calibrate import ALL, kaplan_meier_median  # noqa: E402
from valbot.backtest.engine import BacktestResult  # noqa: E402
from valbot.config import load_settings  # noqa: E402
from valbot.options.timing import estimate_close_days, gap_bucket, kappa_for  # noqa: E402
from valbot.strategy import Calibration  # noqa: E402

SURVIVORSHIP_NOTE = ("Universe = today's index members; companies that failed or left the "
                     "index are absent, so results are optimistic.")
NA = "not available"
IN_SAMPLE, OUT_OF_SAMPLE = "in_sample", "out_of_sample"  # keys of `results`
BUCKETS = ["25-40", "40-60", ">60"]
METRIC_ROWS = [("n_trades", "Trades", "{:d}"), ("win_rate", "Win rate", "{:.1%}"),
               ("avg_return", "Avg return / trade", "{:.1%}"),
               ("median_return", "Median return / trade", "{:.1%}"),
               ("total_return", "Total return", "{:.1%}"), ("cagr", "CAGR", "{:.1%}"),
               ("max_drawdown", "Max drawdown", "{:.1%}"),
               ("avg_days_held", "Avg days held", "{:.0f}"), ("rolls", "Rolled trades", "{:d}"),
               ("roll_win_rate", "Roll win rate", "{:.1%}")]


def _f(v, fmt: str = "{:.3f}") -> str:
    if v is None or (isinstance(v, float) and v != v):
        return NA
    return fmt.format(v)


def _table(headers: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out + [""]


def _metrics_table(m: dict | None) -> list[str]:
    if not m:
        return [f"Metrics {NA}.", ""]
    return _table(["Metric", "Value"], [[label, _f(m.get(k), fmt)] for k, label, fmt in METRIC_ROWS])


def _exits(m: dict | None) -> list[str]:
    if not m:
        return [f"Exit data {NA}.", ""]
    rows = [[k, v] for k, v in sorted((m.get("exits_by_reason") or {}).items())]
    out = _table(["Exit reason", "Trades"], rows) if rows else [f"No exits {NA}.", ""]
    return out + [f"Rolled trades: {m.get('rolls', 0)}; roll win rate: "
                  f"{_f(m.get('roll_win_rate'), '{:.1%}')}.", ""]


def _bucket_stats(events: pd.DataFrame, calib: Calibration, options_cfg) -> list[dict]:
    """Per gap bucket: KM median actual days vs the timing model's estimate."""
    out = []
    if events.empty:
        return out
    ev = events.assign(_b=[gap_bucket(m) for m in events["mos"]])
    for b in BUCKETS:
        g = ev[ev["_b"] == b]
        if g.empty:
            continue
        actual = kaplan_meier_median(g["duration"], g["observed"])
        mos, gap0 = float(g["mos"].median()), float(g["gap0"].median())
        kappa, src = kappa_for(ALL, mos, {"kappa": calib.kappa}, options_cfg)
        est = estimate_close_days(1.0, 2.718281828459045 ** gap0, kappa, None, None, None,
                                  options_cfg).days
        out.append({"bucket": b, "n": len(g), "actual": actual, "estimated": est, "src": src})
    return out


def _plot_equity(results: dict[str, BacktestResult], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    drawn = False
    for key, res in results.items():
        if res is not None and len(res.equity):
            ax.plot(pd.to_datetime(list(res.equity.index)), res.equity.to_numpy(), label=key)
            drawn = True
    if drawn:
        ax.legend()
    else:
        ax.text(0.5, 0.5, "no equity data", ha="center", transform=ax.transAxes)
    ax.set_title("Equity curve")
    ax.set_ylabel("Equity")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def _plot_gap(stats: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    if stats:
        xs = range(len(stats))
        ax.bar([x - 0.2 for x in xs], [s["actual"] or 0 for s in stats], 0.4, label="actual (KM)")
        ax.bar([x + 0.2 for x in xs], [s["estimated"] for s in stats], 0.4, label="estimated")
        ax.set_xticks(list(xs), [s["bucket"] for s in stats])
        ax.legend()
    else:
        ax.text(0.5, 0.5, "no gap events", ha="center", transform=ax.transAxes)
    ax.set_title("Gap-close time by margin-of-safety bucket")
    ax.set_ylabel("Calendar days")
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def write_backtest_report(out_dir: Path, results: dict[str, BacktestResult], calib: Calibration,
                          scorecard: pd.DataFrame, events: pd.DataFrame,
                          validation: pd.DataFrame | None, sensitivity: dict[float, dict],
                          as_of: date | None = None, options_cfg=None) -> Path:
    """Write `<out_dir>/<as_of>/report.md`, `equity.png`, `gap_close.png`; return report path.

    `results` keys: "in_sample" (train window) and "out_of_sample" (test window); either
    may be missing. `sensitivity` maps an IV multiplier to that run's metrics dict.
    `as_of` (default today) names the date folder; `options_cfg` (default settings) feeds
    the gap-close estimate."""
    options_cfg = options_cfg or load_settings(env={}).options
    folder = Path(out_dir) / (as_of or date.today()).isoformat()
    folder.mkdir(parents=True, exist_ok=True)
    meta = calib.meta or {}
    oos = results.get(OUT_OF_SAMPLE)
    ins = results.get(IN_SAMPLE)
    oos_m = oos.metrics if oos else meta.get("oos_metrics")
    ins_m = ins.metrics if ins else meta.get("in_sample_metrics")
    stats = _bucket_stats(events, calib, options_cfg)
    _plot_equity({k: v for k, v in results.items() if v is not None}, folder / "equity.png")
    _plot_gap(stats, folder / "gap_close.png")

    verdict = "PASS" if calib.gate_passed else "FAIL"
    reasons = meta.get("gate_reasons") or []
    tr, te = meta.get("train") or {}, meta.get("test") or {}
    L = ["# Backtest report", "", "## Summary", "",
         f"**Gate: {verdict}**", ""]
    L += [f"- {r}" for r in reasons] or ["- no gate reasons recorded"]
    L += ["", f"- Train window: {tr.get('start', NA)} to {tr.get('end', NA)}",
          f"- Test window: {te.get('start', NA)} to {te.get('end', NA)}",
          f"- Last data date: {meta.get('last_data_date') or NA}",
          f"- Git commit: {meta.get('git_commit') or NA}",
          f"- Tickers skipped (no usable data): {', '.join(meta.get('skipped_tickers') or []) or 'none'}",
          "", "## Survivorship note", "", SURVIVORSHIP_NOTE, "",
          "## Out-of-sample metrics", ""]
    dte = meta.get("dte_choice_avg_return") or {}
    L += _metrics_table(oos_m)
    L += [f"The DTE multiplier ({calib.dte_multiplier}) was selected on the test window "
          f"({meta.get('dte_chosen_on') or NA}), so these out-of-sample metrics are mildly "
          "optimistic. Average return per trade for every DTE multiplier choice:", ""]
    L += _table(["DTE multiplier", "Avg return"], [[k, _f(v, "{:.1%}")] for k, v in dte.items()]) \
        if dte else [NA, ""]
    L += ["Pass-1 fit (kappa, model multipliers) excludes signals in the last 548 days of the "
          "train window, whose outcomes were not yet known.", "",
          "## In-sample metrics", ""] + _metrics_table(ins_m)
    L += ["## Equity curve", "", "![equity](equity.png)", "", "## Exits by reason and rolls", ""]
    L += ["Out-of-sample:", ""] + _exits(oos_m) + ["In-sample:", ""] + _exits(ins_m)
    L += ["## Gap-close times", "", "![gap close](gap_close.png)", ""]
    L += _table(["Bucket (MoS %)", "Events", "Actual (KM median, days)", "Estimated (days)",
                 "Kappa source"],
                [[s["bucket"], s["n"], _f(s["actual"], "{:.0f}"), _f(s["estimated"], "{:.0f}"),
                  s["src"]] for s in stats]) if stats else [f"Gap events {NA}.", ""]
    L += ["## Model scorecard (alone vs. consensus)", ""]
    L += _table(["Model", "Signals", "Hit rate", "Median days to hit"],
                [[r.model, r.n_signals, _f(r.hit_rate, "{:.1%}"), _f(r.median_days, "{:.0f}")]
                 for r in scorecard.itertuples()]) if len(scorecard) else [f"Scorecard {NA}.", ""]
    L += ["## Calibration values", "", f"- DTE multiplier: {calib.dte_multiplier}",
          f"- Gate passed: {calib.gate_passed}", "", "Model multipliers:", ""]
    L += _table(["Model", "Multiplier"], [[k, _f(v)] for k, v in sorted(calib.multipliers.items())]) \
        if calib.multipliers else ["none (all 1.0)", ""]
    L += ["Kappa per bucket:", ""]
    L += _table(["Bucket", "Kappa"], [[k, _f(v, "{:.5f}")] for k, v in sorted(calib.kappa.items())]) \
        if calib.kappa else ["none (default kappa)", ""]
    L += ["## Sensitivity to the IV multiplier", ""]
    L += _table(["IV multiplier", "Trades", "Win rate", "Avg return", "Total return",
                 "Max drawdown"],
                [[k, _f(m.get("n_trades"), "{:d}"), _f(m.get("win_rate"), "{:.1%}"),
                  _f(m.get("avg_return"), "{:.1%}"), _f(m.get("total_return"), "{:.1%}"),
                  _f(m.get("max_drawdown"), "{:.1%}")] for k, m in sorted(sensitivity.items())]
                ) if sensitivity else [f"Sensitivity runs {NA}.", ""]
    L += ["## Synthetic vs. real option prices", ""]
    if validation is None or validation.empty:
        L += [f"Real option prices {NA} (no Alpaca keys, or no trades on/after 2024-02-01).", ""]
    else:
        e = validation["abs_pct_error"]
        L += [f"- Legs compared: {len(validation)}", f"- Mean abs % error: {e.mean():.1%}",
              f"- Median abs % error: {e.median():.1%}", f"- Max abs % error: {e.max():.1%}", ""]
    L += ["## Known limitations", "",
          "- Options before 2024 are synthetic (Black-Scholes on realized volatility times an "
          "IV multiplier), not real quotes.",
          "- Earnings dates come from 10-Q/10-K filing dates, an approximation.",
          "- No forward EPS or analyst price targets exist in the backtest; those inputs are "
          "excluded from valuation.", ""]
    path = folder / "report.md"
    path.write_text("\n".join(L), encoding="utf-8")
    return path
