"""Command-line interface (spec §14): scan, trade, run, backtest, report, status, kill,
unkill. `main` returns the exit code: 0 ok, 1 error, 2 blocked (backtest gate, live
gate refused, --force in live mode, or a database holding another mode's positions).

Safety rules enforced here:
- Alpaca is only reached through AlpacaBroker (make_broker), whose gated client is
  paper unless trading.mode is live AND ALPACA_PAPER=false AND the phrase is typed.
  The broker is built once per process and its client is handed to the data provider,
  so live mode asks for the phrase once.
- `scan` never submits orders; `trade` and the scheduled execute job place buys only
  when the backtest gate allows (gate.orders_allowed); sells (exits, roll-outs) always
  go, since closing risk is never gated; `--force` is refused in live mode.
- The kill switch blocks all new orders. `kill` never consults the backtest gate:
  cancelling orders and flattening (sells only) must always be possible."""
from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from valbot.backtest.calibrate import walk_forward_detail
from valbot.backtest.engine import run_backtest
from valbot.backtest.report import IN_SAMPLE, OUT_OF_SAMPLE, write_backtest_report
from valbot.backtest.validate import make_alpaca_bars_fn, synthetic_vs_real
from valbot.broker.alpaca_broker import AlpacaBroker, MissingAlpacaKeys
from valbot.config import Settings, load_settings
from valbot.data.edgar import EdgarClient
from valbot.data.historical import BENCHMARK, HistoricalProvider
from valbot.data.prices import load_history
from valbot.data.rates import RateHistory, aaa_yield, treasury_10y
from valbot.data.universe import current_sp500
from valbot.data.yfinance_live import CACHE_SUBDIR, HISTORY_DAYS, LiveProvider
from valbot.gate import FORCE_LIVE_REASON, FORCED_PREFIX, orders_allowed
from valbot.orders import OrderIntent
from valbot.reporting.daily import write_daily_summary
from valbot.risk import LiveTradingRefused, activate_kill, clear_kill, kill_switch_active
from valbot.scheduler import build_scheduler, is_trading_day, previous_trading_day
from valbot.store import Store
from valbot.strategy import (
    KILL_REASON,
    Calibration,
    CalibrationError,
    apply_fills,
    execute,
    manage_positions,
    run_decisions,
)

log = logging.getLogger("valbot")

EXIT_OK, EXIT_ERROR, EXIT_BLOCKED = 0, 1, 2
EDGAR_SUBDIR = "edgar"
PRICES_SUBDIR = "prices"
DAILY_SUBDIR = "daily"
BACKTEST_SUBDIR = "backtest"
# The pass-1 fit needs signals whose 18-month outcome is known inside the train window;
# below this many horizons most train signals are censored and multipliers stay 1.0.
TRAIN_WINDOW_MIN_HORIZONS = 3

prompt = input  # the live-confirmation reader (replaced in tests)
sleep = time.sleep  # waits between order polls (replaced in tests)


class CliError(Exception):
    """A user-facing setup problem (exit code 1)."""


class ModeMismatch(Exception):
    """The database holds open positions or unsent intents of another trading mode
    (exit code 2)."""


# ---- building blocks (module-level so tests can substitute them) -------------------

def today(settings: Settings) -> date:
    """Today's date in the trading timezone."""
    return datetime.now(ZoneInfo(settings.trading.timezone)).date()


def _ask(text: str) -> str:
    return prompt(text)  # looked up at call time


def open_store(settings: Settings) -> Store:
    db = Path(settings.paths.db)
    db.parent.mkdir(parents=True, exist_ok=True)
    return Store(db, mode=settings.trading.mode)


def check_mode(settings: Settings, store: Store) -> None:
    """Refuse to trade a database whose open positions or unsent intents belong to the
    other mode (paper positions would be managed with live orders, or vice versa)."""
    mode = settings.trading.mode
    conflicts = store.mode_conflicts(mode)
    if conflicts:
        shown = "; ".join(conflicts[:5]) + (f"; ... ({len(conflicts)} in all)"
                                            if len(conflicts) > 5 else "")
        raise ModeMismatch(
            f"trading.mode is {mode!r} but {settings.paths.db} holds rows of another mode: "
            f"{shown}. Close them in that mode, or use a separate database (paths.db) "
            "per mode.")


def make_broker(settings: Settings, store: Store) -> AlpacaBroker:
    """The only way the CLI reaches Alpaca. Refuses a database of the other mode
    (before any client or prompt); in live mode it then asks for the phrase."""
    check_mode(settings, store)
    return AlpacaBroker(settings, recorded_qty=store.filled_qty, input_fn=_ask)


def _cache_dir(settings: Settings) -> Path:
    return Path(settings.paths.data_dir) / CACHE_SUBDIR


def require_email(settings: Settings) -> str:
    email = settings.secrets.sec_email
    if not email:
        raise CliError("SEC_CONTACT_EMAIL is not set: SEC EDGAR requires a contact email in "
                       "the User-Agent. Put it in .env (see .env.example).")
    return email


def make_edgar(settings: Settings) -> EdgarClient:
    return EdgarClient(require_email(settings), _cache_dir(settings) / EDGAR_SUBDIR)


def make_live_provider(settings: Settings, store: Store,
                       broker: AlpacaBroker | None = None) -> LiveProvider:
    """A fresh LiveProvider (its caches are not day-keyed: build one per command or job).
    With a broker, its gated trading client is reused (no second client, no second
    live confirmation). Without an SEC email there is no EDGAR client: enough for
    quotes and spot (kill --flatten), not for valuations (callers check the email)."""
    edgar = make_edgar(settings) if settings.secrets.sec_email else None
    return LiveProvider(settings, edgar, store,
                        alpaca_trading=broker.client if broker is not None else None)


def load_calibration(settings: Settings) -> Calibration:
    """Calibration for decisions (scan/report). Missing or malformed -> defaults; the
    order gate is checked separately by orders_allowed."""
    path = Path(settings.paths.calibration)
    if not path.exists():
        log.warning("%s missing: using default calibration (run `valbot backtest`)", path)
        return Calibration.default()
    try:
        return Calibration.load(path)
    except (CalibrationError, OSError, UnicodeDecodeError) as exc:
        log.warning("%s unreadable (%s): using default calibration", path, exc)
        return Calibration.default()


def refresh_data(settings: Settings, as_of: date) -> int:
    """Re-download EDGAR companyfacts for members with a new 10-K/10-Q. Returns the count."""
    edgar = make_edgar(settings)
    members = current_sp500(_cache_dir(settings))
    refreshed = 0
    for ticker, cik in zip(members["ticker"], members["cik"]):
        try:
            refreshed += bool(edgar.refresh_if_new_filing(int(cik)))
        except Exception as exc:  # one company must not stop the refresh
            log.warning("refresh %s (CIK %s) failed: %s", ticker, cik, exc)
    log.info("refresh %s: companyfacts re-downloaded for %d companies", as_of, refreshed)
    return refreshed


def _rng(as_of: date) -> np.random.Generator:
    return np.random.default_rng(as_of.toordinal())  # same day -> same draws on a rerun


def _save_equity(store: Store, as_of: date, account) -> None:
    open_eq = account.open_equity if account.open_equity is not None else account.equity
    store.save_equity(as_of, account.equity, open_eq)


def _refuse_live_force(settings: Settings, force: bool) -> bool:
    if force and settings.trading.mode == "live":
        print(f"refused: {FORCE_LIVE_REASON}", file=sys.stderr)
        return True
    return False


# ---- shared job bodies (CLI commands and scheduler) ---------------------------------

def _trade(settings: Settings, store: Store, broker: AlpacaBroker, force: bool,
           as_of: date) -> int:
    """Execute the intents decided after the previous trading day's close (spec §14:
    09:45 places the prior evening's decisions using live quotes). The previous trading
    day comes from the Alpaca calendar, so intents older than that (bot down, holiday
    backlog) are never executed at stale prices; nothing runs on a closed day."""
    allowed, reason = orders_allowed(settings, settings.paths.calibration, force)
    print(f"orders allowed: {reason}" if allowed else
          f"buys BLOCKED (sells still execute: closing risk is never gated): {reason}")
    prev = previous_trading_day(broker.client, as_of)
    if prev is None:
        print(f"market closed on {as_of}: nothing executed")
        return EXIT_OK if allowed else EXIT_BLOCKED
    kill = kill_switch_active(Path(settings.paths.data_dir))
    store.start_run(settings.trading.mode, "trade", allowed and reason.startswith(FORCED_PREFIX),
                    reason, as_of=as_of)
    _save_equity(store, as_of, broker.account())
    provider = make_live_provider(settings, store, broker)
    # fills since the scan first, so a sell never targets a position already sold
    apply_fills(broker.poll_fills(), store, as_of, {}, provider)
    pending = len(store.pending_intents(prev))
    fills = execute(as_of, provider, broker, store, settings, allow_orders=allowed,
                    quote_fn=provider.open_quote, kill=kill, intents_from=prev,
                    open_intent_ids=broker.open_intent_ids())
    if kill:
        print(f"{KILL_REASON}: all new orders blocked (valbot unkill to resume)")
    print(f"{pending} pending intent(s) from {prev} processed; {len(fills)} fill(s) recorded")
    if not pending and store.pending_intents(as_of):
        print(f"note: the pending intents are dated today ({as_of}); `trade` executes the "
              f"previous trading day's ({prev}) intents, so these run on the next session")
    return EXIT_OK if allowed else EXIT_BLOCKED


def _scan(settings: Settings, store: Store, broker: AlpacaBroker, as_of: date,
          cancel_open: bool = False) -> int:
    """Record the day's fills, value the universe, decide exits/rolls/entries (saved as
    pending intents for the next session) and write the daily summary. Never submits
    an order. `cancel_open` (the scheduled after-close job) cancels the bot's unfilled
    day orders first."""
    provider = make_live_provider(settings, store, broker)
    if cancel_open:
        broker.cancel_open()
    apply_fills(broker.poll_fills(), store, as_of, {}, provider)
    kill = kill_switch_active(Path(settings.paths.data_dir))
    calib = load_calibration(settings)
    account = broker.account()
    _save_equity(store, as_of, account)
    run_id = store.start_run(settings.trading.mode, "scan", False,
                             "scan" + (" (kill switch active)" if kill else ""), as_of=as_of)
    intents = run_decisions(as_of, provider, store, settings, calib, _rng(as_of), account,
                            kill=kill, run_id=run_id)
    path = write_daily_summary(as_of, store, settings, calib,
                               Path(settings.paths.reports_dir) / DAILY_SUBDIR)
    print(path.read_text(encoding="utf-8"))
    print(f"{len(intents)} intent(s) saved for the next session; summary: {path}")
    return EXIT_OK


# ---- commands -------------------------------------------------------------------

def cmd_scan(args, settings: Settings) -> int:
    require_email(settings)
    as_of = today(settings)
    store = open_store(settings)
    try:
        broker = make_broker(settings, store)  # read-only use: account, fills, client
        refresh_data(settings, as_of)
        return _scan(settings, store, broker, as_of)
    finally:
        store.close()


def cmd_trade(args, settings: Settings) -> int:
    if _refuse_live_force(settings, args.force):
        return EXIT_BLOCKED
    store = open_store(settings)
    try:
        broker = make_broker(settings, store)
        return _trade(settings, store, broker, args.force, today(settings))
    finally:
        store.close()


def cmd_run(args, settings: Settings) -> int:
    if _refuse_live_force(settings, args.force):
        return EXIT_BLOCKED
    require_email(settings)
    allowed, reason = orders_allowed(settings, settings.paths.calibration, args.force)
    print(f"{'orders allowed' if allowed else 'buys BLOCKED (sells still execute)'} "
          f"(re-checked before every execute job): {reason}")
    store = open_store(settings)
    try:
        # Live mode: the broker's gated client asks for the phrase here, once, before
        # the scheduler starts; every job reuses this broker.
        broker = make_broker(settings, store)
        jobs: dict[str, Callable[[], object]] = {
            "refresh": lambda: refresh_data(settings, today(settings)),
            "execute": lambda: _trade(settings, store, broker, args.force, today(settings)),
            "scan": lambda: _scan(settings, store, broker, today(settings), cancel_open=True),
        }
        sched = build_scheduler(settings, jobs,
                                is_trading_day=lambda d: is_trading_day(broker.client, d))
        t = settings.trading
        print(f"scheduler running ({t.mode.upper()}, {t.timezone}): refresh {t.refresh_time}, "
              f"execute {t.execute_time}, scan {t.scan_time}, trading days only. Ctrl-C stops.")
        try:
            sched.start()
        except (KeyboardInterrupt, SystemExit):
            print("scheduler stopped")
        return EXIT_OK
    finally:
        store.close()


def make_historical_factory(settings: Settings, start: date, end: date
                            ) -> Callable[..., HistoricalProvider]:
    """Load prices (from HISTORY_DAYS before `start`, for beta), rates and the universe
    once; the factory builds a HistoricalProvider at an IV multiplier (default config)."""
    edgar = make_edgar(settings)
    cache = _cache_dir(settings)
    members = current_sp500(cache)
    first = start - timedelta(days=HISTORY_DAYS)
    tickers = sorted(set(members["ticker"]) | {BENCHMARK})
    prices = load_history(tickers, first, end, cache / PRICES_SUBDIR)
    rates = RateHistory(treasury_10y(first, end),
                        aaa_yield(first, end, settings.valuation.aaa_fallback))
    sic: dict[str, int] = {}

    def factory(iv_multiplier: float | None = None) -> HistoricalProvider:
        m = settings.backtest.iv_multiplier if iv_multiplier is None else iv_multiplier
        return HistoricalProvider(settings, edgar, prices, rates, members, sic, m)

    return factory


def run_sensitivity(factory, settings: Settings, wf, end: date) -> dict[float, dict]:
    """Test-window metrics at each IV multiplier (spec §12): the configured multiplier is
    the out-of-sample run itself; the others re-run the test window with the same
    calibration it used (pass-1 fit, chosen DTE multiplier)."""
    calib, bt = wf.calibration, settings.backtest
    meta = calib.meta
    test_start = date.fromisoformat(meta["test"]["start"])
    used = Calibration(dict(meta.get("pass1_multipliers") or {}),
                       dict(meta.get("pass1_kappa") or {}), calib.dte_multiplier, False, {})
    out = {bt.iv_multiplier: wf.out_of_sample[calib.dte_multiplier].result.metrics}
    for m in bt.sensitivity:
        store = Store(":memory:")
        try:
            out[m] = run_backtest(factory(m), settings, used, test_start, end, store).metrics
        finally:
            store.close()
    return out


def _bars_fn(settings: Settings):
    try:
        return make_alpaca_bars_fn(settings.secrets)
    except Exception as exc:  # validation is optional: never abort the backtest for it
        log.warning("Alpaca option bars unavailable (%s): validation skipped", exc)
        return None


def cmd_backtest(args, settings: Settings) -> int:
    require_email(settings)
    bt = settings.backtest
    if args.start is not None:
        bt.start = args.start.isoformat()
    start, train_end = date.fromisoformat(bt.start), date.fromisoformat(bt.train_end)
    end = args.end or today(settings)
    if not start < train_end < end:
        raise CliError(f"need start < train_end < end; got {start}, {train_end}, {end}")
    train_days = (train_end - start).days
    if train_days < TRAIN_WINDOW_MIN_HORIZONS * bt.horizon_days:
        print(f"WARNING: train window {start}..{train_end} is {train_days} days, under "
              f"{TRAIN_WINDOW_MIN_HORIZONS} x the {bt.horizon_days}-day horizon: most train "
              "signals have no known outcome, so model multipliers will mostly stay 1.0.")
    factory = make_historical_factory(settings, start, end)
    store = open_store(settings)
    try:
        wf = walk_forward_detail(factory, settings, store, end=end)
    finally:
        store.close()
    calib = wf.calibration
    calib_path = Path(settings.paths.calibration)
    calib_path.parent.mkdir(parents=True, exist_ok=True)
    calib.save(calib_path)
    best = wf.out_of_sample[calib.dte_multiplier].result
    sensitivity = {} if args.skip_sensitivity else run_sensitivity(factory, settings, wf, end)
    validation = synthetic_vs_real(best.trades, None, _bars_fn(settings))
    report = write_backtest_report(
        Path(settings.paths.reports_dir) / BACKTEST_SUBDIR,
        {IN_SAMPLE: wf.in_sample.result, OUT_OF_SAMPLE: best}, calib, wf.scorecard,
        wf.events, validation, sensitivity, as_of=end, settings=settings)
    print(f"backtest gate: {'PASS' if calib.gate_passed else 'FAIL'}")
    for r in calib.meta.get("gate_reasons") or []:
        print(f"  - {r}")
    print(f"calibration written to {calib_path}")
    print(f"report: {report} (read it before paper trading)")
    return EXIT_OK


def cmd_report(args, settings: Settings) -> int:
    as_of = args.date or today(settings)
    store = open_store(settings)
    try:
        path = write_daily_summary(as_of, store, settings, load_calibration(settings),
                                   Path(settings.paths.reports_dir) / DAILY_SUBDIR)
    finally:
        store.close()
    print(path.read_text(encoding="utf-8"))
    print(f"summary: {path}")
    return EXIT_OK


def cmd_status(args, settings: Settings) -> int:
    """Offline: mode, kill switch, order gate and open positions from the local store."""
    allowed, reason = orders_allowed(settings, settings.paths.calibration, False)
    kill = kill_switch_active(Path(settings.paths.data_dir))
    paper = "true" if settings.secrets.alpaca_paper else "false"
    store = open_store(settings)
    try:
        positions = store.open_positions()
    finally:
        store.close()
    as_of = today(settings)
    lines = [f"Mode: {settings.trading.mode.upper()} (ALPACA_PAPER={paper})",
             f"Kill switch: {'ACTIVE' if kill else 'off'}",
             f"Buys: {'allowed' if allowed else 'BLOCKED (sells still allowed)'}: {reason}",
             f"Open positions: {len(positions)}/{settings.risk.max_positions}"]
    for p in positions:
        lines.append(f"  {p.contract.symbol} {p.ticker} x{p.qty} entry {p.entry_premium:.2f} "
                     f"on {p.entry_date} DTE {(p.contract.expiry - as_of).days} "
                     f"rolls {p.rolls} sector {p.sector}")
    print("\n".join(lines))
    return EXIT_OK


def cmd_kill(args, settings: Settings) -> int:
    """Kill switch first (blocks all new orders even if Alpaca cannot be reached), then
    cancel the bot's open orders; with --flatten, sell every open position at the limit
    price. Never consults the backtest gate."""
    data_dir = Path(settings.paths.data_dir)
    activate_kill(data_dir)
    print(f"Kill switch ACTIVE ({data_dir / 'KILL'}): all new orders are blocked until "
          "`valbot unkill`.")
    as_of = today(settings)
    store = open_store(settings)
    try:
        broker = make_broker(settings, store)  # same live gate as every order path
        broker.cancel_open()
        print("cancelled the bot's open orders")
        if not args.flatten:
            return EXIT_OK
        provider = make_live_provider(settings, store, broker)
        working = _await_cancels(settings, store, broker, provider, as_of)
        run_id = store.start_run(settings.trading.mode, "kill", False, "kill --flatten",
                                 as_of=as_of)
        sells = manage_positions(as_of, provider, store, settings, Calibration.default(),
                                 _rng(as_of), broker.account(), valuations={}, flatten=True,
                                 run_id=run_id, kill=True)
        # A same-day flatten sell reused by the dedupe that is no longer working (failed,
        # cancelled or expired) is retried as a NEW intent: a new id means a new
        # client_order_id (Alpaca rejects duplicates) and clean fill attribution.
        for i, it in enumerate(sells):
            pos = store.get_position(it.position_id)
            if it.id in working or store.intent_status(it.id) == "pending" or pos is None:
                continue
            fresh = OrderIntent(as_of, it.ticker, "sell", it.contract, pos.qty, it.limit_price,
                                it.reason, it.kind, position_id=pos.id)
            fresh.id = store.save_intent(as_of, fresh, force_new=True)
            sells[i] = fresh
        keep = {it.id for it in sells}
        for it in store.all_pending_intents():  # no second sell for the same position
            if it.id not in keep:
                store.mark_intent(it.id, "blocked")
                store.save_decision(run_id, as_of, it.ticker, "blocked",
                                    f"{KILL_REASON}: superseded by kill --flatten",
                                    {"intent_id": it.id, "kind": it.kind, "side": it.side})
        fills = execute(as_of, provider, broker, store, settings, allow_orders=True,
                        kill=True, flatten=True, open_intent_ids=working)
        for wid in sorted(working):
            w = store.get_intent(wid)
            if w is not None:
                print(f"order still working after {settings.trading.cancel_wait_seconds:g}s "
                      f"(cancel pending): {w.side} {w.contract.symbol} (intent {wid}); "
                      "its position was skipped. Re-run `valbot kill --flatten` shortly.")
        held = len(store.open_positions())
        print(f"flatten: {len(sells)} sell intent(s) for open positions; {len(fills)} fill(s) "
              f"so far; {held} position(s) still open (check `valbot status`)")
        return EXIT_OK
    finally:
        store.close()


def _await_cancels(settings: Settings, store: Store, broker: AlpacaBroker, provider,
                   as_of: date) -> set[int]:
    """After cancel_open: poll (bounded by trading.cancel_wait_seconds) until none of
    the bot's orders is still working, recording any fills seen meanwhile. Returns the
    intent ids still working at the end."""
    t = settings.trading
    polls = max(1, math.ceil(t.cancel_wait_seconds / t.cancel_poll_seconds))
    for i in range(polls + 1):
        apply_fills(broker.poll_fills(), store, as_of, {}, provider)
        working = broker.open_intent_ids()
        if not working or i == polls:
            return working
        sleep(t.cancel_poll_seconds)
    return working


def cmd_unkill(args, settings: Settings) -> int:
    clear_kill(Path(settings.paths.data_dir))
    print("Kill switch cleared: new orders are allowed again (subject to the backtest gate).")
    return EXIT_OK


# ---- parser and entry point -------------------------------------------------------

def _date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a YYYY-MM-DD date: {text!r}") from exc


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="valbot", description="Valuation-driven options bot "
                                "(paper trading by default).")
    p.add_argument("--config", type=Path, default=None,
                   help="YAML file merged over config/default.yaml")
    p.add_argument("-v", "--verbose", action="store_true", help="debug logging")
    sub = p.add_subparsers(dest="command", required=True)

    sub.add_parser("scan", help="refresh data, value, decide, save intents, daily summary "
                   "(never places orders)").set_defaults(func=cmd_scan)
    t = sub.add_parser("trade", help="execute the previous trading day's intents "
                       "(backtest gate applies)")
    t.add_argument("--force", action="store_true",
                   help="override a failed/missing backtest gate (paper mode only)")
    t.set_defaults(func=cmd_trade)
    r = sub.add_parser("run", help="scheduler: refresh, execute and scan on trading days")
    r.add_argument("--force", action="store_true",
                   help="override a failed/missing backtest gate (paper mode only)")
    r.set_defaults(func=cmd_run)
    b = sub.add_parser("backtest", help="walk-forward backtest; writes calibration.json and "
                       "the report")
    b.add_argument("--start", type=_date, default=None,
                   help="first backtest day (default backtest.start)")
    b.add_argument("--end", type=_date, default=None, help="last backtest day (default today)")
    b.add_argument("--skip-sensitivity", action="store_true",
                   help="skip the IV-multiplier sensitivity re-runs of the test window")
    b.set_defaults(func=cmd_backtest)
    rep = sub.add_parser("report", help="write and print the daily summary")
    rep.add_argument("--date", type=_date, default=None, help="YYYY-MM-DD (default today)")
    rep.set_defaults(func=cmd_report)
    sub.add_parser("status", help="mode, kill switch, gate and open positions (offline)"
                   ).set_defaults(func=cmd_status)
    k = sub.add_parser("kill", help="block all new orders and cancel the bot's open orders")
    k.add_argument("--flatten", action="store_true", help="also sell every open position")
    k.set_defaults(func=cmd_kill)
    sub.add_parser("unkill", help="clear the kill switch").set_defaults(func=cmd_unkill)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        settings = load_settings(args.config)
    except (OSError, ValueError) as exc:  # unreadable file, bad YAML value, ALPACA_PAPER typo
        print(f"error: configuration: {exc}", file=sys.stderr)
        return EXIT_ERROR
    try:
        return args.func(args, settings)
    except (LiveTradingRefused, ModeMismatch) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return EXIT_BLOCKED
    except EOFError:
        print("refused: no confirmation could be read (no terminal input); refusing live "
              "trading", file=sys.stderr)
        return EXIT_BLOCKED
    except (CliError, MissingAlpacaKeys) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
