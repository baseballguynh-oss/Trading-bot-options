"""CLI and scheduler, offline: Alpaca's TradingClient is mocked, the data provider is
the in-memory FakeProvider, and every path (db, reports, calibration) is under tmp."""
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from zoneinfo import ZoneInfo

import pandas as pd
import pytest
import yaml
from alpaca.trading.enums import OrderSide, QueryOrderStatus

from tests.fakes import FakeProvider
from valbot import cli
from valbot.broker import alpaca_broker as ab
from valbot.config import load_settings
from valbot.exits import OpenPosition
from valbot.options.chain import OptionContract
from valbot.orders import OrderIntent
from valbot.risk import LIVE_PHRASE, activate_kill, kill_switch_active
from valbot.scheduler import build_scheduler
from valbot.store import Store
from valbot.strategy import Calibration

AS_OF = date(2025, 3, 3)    # a Monday
PREV = date(2025, 2, 28)    # the trading day before
EXPIRY = date(2025, 9, 19)
ENV = {"ALPACA_API_KEY": "k-test", "ALPACA_SECRET_KEY": "s-test", "ALPACA_PAPER": "true",
       "SEC_CONTACT_EMAIL": "ops@example.com"}


# ---- fixtures -----------------------------------------------------------------

class Paths:
    def __init__(self, root: Path, mode: str = "paper"):
        self.mode = mode
        self.data = root / "data"
        self.db = self.data / "valbot.sqlite"
        self.reports = root / "reports"
        self.calib = root / "calibration.json"
        self.config = root / f"config-{mode}.yaml"
        self.config.write_text(yaml.safe_dump({
            "paths": {"data_dir": str(self.data), "db": str(self.db),
                      "reports_dir": str(self.reports), "calibration": str(self.calib)},
            "options": {"mc_paths": 500},
            "trading": {"mode": mode}}))

    def store(self) -> Store:
        self.data.mkdir(parents=True, exist_ok=True)
        return Store(self.db, mode=self.mode)

    def calibration(self, passed: bool) -> None:
        Calibration({}, {}, 1.75, passed, {"gate_reasons": ["too few trades"]}).save(self.calib)


@pytest.fixture
def env(monkeypatch):
    for k, v in ENV.items():
        monkeypatch.setenv(k, v)


@pytest.fixture
def paths(tmp_path, env):
    return Paths(tmp_path)


@pytest.fixture
def live_paths(tmp_path, env, monkeypatch):
    monkeypatch.setenv("ALPACA_PAPER", "false")
    return Paths(tmp_path, mode="live")


@pytest.fixture
def client(monkeypatch):
    """The mocked TradingClient: `client.cls` is the class, `client.inst` the instance."""
    inst = mock.MagicMock(name="TradingClient()")
    inst.get_account.return_value = SimpleNamespace(equity="100000", cash="100000",
                                                    last_equity="100000")
    inst.get_orders.return_value = []
    inst.get_calendar.return_value = [SimpleNamespace(date=PREV), SimpleNamespace(date=AS_OF)]
    inst.submit_order.side_effect = lambda req: SimpleNamespace(id=f"o-{req.client_order_id}")
    cls = mock.MagicMock(name="TradingClient", return_value=inst)
    monkeypatch.setattr(ab, "TradingClient", cls)
    return SimpleNamespace(cls=cls, inst=inst)


def never_prompted(_text):
    raise AssertionError("must not prompt")


@pytest.fixture
def fake(monkeypatch):
    """FakeProvider for every command; fixed clock; no network refresh; no prompts."""
    provider = FakeProvider(AS_OF, load_settings(env={}).backtest)
    built = []

    def make_live_provider(settings, store, broker=None):
        built.append(broker)
        return provider

    monkeypatch.setattr(cli, "make_live_provider", make_live_provider)
    monkeypatch.setattr(cli, "today", lambda settings: AS_OF)
    monkeypatch.setattr(cli, "refresh_data", lambda settings, as_of: 0)
    monkeypatch.setattr(cli, "prompt", never_prompted)
    provider.sleeps = []
    monkeypatch.setattr(cli, "sleep", provider.sleeps.append, raising=False)
    provider.built_with = built
    return provider


def run(paths, *args) -> int:
    return cli.main(["--config", str(paths.config), *args])


def seed_intent(paths, as_of=PREV, side="buy", ticker="CHEAP", kind="entry",
                position_id=None, qty=2, status=None) -> int:
    store = paths.store()
    try:
        c = OptionContract(ticker, EXPIRY, 90.0)
        iid = store.save_intent(as_of, OrderIntent(as_of, ticker, side, c, qty, 5.0, "seeded",
                                                   kind, position_id=position_id))
        if status is not None:
            store.mark_intent(iid, status, f"o{iid}")
        return iid
    finally:
        store.close()


def seed_position(paths, ticker, strike=90.0, qty=3) -> int:
    store = paths.store()
    try:
        return store.open_position(OpenPosition(
            None, ticker, "Industrials", OptionContract(ticker, EXPIRY, strike), qty, 5.0, 80.0,
            date(2024, 9, 3), date(2024, 9, 3), 0))
    finally:
        store.close()


def intent_status(paths, intent_id) -> str:
    store = paths.store()
    try:
        return store.conn.execute("SELECT status FROM intents WHERE id=?",
                                  (intent_id,)).fetchone()["status"]
    finally:
        store.close()


def submitted(client):
    return [c.args[0] for c in client.inst.submit_order.call_args_list]


def output(capsys) -> str:
    got = capsys.readouterr()
    return got.out + got.err


# ---- trade --------------------------------------------------------------------

def test_cli_trade_blocked_without_calibration(paths, client, fake, capsys):
    iid = seed_intent(paths)
    assert run(paths, "trade") == 2
    assert "backtest gate" in output(capsys)
    client.inst.submit_order.assert_not_called()
    assert intent_status(paths, iid) == "blocked"


def test_cli_trade_force_records_run(paths, client, fake):
    seed_intent(paths)
    assert run(paths, "trade", "--force") == 0
    store = paths.store()
    runs = store.runs_for(AS_OF)
    store.close()
    trade_runs = runs[runs.kind == "trade"]
    assert list(trade_runs.forced) == [1]
    assert len(submitted(client)) == 1


def test_cli_trade_executes_only_prior_trading_day_intents(paths, client, fake):
    paths.calibration(passed=True)
    prev = seed_intent(paths, as_of=PREV, ticker="CHEAP")
    today = seed_intent(paths, as_of=AS_OF, ticker="P")
    stale = seed_intent(paths, as_of=date(2025, 2, 20), ticker="Q")
    assert run(paths, "trade") == 0
    reqs = submitted(client)
    assert [r.symbol for r in reqs] == [OptionContract("CHEAP", EXPIRY, 90.0).symbol]
    assert reqs[0].client_order_id.startswith("valbot-")
    assert intent_status(paths, prev) == "submitted"
    assert intent_status(paths, today) == "pending"
    assert intent_status(paths, stale) == "pending"
    # the broker's trading client was handed to the provider (one client per process)
    assert fake.built_with[0].client is client.inst


def test_cli_trade_kill_switch_blocks_all_orders(paths, client, fake):
    paths.calibration(passed=True)
    iid = seed_intent(paths)
    activate_kill(paths.data)
    assert run(paths, "trade") == 0
    client.inst.submit_order.assert_not_called()
    assert intent_status(paths, iid) == "blocked"


def test_cli_trade_market_closed_places_nothing(paths, client, fake, capsys):
    paths.calibration(passed=True)
    iid = seed_intent(paths)
    client.inst.get_calendar.return_value = [SimpleNamespace(date=PREV)]
    assert run(paths, "trade") == 0
    assert "market closed" in output(capsys)
    client.inst.submit_order.assert_not_called()
    assert intent_status(paths, iid) == "pending"


def test_cli_trade_force_refused_in_live_mode(live_paths, client, fake, capsys):
    assert run(live_paths, "trade", "--force") == 2
    assert "cannot force in live mode" in output(capsys)
    client.cls.assert_not_called()


def test_cli_live_trade_confirms_once_and_shares_the_client(live_paths, client, fake,
                                                            monkeypatch):
    live_paths.calibration(passed=True)
    seed_intent(live_paths)
    prompts = []
    monkeypatch.setattr(cli, "prompt", lambda text: prompts.append(text) or LIVE_PHRASE)
    assert run(live_paths, "trade") == 0
    assert len(prompts) == 1
    client.cls.assert_called_once_with("k-test", "s-test", paper=False)
    assert fake.built_with[0].client is client.inst
    assert len(submitted(client)) == 1


def test_cli_live_refused_without_phrase(live_paths, client, fake, monkeypatch, capsys):
    live_paths.calibration(passed=True)
    monkeypatch.setattr(cli, "prompt", lambda text: "yes")
    assert run(live_paths, "trade") == 2
    assert "refusing" in output(capsys)
    client.cls.assert_not_called()


def test_make_live_provider_uses_the_broker_client(paths):
    settings = load_settings(paths.config)
    store = paths.store()
    broker = SimpleNamespace(client=object())
    provider = cli.make_live_provider(settings, store, broker)
    store.close()
    assert provider._trading is broker.client


# ---- scan ---------------------------------------------------------------------

def test_cli_scan_never_submits_orders(paths, client, fake, capsys):
    assert run(paths, "scan") == 0  # no calibration: scanning still works
    client.inst.submit_order.assert_not_called()
    store = paths.store()
    pending = store.pending_intents(AS_OF)
    runs = store.runs_for(AS_OF)
    store.close()
    assert [(i.ticker, i.side) for i in pending] == [("CHEAP", "buy")]
    assert list(runs.kind) == ["scan"]
    summary = paths.reports / "daily" / f"{AS_OF}.md"
    assert summary.exists()
    assert f"Daily summary {AS_OF}" in output(capsys)


def test_cli_scan_with_kill_creates_no_entries(paths, client, fake):
    activate_kill(paths.data)
    assert run(paths, "scan") == 0
    store = paths.store()
    pending = store.pending_intents(AS_OF)
    store.close()
    assert pending == []
    client.inst.submit_order.assert_not_called()


def test_cli_scan_needs_sec_contact_email(paths, client, fake, monkeypatch, capsys):
    monkeypatch.setenv("SEC_CONTACT_EMAIL", "")
    assert run(paths, "scan") == 1
    assert "SEC_CONTACT_EMAIL" in output(capsys)
    client.cls.assert_not_called()


# ---- kill / unkill / status / report -------------------------------------------

def test_cli_kill_creates_file_and_cancels(paths, client, fake):
    client.inst.get_orders.return_value = [
        SimpleNamespace(id="o1", client_order_id="valbot-20250303-1", filled_qty="0",
                        filled_avg_price=None),
        SimpleNamespace(id="o2", client_order_id="my-own-order", filled_qty="0",
                        filled_avg_price=None)]
    assert run(paths, "kill") == 0  # no calibration file: kill still works
    assert kill_switch_active(paths.data)
    client.inst.cancel_order_by_id.assert_called_once_with("o1")
    client.inst.submit_order.assert_not_called()


def test_cli_kill_flatten_sells_every_position_despite_failed_gate(paths, client, fake):
    paths.calibration(passed=False)
    p1 = seed_position(paths, "CHEAP", qty=3)
    seed_position(paths, "T", strike=125.0, qty=2)
    buy = seed_intent(paths, as_of=PREV, ticker="P")
    old_sell = seed_intent(paths, as_of=AS_OF, ticker="CHEAP", side="sell", kind="roll_out",
                           position_id=p1)
    assert run(paths, "kill", "--flatten") == 0
    assert kill_switch_active(paths.data)
    reqs = submitted(client)
    assert sorted((r.symbol, r.qty) for r in reqs) == sorted([
        (OptionContract("CHEAP", EXPIRY, 90.0).symbol, 3),
        (OptionContract("T", EXPIRY, 125.0).symbol, 2)])
    assert all(r.side == OrderSide.SELL and r.limit_price > 0 for r in reqs)
    assert intent_status(paths, buy) == "blocked"
    assert intent_status(paths, old_sell) == "blocked"  # superseded: no double sell


def test_cli_kill_in_live_mode_goes_through_the_gate(live_paths, client, fake, monkeypatch):
    monkeypatch.setattr(cli, "prompt", lambda text: "no")
    assert run(live_paths, "kill", "--flatten") == 2
    assert kill_switch_active(live_paths.data)  # new orders blocked even so
    client.cls.assert_not_called()


def test_cli_unkill_clears_the_switch(paths, client, fake):
    activate_kill(paths.data)
    assert run(paths, "unkill") == 0
    assert not kill_switch_active(paths.data)


def test_cli_status_is_offline(paths, client, fake, capsys):
    seed_position(paths, "CHEAP")
    activate_kill(paths.data)
    assert run(paths, "status") == 0
    out = output(capsys)
    assert "PAPER" in out and "Kill switch: ACTIVE" in out and "backtest gate" in out
    assert OptionContract("CHEAP", EXPIRY, 90.0).symbol in out
    client.cls.assert_not_called()


def test_cli_report_writes_and_prints(paths, client, fake, capsys):
    assert run(paths, "report", "--date", "2025-02-28") == 0
    assert (paths.reports / "daily" / "2025-02-28.md").exists()
    assert "Daily summary 2025-02-28" in output(capsys)
    client.cls.assert_not_called()


# ---- backtest -----------------------------------------------------------------

@pytest.fixture
def backtest_fakes(monkeypatch):
    calls = {}
    oos = SimpleNamespace(metrics={"n_trades": 40}, trades=pd.DataFrame())
    ins = SimpleNamespace(metrics={"n_trades": 50}, trades=pd.DataFrame())
    meta = {"test": {"start": "2019-01-01"}, "pass1_multipliers": {"dcf": 1.2},
            "pass1_kappa": {}, "gate_reasons": []}
    wf = SimpleNamespace(calibration=Calibration({"dcf": 1.1}, {}, 1.75, True, meta),
                         in_sample=SimpleNamespace(result=ins),
                         out_of_sample={1.5: SimpleNamespace(result=oos),
                                        1.75: SimpleNamespace(result=oos)},
                         events=pd.DataFrame(), scorecard=pd.DataFrame())

    def factory(iv_multiplier=None):
        return SimpleNamespace(iv_multiplier=iv_multiplier)

    def make_factory(settings, start, end):
        calls["factory"] = (start, end)
        return factory

    def walk(provider_factory, settings, store, end=None, **kw):
        calls["walk_end"] = end
        return wf

    def backtest(provider, settings, calib, start, end, store, seed=42):
        calls.setdefault("sensitivity", []).append((provider.iv_multiplier, start, end))
        return SimpleNamespace(metrics={"n_trades": 7})

    def report(out_dir, results, calib, scorecard, events, validation, sensitivity,
               as_of=None, settings=None):
        calls["report"] = dict(results=results, sensitivity=sensitivity, as_of=as_of,
                               settings=settings, validation=validation)
        return Path(out_dir) / "report.md"

    monkeypatch.setattr(cli, "make_historical_factory", make_factory)
    monkeypatch.setattr(cli, "walk_forward_detail", walk)
    monkeypatch.setattr(cli, "run_backtest", backtest)
    monkeypatch.setattr(cli, "write_backtest_report", report)
    monkeypatch.setattr(cli, "make_alpaca_bars_fn", lambda secrets: None)
    return calls


def test_cli_backtest_saves_calibration_and_report(paths, client, fake, backtest_fakes):
    assert run(paths, "backtest", "--end", "2025-03-01") == 0
    calls = backtest_fakes
    assert calls["walk_end"] == date(2025, 3, 1)
    calib = Calibration.load(paths.calib)
    assert calib.gate_passed and calib.multipliers == {"dcf": 1.1}
    rep = calls["report"]
    assert set(rep["results"]) == {"in_sample", "out_of_sample"}
    assert rep["results"]["out_of_sample"].metrics == {"n_trades": 40}
    assert rep["settings"] is not None and rep["as_of"] == date(2025, 3, 1)
    assert set(rep["sensitivity"]) == {0.9, 1.1, 1.3}
    assert sorted(m for m, *_ in calls["sensitivity"]) == [0.9, 1.3]
    assert all(s == date(2019, 1, 1) and e == date(2025, 3, 1)
               for _, s, e in calls["sensitivity"])
    client.cls.assert_not_called()


def test_cli_backtest_skip_sensitivity_and_short_train_warning(paths, client, fake,
                                                               backtest_fakes, capsys):
    assert run(paths, "backtest", "--start", "2018-01-01", "--end", "2025-03-01",
               "--skip-sensitivity") == 0
    assert "sensitivity" not in backtest_fakes
    assert backtest_fakes["report"]["sensitivity"] == {}
    assert "WARNING" in output(capsys)


# ---- scheduler and run ---------------------------------------------------------

def _fields(trigger) -> dict:
    return {f.name: str(f) for f in trigger.fields}


def test_scheduler_jobs_registered():
    settings = load_settings(env={})
    jobs = {"refresh": mock.Mock(), "execute": mock.Mock(), "scan": mock.Mock()}
    sched = build_scheduler(settings, jobs, is_trading_day=lambda d: True)
    got = {j.id: j for j in sched.get_jobs()}
    assert set(got) == {"refresh", "execute", "scan"}
    t = settings.trading
    for name, hhmm in (("refresh", t.refresh_time), ("execute", t.execute_time),
                       ("scan", t.scan_time)):
        f = _fields(got[name].trigger)
        hour, minute = hhmm.split(":")
        assert (f["hour"], f["minute"], f["day_of_week"]) == (str(int(hour)), str(int(minute)),
                                                             "mon-fri")
        assert str(got[name].trigger.timezone) == "America/New_York"
    assert str(sched.timezone) == str(ZoneInfo(t.timezone))


def test_scheduler_job_skips_closed_market():
    settings = load_settings(env={})
    open_days = {"answer": False}
    jobs = {"refresh": mock.Mock(), "execute": mock.Mock(), "scan": mock.Mock()}
    sched = build_scheduler(settings, jobs, is_trading_day=lambda d: open_days["answer"])
    execute = sched.get_job("execute").func
    execute()
    jobs["execute"].assert_not_called()
    open_days["answer"] = True
    execute()
    jobs["execute"].assert_called_once()


def test_scheduler_job_skips_when_calendar_fails():
    settings = load_settings(env={})
    jobs = {"refresh": mock.Mock(), "execute": mock.Mock(), "scan": mock.Mock()}

    def broken(_day):
        raise RuntimeError("calendar down")

    sched = build_scheduler(settings, jobs, is_trading_day=broken)
    sched.get_job("execute").func()
    jobs["execute"].assert_not_called()


def test_cli_run_live_confirms_once_before_scheduler_starts(live_paths, client, fake,
                                                           monkeypatch):
    prompts = []
    monkeypatch.setattr(cli, "prompt", lambda text: prompts.append(text) or LIVE_PHRASE)
    seen = {}

    def fake_build(settings, jobs, is_trading_day=None):
        sched = mock.Mock()
        sched.start.side_effect = lambda: seen.update(prompts_at_start=len(prompts),
                                                      jobs=set(jobs))
        return sched

    monkeypatch.setattr(cli, "build_scheduler", fake_build)
    assert run(live_paths, "run") == 0
    assert seen == {"prompts_at_start": 1, "jobs": {"refresh", "execute", "scan"}}
    client.cls.assert_called_once_with("k-test", "s-test", paper=False)


def test_cli_run_force_refused_in_live_mode(live_paths, client, fake, monkeypatch):
    monkeypatch.setattr(cli, "build_scheduler", mock.Mock())
    assert run(live_paths, "run", "--force") == 2
    cli.build_scheduler.assert_not_called()
    client.cls.assert_not_called()


def test_cli_run_jobs_execute_and_scan(paths, client, fake, monkeypatch):
    """The scheduled execute job trades prior-day intents; the scan job never orders."""
    paths.calibration(passed=True)
    seed_intent(paths)
    seen = {}

    def fake_build(settings, jobs, is_trading_day=None):
        def start():
            seen["open"] = is_trading_day(AS_OF)
            jobs["execute"]()
            seen["after_execute"] = len(submitted(client))
            jobs["scan"]()
            seen["after_scan"] = len(submitted(client))
        return mock.Mock(start=start)

    monkeypatch.setattr(cli, "build_scheduler", fake_build)
    assert run(paths, "run") == 0
    assert seen == {"open": True, "after_execute": 1, "after_scan": 1}
    store = paths.store()
    kinds = list(store.runs_for(AS_OF).kind)
    pending = store.pending_intents(AS_OF)
    store.close()
    assert kinds == ["trade", "scan"]
    assert [(i.ticker, i.side) for i in pending] == [("CHEAP", "buy")]


def test_cli_bad_alpaca_paper_value_is_a_config_error(paths, client, fake, monkeypatch, capsys):
    monkeypatch.setenv("ALPACA_PAPER", "flase")
    assert run(paths, "trade") == 1
    assert "ALPACA_PAPER" in output(capsys)
    client.cls.assert_not_called()


# ---- sell reconciliation and re-flatten (ruling R18) ------------------------------

class Orders:
    """Alpaca orders by query: `open` for status=OPEN, `all` for status=ALL."""

    def __init__(self, client):
        self.open, self.all = [], []
        client.inst.get_orders.side_effect = self

    def __call__(self, req):
        return list(self.open if req.status == QueryOrderStatus.OPEN else self.all)


def order(iid, as_of=AS_OF, filled=0, avg=None):
    return SimpleNamespace(id=f"o{iid}", client_order_id=f"valbot-{as_of:%Y%m%d}-{iid}",
                           filled_qty=str(filled), filled_avg_price=None if avg is None else str(avg))


def position_open(paths, pid) -> bool:
    store = paths.store()
    try:
        return any(p.id == pid for p in store.open_positions())
    finally:
        store.close()


def test_cli_second_flatten_same_day_resubmits(paths, client, fake):
    seed_position(paths, "CHEAP", qty=3)
    client.inst.submit_order.side_effect = RuntimeError("rejected")
    assert run(paths, "kill", "--flatten") == 0
    client.inst.submit_order.side_effect = lambda req: SimpleNamespace(id=f"o-{req.client_order_id}")
    client.inst.submit_order.reset_mock()
    assert run(paths, "kill", "--flatten") == 0
    reqs = submitted(client)
    assert [(r.symbol, r.qty, r.side) for r in reqs] == [
        (OptionContract("CHEAP", EXPIRY, 90.0).symbol, 3, OrderSide.SELL)]


def test_cli_trade_skips_sell_when_earlier_sell_already_filled(paths, client, fake):
    paths.calibration(passed=True)
    orders = Orders(client)
    pid = seed_position(paths, "CHEAP", qty=3)
    old_day = date(2025, 2, 27)
    old = seed_intent(paths, as_of=old_day, side="sell", kind="exit", position_id=pid, qty=3,
                      status="submitted")
    new = seed_intent(paths, as_of=PREV, side="sell", kind="exit", position_id=pid, qty=3)
    orders.all = [order(old, as_of=old_day, filled=3, avg=6.0)]  # filled after the scan
    assert run(paths, "trade") == 0
    client.inst.submit_order.assert_not_called()
    assert not position_open(paths, pid)
    assert intent_status(paths, new) == "cancelled"


def test_cli_flatten_waits_for_cancel_and_applies_the_fill(paths, client, fake, monkeypatch):
    orders = Orders(client)
    pid = seed_position(paths, "CHEAP", qty=3)
    x = seed_intent(paths, as_of=AS_OF, side="sell", kind="roll_out", position_id=pid, qty=3,
                    status="submitted")
    orders.open, orders.all = [order(x)], [order(x)]

    def sleep(seconds):
        fake.sleeps.append(seconds)
        orders.open, orders.all = [], [order(x, filled=3, avg=6.0)]  # the cancel lost the race

    monkeypatch.setattr(cli, "sleep", sleep, raising=False)
    assert run(paths, "kill", "--flatten") == 0
    client.inst.cancel_order_by_id.assert_called_once_with(f"o{x}")
    assert len(fake.sleeps) == 1
    assert not position_open(paths, pid)
    client.inst.submit_order.assert_not_called()


def test_cli_flatten_skips_and_reports_position_with_order_still_working(paths, client, fake,
                                                                         capsys):
    orders = Orders(client)
    p1 = seed_position(paths, "CHEAP", qty=3)
    seed_position(paths, "T", strike=125.0, qty=2)
    x = seed_intent(paths, as_of=AS_OF, side="sell", kind="roll_out", position_id=p1, qty=3,
                    status="submitted")
    orders.open, orders.all = [order(x)], [order(x)]  # never cancels
    assert run(paths, "kill", "--flatten") == 0
    settings = load_settings(paths.config)
    assert 0 < sum(fake.sleeps) <= settings.trading.cancel_wait_seconds
    reqs = submitted(client)
    assert [(r.symbol, r.qty) for r in reqs] == [(OptionContract("T", EXPIRY, 125.0).symbol, 2)]
    out = output(capsys)
    assert "still working" in out and OptionContract("CHEAP", EXPIRY, 90.0).symbol in out
    assert position_open(paths, p1)


def test_cli_trade_hints_when_only_todays_intents_are_pending(paths, client, fake, capsys):
    paths.calibration(passed=True)
    seed_intent(paths, as_of=AS_OF)
    assert run(paths, "trade") == 0
    client.inst.submit_order.assert_not_called()
    assert "dated today" in output(capsys)


def test_cli_reflatten_after_accepted_unfilled_order_uses_a_new_client_id(paths, client,
                                                                          fake):
    """First flatten: Alpaca accepts the sell, it does not fill, the kill cancels it.
    The retry must be a new intent (new client_order_id: Alpaca rejects duplicates) and
    its fill must be attributed to the new intent."""
    orders = Orders(client)
    pid = seed_position(paths, "CHEAP", qty=3)
    seen = []

    def accept_unfilled(req):
        if req.client_order_id in seen:
            raise RuntimeError("422 client_order_id must be unique")
        seen.append(req.client_order_id)
        return SimpleNamespace(id=f"o-{req.client_order_id}")

    client.inst.submit_order.side_effect = accept_unfilled
    assert run(paths, "kill", "--flatten") == 0
    assert len(seen) == 1
    first_iid = int(seen[0].rsplit("-", 1)[-1])

    def accept_and_fill(req):
        accept_unfilled(req)
        orders.all = [SimpleNamespace(id=f"o-{req.client_order_id}",
                                      client_order_id=req.client_order_id, filled_qty="3",
                                      filled_avg_price="6.0")]
        return SimpleNamespace(id=f"o-{req.client_order_id}")

    client.inst.submit_order.reset_mock()
    client.inst.submit_order.side_effect = accept_and_fill
    assert run(paths, "kill", "--flatten") == 0
    reqs = submitted(client)
    assert len(reqs) == 1 and reqs[0].client_order_id != seen[0]
    assert reqs[0].side == OrderSide.SELL and reqs[0].qty == 3
    new_iid = int(reqs[0].client_order_id.rsplit("-", 1)[-1])
    store = paths.store()
    try:
        assert store.filled_qty(new_iid) == 3 and store.filled_qty(first_iid) == 0
        assert store.intent_status(first_iid) == "cancelled"
        assert store.intent_status(new_iid) == "filled"
    finally:
        store.close()
    assert not position_open(paths, pid)


# ---- trading mode stored in the database (final review I4) -----------------------

@pytest.mark.parametrize("command", [["trade"], ["scan"], ["kill"], ["run"]])
def test_cli_refuses_when_stored_mode_differs(tmp_path, env, client, fake, monkeypatch,
                                              capsys, command):
    paper = Paths(tmp_path)
    seed_position(paper, "CHEAP")  # an open PAPER position
    monkeypatch.setenv("ALPACA_PAPER", "false")
    live = Paths(tmp_path, mode="live")
    live.calibration(passed=True)
    monkeypatch.setattr(cli, "build_scheduler", mock.Mock())
    assert run(live, *command) == 2
    out = output(capsys)
    assert "paper" in out and "live" in out and "mode" in out
    client.cls.assert_not_called()  # refused before any client (and before the phrase)
    client.inst.submit_order.assert_not_called()


def test_cli_mode_check_counts_pending_intents(tmp_path, env, client, fake, capsys):
    live = Paths(tmp_path, mode="live")
    seed_intent(live)  # a pending LIVE intent
    paper = Paths(tmp_path)
    assert run(paper, "trade", "--force") == 2
    assert "live" in output(capsys)
    client.inst.submit_order.assert_not_called()


def test_cli_trade_failed_gate_still_sells(paths, client, fake, capsys):
    paths.calibration(passed=False)
    pid = seed_position(paths, "CHEAP", qty=3)
    sell = seed_intent(paths, side="sell", kind="exit", position_id=pid, qty=3)
    buy = seed_intent(paths, ticker="P")
    assert run(paths, "trade") == 2  # buys were blocked
    reqs = submitted(client)
    assert [(r.side, r.qty) for r in reqs] == [(OrderSide.SELL, 3)]
    assert intent_status(paths, sell) == "submitted"
    assert intent_status(paths, buy) == "blocked"
    assert "sells still execute" in output(capsys)
