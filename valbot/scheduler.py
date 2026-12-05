"""Daily scheduler (spec §14) and Alpaca trading-calendar helpers.

Three jobs, Mon-Fri in the configured timezone (America/New_York): refresh data,
execute the prior evening's intents, and scan + decide + daily summary. Each job first
asks the trading calendar whether the market is open today and returns if it is not
(or if the calendar cannot be read: fail closed).

Jobs run on the scheduler's own thread (DebugExecutor), one after another: the jobs
share one SQLite connection, which is bound to the thread that opened it, and the
daily steps are meant to be sequential anyway."""
from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from alpaca.trading.requests import GetCalendarRequest
from apscheduler.executors.debug import DebugExecutor
from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger

from valbot.config import Settings

log = logging.getLogger(__name__)

JOB_TIMES = (("refresh", "refresh_time"), ("execute", "execute_time"), ("scan", "scan_time"))
WEEKDAYS = "mon-fri"
CALENDAR_LOOKBACK_DAYS = 14   # covers any run of holidays before a trading day
MISFIRE_GRACE_S = 30 * 60     # a job delayed by a busy machine still runs within 30 min


# ---- trading calendar (via the gated Alpaca trading client) --------------------

def market_days(client, start: date, end: date) -> list[date]:
    """Trading days in [start, end] from the Alpaca calendar."""
    return sorted(c.date for c in client.get_calendar(GetCalendarRequest(start=start, end=end)))


def is_trading_day(client, day: date) -> bool:
    return day in market_days(client, day, day)


def previous_trading_day(client, day: date) -> date | None:
    """The last trading day before `day`, or None when `day` itself is not a trading day
    (nothing is executed on a closed day)."""
    days = market_days(client, day - timedelta(days=CALENDAR_LOOKBACK_DAYS), day)
    if day not in days:
        return None
    earlier = [d for d in days if d < day]
    return earlier[-1] if earlier else None


# ---- scheduler -------------------------------------------------------------------

def _hour_minute(hhmm: str) -> tuple[int, int]:
    hour, minute = hhmm.split(":")
    return int(hour), int(minute)


def _guarded(name: str, job: Callable[[], object], tz: ZoneInfo,
             is_trading_day_fn: Callable[[date], bool] | None) -> Callable[[], None]:
    def run() -> None:
        today = datetime.now(tz).date()
        if is_trading_day_fn is not None:
            try:
                open_today = is_trading_day_fn(today)
            except Exception:  # fail closed: no calendar, no job
                log.exception("%s: trading calendar unavailable on %s; job skipped", name, today)
                return
            if not open_today:
                log.info("%s: market closed on %s; job skipped", name, today)
                return
        log.info("%s: starting for %s", name, today)
        job()
    return run


def build_scheduler(settings: Settings, jobs: Mapping[str, Callable[[], object]], *,
                    is_trading_day: Callable[[date], bool] | None = None) -> BlockingScheduler:
    """Register the refresh, execute and scan jobs at the configured times (Mon-Fri, in
    trading.timezone). `is_trading_day(today)` gates every job; the CLI always passes the
    Alpaca calendar check."""
    tz = ZoneInfo(settings.trading.timezone)
    sched = BlockingScheduler(timezone=tz, executors={"default": DebugExecutor()},
                              job_defaults={"coalesce": True, "max_instances": 1,
                                            "misfire_grace_time": MISFIRE_GRACE_S})
    for name, attr in JOB_TIMES:
        hour, minute = _hour_minute(getattr(settings.trading, attr))
        sched.add_job(_guarded(name, jobs[name], tz, is_trading_day),
                      CronTrigger(day_of_week=WEEKDAYS, hour=hour, minute=minute, timezone=tz),
                      id=name, name=name)
    return sched
