"""SEC EDGAR client: polite (<= 10 req/s, identifying User-Agent) with an on-disk JSON cache."""
from __future__ import annotations

import json
import os
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable

import requests

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
FACTS_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

MAX_REQUESTS_PER_SECOND = 10
FACTS_MAX_AGE_DAYS = 1.0
SUBMISSIONS_MAX_AGE_DAYS = 1.0
TICKERS_MAX_AGE_DAYS = 7.0
REQUEST_TIMEOUT_S = 30
PERIODIC_FORMS = ("10-K", "10-Q", "10-K/A", "10-Q/A")


class EdgarClient:
    def __init__(self, email: str, cache_dir: Path, session=None,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        if not email:
            raise ValueError("EdgarClient needs a contact email (SEC_CONTACT_EMAIL) for its User-Agent")
        self._headers = {"User-Agent": f"valbot {email}"}
        self._cache_dir = Path(cache_dir)
        self._session = session if session is not None else requests.Session()
        self._clock = clock
        self._sleep = sleep
        self._sent: deque[float] = deque(maxlen=MAX_REQUESTS_PER_SECOND)

    # ---- public API ----

    def ticker_to_cik(self, max_age_days: float = TICKERS_MAX_AGE_DAYS) -> dict[str, int]:
        raw = self._cached("company_tickers.json", TICKERS_URL, max_age_days)
        return {str(v["ticker"]).upper(): int(v["cik_str"]) for v in raw.values()}

    def companyfacts(self, cik: int, max_age_days: float = FACTS_MAX_AGE_DAYS) -> dict:
        return self._cached(f"facts_{cik:010d}.json", FACTS_URL.format(cik=cik), max_age_days)

    def submissions(self, cik: int, max_age_days: float = SUBMISSIONS_MAX_AGE_DAYS) -> dict:
        return self._cached(f"subs_{cik:010d}.json", SUBMISSIONS_URL.format(cik=cik), max_age_days)

    def refresh_if_new_filing(self, cik: int) -> bool:
        """Re-read submissions; if a 10-K/10-Q is newer than the cached one (or nothing is
        cached), re-download companyfacts. Returns True when companyfacts was refreshed."""
        old_path = self._path(f"subs_{cik:010d}.json")
        old = latest_periodic_filing(json.loads(old_path.read_text())) if old_path.exists() else None
        new = latest_periodic_filing(self.submissions(cik, max_age_days=0))
        facts_missing = not self._path(f"facts_{cik:010d}.json").exists()
        if old is not None and new == old and not facts_missing:
            return False
        self.companyfacts(cik, max_age_days=0)
        return True

    # ---- internals ----

    def _path(self, name: str) -> Path:
        return self._cache_dir / name

    def _cached(self, name: str, url: str, max_age_days: float) -> Any:
        path = self._path(name)
        if max_age_days > 0 and path.exists():
            if time.time() - path.stat().st_mtime <= max_age_days * 86400:
                return json.loads(path.read_text())
        data = self._fetch(url)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, path)
        return data

    def _throttle(self) -> None:
        """Token bucket: block until fewer than 10 requests fall in the last second."""
        while True:
            now = self._clock()
            if len(self._sent) < MAX_REQUESTS_PER_SECOND or now - self._sent[0] >= 1.0:
                self._sent.append(now)
                return
            self._sleep(self._sent[0] + 1.0 - now)

    def _fetch(self, url: str) -> Any:
        self._throttle()
        resp = self._session.get(url, headers=self._headers, timeout=REQUEST_TIMEOUT_S)
        resp.raise_for_status()
        return resp.json()


def latest_periodic_filing(subs: dict) -> tuple[str, str] | None:
    """(filing date, accession number) of the newest 10-K/10-Q in a submissions payload."""
    recent = subs.get("filings", {}).get("recent", {})
    rows = zip(recent.get("filingDate", []), recent.get("accessionNumber", []), recent.get("form", []))
    keys = [(d, a) for d, a, f in rows if f in PERIODIC_FORMS]
    return max(keys) if keys else None
