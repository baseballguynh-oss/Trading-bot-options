import json
import os
import time

import pytest
import requests

from valbot.data.edgar import EdgarClient


class FakeClock:
    def __init__(self):
        self.now = 1000.0
        self.slept = 0.0

    def __call__(self):
        return self.now

    def sleep(self, secs):
        self.slept += secs
        self.now += secs


class FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, clock, payloads=None, status=200):
        self.clock = clock
        self.calls = []  # (time, url, headers)
        self.payloads = payloads or {}
        self.status = status

    def get(self, url, headers=None, timeout=None):
        self.calls.append((self.clock(), url, dict(headers or {})))
        return FakeResponse(self.payloads.get(url, {"url": url}), self.status)


def make_client(tmp_path, payloads=None, status=200):
    clock = FakeClock()
    session = FakeSession(clock, payloads, status)
    client = EdgarClient("a@b.c", tmp_path / "cache", session=session,
                         clock=clock, sleep=clock.sleep)
    return client, session, clock


def test_user_agent_and_rate_limit(tmp_path):
    client, session, clock = make_client(tmp_path)
    start = clock()
    for cik in range(25):  # distinct CIKs, so nothing is served from cache
        client.companyfacts(cik)
    assert len(session.calls) == 25
    assert clock() - start >= 2.0
    assert all(h["User-Agent"] == "valbot a@b.c" for _, _, h in session.calls)
    times = [t for t, _, _ in session.calls]
    # never more than 10 requests inside any rolling second
    assert all(times[i + 10] - times[i] >= 1.0 for i in range(len(times) - 10))


def test_burst_of_ten_does_not_wait(tmp_path):
    client, session, clock = make_client(tmp_path)
    for cik in range(10):
        client.companyfacts(cik)
    assert clock.slept == 0.0


def test_requires_email(tmp_path):
    with pytest.raises(ValueError):
        EdgarClient("", tmp_path)


def test_urls(tmp_path):
    client, session, _ = make_client(tmp_path)
    client.companyfacts(320193)
    client.submissions(320193)
    urls = [u for _, u, _ in session.calls]
    assert urls == [
        "https://data.sec.gov/api/xbrl/companyfacts/CIK0000320193.json",
        "https://data.sec.gov/submissions/CIK0000320193.json",
    ]


def test_ticker_to_cik(tmp_path):
    url = "https://www.sec.gov/files/company_tickers.json"
    payload = {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple"},
               "1": {"cik_str": 789019, "ticker": "msft", "title": "Microsoft"}}
    client, _, _ = make_client(tmp_path, {url: payload})
    assert client.ticker_to_cik() == {"AAPL": 320193, "MSFT": 789019}


def test_responses_are_cached_on_disk(tmp_path):
    client, session, _ = make_client(tmp_path)
    first = client.companyfacts(5)
    second = client.companyfacts(5)
    assert first == second
    assert len(session.calls) == 1
    # a fresh client (new process) reads the same cache file
    client2, session2, _ = make_client(tmp_path)
    assert client2.companyfacts(5) == first
    assert session2.calls == []


def test_cache_expires_after_max_age(tmp_path):
    client, session, _ = make_client(tmp_path)
    client.companyfacts(5)
    for f in (tmp_path / "cache").glob("*.json"):
        old = time.time() - 2 * 86400
        os.utime(f, (old, old))
    client.companyfacts(5)
    assert len(session.calls) == 2
    client.companyfacts(5, max_age_days=1000)  # explicit max age keeps stale-ok reads
    assert len(session.calls) == 2


def test_http_error_is_raised_not_swallowed(tmp_path):
    client, _, _ = make_client(tmp_path, status=404)
    with pytest.raises(requests.HTTPError):
        client.companyfacts(5)
    assert not list((tmp_path / "cache").glob("*facts*"))


def _subs(accession, filed, form="10-Q"):
    return {"sic": "3571", "filings": {"recent": {
        "accessionNumber": [accession], "filingDate": [filed], "form": [form]}}}


def test_refresh_if_new_filing(tmp_path):
    surl = "https://data.sec.gov/submissions/CIK0000000007.json"
    furl = "https://data.sec.gov/api/xbrl/companyfacts/CIK0000000007.json"
    client, session, _ = make_client(tmp_path, {surl: _subs("A1", "2024-05-01")})
    assert client.refresh_if_new_filing(7) is True  # nothing cached yet
    n = len(session.calls)
    assert client.refresh_if_new_filing(7) is False  # same latest filing
    assert [u for _, u, _ in session.calls[n:]] == [surl]  # only submissions re-read
    session.payloads[surl] = _subs("A2", "2024-08-01")
    assert client.refresh_if_new_filing(7) is True
    assert [u for _, u, _ in session.calls[n:]].count(furl) == 1


def test_refresh_ignores_non_periodic_filings(tmp_path):
    surl = "https://data.sec.gov/submissions/CIK0000000007.json"
    client, session, _ = make_client(tmp_path, {surl: _subs("A1", "2024-05-01")})
    client.refresh_if_new_filing(7)
    both = _subs("A2", "2024-06-01", form="8-K")
    for k, v in _subs("A1", "2024-05-01")["filings"]["recent"].items():
        both["filings"]["recent"][k] += v
    session.payloads[surl] = both
    assert client.refresh_if_new_filing(7) is False


def test_cache_files_are_plain_json(tmp_path):
    client, _, _ = make_client(tmp_path)
    client.companyfacts(9)
    (f,) = (tmp_path / "cache").glob("*.json")
    assert json.loads(f.read_text())["url"].endswith("CIK0000000009.json")
