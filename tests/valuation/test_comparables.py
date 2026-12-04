from dataclasses import replace

import pytest

from tests.factories import make_acme
from valbot.valuation.comparables import MULTIPLES, PeerTable, comparables_values, company_multiples

MEDIANS = {"pe": 14, "fwd_pe": 12, "ev_ebitda": 8, "ps": 1.5, "pb": 2.0, "peg": 1.5}


def _peer(i, industry="Machinery", sector="Industrials", pe=10.0):
    return make_acme(ticker=f"P{i}", industry=industry, sector=sector, price=pe * 1.0, ttm_eps=1.0)


def test_multiples_names():
    assert MULTIPLES == ("pe", "fwd_pe", "ev_ebitda", "ps", "pb", "peg")


def test_company_multiples_acme(acme):
    m = company_multiples(acme)
    assert m["pe"] == pytest.approx(12 / 1.11)
    assert m["fwd_pe"] == pytest.approx(10.0)
    assert m["ev_ebitda"] == pytest.approx(1400 / 200)
    assert m["ps"] == pytest.approx(1200 / 1130)
    assert m["pb"] == pytest.approx(12 / 8.0)
    assert m["peg"] is not None


def test_comps_acme(acme):
    res = {r.model: r for r in comparables_values(acme, MEDIANS, "industry:Machinery (7 peers)")}
    assert set(res) == {"comps_" + m for m in MULTIPLES}
    assert all(r.family == "comps" for r in res.values())
    assert res["comps_pe"].value == pytest.approx(15.54, rel=1e-5)
    assert res["comps_fwd_pe"].value == pytest.approx(14.40, rel=1e-5)
    assert res["comps_ev_ebitda"].value == pytest.approx(14.00, rel=1e-5)
    assert res["comps_ps"].value == pytest.approx(16.95, rel=1e-5)
    assert res["comps_pb"].value == pytest.approx(16.00, rel=1e-5)
    assert res["comps_peg"].value == pytest.approx(12.05598, rel=1e-5)


def test_comps_na_when_negative_eps():
    snap = make_acme(ttm_eps=-1.0)
    res = {r.model: r for r in comparables_values(snap, MEDIANS, "industry:Machinery (7 peers)")}
    assert res["comps_pe"].value is None and res["comps_pe"].reason
    assert res["comps_peg"].value is None and res["comps_peg"].reason
    assert res["comps_pb"].value is not None


def test_comps_na_when_median_missing(acme):
    meds = dict(MEDIANS, pb=None)
    res = {r.model: r for r in comparables_values(acme, meds, "sector:Industrials (fallback)")}
    assert res["comps_pb"].value is None
    assert "sector:Industrials" in res["comps_pb"].reason


def test_comps_empty_snapshot_all_na(empty_snap):
    res = comparables_values(empty_snap, MEDIANS, "g")
    assert len(res) == 6 and all(r.value is None and r.reason for r in res)


def test_peer_group_uses_industry_when_enough(cfg):
    snaps = [make_acme()] + [_peer(i) for i in range(5)]
    meds, group = PeerTable.from_snapshots(snaps, cfg).medians_for(snaps[0])
    assert group.startswith("industry:Machinery") and "5 peers" in group


def test_peer_group_falls_back_to_sector(cfg):
    snaps = [make_acme()]
    snaps += [_peer(i) for i in range(3)]
    snaps += [_peer(10 + i, industry="Other") for i in range(10)]
    _, group = PeerTable.from_snapshots(snaps, cfg).medians_for(snaps[0])
    assert group.startswith("sector:")


def test_peer_median_excludes_self_and_negatives(cfg):
    pes = [10.0, 12.0, 14.0, 20.0, 100.0]
    peers = [_peer(i, pe=p) for i, p in enumerate(pes)]
    peers.append(replace(_peer(9), ttm_eps=-1.0))
    me = make_acme(price=1000.0)  # would distort the median if included
    meds, group = PeerTable.from_snapshots([me] + peers, cfg).medians_for(me)
    # positives 10,12,14,20,100 -> 1st/99th pct trim drops 10 and 100 -> median(12,14,20)=14
    assert meds["pe"] == pytest.approx(14.0)
    assert "6 peers" in group


def test_no_valid_peers_gives_none(cfg):
    me = make_acme()
    meds, _ = PeerTable.from_snapshots([me], cfg).medians_for(me)
    assert all(v is None for v in meds.values())
