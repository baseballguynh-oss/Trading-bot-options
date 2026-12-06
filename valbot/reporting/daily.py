"""Daily summary report (spec: daily summary). Reads only the store; writes Markdown."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pandas as pd

from valbot.risk import kill_switch_active
from valbot.store import Store

TOP_SKIPS = 10
CONTRACT_MULTIPLIER = 100


def _details(raw) -> dict:
    try:
        d = json.loads(raw) if isinstance(raw, str) else {}
    except json.JSONDecodeError:
        return {}
    return d if isinstance(d, dict) else {}


def _num(x) -> float | None:
    return None if x is None or pd.isna(x) else float(x)


def _pct(x, signed: bool = True) -> str:
    return "n/a" if x is None else f"{x:{'+' if signed else ''}.1%}"


def _money(x) -> str:
    return "n/a" if x is None else f"${x:,.2f}"


def _header(as_of: date, store: Store, settings, calib) -> list[str]:
    mode = settings.trading.mode.upper()
    runs = store.runs_for(as_of)
    forced = (not runs.empty) and bool(runs["forced"].astype(bool).any())
    gate = "PASSED" if calib.gate_passed else "NOT PASSED (buys blocked; sells still allowed)"
    lines = [f"# Daily summary {as_of.isoformat()}", "", f"- Mode: **{mode}**",
             f"- Calibration gate: {gate}"]
    if forced:
        lines.append("- **GATE OVERRIDDEN (--force)**: buys allowed in paper despite the gate")
    return lines + [""]


def _risk(as_of: date, store: Store, settings) -> list[str]:
    risk = settings.risk
    positions = store.open_positions()
    row = store.conn.execute(
        "SELECT equity, open_equity FROM daily_equity WHERE as_of=?",
        (as_of.isoformat(),)).fetchone()
    equity = row["equity"] if row else None
    out = ["## Account and risk usage", ""]
    out.append(f"- Equity: {_money(equity)}" if equity is not None else "- Equity: none recorded")
    out.append(f"- Positions: {len(positions)}/{risk.max_positions}")
    sectors: dict[str, float] = {}
    for p in positions:
        sectors[p.sector] = sectors.get(p.sector, 0.0) + (
            p.entry_premium * p.qty * CONTRACT_MULTIPLIER)
    if sectors and equity:
        out.append(f"- Sector premium (limit {risk.max_sector_pct:.0%} of equity): "
                   + ", ".join(f"{s} {v / equity:.1%}" for s, v in sorted(sectors.items())))
    else:
        out.append("- Sector premium: none")
    if row:
        floor = row["open_equity"] * (1 - risk.daily_loss_pct)
        hit = row["equity"] <= floor
        out.append(f"- Daily loss: {'LIMIT HIT' if hit else 'ok'} (equity "
                   f"${row['equity']:,.0f} vs floor ${floor:,.0f}, limit {risk.daily_loss_pct:.0%})")
    else:
        out.append("- Daily loss: none recorded")
    kill = kill_switch_active(Path(settings.paths.data_dir))
    out.append(f"- Kill switch: {'ACTIVE' if kill else 'off'}")
    return out + [""]


def _model_table(as_of: date, ticker: str, store: Store, cons: pd.DataFrame) -> list[str]:
    vals = store.valuations_for(as_of, ticker)
    crow = cons[cons["ticker"] == ticker]
    weights: dict = {}
    dropped: dict[str, str] = {}
    out: list[str] = []
    if not crow.empty:
        c = crow.iloc[0]
        weights = _details(c["weights"])
        for r, why in json.loads(c["dropped"] or "[]"):
            dropped[r["model"]] = why
    out += ["| Model | Value | Weight | Status |", "|---|---|---|---|"]
    if vals.empty:
        out.append("| none | | | |")
    for _, v in vals.iterrows():
        val = _num(v["value"])
        if v["model"] in weights:
            status, w = "used", f"{weights[v['model']]:.2f}"
        elif v["model"] in dropped:
            status, w = f"dropped: {dropped[v['model']]}", "-"
        else:
            status, w = f"dropped: {v['reason']}", "-"
        out.append(f"| {v['model']} | {_money(val)} | {w} | {status} |")
    if not crow.empty:
        c = crow.iloc[0]
        out += ["", f"Consensus {_money(_num(c['consensus']))} vs price {_money(_num(c['price']))}; "
                f"margin of safety {_pct(_num(c['margin_of_safety']))}; "
                f"spread (CV) {_pct(_num(c['spread_cv']), False)}; "
                f"confidence {_pct(_num(c['confidence']), False)}"]
    return out


def _trades(as_of: date, store: Store, dec: pd.DataFrame, cons: pd.DataFrame) -> list[str]:
    out = ["## New trades", ""]
    buys = dec[dec["action"] == "buy"] if not dec.empty else dec
    if buys.empty:
        return out + ["none", ""]
    for _, b in buys.iterrows():
        d = _details(b["details"])
        out += [f"### {b['ticker']}", "", b["reason"], ""]
        out += _model_table(as_of, b["ticker"], store, cons)
        out += ["", f"Analyst check (not a vote): {d.get('analyst') or 'none'}",
                f"Expiry reason: {(d.get('expiry') or {}).get('reason', 'none')}"]
        strike = d.get("strike") or {}
        out.append(f"Strike reason: {strike.get('reason', 'none')}")
        evals = strike.get("evals") or []
        if evals:
            out += ["", "| Candidate | Strike | EV |", "|---|---|---|"]
            out += [f"| {e['label']} | {e['strike']:g} | {_pct(e.get('ev'))} |" for e in evals]
        out.append("")
    return out


def _exits(dec: pd.DataFrame) -> list[str]:
    out = ["## Exits and rolls", ""]
    rows = dec[dec["action"].isin(["sell", "roll"])] if not dec.empty else dec
    if rows.empty:
        return out + ["none", ""]
    out += [f"- {r['ticker']} ({r['action']}): {r['reason']}" for _, r in rows.iterrows()]
    return out + [""]


def _open_positions(store: Store, dec: pd.DataFrame) -> list[str]:
    out = ["## Open positions", ""]
    positions = store.open_positions()
    if not positions:
        return out + ["none", ""]
    held = {}
    if not dec.empty:
        for _, r in dec[dec["action"].isin(["hold", "roll", "sell", "blocked"])].iterrows():
            det = _details(r["details"])
            if det.get("position_id") is not None:
                held[det["position_id"]] = det
    out += ["| Ticker | Contract | Entry prem | Entry spot | Spot | Consensus | P&L | DTE "
            "| Progress to target |", "|---|---|---|---|---|---|---|---|---|"]
    for p in positions:
        d = held.get(p.id, {})
        spot, mid, cons = d.get("spot"), d.get("mid"), d.get("consensus")
        pnl = None if mid is None else mid / p.entry_premium - 1
        prog = None
        if spot is not None and cons is not None and cons != p.entry_spot:
            prog = (spot - p.entry_spot) / (cons - p.entry_spot)
        dte = d.get("dte")
        out.append(f"| {p.ticker} | {p.contract.symbol} | {_money(p.entry_premium)} | "
                   f"{_money(p.entry_spot)} | {_money(spot)} | {_money(cons)} | {_pct(pnl)} | "
                   f"{'n/a' if dte is None else dte} | {_pct(prog, False)} |")
    return out + [""]


def _skips(dec: pd.DataFrame, cons: pd.DataFrame) -> list[str]:
    out = ["## Top skipped gate-passers", ""]
    if dec.empty or cons.empty:
        return out + ["none", ""]
    passers = cons[cons["gate_passed"] == 1].drop_duplicates("ticker", keep="last")
    mos = dict(zip(passers["ticker"], passers["margin_of_safety"], strict=True))
    rows = dec[dec["action"].isin(["skip", "blocked"]) & dec["ticker"].isin(mos)].copy()
    if rows.empty:
        return out + ["none", ""]
    rows["mos"] = rows["ticker"].map(mos)
    rows = rows.sort_values("mos", ascending=False).head(TOP_SKIPS)
    out += [f"{i}. {r['ticker']} (margin of safety {_pct(_num(r['mos']))}): {r['reason']}"
            for i, (_, r) in enumerate(rows.iterrows(), 1)]
    return out + [""]


def write_daily_summary(as_of: date, store: Store, settings, calib, out_dir: Path) -> Path:
    """Write `<out_dir>/YYYY-MM-DD.md` for `as_of` and return its path."""
    dec = store.decisions_for(as_of)
    cons = store.consensus_for(as_of)
    lines = (_header(as_of, store, settings, calib) + _risk(as_of, store, settings)
             + _trades(as_of, store, dec, cons) + _exits(dec)
             + _open_positions(store, dec) + _skips(dec, cons))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{as_of.isoformat()}.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
