"""Exit and single-roll rules (spec §10). Pure: no network, no clock."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal

from valbot.config import ExitsConfig
from valbot.options.chain import OptionContract


@dataclass
class OpenPosition:
    id: int | None
    ticker: str
    sector: str
    contract: OptionContract
    qty: int
    entry_premium: float
    entry_spot: float
    entry_date: date
    first_entry_date: date
    rolls: int


@dataclass(frozen=True)
class ExitDecision:
    action: Literal["hold", "sell", "roll"]
    reason: str


def decide_exit(
    pos: OpenPosition,
    as_of: date,
    spot: float | None,
    option_mid: float | None,
    consensus: float | None,
    gate_passed_now: bool,
    kill: bool,
    cfg: ExitsConfig,
    *,
    min_new_dte: int = 60,
    consensus_known: bool = True,
) -> ExitDecision:
    """consensus_known=False means no valuation exists today (a data gap): the target
    and thesis checks are skipped, the premium stop still applies, and a position at
    the roll DTE is sold rather than rolled because the trade gate cannot be checked."""
    if kill:
        return ExitDecision("sell", "kill switch active")
    if spot is None or option_mid is None:
        return ExitDecision(
            "hold", f"no quote (spot={spot}, option mid={option_mid}); position carried"
        )
    if not consensus_known:
        return _without_valuation(pos, as_of, option_mid, cfg)
    if consensus is not None and spot >= consensus:
        return ExitDecision(
            "sell", f"target reached: spot {spot:.2f} >= consensus {consensus:.2f}"
        )
    if consensus is None:
        return ExitDecision(
            "sell", "thesis broken: consensus is N/A (no valid valuation target)"
        )
    if consensus < pos.entry_spot:
        return ExitDecision(
            "sell",
            f"thesis broken: consensus {consensus:.2f} < entry spot {pos.entry_spot:.2f}",
        )
    stopped = _premium_stop(pos, option_mid, cfg)
    if stopped is not None:
        return stopped
    stop = cfg.premium_stop * pos.entry_premium
    dte = (pos.contract.expiry - as_of).days
    if dte <= cfg.roll_dte:
        held = (as_of - pos.first_entry_date).days
        cap = cfg.max_hold_days - min_new_dte
        failed = []
        if pos.rolls >= cfg.max_rolls:
            failed.append(f"rolls {pos.rolls} >= max {cfg.max_rolls}")
        if not gate_passed_now:
            failed.append("calibration gate not passed now")
        if held >= cap:
            failed.append(f"hold cap: held {held}d >= {cap}d")
        if failed:
            return ExitDecision(
                "sell", f"DTE {dte} <= {cfg.roll_dte}, no roll: " + "; ".join(failed)
            )
        return ExitDecision(
            "roll",
            f"DTE {dte} <= {cfg.roll_dte}: roll (rolls {pos.rolls} < {cfg.max_rolls}, "
            f"gate passed, held {held}d < {cap}d)",
        )
    return ExitDecision(
        "hold",
        f"hold: spot {spot:.2f} < consensus {consensus:.2f}, mid {option_mid:.2f} > "
        f"stop {stop:.2f}, DTE {dte}, rolls {pos.rolls}",
    )


def _premium_stop(pos: OpenPosition, option_mid: float, cfg: ExitsConfig) -> ExitDecision | None:
    stop = cfg.premium_stop * pos.entry_premium
    if option_mid <= stop:
        return ExitDecision(
            "sell",
            f"premium stop: mid {option_mid:.2f} <= stop level {stop:.2f} "
            f"({cfg.premium_stop:.0%} of entry premium {pos.entry_premium:.2f})",
        )
    return None


def _without_valuation(
    pos: OpenPosition, as_of: date, option_mid: float, cfg: ExitsConfig
) -> ExitDecision:
    stopped = _premium_stop(pos, option_mid, cfg)
    if stopped is not None:
        return stopped
    dte = (pos.contract.expiry - as_of).days
    if dte <= cfg.roll_dte:
        return ExitDecision(
            "sell", f"DTE {dte} <= {cfg.roll_dte} and no valuation today; cannot roll"
        )
    stop = cfg.premium_stop * pos.entry_premium
    return ExitDecision(
        "hold",
        f"no valuation today: target/thesis checks skipped; mid {option_mid:.2f} > "
        f"stop {stop:.2f}, DTE {dte}; position carried",
    )
