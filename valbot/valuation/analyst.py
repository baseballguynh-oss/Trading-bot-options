from dataclasses import dataclass

from valbot.config import ConsensusConfig
from valbot.valuation.inputs import CompanySnapshot


@dataclass(frozen=True)
class AnalystCheck:
    target: float | None
    diff_pct: float | None
    flagged: bool
    reason: str


def analyst_check(
    snap: CompanySnapshot, consensus: float | None, cfg: ConsensusConfig
) -> AnalystCheck:
    target = snap.analyst_target
    if target is None:
        return AnalystCheck(None, None, False, "no analyst target available")
    if consensus is None or consensus <= 0:
        return AnalystCheck(target, None, False, "no consensus value to compare against")
    diff = abs(target - consensus) / consensus
    flagged = diff > cfg.analyst_flag_diff
    verb = "differs from" if flagged else "is within tolerance of"
    return AnalystCheck(
        target, diff, flagged,
        f"analyst target {target:.2f} {verb} consensus {consensus:.2f} "
        f"by {diff:.1%} (flag above {cfg.analyst_flag_diff:.0%})",
    )
