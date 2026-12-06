"""Backtest gate before orders (spec §12.2).

Buys are allowed only when calibration.json exists, parses, and has
`gate_passed: true`. The gate never blocks sells (exits, roll-outs, flatten): closing
risk is never gated (strategy.execute applies it to buys only). `--force` overrides
the gate in paper mode only; in live mode it is always refused. Fails closed: anything
unreadable means no buys."""
from __future__ import annotations

from pathlib import Path

from valbot.config import Settings
from valbot.strategy import Calibration, CalibrationError

HINT = "run `valbot backtest` and read the report"
FORCED_PREFIX = "forced"
FORCE_LIVE_REASON = ("cannot force in live mode: the backtest gate always applies to real "
                     "money")


def orders_allowed(settings: Settings, calib_path: Path | str, force: bool) -> tuple[bool, str]:
    """(allowed, reason). The reason always names the backtest gate or the force."""
    if force and settings.trading.mode == "live":
        return False, FORCE_LIVE_REASON
    path = Path(calib_path)
    if not path.exists():
        blocked = f"backtest gate: {path} is missing; {HINT}"
    else:
        try:
            calib = Calibration.load(path)
        except (CalibrationError, OSError, UnicodeDecodeError) as exc:
            blocked = f"backtest gate: {path} is malformed ({exc}); {HINT}"
        else:
            if calib.gate_passed:
                return True, "backtest gate passed"
            why = "; ".join(str(r) for r in calib.meta.get("gate_reasons") or []) or "no reasons"
            blocked = f"backtest gate not passed ({why}); {HINT}"
    if force:
        return True, f"{FORCED_PREFIX} past the gate in paper mode (--force); {blocked}"
    return False, blocked
