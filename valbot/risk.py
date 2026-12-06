"""Risk limits, kill switch and the live-trading gate. No network, no clock."""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from valbot.config import RiskConfig, Settings

LIVE_PHRASE = "I UNDERSTAND THIS USES REAL MONEY"
_KILL_FILE = "KILL"


class LiveTradingRefused(Exception):
    pass


@dataclass(frozen=True)
class PositionView:
    ticker: str
    sector: str
    premium_cost: float
    position_id: int | None = None  # None for a planned trade not yet opened


@dataclass
class PortfolioState:
    equity: float
    open_equity: float
    positions: list[PositionView]


def size_trade(ask: float, equity: float, cfg: RiskConfig) -> tuple[int, str]:
    budget = cfg.max_trade_pct * equity
    pct = f"{cfg.max_trade_pct:.0%}"
    if ask <= 0:
        return 0, f"invalid ask {ask}"
    n = math.floor(budget / (ask * 100))
    if n < 1:
        return 0, (f"one contract costs ${ask * 100:,.0f}, above the {pct} per-trade "
                   f"budget of ${budget:,.0f}")
    return n, f"{n} contract(s) within the {pct} per-trade budget of ${budget:,.0f}"


def check_new_trade(
    ticker: str,
    sector: str,
    premium_cost: float,
    state: PortfolioState,
    cfg: RiskConfig,
    is_roll: bool = False,
    *,
    kill: bool = False,
    outgoing_position_id: int | None = None,
) -> tuple[bool, str]:
    """Return (allowed, reason). Checks in order: kill, daily loss, one-per-ticker,
    max positions, sector cap. For a roll, `outgoing_position_id` names the one
    position being replaced; only it is excluded from the ticker and sector checks
    (another open position in the same ticker still blocks the roll), and a roll is
    not counted against max positions."""
    if kill:
        return False, "kill switch is active"
    floor = state.open_equity * (1 - cfg.daily_loss_pct)
    if state.equity <= floor:
        return False, (f"daily loss limit hit: equity ${state.equity:,.0f} <= "
                       f"${floor:,.0f} ({cfg.daily_loss_pct:.0%} below open)")
    remaining = [p for p in state.positions
                 if not (is_roll and outgoing_position_id is not None
                         and p.position_id == outgoing_position_id)]
    if any(p.ticker == ticker for p in remaining):
        return False, f"already hold a position in ticker {ticker}"
    if not is_roll and len(remaining) >= cfg.max_positions:
        return False, f"max positions reached ({cfg.max_positions})"
    sector_total = sum(p.premium_cost for p in remaining if p.sector == sector) + premium_cost
    cap = cfg.max_sector_pct * state.equity
    if sector_total > cap:
        return False, (f"sector cap: {sector} premium ${sector_total:,.0f} would exceed "
                       f"${cap:,.0f} ({cfg.max_sector_pct:.0%} of equity)")
    return True, "within risk limits"


def kill_switch_active(data_dir: Path) -> bool:
    return (Path(data_dir) / _KILL_FILE).exists()


def activate_kill(data_dir: Path) -> None:
    d = Path(data_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / _KILL_FILE).touch()


def clear_kill(data_dir: Path) -> None:
    (Path(data_dir) / _KILL_FILE).unlink(missing_ok=True)


def assert_live_allowed(settings: Settings, input_fn: Callable[[str], str] = input) -> None:
    if settings.trading.mode != "live":
        return
    if settings.secrets.alpaca_paper is not False:
        raise LiveTradingRefused("live mode requires ALPACA_PAPER=false; refusing")
    prompt = ("LIVE TRADING uses real money and can lose it. "
              f"To continue, type exactly: {LIVE_PHRASE}\n> ")
    if input_fn(prompt).strip() != LIVE_PHRASE:
        raise LiveTradingRefused("confirmation phrase not entered; refusing live trading")
