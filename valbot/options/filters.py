"""Skip filters: IV rank, liquidity and bid/ask spread (spec section 9.4)."""
from __future__ import annotations

import math
from collections.abc import Sequence

from valbot.options.chain import OptionQuote

_RANK_WINDOW = 252


def _rank(value: float, history: Sequence[float]) -> float | None:
    window = [float(x) for x in history[-_RANK_WINDOW:] if x is not None and not math.isnan(x)]
    if not window:
        return None
    lo, hi = min(window), max(window)
    if hi - lo <= 0:
        return None
    return min(100.0, max(0.0, 100.0 * (value - lo) / (hi - lo)))


def iv_rank(
    current_iv: float,
    iv_history: Sequence[float],
    rv30_history: Sequence[float],
) -> tuple[float | None, str]:
    """IV rank on a 0-100 scale. True rank with >=252 IV values, else a
    realized-vol proxy. Returns (None, kind) when the range is zero or empty."""
    if len(iv_history) >= _RANK_WINDOW:
        return _rank(current_iv, iv_history), "true"
    return _rank(current_iv, rv30_history), "proxy"


def liquidity_ok(quote: OptionQuote, cfg) -> tuple[bool, str]:
    """Open interest, volume and spread checks; reason lists every failure."""
    fails: list[str] = []
    if quote.open_interest is None:
        fails.append("open interest unavailable")
    elif quote.open_interest < cfg.min_open_interest:
        fails.append(f"open interest {quote.open_interest} < {cfg.min_open_interest}")
    if quote.volume is None:
        fails.append("volume unavailable")
    elif quote.volume < cfg.min_volume:
        fails.append(f"volume {quote.volume} < {cfg.min_volume}")
    if quote.mid <= 0:
        fails.append("no valid mid, cannot compute spread")
    elif quote.spread_pct > cfg.max_spread_pct:
        fails.append(
            f"spread {quote.spread_pct:.1%} > max {cfg.max_spread_pct:.1%}"
        )
    return (not fails, "; ".join(fails))


def passes_filters(
    quote: OptionQuote, rank: float | None, cfg
) -> tuple[bool, list[str]]:
    """Combine liquidity and IV rank. Unknown rank does not block but is noted."""
    reasons: list[str] = []
    ok, reason = liquidity_ok(quote, cfg)
    if not ok:
        reasons.append(reason)
    if rank is None:
        reasons.append("IV rank unavailable; not blocking")
    elif rank > cfg.max_iv_rank:
        ok = False
        reasons.append(f"IV rank {rank:.1f} > max {cfg.max_iv_rank:g}")
    return ok, reasons
