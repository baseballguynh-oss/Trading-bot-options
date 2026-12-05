"""Typed configuration: YAML defaults deep-merged with an optional override file,
plus secrets read from the environment (never from YAML)."""
from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "default.yaml"


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ValuationConfig(_Section):
    erp: float
    beta_min: float
    beta_max: float
    kd_spread_max: float
    tax_default: float
    tax_max: float
    growth_min: float
    growth_max: float
    terminal_growth: float
    min_spread_over_g: float
    dcf_years: int
    ri_years: int
    ddm_growth_max: float
    graham_g_max: float
    aaa_fallback: float
    comps_min_peers: int
    reverse_dcf_bounds: tuple[float, float]


class ConsensusConfig(_Section):
    mad_z_max: float
    w_count: float
    w_dispersion: float
    w_reverse_dcf: float
    cv_cap: float
    full_count_families: int
    reverse_dcf_fade_pts: float
    min_families: int
    min_confidence: float
    min_margin_of_safety: float
    analyst_flag_diff: float


class OptionsConfig(_Section):
    dte_multiplier: float
    min_dte: int
    leaps_gap: float
    leaps_t_days: int
    leaps_min_dte: int
    default_close_days: int
    default_close_gap_mos: float
    close_band: float
    mom_pos_mult: float
    mom_neg_mult: float
    vol_high_mult: float
    vol_low_mult: float
    itm_delta_lo: float
    itm_delta_hi: float
    mc_paths: int
    min_ev: float
    max_iv_rank: float
    min_open_interest: int
    min_volume: int
    max_spread_pct: float
    limit_spread_frac: float


class ExitsConfig(_Section):
    premium_stop: float
    roll_dte: int
    max_rolls: int
    max_hold_days: int


class RiskConfig(_Section):
    max_trade_pct: float
    max_positions: int
    max_sector_pct: float
    daily_loss_pct: float


class BacktestConfig(_Section):
    start: str
    train_end: str
    iv_multiplier: float
    sensitivity: tuple[float, float]
    spread_pct: float
    spread_min: float
    fee_per_contract: float
    scan_every_n_days: int
    horizon_days: int
    min_bucket_events: int
    min_model_signals: int
    mult_clamp: tuple[float, float]
    dte_multiplier_choices: list[float]
    event_cooldown_days: int
    initial_equity: float


class GateConfig(_Section):
    min_trades: int
    min_avg_return: float
    max_drawdown: float


class TradingConfig(_Section):
    mode: Literal["paper", "live"]
    timezone: str
    refresh_time: str
    execute_time: str
    scan_time: str
    max_spot_age_days: int
    cancel_wait_seconds: float = Field(ge=0)  # kill --flatten: wait for cancels to settle
    cancel_poll_seconds: float = Field(gt=0)


class PathsConfig(_Section):
    data_dir: str
    db: str
    reports_dir: str
    calibration: str


class Secrets(BaseModel):
    alpaca_key: str | None = Field(default=None, repr=False)
    alpaca_secret: str | None = Field(default=None, repr=False)
    alpaca_paper: bool = True
    sec_email: str | None = None


class Settings(_Section):
    valuation: ValuationConfig
    consensus: ConsensusConfig
    options: OptionsConfig
    exits: ExitsConfig
    risk: RiskConfig
    backtest: BacktestConfig
    gate: GateConfig
    trading: TradingConfig
    paths: PathsConfig
    secrets: Secrets = Field(default_factory=Secrets)


def _deep_merge(base: dict[str, Any], over: Mapping[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in over.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def _load_yaml(path: Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


_TRUE_TOKENS = {"1", "true", "yes", "y", "on"}
_FALSE_TOKENS = {"0", "false", "no", "n", "off"}


def _parse_bool(value: str | None, default: bool, name: str = "value") -> bool:
    """Fail closed: unrecognised values raise rather than silently meaning False (live)."""
    if value is None or value.strip() == "":
        return default
    token = value.strip().lower()
    if token in _TRUE_TOKENS:
        return True
    if token in _FALSE_TOKENS:
        return False
    raise ValueError(f"{name}={value!r} is not a recognised boolean (use true/false)")


def _blank_to_none(value: str | None) -> str | None:
    return value if value else None


def load_settings(path: Path | None = None, env: Mapping[str, str] | None = None) -> Settings:
    """Load defaults, deep-merge `path` (if given) over them, and read secrets from `env`.

    With env=None, a local .env is loaded and os.environ is used.
    """
    if env is None:
        load_dotenv()
        env = os.environ
    data = _load_yaml(DEFAULT_CONFIG_PATH)
    if path is not None:
        data = _deep_merge(data, _load_yaml(Path(path)))
    data["secrets"] = {
        "alpaca_key": _blank_to_none(env.get("ALPACA_API_KEY")),
        "alpaca_secret": _blank_to_none(env.get("ALPACA_SECRET_KEY")),
        "alpaca_paper": _parse_bool(env.get("ALPACA_PAPER"), True, "ALPACA_PAPER"),
        "sec_email": _blank_to_none(env.get("SEC_CONTACT_EMAIL")),
    }
    return Settings.model_validate(data)
