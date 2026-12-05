import pytest
from pydantic import ValidationError

from valbot.config import load_settings


def test_defaults_load():
    s = load_settings(env={})
    assert s.risk.max_trade_pct == 0.02
    assert s.risk.max_positions == 8
    assert s.consensus.min_margin_of_safety == 0.25
    assert s.exits.roll_dte == 21
    assert s.trading.mode == "paper"


def test_secrets_from_env():
    s = load_settings(
        env={
            "ALPACA_API_KEY": "k",
            "ALPACA_SECRET_KEY": "s",
            "ALPACA_PAPER": "false",
            "SEC_CONTACT_EMAIL": "a@b.c",
        }
    )
    assert s.secrets.alpaca_key == "k"
    assert s.secrets.alpaca_secret == "s"
    assert s.secrets.alpaca_paper is False
    assert s.secrets.sec_email == "a@b.c"


def test_paper_defaults_true_when_unset():
    assert load_settings(env={}).secrets.alpaca_paper is True


def test_invalid_mode_rejected(tmp_path):
    p = tmp_path / "o.yaml"
    p.write_text("trading: {mode: yolo}\n")
    with pytest.raises(ValidationError):
        load_settings(p, env={})


def test_yaml_deep_merged_over_defaults(tmp_path):
    p = tmp_path / "o.yaml"
    p.write_text("risk: {max_positions: 3}\n")
    s = load_settings(p, env={})
    assert s.risk.max_positions == 3
    assert s.risk.max_trade_pct == 0.02


@pytest.mark.parametrize("raw,expected", [
    ("true", True), ("1", True), ("YES", True), ("y", True), ("on", True),
    ("false", False), ("0", False), ("No", False), ("n", False), ("OFF", False),
])
def test_alpaca_paper_recognised_tokens(raw, expected):
    assert load_settings(env={"ALPACA_PAPER": raw}).secrets.alpaca_paper is expected


@pytest.mark.parametrize("raw", ["ture", "flase", "2", "paper"])
def test_alpaca_paper_typo_raises(raw):
    with pytest.raises(ValueError, match="ALPACA_PAPER"):
        load_settings(env={"ALPACA_PAPER": raw})


@pytest.mark.parametrize("override", ["cancel_wait_seconds: -1", "cancel_poll_seconds: 0",
                                      "cancel_poll_seconds: -0.5"])
def test_cancel_wait_settings_validated(tmp_path, override):
    p = tmp_path / "o.yaml"
    p.write_text(f"trading: {{{override}}}\n")
    with pytest.raises(ValidationError):
        load_settings(p, env={})
