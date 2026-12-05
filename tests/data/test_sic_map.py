import pytest

from valbot.data.sic_map import industry_for_sic, is_reit, sector_for_sic

GICS = {"Energy", "Materials", "Industrials", "Consumer Discretionary",
        "Consumer Staples", "Health Care", "Financials", "Information Technology",
        "Communication Services", "Utilities", "Real Estate"}


def test_sic_mapping():
    assert sector_for_sic(6022) == "Financials"
    assert is_reit(6798)
    assert not is_reit(6022)
    assert sector_for_sic(3571) == "Information Technology"


@pytest.mark.parametrize("sic,sector", [
    (6199, "Financials"), (6311, "Financials"), (6411, "Financials"),
    (6512, "Real Estate"), (1311, "Energy"), (2834, "Health Care"),
    (4911, "Utilities"), (5812, "Consumer Discretionary"), (2911, "Energy"),
    (4813, "Communication Services"), (3674, "Information Technology"),
    (2000, "Consumer Staples"), (1040, "Materials"), (3711, "Consumer Discretionary"),
])
def test_sector_examples(sic, sector):
    assert sector_for_sic(sic) == sector


def test_every_sic_maps_to_a_gics_sector():
    assert {sector_for_sic(s) for s in range(100, 10000)} <= GICS


def test_industry_is_three_digit_group_description():
    assert industry_for_sic(3571) == industry_for_sic(3579)
    assert industry_for_sic(3571) != industry_for_sic(3674)
    assert industry_for_sic(3571) == "Computer and Office Equipment"
    assert isinstance(industry_for_sic(9999), str)
