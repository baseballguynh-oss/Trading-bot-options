import pytest

from tests.factories import make_acme, make_empty
from valbot.config import load_settings


@pytest.fixture
def acme():
    return make_acme()


@pytest.fixture
def empty_snap():
    return make_empty()


@pytest.fixture
def cfg():
    return load_settings(env={}).valuation
