import warnings

import numpy as np
import pytest

from valbot.options.pricing import bs_call, bs_delta, implied_vol


def test_bs_textbook():
    assert bs_call(100, 100, 1, 0.05, 0.2) == pytest.approx(10.45058, abs=1e-4)
    assert bs_delta(100, 100, 1, 0.05, 0.2) == pytest.approx(0.63683, abs=1e-4)


def test_scalar_returns_python_float():
    assert type(bs_call(100, 100, 1, 0.05, 0.2)) is float
    assert type(bs_delta(100, 100, 1, 0.05, 0.2)) is float
    assert type(bs_call(110, 100, 0, 0.05, 0.2)) is float


def test_bs_expired_intrinsic():
    assert bs_call(110, 100, 0, 0.05, 0.2) == 10
    assert bs_call(90, 100, 0, 0.05, 0.2) == 0
    assert bs_delta(110, 100, 0, 0.05, 0.2) == 1.0
    assert bs_delta(90, 100, 0, 0.05, 0.2) == 0.0


def test_bs_vectorized_shape():
    S = np.linspace(80, 120, 12).reshape(3, 4)
    out = bs_call(S, 100, 0.5, 0.03, 0.25)
    assert isinstance(out, np.ndarray) and out.shape == (3, 4)
    assert bs_delta(S, 100, 0.5, 0.03, 0.25).shape == (3, 4)


def test_vectorized_mixed_expiry_and_zero_vol_no_warnings():
    S = np.array([110.0, 90.0, 110.0, 100.0])
    T = np.array([0.0, 0.0, 1.0, 1.0])
    sig = np.array([0.2, 0.2, 0.0, 0.2])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = bs_call(S, 100, T, 0.05, sig)
        d = bs_delta(S, 100, T, 0.05, sig)
    assert c[0] == 10 and c[1] == 0
    assert c[2] == pytest.approx(110 - 100 * np.exp(-0.05))
    assert c[3] == pytest.approx(10.45058, abs=1e-4)
    assert list(d[:2]) == [1.0, 0.0]
    assert d[2] == 1.0
    assert d[3] == pytest.approx(0.63683, abs=1e-4)


def test_zero_vol_scalar_forward_intrinsic():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert bs_call(100, 100, 1, 0.05, 0.0) == pytest.approx(100 - 100 * np.exp(-0.05))
        assert bs_call(50, 100, 1, 0.05, 0.0) == 0.0


def test_iv_roundtrip():
    p = bs_call(100, 105, 0.5, 0.04, 0.35)
    assert implied_vol(p, 100, 105, 0.5, 0.04) == pytest.approx(0.35, abs=1e-6)


def test_iv_none_below_intrinsic():
    assert implied_vol(5.0, 120, 100, 0.5, 0.04) is None
    assert implied_vol(0.0, 100, 100, 0.5, 0.04) is None


def test_iv_none_above_spot_and_expired():
    assert implied_vol(101.0, 100, 100, 0.5, 0.04) is None
    assert implied_vol(5.0, 100, 100, 0.0, 0.04) is None
