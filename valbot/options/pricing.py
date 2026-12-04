"""Black-Scholes call pricing, delta and implied volatility (European, no dividends)."""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr


def _prep(S, K, T_years, r, sigma):
    S, K, T, r, sigma = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (S, K, T_years, r, sigma))
    )
    live = (T > 0) & (sigma > 0) & (S > 0) & (K > 0)
    return S, K, T, r, sigma, live


def _d1_d2(S, K, T, r, sigma, live):
    # Substitute harmless values on non-live elements so no warnings are raised.
    Ss = np.where(live, S, 1.0)
    Ks = np.where(live, K, 1.0)
    Ts = np.where(live, T, 1.0)
    sg = np.where(live, sigma, 1.0)
    vol_sqrt_t = sg * np.sqrt(Ts)
    d1 = (np.log(Ss / Ks) + (r + 0.5 * sg**2) * Ts) / vol_sqrt_t
    return d1, d1 - vol_sqrt_t, Ss, Ks, Ts


def _out(a):
    return float(a) if a.ndim == 0 else a


def bs_call(S, K, T_years, r, sigma):
    """Black-Scholes European call price.

    Vectorized over numpy inputs (broadcasting); returns float for scalar inputs.
    T <= 0 gives intrinsic max(S - K, 0); sigma <= 0 (T > 0) gives the discounted
    forward intrinsic max(S - K*exp(-rT), 0).
    """
    S, K, T, r, sigma, live = _prep(S, K, T_years, r, sigma)
    with np.errstate(all="ignore"):
        d1, d2, Ss, Ks, Ts = _d1_d2(S, K, T, r, sigma, live)
        model = Ss * ndtr(d1) - Ks * np.exp(-r * Ts) * ndtr(d2)
        fallback = np.where(
            T > 0, np.maximum(S - K * np.exp(-r * np.where(T > 0, T, 0.0)), 0.0),
            np.maximum(S - K, 0.0),
        )
    return _out(np.where(live, model, fallback))


def bs_delta(S, K, T_years, r, sigma):
    """Call delta N(d1). T <= 0: 1.0 if S > K else 0.0; sigma <= 0: forward moneyness."""
    S, K, T, r, sigma, live = _prep(S, K, T_years, r, sigma)
    with np.errstate(all="ignore"):
        d1, _, _, _, _ = _d1_d2(S, K, T, r, sigma, live)
        disc_k = K * np.exp(-r * np.where(T > 0, T, 0.0))
        fallback = (S > disc_k).astype(float)
    return _out(np.where(live, ndtr(d1), fallback))


def implied_vol(price, S, K, T_years, r, lo=1e-4, hi=5.0):
    """Implied volatility by Brent root-finding; None if no valid solution.

    None when T <= 0, or price is outside no-arbitrage bounds
    (max(S - K*exp(-rT), 0), S) or not bracketed by [lo, hi].
    """
    if T_years <= 0 or S <= 0 or K <= 0:
        return None
    lower = max(S - K * float(np.exp(-r * T_years)), 0.0)
    if not (lower < price < S):
        return None
    f_lo = bs_call(S, K, T_years, r, lo) - price
    f_hi = bs_call(S, K, T_years, r, hi) - price
    if f_lo > 0 or f_hi < 0:
        return None
    return float(brentq(lambda s: bs_call(S, K, T_years, r, s) - price, lo, hi, xtol=1e-12))
