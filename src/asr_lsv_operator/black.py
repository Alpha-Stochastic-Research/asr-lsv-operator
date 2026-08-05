"""Normalized Black pricing utilities.

The module uses forward-normalized call prices

    c(T, k) = C(T, F_0(T)e^k) / (P(0,T)F_0(T)),

where ``k`` is log-moneyness. Under deterministic carry, the normalized
Black call is

    c = N(d1) - exp(k) N(d2).
"""
from __future__ import annotations

import math
from typing import Union

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

ArrayLike = Union[float, np.ndarray]


def normalized_black_call(k: ArrayLike, maturity: ArrayLike, volatility: ArrayLike) -> np.ndarray:
    """Return a forward-normalized Black call price.

    Parameters
    ----------
    k:
        Log-moneyness ``log(K/F)``.
    maturity:
        Time to maturity in years. Must be non-negative.
    volatility:
        Black implied volatility. Must be non-negative.
    """
    k_arr, t_arr, sigma_arr = np.broadcast_arrays(
        np.asarray(k, dtype=float),
        np.asarray(maturity, dtype=float),
        np.asarray(volatility, dtype=float),
    )
    if np.any(t_arr < 0.0):
        raise ValueError("Maturity must be non-negative.")
    if np.any(sigma_arr < 0.0):
        raise ValueError("Volatility must be non-negative.")

    intrinsic = np.maximum(1.0 - np.exp(k_arr), 0.0)
    sqrt_t = np.sqrt(np.maximum(t_arr, 0.0))
    total_std = sigma_arr * sqrt_t
    live = total_std > 1.0e-14

    safe_total_std = np.where(live, total_std, 1.0)
    d1 = -k_arr / safe_total_std + 0.5 * safe_total_std
    d2 = d1 - safe_total_std
    live_price = ndtr(d1) - np.exp(k_arr) * ndtr(d2)
    return np.where(live, live_price, intrinsic)


def implied_volatility_from_normalized_call(
    price: float,
    k: float,
    maturity: float,
    lower: float = 1.0e-8,
    upper: float = 5.0,
) -> float:
    """Invert one normalized Black call price with a robust scalar solver."""
    if maturity <= 0.0:
        raise ValueError("Maturity must be strictly positive for implied-volatility inversion.")
    intrinsic = max(1.0 - math.exp(k), 0.0)
    if price < intrinsic - 1.0e-12 or price > 1.0 + 1.0e-12:
        raise ValueError("Price lies outside normalized no-arbitrage bounds.")
    if abs(price - intrinsic) <= 1.0e-12:
        return 0.0

    def objective(sigma: float) -> float:
        return float(normalized_black_call(k, maturity, sigma)) - price

    return float(brentq(objective, lower, upper, xtol=1.0e-13, rtol=1.0e-12, maxiter=200))
