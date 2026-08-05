"""Dupire identities in log-implied-variance coordinates."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DupireResult:
    """Numerical fields produced by the division-free Dupire calculation."""

    local_variance: np.ndarray
    g_margin: np.ndarray
    calendar_margin: np.ndarray
    q_t: np.ndarray
    q_k: np.ndarray
    q_kk: np.ndarray
    residual: np.ndarray


def finite_difference_q_derivatives(
    q: np.ndarray,
    maturities: np.ndarray,
    log_moneyness: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute ``q_T``, ``q_k`` and ``q_kk`` on a regular tensor grid."""
    q_arr = np.asarray(q, dtype=float)
    t = np.asarray(maturities, dtype=float)
    k = np.asarray(log_moneyness, dtype=float)
    expected = (t.size, k.size)
    if q_arr.shape != expected:
        raise ValueError(f"q has shape {q_arr.shape}, expected {expected}.")
    q_t = np.gradient(q_arr, t, axis=0, edge_order=2)
    q_k = np.gradient(q_arr, k, axis=1, edge_order=2)
    q_kk = np.gradient(q_k, k, axis=1, edge_order=2)
    return q_t, q_k, q_kk


def gatheral_g_from_log_variance(
    q: np.ndarray,
    q_k: np.ndarray,
    q_kk: np.ndarray,
    maturity_grid: np.ndarray,
    k_grid: np.ndarray,
) -> np.ndarray:
    """Evaluate the butterfly-density factor ``G_q[q]``.

    For total variance ``w = T exp(q)``, this is Gatheral's density factor
    rewritten in ``q = log(I^2)`` coordinates.
    """
    exp_q = np.exp(q)
    return (
        (1.0 - 0.5 * k_grid * q_k) ** 2
        + 0.5 * maturity_grid * exp_q * q_kk
        + 0.25 * maturity_grid * exp_q * q_k**2
        - (maturity_grid**2 * exp_q**2 / 16.0) * q_k**2
    )


def dupire_from_log_variance(
    q: np.ndarray,
    maturities: np.ndarray,
    log_moneyness: np.ndarray,
    floor: float = 1.0e-10,
) -> DupireResult:
    """Compute Dupire local variance and the associated structural residual."""
    t_grid, k_grid = np.meshgrid(maturities, log_moneyness, indexing="ij")
    q_t, q_k, q_kk = finite_difference_q_derivatives(q, maturities, log_moneyness)
    g = gatheral_g_from_log_variance(q, q_k, q_kk, t_grid, k_grid)
    calendar = 1.0 + t_grid * q_t
    numerator = np.exp(q) * calendar
    denominator = np.where(np.abs(g) < floor, np.nan, g)
    local_variance = numerator / denominator
    residual = local_variance * g - numerator
    return DupireResult(
        local_variance=local_variance,
        g_margin=g,
        calendar_margin=calendar,
        q_t=q_t,
        q_k=q_k,
        q_kk=q_kk,
        residual=residual,
    )


def division_free_dupire_residual(
    q: np.ndarray,
    local_variance: np.ndarray,
    q_t: np.ndarray,
    q_k: np.ndarray,
    q_kk: np.ndarray,
    maturity_grid: np.ndarray,
    k_grid: np.ndarray,
) -> np.ndarray:
    """Evaluate ``R_D = a_D G_q[q] - exp(q)(1 + T q_T)``."""
    g = gatheral_g_from_log_variance(q, q_k, q_kk, maturity_grid, k_grid)
    return local_variance * g - np.exp(q) * (1.0 + maturity_grid * q_t)
