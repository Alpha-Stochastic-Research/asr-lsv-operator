"""Synthetic implied-volatility surface families used in the ASR notebook.

The goal is not to claim that this parametric family is a production smile
model. It provides smooth, interpretable and mostly arbitrage-admissible
states for a controlled research experiment.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SurfaceParameters:
    """Parameters of the controlled synthetic implied-volatility family."""

    base_vol: float
    term_slope: float
    skew: float
    curvature: float


def make_surface_grid(
    n_maturities: int = 20,
    n_strikes: int = 31,
    maturity_min: float = 0.10,
    maturity_max: float = 2.00,
    k_min: float = -0.50,
    k_max: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create one regular ``(T, k)`` grid."""
    maturities = np.linspace(maturity_min, maturity_max, n_maturities)
    log_moneyness = np.linspace(k_min, k_max, n_strikes)
    t_grid, k_grid = np.meshgrid(maturities, log_moneyness, indexing="ij")
    return maturities, log_moneyness, t_grid, k_grid


def implied_volatility_surface(
    maturity: np.ndarray,
    log_moneyness: np.ndarray,
    params: SurfaceParameters,
) -> np.ndarray:
    """Evaluate the controlled smooth implied-volatility surface.

    The surface has four economically readable components:

    * a level ``base_vol``;
    * a saturating term-structure contribution;
    * a maturity-decaying skew;
    * a maturity-damped smile curvature.
    """
    t = np.asarray(maturity, dtype=float)
    k = np.asarray(log_moneyness, dtype=float)
    sigma = (
        params.base_vol
        + params.term_slope * (1.0 - np.exp(-t))
        + params.skew * k * np.exp(-0.30 * t)
        + params.curvature * k**2 / (1.0 + 0.50 * t)
    )
    return np.clip(sigma, 0.05, 1.50)


def log_implied_variance(volatility: np.ndarray) -> np.ndarray:
    """Return ``q = log(I^2)``."""
    sigma = np.asarray(volatility, dtype=float)
    if np.any(sigma <= 0.0):
        raise ValueError("Implied volatility must be strictly positive.")
    return np.log(sigma**2)


def sample_surface_parameters(rng: np.random.Generator) -> SurfaceParameters:
    """Sample one synthetic market state from a bounded research domain."""
    return SurfaceParameters(
        base_vol=float(rng.uniform(0.16, 0.28)),
        term_slope=float(rng.uniform(0.00, 0.04)),
        skew=float(rng.uniform(-0.12, -0.02)),
        curvature=float(rng.uniform(0.04, 0.14)),
    )
