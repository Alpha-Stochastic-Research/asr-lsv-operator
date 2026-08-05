"""Projection identities for local-stochastic volatility."""
from __future__ import annotations

import numpy as np


def constant_backbone_moment(v0: float, shape: tuple[int, ...]) -> np.ndarray:
    """Return ``m(t,x)=v0`` for the deterministic-variance backbone."""
    if v0 <= 0.0:
        raise ValueError("v0 must be strictly positive.")
    return np.full(shape, float(v0), dtype=float)


def leverage_squared_from_projection(
    local_variance: np.ndarray,
    conditional_moment: np.ndarray,
    floor: float = 1.0e-10,
) -> np.ndarray:
    """Return ``ell^2 = a_D / m``."""
    a_d = np.asarray(local_variance, dtype=float)
    moment = np.asarray(conditional_moment, dtype=float)
    if np.any(moment <= floor):
        raise ValueError("Conditional moment is too small for stable projection.")
    return a_d / moment


def leverage_from_projection(
    local_variance: np.ndarray,
    conditional_moment: np.ndarray,
    floor: float = 1.0e-10,
) -> np.ndarray:
    """Return the positive leverage ``ell``."""
    ell2 = leverage_squared_from_projection(local_variance, conditional_moment, floor=floor)
    return np.sqrt(np.maximum(ell2, 0.0))


def projection_residual(
    leverage_squared: np.ndarray,
    conditional_moment: np.ndarray,
    local_variance: np.ndarray,
) -> np.ndarray:
    """Evaluate ``R_proj = ell^2 m - a_D``."""
    return (
        np.asarray(leverage_squared, dtype=float)
        * np.asarray(conditional_moment, dtype=float)
        - np.asarray(local_variance, dtype=float)
    )


def independent_flux_error(
    leverage_squared_prediction: np.ndarray,
    conditional_moment_reference: np.ndarray,
    local_variance_reference: np.ndarray,
    eps: float = 1.0e-12,
) -> float:
    """Compute the independent flux score used to avoid endogenous validation."""
    numerator = np.linalg.norm(
        leverage_squared_prediction * conditional_moment_reference - local_variance_reference
    )
    denominator = np.linalg.norm(local_variance_reference) + eps
    return float(numerator / denominator)
