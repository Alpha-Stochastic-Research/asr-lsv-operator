"""Residual diagnostics and governed inference decisions."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

Decision = Literal["ACCEPT", "POLISH", "REJECT"]


@dataclass(frozen=True)
class DiagnosticThresholds:
    """Validation-frozen thresholds for a simple governed-inference demo."""

    min_butterfly_margin: float = 0.05
    min_calendar_margin: float = 0.05
    max_quote_rmse: float = 5.0e-3
    max_dupire_residual: float = 5.0e-2
    max_projection_residual_accept: float = 5.0e-2
    max_projection_residual_polish: float = 1.5e-1
    max_ood_distance: float = 6.0


def normalized_l2(residual: np.ndarray, reference: np.ndarray, eps: float = 1.0e-12) -> float:
    """Return ``||residual||_2 / (||reference||_2 + eps)``."""
    return float(np.linalg.norm(residual) / (np.linalg.norm(reference) + eps))


def mahalanobis_distance(
    vector: np.ndarray,
    mean: np.ndarray,
    covariance: np.ndarray,
    ridge: float = 1.0e-6,
) -> float:
    """Compute a ridge-stabilized Mahalanobis distance."""
    x = np.asarray(vector, dtype=float) - np.asarray(mean, dtype=float)
    cov = np.asarray(covariance, dtype=float)
    regularized = cov + ridge * np.eye(cov.shape[0])
    return float(np.sqrt(x @ np.linalg.solve(regularized, x)))


def governed_decision(
    *,
    quote_rmse: float,
    butterfly_margin: float,
    calendar_margin: float,
    dupire_residual: float,
    projection_residual: float,
    ood_distance: float,
    thresholds: DiagnosticThresholds | None = None,
) -> Decision:
    """Route one prediction to ACCEPT, POLISH or REJECT.

    This is an educational policy. Production thresholds must be estimated,
    validated and frozen on representative historical books.
    """
    tau = thresholds or DiagnosticThresholds()
    if (
        butterfly_margin < tau.min_butterfly_margin
        or calendar_margin < tau.min_calendar_margin
        or quote_rmse > tau.max_quote_rmse
        or dupire_residual > tau.max_dupire_residual
        or projection_residual > tau.max_projection_residual_polish
        or ood_distance > tau.max_ood_distance
    ):
        return "REJECT"
    if projection_residual > tau.max_projection_residual_accept:
        return "POLISH"
    return "ACCEPT"
