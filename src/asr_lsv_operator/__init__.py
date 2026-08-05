"""ASR LSV Operator: an auditable educational research implementation."""

from .black import implied_volatility_from_normalized_call, normalized_black_call
from .data import MarketState, build_synthetic_dataset
from .diagnostics import DiagnosticThresholds, governed_decision
from .dupire import DupireResult, dupire_from_log_variance
from .lsv import independent_flux_error, leverage_from_projection, projection_residual
from .surfaces import SurfaceParameters, implied_volatility_surface, make_surface_grid

__all__ = [
    "DiagnosticThresholds",
    "DupireResult",
    "MarketState",
    "SurfaceParameters",
    "build_synthetic_dataset",
    "dupire_from_log_variance",
    "governed_decision",
    "implied_volatility_from_normalized_call",
    "implied_volatility_surface",
    "independent_flux_error",
    "leverage_from_projection",
    "make_surface_grid",
    "normalized_black_call",
    "projection_residual",
]

__version__ = "0.1.0"
