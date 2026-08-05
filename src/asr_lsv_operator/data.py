"""Controlled synthetic market-state generation."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .black import normalized_black_call
from .dupire import dupire_from_log_variance
from .lsv import constant_backbone_moment, leverage_squared_from_projection
from .surfaces import (
    SurfaceParameters,
    implied_volatility_surface,
    log_implied_variance,
    make_surface_grid,
    sample_surface_parameters,
)


@dataclass
class MarketState:
    """One complete synthetic calibration state."""

    params: SurfaceParameters
    v0: float
    quotes: np.ndarray
    q: np.ndarray
    local_variance: np.ndarray
    conditional_moment: np.ndarray
    leverage_squared: np.ndarray
    volatility: np.ndarray
    g_margin: np.ndarray
    calendar_margin: np.ndarray


def quote_indices_on_full_grid(
    maturities: np.ndarray,
    log_moneyness: np.ndarray,
    quote_maturities: np.ndarray,
    quote_log_moneyness: np.ndarray,
) -> np.ndarray:
    """Map a regular quote sub-grid to flattened full-grid indices."""
    indices: list[int] = []
    for maturity in quote_maturities:
        i = int(np.argmin(np.abs(maturities - maturity)))
        for k in quote_log_moneyness:
            j = int(np.argmin(np.abs(log_moneyness - k)))
            indices.append(i * log_moneyness.size + j)
    return np.asarray(indices, dtype=int)


def make_quote_book(
    quote_maturities: np.ndarray,
    quote_log_moneyness: np.ndarray,
    params: SurfaceParameters,
    rng: np.random.Generator,
    base_half_spread: float = 2.5e-4,
) -> np.ndarray:
    """Create a normalized bid-ask quote book.

    Columns are ``[T, k, bid, ask, confidence_weight]``.
    """
    rows: list[list[float]] = []
    for maturity in quote_maturities:
        for k in quote_log_moneyness:
            sigma = float(implied_volatility_surface(maturity, k, params))
            mid = float(normalized_black_call(k, maturity, sigma))
            half_spread = base_half_spread * float(rng.uniform(0.75, 1.50))
            bid = max(float(max(1.0 - np.exp(k), 0.0)), mid - half_spread)
            ask = min(1.0, mid + half_spread)
            confidence = 1.0 / max(ask - bid, 1.0e-8)
            rows.append([float(maturity), float(k), bid, ask, confidence])
    quotes = np.asarray(rows, dtype=float)
    quotes[:, 4] /= np.median(quotes[:, 4])
    return quotes


def build_synthetic_dataset(
    n_states: int,
    seed: int = 20260805,
    n_maturities: int = 20,
    n_strikes: int = 31,
) -> tuple[list[MarketState], dict[str, np.ndarray]]:
    """Generate arbitrage-screened synthetic market states.

    Sampling is repeated until every accepted state has comfortable positive
    butterfly and calendar margins on the full grid.
    """
    if n_states < 1:
        raise ValueError("n_states must be positive.")
    rng = np.random.default_rng(seed)
    maturities, log_moneyness, t_grid, k_grid = make_surface_grid(
        n_maturities=n_maturities,
        n_strikes=n_strikes,
    )
    quote_maturities = maturities[np.linspace(1, n_maturities - 2, 6, dtype=int)]
    quote_log_moneyness = log_moneyness[np.linspace(2, n_strikes - 3, 11, dtype=int)]

    states: list[MarketState] = []
    attempts = 0
    while len(states) < n_states:
        attempts += 1
        if attempts > 100 * n_states:
            raise RuntimeError("Could not generate enough admissible market states.")
        params = sample_surface_parameters(rng)
        sigma = implied_volatility_surface(t_grid, k_grid, params)
        q = log_implied_variance(sigma)
        dupire = dupire_from_log_variance(q, maturities, log_moneyness)
        a_d = dupire.local_variance
        if (
            np.any(~np.isfinite(a_d))
            or float(np.min(dupire.g_margin)) <= 0.15
            or float(np.min(dupire.calendar_margin)) <= 0.10
            or float(np.min(a_d)) <= 0.002
            or float(np.max(a_d)) >= 0.22
        ):
            continue
        v0 = float(rng.uniform(0.025, 0.075))
        moment = constant_backbone_moment(v0, a_d.shape)
        ell2 = leverage_squared_from_projection(a_d, moment)
        quotes = make_quote_book(quote_maturities, quote_log_moneyness, params, rng)
        states.append(
            MarketState(
                params=params,
                v0=v0,
                quotes=quotes,
                q=q,
                local_variance=a_d,
                conditional_moment=moment,
                leverage_squared=ell2,
                volatility=sigma,
                g_margin=dupire.g_margin,
                calendar_margin=dupire.calendar_margin,
            )
        )

    metadata = {
        "maturities": maturities,
        "log_moneyness": log_moneyness,
        "t_grid": t_grid,
        "k_grid": k_grid,
        "quote_maturities": quote_maturities,
        "quote_log_moneyness": quote_log_moneyness,
        "quote_indices": quote_indices_on_full_grid(
            maturities,
            log_moneyness,
            quote_maturities,
            quote_log_moneyness,
        ),
    }
    return states, metadata
