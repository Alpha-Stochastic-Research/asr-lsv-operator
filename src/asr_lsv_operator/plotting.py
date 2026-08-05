"""Reusable plotting helpers for the research notebook."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_surface(
    t_grid: np.ndarray,
    k_grid: np.ndarray,
    values: np.ndarray,
    title: str,
    zlabel: str,
    path: str | Path | None = None,
):
    """Plot one three-dimensional surface."""
    figure = plt.figure(figsize=(9, 6))
    axis = figure.add_subplot(111, projection="3d")
    surface = axis.plot_surface(k_grid, t_grid, values, cmap="viridis", linewidth=0, antialiased=True)
    axis.set_xlabel("log-moneyness k")
    axis.set_ylabel("maturity T")
    axis.set_zlabel(zlabel)
    axis.set_title(title)
    figure.colorbar(surface, ax=axis, shrink=0.65, pad=0.12)
    figure.tight_layout()
    if path is not None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=160, bbox_inches="tight")
    return figure, axis


def plot_heatmap(
    maturities: np.ndarray,
    log_moneyness: np.ndarray,
    values: np.ndarray,
    title: str,
    label: str,
    path: str | Path | None = None,
):
    """Plot one two-dimensional field heatmap."""
    figure, axis = plt.subplots(figsize=(8, 5))
    image = axis.imshow(
        values,
        origin="lower",
        aspect="auto",
        extent=[log_moneyness.min(), log_moneyness.max(), maturities.min(), maturities.max()],
        cmap="viridis",
    )
    axis.set_xlabel("log-moneyness k")
    axis.set_ylabel("maturity T")
    axis.set_title(title)
    figure.colorbar(image, ax=axis, label=label)
    figure.tight_layout()
    if path is not None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=160, bbox_inches="tight")
    return figure, axis
