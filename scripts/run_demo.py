"""Run a deterministic end-to-end ASR LSVGuard sanity check."""
from __future__ import annotations

import numpy as np

from asr_lsv_operator.data import build_synthetic_dataset
from asr_lsv_operator.lsv import projection_residual


def main() -> None:
    states, metadata = build_synthetic_dataset(n_states=3, seed=20260805)
    state = states[0]
    residual = projection_residual(
        state.leverage_squared,
        state.conditional_moment,
        state.local_variance,
    )
    print("ASR LSVGuard deterministic demo")
    print(f"grid: {metadata['t_grid'].shape}")
    print(f"quotes: {state.quotes.shape[0]}")
    print(f"minimum butterfly margin: {state.g_margin.min():.6f}")
    print(f"minimum calendar margin: {state.calendar_margin.min():.6f}")
    print(f"maximum projection residual: {np.abs(residual).max():.3e}")


if __name__ == "__main__":
    main()
