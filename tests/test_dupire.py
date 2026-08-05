import numpy as np

from asr_lsv_operator.dupire import dupire_from_log_variance
from asr_lsv_operator.surfaces import make_surface_grid


def test_flat_black_dupire_identity() -> None:
    maturities, log_moneyness, t_grid, _ = make_surface_grid(15, 21)
    volatility = 0.24
    q = np.full_like(t_grid, np.log(volatility**2))
    result = dupire_from_log_variance(q, maturities, log_moneyness)
    assert np.allclose(result.local_variance, volatility**2, atol=1.0e-10)
    assert np.allclose(result.g_margin, 1.0, atol=1.0e-10)
    assert np.allclose(result.calendar_margin, 1.0, atol=1.0e-10)
