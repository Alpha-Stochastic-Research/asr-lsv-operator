import numpy as np

from asr_lsv_operator.black import (
    implied_volatility_from_normalized_call,
    normalized_black_call,
)


def test_black_inversion_round_trip() -> None:
    maturity = 1.25
    k = -0.10
    volatility = 0.27
    price = float(normalized_black_call(k, maturity, volatility))
    recovered = implied_volatility_from_normalized_call(price, k, maturity)
    assert np.isclose(recovered, volatility, atol=1.0e-10)


def test_zero_maturity_returns_intrinsic() -> None:
    k = -0.20
    price = float(normalized_black_call(k, 0.0, 0.30))
    assert np.isclose(price, max(1.0 - np.exp(k), 0.0))
