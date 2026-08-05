import numpy as np

from asr_lsv_operator.lsv import (
    constant_backbone_moment,
    leverage_squared_from_projection,
    projection_residual,
)


def test_constant_backbone_projection_is_exact() -> None:
    local_variance = np.array([[0.04, 0.05], [0.06, 0.07]])
    moment = constant_backbone_moment(0.05, local_variance.shape)
    ell2 = leverage_squared_from_projection(local_variance, moment)
    residual = projection_residual(ell2, moment, local_variance)
    assert np.allclose(residual, 0.0, atol=1.0e-14)
