import numpy as np
import pytest

from fmeta.engine.grid import BiasSettings
from fmeta.engine.pilot import adapt


def test_unbiased_fluctuations_set_separate_bounded_hill_scales():
    original = BiasSettings(sigma_s=0.03, sigma_rho=0.2)
    y = np.array([[0.4, 1.0], [0.40001, 4.0], [0.4, 1.5]])
    calibrated = adapt(original, y)
    assert calibrated.sigma_s == pytest.approx(0.015)
    assert calibrated.sigma_rho == pytest.approx(0.4)
    assert calibrated.height == pytest.approx(0.05 * original.kT)
    assert calibrated.height < original.height
    with pytest.raises(ValueError, match="two finite"):
        adapt(original, y[:1])
