import pytest

import aerosandbox.numpy as np
from aerosandbox.geometry.nosecone_shapes import LV_haack, haack_series, karman, tangent


@pytest.mark.parametrize("shape, C", [(karman, 0), (LV_haack, 1 / 3), (tangent, 2 / 3)])
def test_haack_series(shape, C):
    """
    The volume of a Haack-series body is (1/2 + 3/16 C) times that of the cylinder around it. At a quarter of the
    length, theta is 60 degrees in https://en.wikipedia.org/wiki/Nose_cone_design#Haack_series.
    """
    x = np.cosspace(0, 1, 1001)
    radius = shape(x)
    assert radius == pytest.approx(haack_series(x, C=C))
    assert radius[[0, -1]] == pytest.approx([0, 1], abs=1e-6)
    assert np.trapezoid(radius**2, x) == pytest.approx(1 / 2 + 3 / 16 * C, rel=1e-4)
    square = (np.pi / 3 - 3**0.5 / 4 + C * 3 * 3**0.5 / 8) / np.pi
    assert shape(0.25) == pytest.approx(square**0.5)
