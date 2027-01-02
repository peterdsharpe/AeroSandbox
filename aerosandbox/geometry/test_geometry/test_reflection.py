import casadi as cas
import pytest

import aerosandbox.numpy as np
from aerosandbox.geometry.common import reflect_over_XZ_plane


@pytest.mark.parametrize("array_type", [np.array, cas.DM])
def test_reflection(array_type):
    """Works on a single point, and on points in rows, of which there may be three, too, and on batches of any shape."""
    mirror = np.array([1, -1, 1])
    points = np.arange(1, 13).reshape((4, 3))
    for given in (points[0], points[:1], points[:3], points):
        result = reflect_over_XZ_plane(array_type(given))
        assert result.flatten() == pytest.approx((given * mirror).flatten())

    with pytest.raises(ValueError, match=r"of shape \(\.\.\., 3\)"):
        reflect_over_XZ_plane(array_type(points.T))


def test_shapes_that_are_not_points():
    assert reflect_over_XZ_plane(np.ones((2, 1, 3)))[..., 1] == pytest.approx(-np.ones((2, 1)))  # A batch of points
    for shape in [(3, 1), (2, 3, 4)]:
        with pytest.raises(ValueError, match=r"of shape \(\.\.\., 3\)"):
            reflect_over_XZ_plane(np.ones(shape))
