"""What `test_matches_numpy.py` does not cover, which compares these functions with NumPy."""

import aerosandbox.numpy as np
import casadi as cas
import pytest


def test_ends_are_exact():
    """Points at the root and tip of a wing, for example, must not move by rounding."""
    for function in (np.linspace, np.cosspace, np.sinspace):
        points = function(0.1, 0.7, 23)
        assert (points[0], points[-1]) == (0.1, 0.7)
        assert np.all(np.diff(points) > 0)


def test_geomspace_casadi():
    """This used to return linearly-spaced values, and to fail for symbolic ends."""
    x = cas.MX.sym("x")
    result = cas.Function("f", [x], [np.geomspace(x, 1e4, 5)])(1)
    assert result.full().flatten() == pytest.approx([1, 10, 100, 1000, 10000])

    with pytest.raises(ValueError, match="positive"):
        np.geomspace(cas.DM(-1), 1e4, 5)
