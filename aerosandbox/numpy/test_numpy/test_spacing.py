"""What `test_matches_numpy.py` does not cover, which compares these functions with NumPy."""

import aerosandbox as asb
import aerosandbox.numpy as np
import pytest


def test_ends_are_exact():
    """Points at the root and tip of a wing, for example, must not move by rounding."""
    for function in (np.linspace, np.cosspace, np.sinspace):
        points = function(0.1, 0.7, 23)
        assert (points[0], points[-1]) == (0.1, 0.7)
        assert np.all(np.diff(points) > 0)
        # As `linspace()`, one point is the start, and none is none (sinspace gave the stop, and raised)
        assert function(0.1, 0.7, 1).tolist() == [0.1] and function(0.1, 0.7, 0).shape == (0,)
    assert np.sinspace(0.1, 0.7, 1, reverse_spacing=True).tolist() == [0.1]
    assert tuple(np.sinspace(0.1, 0.7, 23, reverse_spacing=True)[[0, -1]]) == (0.1, 0.7)
    fractions = 1 - np.cos(np.linspace(0, np.pi / 2, 10))
    fractions[-1] = 1
    assert np.sinspace(0, 1, 10).tolist() == fractions.tolist()  # The bits of 4.x


def test_geomspace_of_unknowns():
    """This used to return linearly-spaced values, and to fail for symbolic ends."""
    opti = asb.Opti()
    result = opti.value(np.geomspace(opti.parameter(1), 1e4, 5))
    assert result == pytest.approx([1, 10, 100, 1000, 10000])
