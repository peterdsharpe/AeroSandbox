"""What `test_matches_numpy.py` does not cover, which compares the repaired operations with NumPy."""

import aerosandbox.numpy as np
import casadi as cas
import pytest


def test_masks_that_can_not_select():
    x = cas.MX.sym("x", 4)
    with pytest.raises(TypeError, match="np.where"):
        x[x > 0]
    with pytest.raises(IndexError, match="shape"):
        x[np.array([True, False])]
