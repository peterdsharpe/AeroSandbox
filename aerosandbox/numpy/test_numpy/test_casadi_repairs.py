"""What `test_matches_numpy.py` does not cover, which compares the repaired operations with NumPy."""

import aerosandbox.numpy as np
import casadi as cas
import pandas as pd
import pytest


def test_masks():
    x = cas.MX.sym("x", 4)
    mask = pd.Series([False, True, True, False], dtype="boolean")  # Not NumPy's type
    assert x[mask].shape == (2, 1)

    for condition in (x > 0, (x > 0) * (x < 9)):
        with pytest.raises(TypeError, match="np.where"):
            x[condition]
    with pytest.raises(IndexError, match="shape"):
        x[np.array([True, False])]

    index = cas.MX.sym("index", 4)  # Not a condition
    assert x[index].shape == (4, 1)
