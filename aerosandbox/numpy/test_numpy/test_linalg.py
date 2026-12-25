"""What `test_matches_numpy.py` does not cover, which compares these functions with NumPy."""

import aerosandbox.numpy as np
import casadi as cas
import pytest


@pytest.mark.parametrize("to_array", [np.array, cas.DM])
def test_inv_symmetric_3x3(to_array):
    """The elements come in the order 11, 22, 33, 12, 23, 13."""

    def pack(matrix):
        return [
            matrix[i, j] for i, j in [(0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2)]
        ]

    matrix = np.array([[4.0, 1.0, 1.5], [1.0, 5.0, 2.0], [1.5, 2.0, 6.0]])
    inverse = np.linalg.inv_symmetric_3x3(*pack(to_array(matrix)))
    assert [float(a) for a in inverse] == pytest.approx(pack(np.linalg.inv(matrix)))


def test_manual_products():
    """For sequences of anything that can be multiplied, these use only Python."""
    x, y = [1, 2, 3], [4, 5, 7]
    assert np.dot(x, y, manual=True) == np.linalg.inner(x, y, manual=True) == 35
    assert np.linalg.outer(x, y, manual=True) == [[4, 5, 7], [8, 10, 14], [12, 15, 21]]
    assert np.cross(x, y, manual=True) == (-1, 5, -3)


def test_norms_that_casadi_types_do_not_have():
    matrix, vector = cas.MX.sym("A", 2, 2), cas.MX.sym("x", 3)
    with pytest.raises(NotImplementedError, match="spectral"):
        np.linalg.norm(matrix, ord=2)
    with pytest.raises(ValueError, match="axis"):
        np.linalg.norm(matrix, ord="fro", axis=0)
    for x in (matrix, vector):
        with pytest.raises(ValueError, match="ord"):
            np.linalg.norm(x, ord="nuc")


def test_cross_with_an_invalid_axis():
    with pytest.raises(ValueError, match="axis"):
        np.cross(cas.DM([1, 2, 3]), cas.DM([4, 5, 7]), axis=2)
