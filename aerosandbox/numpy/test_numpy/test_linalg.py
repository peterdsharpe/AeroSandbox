"""What `test_matches_numpy.py` does not cover, which compares these functions with NumPy."""

import aerosandbox as asb
import aerosandbox.numpy as np
import casadi as cas
import numpy as onp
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
    # The names of version 4 work until version 6
    with pytest.warns(DeprecationWarning, match="`x` is now `a`"):
        assert np.inner(x=x, y=y) == 35  # ty: ignore[missing-argument, unknown-argument]  # On purpose
    with pytest.warns(DeprecationWarning, match="`y` is now `b`"):
        assert np.outer(x, y=y, manual=True) == np.outer(x, y, manual=True)  # ty: ignore[no-matching-overload]  # On purpose
    for product in (np.inner, np.outer):  # `manual` by position, as version 4 took it
        with pytest.raises(TypeError, match="give `manual` by name"):
            product(x, y, True)  # ty: ignore[too-many-positional-arguments, no-matching-overload]  # On purpose


def test_norms_that_unknowns_do_not_have():
    matrix = asb.Opti().variable(init_guess=np.eye(2))
    for ord in (2, -2, 3, "nuc"):
        with pytest.raises((ValueError, NotImplementedError), match="ord"):
            np.linalg.norm(matrix, ord=ord)
    with pytest.raises((ValueError, NotImplementedError), match="ord"):
        np.linalg.norm(matrix[0], ord="nuc")
    with pytest.raises((ValueError, NotImplementedError), match="ord"):
        np.linalg.norm(matrix, ord="fro", axis=0)


def test_cross_with_an_invalid_axis():
    with pytest.raises(ValueError, match="axis"):
        np.cross(cas.DM([1, 2, 3]), cas.DM([4, 5, 7]), axis=2)


def test_cross_of_single_vectors_agrees_with_numpy():
    """Two arrays of floats take a shortcut. Everything else must not, such as a row of a table, with its own index."""
    pd = pytest.importorskip("pandas")

    a, b = onp.array([1.1, 2.3, -3.7]), onp.array([1.0, 2.0, 3.0])
    np.testing.assert_allclose(np.cross(a, b), [14.3, -7, -0.1])
    for second in (
        pd.Series(b, index=[2, 1, 0]),
        pd.Series(b, index=["x", "y", "z"]),
        b.tolist(),
        b.astype(int),
        b.astype("float32"),
    ):
        result = np.cross(a, second)
        assert result.dtype == float
        np.testing.assert_array_equal(result, onp.cross(a, onp.asarray(second)))

    # The result is too large for the type of the input.
    small = onp.array([100, 120, 90], dtype="int8")
    np.testing.assert_array_equal(np.cross([1, 2, 3], small), [-180, 210, -80])
