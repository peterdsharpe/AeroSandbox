"""What `test_matches_numpy.py` does not cover, which compares these functions with NumPy."""

from aerosandbox.numpy.array import array, length
import pytest
import aerosandbox.numpy as np
import casadi as cas


def test_array_casadi_contents_with_dtype():
    """array() with CasADi contents and a (numeric) dtype should ignore the
    dtype and build a CasADi array, as documented (regression test: it used
    to route to numpy.array() and crash with ValueError). An explicit object
    dtype keeps returning a NumPy object-array."""
    x = cas.MX.sym("x")

    a = array([x, 2], dtype=float)
    assert isinstance(a, cas.MX)
    assert a.shape == (2, 1)

    obj = array([x, x], dtype="O")
    assert isinstance(obj, np.ndarray)
    assert obj.dtype == object

    # Pure-numeric inputs still honor dtype:
    b = array([1, 2], dtype=float)
    assert isinstance(b, np.ndarray)
    assert b.dtype == float


def test_length_of_numbers():
    for x in (5, 5.0, np.array(5), np.array([5]), [5]):
        assert length(x) == 1
    assert length([1, 2, 3]) == length(np.array([1, 2, 3])) == 3
    assert length(np.ones((3, 2))) == 3


def test_length_of_list_of_casadi_types():
    """length() of a Python list of CasADi expressions must be the list
    length. (Guards against the regression from commit f45b11a4, where an
    asarray()-based length() raised TypeError internally and returned 1,
    giving Wing.mesh_body() empty face arrays and crashing the VLM with an
    IndexError.)"""
    x = cas.MX.sym("x")

    assert length([x, x, x]) == 3
    assert length([x]) == 1
    assert length([x * 2, x**2]) == 2
    assert length((x, x)) == 2
    assert length([cas.DM(1), cas.DM(2)]) == 2
    assert length([cas.SX.sym("y"), cas.SX.sym("z")]) == 2
    assert length([x, 2.0, np.array(3)]) == 3

    # CasADi arrays themselves (always 2D internally):
    assert length(x) == 1
    assert length(cas.MX.sym("v", 4)) == 4
    assert length(cas.MX.sym("r", 1, 4)) == 4

    # A list of CasADi matrices has the length of the *list* (like len()).
    # Wing.mesh_thin_surface() relies on this to count spanwise strips.
    strips = [cas.MX.sym(f"s{i}", 7, 3) for i in range(5)]
    assert length(strips) == 5


def test_zeros_like_and_friends_casadi():
    """For a CasADi matrix, these used to return a 1D array. CasADi vectors, which always have
    two dimensions, still count as 1D arrays."""
    matrix = cas.DM(np.ones((3, 2)))
    column = cas.DM(np.ones(3))
    for x, shape in [(matrix, (3, 2)), (column, (3,)), (column.T, (3,))]:
        assert np.array_equal(np.zeros_like(x), np.zeros(shape))
        assert np.array_equal(np.ones_like(x), np.ones(shape))
        assert np.array_equal(np.full_like(x, 7.0), np.full(shape, 7.0))
        assert np.empty_like(x).shape == shape
    assert np.empty_like(np.ones((3, 2))).shape == (3, 2)
    assert np.array_equal(np.full_like(np.ones(3), 7), [7, 7, 7])


def test_concatenate_casadi_empty_slice():
    """An empty slice of a one-element vector used to add a row."""
    one = cas.DM([3.0])
    result = np.concatenate([one, one[1:], cas.DM([4.0, 5.0])])
    assert result.full().flatten() == pytest.approx([3, 4, 5])


def test_assert_equal_shape():
    a, b = np.array([1, 2, 3]), np.array([1, 2, 3, 4])
    np.assert_equal_shape([a, a])
    np.assert_equal_shape({"a": a, "also a": a})
    np.assert_equal_shape([2, 3, 4])
    with pytest.raises(ValueError):
        np.assert_equal_shape([a, b])
    with pytest.raises(ValueError, match="span, chord"):
        np.assert_equal_shape({"span": a, "chord": b})


def test_errors_for_shapes_that_casadi_does_not_have():
    x = cas.MX.sym("x", 4)
    for function in (
        lambda: np.stack([x, x], axis=2),
        lambda: np.stack([x, np.ones((4, 1))]),
        lambda: np.reshape(x, (2, 2, 1)),
        lambda: np.tile(x, (2, 1, 1)),
        lambda: np.hstack([x, x]),
        lambda: np.sum(x, axis=2),
        lambda: np.sum(x, axis=-2),  # A vector has no such axis.
    ):
        with pytest.raises(ValueError):
            function()
    with pytest.raises(NotImplementedError, match="square"):
        np.diag(cas.MX.sym("A", 2, 3))
