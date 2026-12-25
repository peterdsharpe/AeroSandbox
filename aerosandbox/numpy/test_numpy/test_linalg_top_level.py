import pytest
import aerosandbox.numpy as np
import casadi as cas


def test_cross_1D_input():
    a = np.array([1, 1, 1])
    b = np.array([1, 2, 3])

    cas_a = cas.DM(a)
    cas_b = cas.DM(b)

    correct_result = np.cross(a, b)
    cas_correct_result = cas.DM(correct_result)

    assert np.all(np.cross(a, cas_b) == cas_correct_result)
    assert np.all(np.cross(cas_a, b) == cas_correct_result)
    assert np.all(np.cross(cas_a, cas_b) == cas_correct_result)


def test_cross_2D_input_last_axis():
    a = np.tile(np.array([1, 1, 1]), (3, 1))
    b = np.tile(np.array([1, 2, 3]), (3, 1))

    cas_a = cas.DM(a)
    cas_b = cas.DM(b)

    correct_result = np.cross(a, b)
    cas_correct_result = cas.DM(correct_result)

    assert np.all(np.cross(a, cas_b) == cas_correct_result)
    assert np.all(np.cross(cas_a, b) == cas_correct_result)
    assert np.all(np.cross(cas_a, cas_b) == cas_correct_result)


def test_cross_2D_input_first_axis():
    a = np.tile(np.array([1, 1, 1]), (3, 1)).T
    b = np.tile(np.array([1, 2, 3]), (3, 1)).T

    cas_a = cas.DM(a)
    cas_b = cas.DM(b)

    correct_result = np.cross(a, b, axis=0)
    cas_correct_result = cas.DM(correct_result)

    assert np.all(np.cross(a, cas_b, axis=0) == cas_correct_result)
    assert np.all(np.cross(cas_a, b, axis=0) == cas_correct_result)
    assert np.all(np.cross(cas_a, cas_b, axis=0) == cas_correct_result)


def test_cross_of_single_vectors_agrees_with_numpy():
    """Two arrays of floats take a shortcut. Everything else must not, such as a row of a table, with its own index."""
    import numpy as onp
    import pandas as pd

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

    small = onp.array(
        [100, 120, 90], dtype=onp.int8
    )  # The result is too large for int8
    np.testing.assert_array_equal(np.cross([1, 2, 3], small), [-180, 210, -80])


if __name__ == "__main__":
    pytest.main()
