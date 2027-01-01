import aerosandbox.numpy as np
import casadi as cas
import pytest


@pytest.mark.parametrize(
    "x, derivative_degree, expected",
    [
        ([-1, 0, 1], 2, [1, -2, 1]),
        ([-2, -1, 0, 1, 2], 2, [-1 / 12, 4 / 3, -5 / 2, 4 / 3, -1 / 12]),
        ([0, 1, 2, 3, 4], 3, [-5 / 2, 9, -12, 7, -3 / 2]),
        (
            range(9),
            1,
            [-761 / 280, 8, -14, 56 / 3, -35 / 2, 56 / 5, -14 / 3, 8 / 7, -1 / 8],
        ),
    ],
)
def test_published_coefficients(x, derivative_degree, expected):
    """From tables 1 and 3 of Fornberg's paper (see the docstring of the function)."""
    assert np.finite_difference_coefficients(
        x=x, x0=0, derivative_degree=derivative_degree
    ) == pytest.approx(np.array(expected))


@pytest.mark.parametrize("derivative_degree", [1, 2, 3])
def test_exact_for_polynomials_on_uneven_grids(derivative_degree):
    x = np.array([-1.0, 0.5, 0.7, 2.0, 3.5])
    polynomial = np.polynomial.Polynomial([3, -1, 2, 0.5, -0.3])
    expected = polynomial.deriv(derivative_degree)(0.4)

    for grid in (x, cas.DM(x)):
        coefficients = np.finite_difference_coefficients(
            x=grid, x0=0.4, derivative_degree=derivative_degree
        )
        assert float(np.dot(coefficients, polynomial(x))) == pytest.approx(expected)


def test_x0_as_a_list():
    """`x0` as a list is an array, as in 4.x: `0 * [0.5]` gave an empty array without an error."""
    for x0 in ([0.5], [0.5, 1.0]):
        coefficients = np.finite_difference_coefficients([-1.0, 0.0, 1.0], x0)
        assert np.shape(coefficients) == (len(x0), 3)
        assert coefficients == pytest.approx(np.finite_difference_coefficients([-1.0, 0.0, 1.0], np.array(x0)))


def test_too_few_points():
    with pytest.raises(ValueError, match="at least"):
        np.finite_difference_coefficients(x=[0, 1], x0=0, derivative_degree=2)
    with pytest.raises(ValueError, match=">= 1"):
        np.finite_difference_coefficients(x=[0, 1], x0=0, derivative_degree=0)
