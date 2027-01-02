"""The gradients, and CasADi types, are in `test_matches_numpy.py`."""

from typing import Any

import aerosandbox.numpy as np
from aerosandbox.numpy.integrate_discrete import (
    integrate_discrete_intervals,
    integrate_discrete_squared_curvature,
)
import pytest
from scipy.integrate import quad

X = np.array([0, 0.5, 1.7, 1.9, 3.2, 5.0, 8.0, 8.6])  # An uneven grid


@pytest.mark.parametrize(
    "aliases, first_and_last_point",
    [
        (["forward_euler", "forward", "euler_forward", "left", "left_riemann"], (1, 0)),
        (
            ["backward_euler", "backward", "euler_backward", "right", "right_riemann"],
            (0, 1),
        ),
        (["trapezoidal", "trapezoid", "trapz"], (0.5, 0.5)),
    ],
)
def test_methods_that_use_two_points(aliases, first_and_last_point):
    f = np.exp(X / 3)
    first, last = first_and_last_point
    average = first * f[:-1] + last * f[1:]
    for method in aliases:
        result = integrate_discrete_intervals(f, X, method=method)
        assert result == pytest.approx(average * np.diff(X))
        result = integrate_discrete_intervals(f, X, method=method, multiply_by_dx=False)
        assert result == pytest.approx(average)
    assert integrate_discrete_intervals(f, method=method) == pytest.approx(average)


@pytest.mark.parametrize(
    "aliases, degree, inner",
    [
        (["forward_simpson", "simpson_forward", "simpson"], 2, slice(None, -1)),
        (["backward_simpson", "simpson_backward"], 2, slice(1, None)),
        (["cubic", "cubic_spline"], 3, slice(1, -1)),
    ],
)
def test_methods_that_look_beyond_the_interval(aliases, degree, inner):
    """
    Each interval is exact for polynomials of the method's degree, on any grid, except for those at the ends, where
    points are missing. There, "lower_order" is still exact for polynomials of a lower degree.
    """

    def integrals(degree):
        coefficients = np.array([1.0, -2.0, 3.0, 0.5])[: degree + 1]
        polynomial = np.polynomial.Polynomial(coefficients)
        return polynomial(X), np.diff(polynomial.integ()(X))

    for method in aliases:
        f, expected = integrals(degree)
        result = integrate_discrete_intervals(f, X, method=method)
        assert result[inner] == pytest.approx(expected[inner])

        inner_result = integrate_discrete_intervals(
            f, X, method=method, method_endpoints="ignore"
        )
        assert inner_result == pytest.approx(expected[inner])
        inner_average = integrate_discrete_intervals(
            f, X, method=method, method_endpoints="ignore", multiply_by_dx=False
        )
        assert inner_average == pytest.approx((expected / np.diff(X))[inner])

        f, expected = integrals(degree - 1)
        assert integrate_discrete_intervals(f, X, method=method) == pytest.approx(
            expected
        )


def test_hermite_simpson_exactness():
    """Each interval should be exact for parabolas on any spacing, and each pair of
    intervals (i.e., Simpson's rule) exact for cubics if its middle point is centered."""
    x = np.array([0, 1, 3, 4, 4.5, 6, 7])
    result = integrate_discrete_intervals(x**2, x, method="hermite_simpson")
    assert np.allclose(result, np.diff(x**3 / 3))

    x = np.array([0, 1, 2, 4, 6, 7, 8])
    result = integrate_discrete_intervals(x**3, x, method="hermite_simpson")
    assert np.allclose(result[::2] + result[1::2], np.diff(x[::2] ** 4 / 4))


@pytest.mark.parametrize("n_points", [1, 2, 10])
def test_hermite_simpson_needs_odd_number_of_points(n_points):
    x = np.linspace(0, 1, n_points)
    with pytest.raises(ValueError, match="odd number of points"):
        integrate_discrete_intervals(x, x, method="hermite_simpson")


@pytest.mark.parametrize(
    "method, order", [("simpson", 3), ("backward_simpson", 3), ("cubic", 4)]
)
def test_periodic_endpoints(method, order):
    """
    The result should not depend on where the period starts, and the end intervals should be as accurate as the others.
    """

    def f(x):
        return np.exp(np.sin(x))

    def integrate(n_intervals, start, method_endpoints="periodic"):
        x = start + np.linspace(0, 2 * np.pi, n_intervals + 1)
        return integrate_discrete_intervals(
            f(x), x, method=method, method_endpoints=method_endpoints
        )

    ### Move the start by 5 intervals
    result = integrate(20, start=0)
    assert np.length(result) == 20
    assert integrate(20, start=2 * np.pi * 5 / 20) == pytest.approx(np.roll(result, -5))
    assert integrate(20, start=0, method_endpoints="ignore") == pytest.approx(
        result[method != "simpson" : -1 if method != "backward_simpson" else None]
    )

    ### Check the first and last interval with accurate integrals
    def max_error(n_intervals):
        x = np.linspace(0, 2 * np.pi, n_intervals + 1)
        result = integrate(n_intervals, start=0)
        return max(
            abs(result[i] - quad(f, x[i], x[i + 1], epsabs=1e-14)[0])
            for i in (0, n_intervals - 1)
        )

    # The error of one interval is one order smaller than that of the whole integral.
    assert np.log2(max_error(40) / max_error(80)) > order + 0.7


def test_periodic_endpoints_need_periodic_data():
    x = np.linspace(0, 2 * np.pi, 21)[:-1]  # Lacks the last point
    with pytest.raises(ValueError, match="next period"):
        integrate_discrete_intervals(
            np.sin(x), x, method="cubic", method_endpoints="periodic"
        )
    torch = pytest.importorskip("torch")
    with pytest.raises(ValueError, match="next period"):  # Also of PyTorch, which gave a result
        integrate_discrete_intervals(torch.tensor(np.sin(x)), torch.tensor(x), method="cubic", method_endpoints="periodic")


def test_batches_and_the_columns_of_version_4():
    """
    A batch has its points along the last axis; what AeroSandbox 4 laid out as columns, with the points first, raises an
    error that says to pass `f.T`, where it would give an empty or constant result.
    """
    f = np.cos(X)[:, None] * np.array([1.0, 2.0, 3.0])  # Columns, (8, 3)
    x = X[:, None] * np.ones(3)
    for f_4, x_4 in [(f[:, :1], X[:, None]), (f, x), (f, X[::-1])]:
        for method in ("trapezoidal", "cubic", "simpson"):
            with pytest.raises(ValueError, match=r"pass `f\.T`"):
                integrate_discrete_intervals(f_4, x_4, method=method)
    for method in ("trapezoidal", "cubic", "simpson", "backward_simpson"):
        rows = [integrate_discrete_intervals(row, X, method=method) for row in f.T]
        assert integrate_discrete_intervals(f.T, x.T, method=method) == pytest.approx(np.stack(rows))
        assert integrate_discrete_intervals(f.T, X, method=method) == pytest.approx(np.stack(rows))
    periodic = np.sin(X / X[-1] * 2 * np.pi)[None, :] * np.array([[1.0], [2.0]])
    assert integrate_discrete_intervals(periodic, X, method="cubic", method_endpoints="periodic") == pytest.approx(
        np.stack([integrate_discrete_intervals(row, X, method="cubic", method_endpoints="periodic") for row in periodic])
    )
    assert np.shape(integrate_discrete_intervals(np.zeros((0, 8)), X)) == (0, 7)  # An empty batch
    assert np.shape(integrate_discrete_squared_curvature(np.zeros((0, 8)), X)) == (0, 7)


def test_batches_without_x_or_dx_raise_an_error_with_the_cure():
    """
    AeroSandbox 4 integrated an `f` of two axes along its columns without `x`, or with `multiply_by_dx=False`, without an
    error. Version 5 would take its rows: an error says so, and its cures give the rows and the columns.
    """
    f = np.cos(X)[:, None] * np.array([1.0, 2.0, 3.0])  # Columns, (8, 3)
    for f_2 in (f, f.T, f[None]):
        with pytest.raises(ValueError, match=r"without `x`.*np\.arange\(f\.shape\[-1\]\)"):
            integrate_discrete_intervals(f_2)
        with pytest.raises(ValueError, match=r"without `x`"):
            integrate_discrete_intervals(f_2, multiply_by_dx=False)
        with pytest.raises(ValueError, match=r"`multiply_by_dx=False`.*np\.diff\(x\)"):
            integrate_discrete_intervals(f_2, np.arange(f_2.shape[-1]), multiply_by_dx=False)
    # The cures: for the rows of `f.T`, as a loop over them; for the columns of `f`, the same, transposed
    rows = np.stack([integrate_discrete_intervals(row) for row in f.T])
    assert integrate_discrete_intervals(f.T, np.arange(f.shape[0])) == pytest.approx(rows)
    averages = np.stack([integrate_discrete_intervals(row, X, multiply_by_dx=False) for row in f.T])
    assert integrate_discrete_intervals(f.T, X) / np.diff(X) == pytest.approx(averages)


def test_bools_and_one_number():
    """Bools are the numbers 0 and 1, alone as in a batch (`True + True` is `True`); one number `f` says what it is."""
    f = np.array([False, True, True, True])
    assert integrate_discrete_intervals(f) == pytest.approx([0.5, 1, 1])
    assert integrate_discrete_intervals(f[None, :], np.arange(4)) == pytest.approx(np.array([[0.5, 1, 1]]))
    for f_0 in (2.0, np.array(2.0)):
        with pytest.raises(ValueError, match="`f` is one number"):
            integrate_discrete_intervals(f_0)
        with pytest.raises(ValueError, match="`f` is one number"):
            integrate_discrete_squared_curvature(f_0)
    assert integrate_discrete_intervals(2.0, X) == pytest.approx(2 * np.diff(X))  # With points, it broadcasts


def test_midpoint_deprecation_warning():
    """The old alias 'midpoint' warns with a `DeprecationWarning` that says what to write, and computes the
    trapezoidal result (regression test: it used to raise the warning class as an exception)."""
    x = np.linspace(0, 10, 11)
    f = x**2

    with pytest.warns(DeprecationWarning, match='method="trapezoidal"'):
        result = integrate_discrete_intervals(f, x, method="midpoint")

    expected = integrate_discrete_intervals(f, x, method="trapezoidal")
    assert np.allclose(result, expected)


def test_cubic_with_few_points():
    """With two points, the cubic method used to return an empty array, whose sum is 0."""
    for n in (2, 3):
        x = np.arange(n) * 2.0
        result = integrate_discrete_intervals(3 * x + 1, x, method="cubic")
        assert result == pytest.approx(np.diff(1.5 * x**2 + x))


@pytest.mark.parametrize(
    "method, degree", [("cubic", 3), ("simpson", 2), ("hybrid_simpson_cubic", 2)]
)
def test_squared_curvature(method, degree):
    """Each interval is exact for polynomials, on any grid. For x**3, it is the integral of (6 x)**2."""
    expected = {2: 4 * np.diff(X), 3: 12 * np.diff(X**3)}[degree]
    result = integrate_discrete_squared_curvature(X**degree, X, method=method)
    assert result == pytest.approx(expected)

    n = np.arange(6)
    assert integrate_discrete_squared_curvature(
        n**degree, method=method
    ) == pytest.approx(
        integrate_discrete_squared_curvature(n**degree, n, method=method)
    )


def test_squared_curvature_of_a_sine_wave():
    """The integral of sin(x)**2 over a period is pi."""
    x = np.linspace(0, 2 * np.pi, 200)
    for method in ("cubic", "simpson", "hybrid_simpson_cubic"):
        result = integrate_discrete_squared_curvature(np.sin(x), x, method=method)
        assert np.sum(result) == pytest.approx(np.pi, rel=2e-3)


def test_squared_curvature_with_few_points():
    x = np.array([0.0, 1.0, 3.0])
    for method in ("cubic", "simpson", "hybrid_simpson_cubic"):
        result = integrate_discrete_squared_curvature(x**2, x, method=method)
        assert result == pytest.approx([4, 8])
        with pytest.raises(ValueError):
            integrate_discrete_squared_curvature(x[:2], x[:2], method=method)


def test_invalid_options():
    options: list[dict[str, Any]] = [
        {"method": "nope"},
        {"method": "cubic", "method_endpoints": "nope"},
    ]
    for kwargs in options:
        with pytest.raises(ValueError, match="nope"):
            integrate_discrete_intervals(X**2, X, **kwargs)
    with pytest.raises(ValueError):
        integrate_discrete_squared_curvature(X**2, X, method="nope")  # ty: ignore[invalid-argument-type]  # On purpose


def test_available_in_np_namespace():
    """The trapz() deprecation message tells users to migrate to
    asb.numpy.integrate_discrete_intervals, so that name (and its sibling)
    must be importable from the aerosandbox.numpy namespace (regression
    test: they used to raise AttributeError)."""
    assert np.integrate_discrete_intervals is integrate_discrete_intervals
    assert (
        np.integrate_discrete_squared_curvature is integrate_discrete_squared_curvature
    )
