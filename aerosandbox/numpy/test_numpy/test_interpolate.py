import aerosandbox as asb
import aerosandbox.numpy as np
import numpy as onp
import pytest
import casadi as cas


def test_interp():
    x_np = np.arange(5)
    y_np = x_np + 10

    for x, y in zip([x_np, cas.DM(x_np)], [y_np, cas.DM(y_np)]):
        assert np.interp(0, x, y) == pytest.approx(10)
        assert np.interp(4, x, y) == pytest.approx(14)
        assert np.interp(0.5, x, y) == pytest.approx(10.5)
        assert np.interp(-1, x, y) == pytest.approx(10)
        assert np.interp(5, x, y) == pytest.approx(14)
        assert np.interp(-1, x, y, left=-10) == pytest.approx(-10)
        assert np.interp(5, x, y, right=-10) == pytest.approx(-10)
        assert np.interp(5, x, y, period=4) == pytest.approx(11)


def test_interp_period_negative_x():
    """interp() with `period` should wrap negative query points into the
    period, matching numpy.interp (regression test: the CasADi branch used
    fmod(), which is negative for negative x, causing extrapolation)."""
    xp = np.linspace(0, 360, 361)
    fp = np.sin(np.radians(xp))

    for x in [-90, -90.0, -450.0, -360.0, 270.0]:
        expected = np.interp(x, xp, fp, period=360)
        result = np.interp(cas.DM(x), xp, fp, period=360)
        assert float(result) == pytest.approx(expected, abs=1e-10), f"{x=}"

    # Same check with the breakpoint data given as CasADi types:
    for x in [-90.0, 270.0]:
        expected = np.interp(x, xp, fp, period=360)
        result = np.interp(x, cas.DM(xp), cas.DM(fp), period=360)
        assert float(result) == pytest.approx(expected, abs=1e-10), f"{x=}"


def _evaluate(f, x):
    """Evaluates f and its derivative (assumed elementwise) at x, through a CasADi symbol."""
    sym = cas.MX.sym("x", *cas.DM(x).shape)
    result = f(sym)
    function = cas.Function(
        "f", [sym], [result, cas.diag(cas.jacobian(cas.vec(result), cas.vec(sym)))]
    )
    return tuple(out.full() for out in function(x))


def test_interp_casadi_vector_matches_numpy():
    """A vector or matrix of symbolic x, inside and outside the table, at a knot, and with NaN."""
    xp = np.array([0.0, 1.0, 2.5, 4.0])
    fp = np.array([1.0, 3.0, 2.0, 5.0])
    x = np.array([-1.0, 0.3, 1.0, 3.0, 4.0, 6.0, np.nan, np.inf])

    value, derivative = _evaluate(lambda x: np.interp(x, xp, fp), x)
    assert value.reshape(-1) == pytest.approx(np.interp(x, xp, fp), nan_ok=True)
    assert derivative.reshape(-1)[:6] == pytest.approx([0, 2, -2 / 3, 2, 2, 0])

    x = np.reshape(x[:6], (2, 3))
    value, _ = _evaluate(lambda x: np.interp(x, xp, fp, left=-7, right=9), x)
    assert value == pytest.approx(np.interp(x, xp, fp, left=-7, right=9))


@pytest.mark.parametrize("x", [0.5, 2, np.float64(0.5), np.array([-1.0, 0.5, 9.0])])
def test_interp_numeric_x_symbolic_table(x):
    """np.float64 x with a symbolic fp used to raise an IndexError."""
    xp = np.array([0.0, 1.0, 2.5, 4.0])
    fp = np.array([1.0, 3.0, 2.0, 5.0])
    for table in [
        np.interp(x, xp, cas.MX(cas.DM(fp))),
        np.interp(x, cas.MX(cas.DM(xp)), fp),
    ]:
        assert cas.evalf(table).full().reshape(-1) == pytest.approx(
            np.interp(x, xp, fp)
        )


@pytest.mark.parametrize(
    "xp", [[10.0, 180.0, 300.0], [0.0, 90.0, 360.0], [-20.0, 180.0, 340.0]]
)
def test_interp_period_closes_the_loop(xp):
    """Between the last data point and the first one, `period` used to extrapolate."""
    fp = np.array([1.0, 2.0, 3.0])
    x = np.array([-370.0, 5.0, 100.0, 310.0, 350.0, 365.0])
    value, _ = _evaluate(lambda x: np.interp(x, xp, fp, period=360), x)
    assert value.reshape(-1) == pytest.approx(np.interp(x, xp, fp, period=360))


def test_interp_in_optimization():
    """The optimizer must not find values that the table does not have."""
    opti = asb.Opti()
    x = opti.variable(init_guess=0.5, lower_bound=0, upper_bound=9)
    y = np.interp(x, [0, 1, 2], [0, 1, 1.5])
    opti.minimize((y - 5) ** 2)
    sol = opti.solve(verbose=False)
    assert sol(y) == pytest.approx(1.5, abs=1e-4)


def test_interpn_linear():
    ### NumPy test

    def value_func_3d(x, y, z):
        return 2 * x + 3 * y - z

    x = np.linspace(0, 5, 10)
    y = np.linspace(0, 5, 20)
    z = np.linspace(0, 5, 30)
    points = (x, y, z)
    values = value_func_3d(*np.meshgrid(*points, indexing="ij"))

    point = np.array([2.21, 3.12, 1.15])
    value = np.interpn(points, values, point)
    assert value == pytest.approx(value_func_3d(*point))

    ### CasADi test
    point = cas.DM(point)
    value = np.interpn(points, values, point)
    assert value == pytest.approx(float(value_func_3d(point[0], point[1], point[2])))


def test_interpn_linear_multiple_samples():
    ### NumPy test

    def value_func_3d(x, y, z):
        return 2 * x + 3 * y - z

    x = np.linspace(0, 5, 10)
    y = np.linspace(0, 5, 20)
    z = np.linspace(0, 5, 30)
    points = (x, y, z)
    values = value_func_3d(*np.meshgrid(*points, indexing="ij"))

    point = np.array([[2.21, 3.12, 1.15], [3.42, 0.81, 2.43]])
    value = np.interpn(points, values, point)
    assert np.all(
        value
        == pytest.approx(value_func_3d(*[point[:, i] for i in range(point.shape[1])]))
    )
    assert np.length(value) == 2

    ### CasADi test
    point = cas.DM(point)
    value = np.interpn(points, values, point)
    value_actual = value_func_3d(
        *[np.array(point[:, i]) for i in range(point.shape[1])]
    )
    for i in range(np.length(value)):
        assert value[i] == pytest.approx(float(value_actual[i]))  # type: ignore[index]
    assert value.shape == (2,)  # type: ignore[union-attr]


def test_interpn_bspline_casadi():
    """
    The bspline method should interpolate seperable cubic multidimensional polynomials exactly.
    """

    def func(x, y, z):  # Sphere function
        return x**3 + y**3 + z**3

    x = np.linspace(-5, 5, 10)
    y = np.linspace(-5, 5, 20)
    z = np.linspace(-5, 5, 30)
    points = (x, y, z)
    values = func(*np.meshgrid(*points, indexing="ij"))

    point = np.array([0.4, 0.5, 0.6])
    value = np.interpn(points, values, point, method="bspline")

    assert value == pytest.approx(func(*point))


def test_interpn_bspline_matches_casadi():
    """The splines are fitted by SciPy, since CasADi needs minutes for a large table. Both
    must give the same spline, on an uneven grid with a different length for each axis."""
    x = np.array([0.0, 1.0, 1.5, 3.0])
    y = np.array([-2.0, -1.0, 1.0, 1.5, 2.0])
    z = np.linspace(0, 1, 6) ** 2
    values = np.random.default_rng(0).normal(size=(4, 5, 6))
    xi = np.random.default_rng(1).uniform(size=(20, 3)) * [3, 4, 1] - [0, 2, 0]
    reference = cas.interpolant("f", "bspline", [x, y, z], values.ravel(order="F"))

    assert np.interpn((x, y, z), values, xi, method="bspline") == pytest.approx(
        reference(xi.T).full()[0], rel=1e-9, abs=1e-9
    )

    with pytest.raises(ValueError, match="4 points"):
        np.interpn((x[:3], y, z), values[:3], xi, method="bspline", bounds_error=False)


def test_interpn_bspline_all_zero_values_shape():
    """The all-zeros-`values` workaround for the CasADi bspline bug should
    return the same shape as a nonzero table would (regression test: it used
    to return zeros with the shape of xi, i.e. (n_points, n_dimensions))."""
    x = np.linspace(0, 1, 5)
    y = np.linspace(0, 1, 6)
    points = (x, y)
    values_zero = np.zeros((5, 6))
    values_nonzero = np.ones((5, 6))

    ### Multiple query points
    xi = np.stack([np.linspace(0.1, 0.9, 7), np.linspace(0.2, 0.8, 7)], axis=1)
    result_zero = np.interpn(points, values_zero, xi, method="bspline")
    result_nonzero = np.interpn(points, values_nonzero, xi, method="bspline")
    assert result_zero.shape == result_nonzero.shape == (7,)
    assert result_zero == pytest.approx(0)

    ### Single (scalar-like) query point: both should return a float
    point = np.array([0.5, 0.5])
    result_zero = np.interpn(points, values_zero, point, method="bspline")
    result_nonzero = np.interpn(points, values_nonzero, point, method="bspline")
    assert isinstance(result_zero, float)
    assert isinstance(result_nonzero, float)
    assert result_zero == pytest.approx(0)

    ### Unknown query points: check that it runs and is zero
    xi_sym = cas.MX.sym("xi", 7, 2)
    result_sym = np.interpn(
        points, values_zero, xi_sym, method="bspline", bounds_error=False
    )
    assert result_sym.shape == (7,)
    value = cas.Function("f", [xi_sym], [result_sym])(xi)
    assert value.full() == pytest.approx(0)


def test_interpn_fill_value_None_does_not_mutate_xi():
    """interpn() with fill_value=None used to clamp out-of-bounds points by
    assigning into the caller's xi array in-place (regression test)."""
    x = np.linspace(0, 1, 5)
    points = (x,)
    values = 2 * x

    ### 2D NumPy xi
    xi = np.array([[-0.5], [0.5], [1.5]])
    xi_snapshot = xi.copy()
    result = np.interpn(
        points, values, xi, method="bspline", fill_value=None, bounds_error=False
    )
    assert np.all(xi == xi_snapshot)  # Caller's array must be unchanged
    assert result == pytest.approx([0.0, 1.0, 2.0])  # Clamped extrapolation

    ### 1D NumPy xi (goes through a reshaped view internally)
    xi = np.array([-0.5, 0.5, 1.5])
    xi_snapshot = xi.copy()
    result = np.interpn(
        points, values, xi, method="bspline", fill_value=None, bounds_error=False
    )
    assert np.all(xi == xi_snapshot)
    assert result == pytest.approx([0.0, 1.0, 2.0])

    ### CasADi DM xi
    xi = cas.DM([-0.5, 0.5, 1.5])
    xi_snapshot = cas.DM(xi)
    result = np.interpn(
        points, values, xi, method="bspline", fill_value=None, bounds_error=False
    )
    assert np.all(cas.DM(xi) == xi_snapshot)
    assert result == pytest.approx([0.0, 1.0, 2.0])


def test_interpn_bounds_error_one_sample():
    def value_func_3d(x, y, z):
        return 2 * x + 3 * y - z

    x = np.linspace(0, 5, 10)
    y = np.linspace(0, 5, 20)
    z = np.linspace(0, 5, 30)
    points = (x, y, z)
    values = value_func_3d(*np.meshgrid(*points, indexing="ij"))

    point = np.array([5.21, 3.12, 1.15])
    with pytest.raises(ValueError):
        np.interpn(points, values, point)

    ### CasADi test
    point = cas.DM(point)
    with pytest.raises(ValueError):
        np.interpn(points, values, point)


def test_interpn_bounds_error_multiple_samples():
    def value_func_3d(x, y, z):
        return 2 * x + 3 * y - z

    x = np.linspace(0, 5, 10)
    y = np.linspace(0, 5, 20)
    z = np.linspace(0, 5, 30)
    points = (x, y, z)
    values = value_func_3d(*np.meshgrid(*points, indexing="ij"))

    point = np.array([[2.21, 3.12, 1.15], [3.42, 5.81, 2.43]])
    with pytest.raises(ValueError):
        np.interpn(points, values, point)

    ### CasADi test
    point = cas.DM(point)
    with pytest.raises(ValueError):
        np.interpn(points, values, point)


def test_interpn_fill_value():
    def value_func_3d(x, y, z):
        return 2 * x + 3 * y - z

    x = np.linspace(0, 5, 10)
    y = np.linspace(0, 5, 20)
    z = np.linspace(0, 5, 30)
    points = (x, y, z)
    values = value_func_3d(*np.meshgrid(*points, indexing="ij"))

    point = np.array([5.21, 3.12, 1.15])

    value = np.interpn(
        points, values, point, method="bspline", bounds_error=False, fill_value=-17
    )
    assert value == pytest.approx(-17)

    value = np.interpn(
        points,
        values,
        point,
        method="bspline",
        bounds_error=False,
    )
    assert np.isnan(value)

    value = np.interpn(
        points, values, point, method="bspline", bounds_error=None, fill_value=None
    )
    assert value == pytest.approx(value_func_3d(5, 3.12, 1.15))


def test_interpn_linear_extrapolates_in_both_backends():
    """With `fill_value=None`, CasADi used to hold the value at the edge, against the docs."""
    x = np.linspace(0, 4, 5)
    xi = np.array([5.0, -1.0, 2.5])
    expected = [23, -1, 6.5]
    for points in (xi, cas.DM(xi)):
        assert np.interpn(
            (x,), x**2, points, bounds_error=False, fill_value=None
        ) == pytest.approx(expected)


def test_interpn_keeps_the_shape_of_xi():
    x = np.linspace(0, 4, 5)
    xi = np.ones((3, 2, 2))
    result = np.interpn((x, x), np.outer(x, x), xi)
    assert result.shape == (3, 2)
    assert result == pytest.approx(1)


def test_interp_period_with_unknown_knots():
    """The order of the knots in the solution counts, not that in the initial guess."""
    opti = asb.Opti()
    shift = opti.variable(init_guess=0)
    knots, values = onp.array([0, 90, 180, 270]), onp.array([0, 1, 5, 2])
    x = onp.array([[45.0, 100], [-30, 1000]])
    result = np.interp(x, knots + shift, values, period=360)
    opti.subject_to(shift == 100)
    opti.minimize(shift)
    sol = opti.solve(verbose=False)
    expected = onp.interp(x, knots + 100, values, period=360)
    assert sol(result) == pytest.approx(expected, abs=1e-6)


def test_interp_numeric_x_symbolic_fp_is_sparse():
    """Each result depends on two data points at most. (Resampling a trajectory must not
    need a dense matrix.)"""
    n = 500
    xp = np.linspace(0, 1, n)
    x = np.linspace(-0.1, 1.1, 2 * n)
    fp = cas.MX.sym("fp", n)
    for period in (None, 1.5):
        result = np.interp(x, xp, fp, period=period)
        assert cas.jacobian(result, fp).nnz() <= 2 * len(x)
        value = cas.Function("f", [fp], [result])(np.sin(9 * xp))
        assert value.full()[:, 0] == pytest.approx(
            np.interp(x, xp, np.sin(9 * xp), period=period)
        )


def test_interp_numeric_x_symbolic_fp_special_points():
    """NaN and infinite x, repeated xp, and a table with one point."""
    x = np.array([np.nan, -np.inf, 0, 1, 2, np.inf])
    for xp in ([0, 1, 1, 2], [0, 0, 2, 2], [1]):
        fp = np.arange(len(xp)) ** 2 + 3.0
        symbol = cas.MX.sym("fp", len(xp))
        result = np.reshape(symbol, -1)
        result = cas.Function("f", [symbol], [np.interp(x, xp, result)])(fp)
        assert result.full()[:, 0] == pytest.approx(np.interp(x, xp, fp), nan_ok=True)


if __name__ == "__main__":
    pytest.main()
