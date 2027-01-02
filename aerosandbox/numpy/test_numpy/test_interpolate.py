from typing import Any

import casadi as cas
import numpy as onp
import pytest

import aerosandbox as asb
import aerosandbox.numpy as np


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
    import aerosandbox as asb

    opti = asb.Opti()
    x = opti.variable(init_guess=0.5, lower=0, upper=9)
    y = np.interp(x, [0, 1, 2], [0, 1, 1.5])
    opti.minimize((y - 5) ** 2)
    sol = opti.solve(verbose=False)
    assert sol(y) == pytest.approx(1.5, abs=1e-4)


@pytest.fixture(scope="module")
def grid():
    """A linear function on a grid with a different length for each axis."""
    points = (np.linspace(0, 5, 4), np.linspace(0, 5, 5), np.linspace(0, 5, 6))
    x, y, z = np.meshgrid(*points, indexing="ij")
    return points, 2 * x + 3 * y - z


def test_interpolate_cubic_in_optimization():
    """
    Each point takes its piece of the spline where it is, also while the optimizer moves it across knots, where the
    spline is C2: as scipy's `CubicSpline`, at the optimum and from a formula made at another initial guess.
    """
    import scipy.interpolate

    xp, fp, bc = onp.arange(5.0), onp.sin(onp.arange(5.0))[:, None], ((2, 0.0), (2, 0.0))
    spline = scipy.interpolate.CubicSpline(xp, fp[:, 0], bc_type="natural")
    opti = asb.Opti()
    x = opti.variable(init_guess=0.5, lower=0, upper=4)
    y = np.interpolate_cubic((1 * x)[None], xp, fp, bc)[0, 0]
    opti.minimize(-y)
    sol = opti.solve(verbose=False)
    assert sol(y) == pytest.approx(spline(sol(x)), abs=1e-12)
    assert sol(x) == pytest.approx(onp.pi / 2, abs=0.01)
    slopes = np.gradient_of(lambda x: np.sum(np.gradient_of(lambda x: np.sum(np.interpolate_cubic(x[None], xp, fp, bc)), x)), x)
    for at in (3 - 1e-9, 3 + 1e-9):
        opti.set_initial(x, at)
        assert opti.initial()(slopes) == pytest.approx(spline(3.0, 2), rel=1e-6)


def test_interpolate_cubic_is_that_of_scipy():
    """
    The values of SciPy's `CubicSpline`, with its conditions at the ends ("not-a-knot" by default, also through two and
    three points), for `fp` of one value at each point (1D: a 1D fp was read as rows, with a wrong result), or several,
    inside and outside, with numbers and in an `Opti`.
    """
    import scipy.interpolate

    x = onp.array([[-0.5, 0.05, 1.0], [2.1, 3.9, 4.5]])
    conditions: list = ["not-a-knot", "natural", "clamped", ((1, 0.3), "not-a-knot"), ("natural", (2, -0.2)), ((1, 0.0), (1, 1.0))]
    for n in (2, 3, 4, 6):
        xp = onp.array([0, 0.1, 0.5, 2.0, 2.2, 4.0])[:: 6 // n][:n]
        for fp in (onp.cos(xp), onp.stack([onp.cos(xp), xp**2], axis=-1)[:, None, :]):
            for condition in conditions:  # With derivatives of the shape of a row of `fp`, which SciPy needs
                bc_type: Any = condition if isinstance(condition, str) else tuple(
                    c if isinstance(c, str) else (c[0], c[1] * onp.ones(fp.shape[1:])) for c in condition
                )
                expected = scipy.interpolate.CubicSpline(xp, fp, bc_type=bc_type)(x)
                assert np.interpolate_cubic(x, xp, fp, bc_type) == pytest.approx(expected, rel=1e-12, abs=1e-12)
    opti = asb.Opti()
    v = opti.variable(init_guess=x)
    expected = scipy.interpolate.CubicSpline(xp, onp.cos(xp))(x)
    assert opti.value(np.interpolate_cubic(v, xp, onp.cos(xp))) == pytest.approx(expected, rel=1e-12, abs=1e-12)
    with pytest.raises(ValueError, match="bc_type"):
        np.interpolate_cubic(x, xp, onp.cos(xp), ((3, 0.0), (1, 0.0)))  # Was read as (1, 0.0)
    with pytest.raises(ValueError, match="at least 2 points"):  # It raised an `IndexError`
        np.interpolate_cubic(x, xp[:1], onp.cos(xp[:1]))
    with pytest.raises(ValueError, match="one value, or one row, for each point"):  # It raised an `IndexError`
        np.interpolate_cubic(x, xp, onp.cos(xp[:-1]))


@pytest.mark.parametrize("to_array", [np.array, cas.DM])
@pytest.mark.parametrize("method", ["linear", "bspline"])
def test_interpn(grid, method, to_array):
    """Both methods are exact for a linear function, for one point or several."""
    points, values = grid
    xi = np.array([[2.21, 3.12, 1.15], [3.42, 0.81, 2.43]])
    result = np.interpn(points, values, to_array(xi), method=method)
    assert result.shape == (2,)
    assert result == pytest.approx(xi @ [2, 3, -1])
    flipped = (points[0], points[1][::-1], points[2][::-1])  # Descending axes, as SciPy takes them
    assert np.interpn(flipped, values[:, ::-1, ::-1], to_array(xi), method=method) == pytest.approx(result, rel=1e-14)
    result = np.interpn(points, values, to_array(xi[0]), method=method)
    assert result == pytest.approx(xi[0] @ [2, 3, -1])

    ### Outside of the grid
    xi[1, 1] = 5.81
    with pytest.raises(ValueError, match="out of bounds"):
        np.interpn(points, values, to_array(xi), method=method)
    kwargs = {"method": method, "bounds_error": False}
    result = np.interpn(points, values, to_array(xi), fill_value=-17, **kwargs)
    assert result == pytest.approx([xi[0] @ [2, 3, -1], -17])
    result = np.interpn(points, values, to_array(xi), **kwargs)
    assert np.isnan(result).tolist() == [False, True]


@pytest.mark.parametrize("method", ["linear", "bspline"])
def test_interpn_in_one_dimension_is_that_of_scipy(method):
    """With one axis, AeroSandbox evaluates the spline itself, without SciPy (slow to load), by SciPy's operations in its
    order: the same numbers, at the knots, between them and outside, also with several values at each point."""
    import scipy.interpolate

    x = np.sort(np.random.default_rng(0).uniform(-3, 7, 9))
    values = np.random.default_rng(1).normal(size=(9, 2))
    xi = np.concatenate([x, np.nextafter(x, np.inf), np.linspace(-5, 9, 101), [np.nan]])
    degree = {"linear": 1, "bspline": 3}[method]
    for y in (values[:, 0], values):
        spline = scipy.interpolate.make_interp_spline(x, y, k=degree)
        at = np.clip(xi, x[0], x[-1]) if method == "bspline" else xi  # Splines hold their value outside
        expected = scipy.interpolate.NdBSpline((spline.t,), spline.c, degree)(at[:, None])
        result = np.interpn((x,), y, xi[:, None], method=method, bounds_error=False, fill_value=None)
        assert result == pytest.approx(expected, rel=1e-14, abs=1e-14, nan_ok=True)
        for k in range(len(xi)):  # One point alone takes its own path, on Python's floats: bit for bit the same numbers
            alone = np.interpn((x,), y, xi[k : k + 1, None], method=method, bounds_error=False, fill_value=None)
            assert onp.array_equal(alone, result[k : k + 1], equal_nan=True)


def test_interpn_nearest_and_errors(grid):
    points, values = grid
    xi = np.array([[0.9, 2.4, 1.6]])  # The nearest points are 5 / 3, 2.5, and 2.
    result = np.interpn(points, values, xi, method="nearest")
    assert result == pytest.approx(2 * 5 / 3 + 3 * 2.5 - 2)

    with pytest.raises(TypeError, match="not differentiable"):
        np.interpn(points, values, asb.Opti().parameter(xi), method="nearest")
    with pytest.raises(ValueError, match="'linear', 'bspline', 'nearest'"):
        np.interpn(points, values, xi, method="cubic")  # ty: ignore[invalid-argument-type]  # On purpose
    with pytest.raises(ValueError, match=r"\(4, 5, 6\)"):
        np.interpn(points, values.T, xi)
    with pytest.raises(TypeError, match="NumPy"):
        np.interpn(points, cas.DM(values[0]), xi)  # ty: ignore[invalid-argument-type]  # On purpose
    with pytest.raises(ValueError, match="bounds_error"):
        np.interpn(points, values, cas.MX.sym("xi", *xi.shape))


def test_interpn_bspline_casadi():
    """
    The bspline method should interpolate separable cubic multidimensional polynomials exactly.
    """

    def func(x, y, z):  # Sphere function
        return x**3 + y**3 + z**3

    x = np.linspace(-5, 5, 6)
    y = np.linspace(-5, 5, 7)
    z = np.linspace(-5, 5, 8)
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


@pytest.mark.parametrize("method", ["linear", "bspline"])
@pytest.mark.parametrize("library", ["numpy", "opti", "dual", "torch"])
def test_interpn_with_several_values_at_each_point(method, library):
    """Values with trailing axes, as in SciPy: each is interpolated as alone, with numbers, in an `Opti`, by the formula
    (dual numbers, PyTorch), and their derivatives too."""
    import scipy.interpolate

    from aerosandbox.numpy._dispatch import jacobian_of

    points = (np.array([0.0, 1.0, 1.5, 3.0]), np.linspace(-2, 2, 5))
    values = np.random.default_rng(0).normal(size=(4, 5, 2, 3))
    xi = np.random.default_rng(1).uniform(size=(6, 2)) * [3, 4] - [0, 2]
    expected = scipy.interpolate.interpn(points, values, xi, method="cubic" if method == "bspline" else method)
    alone = onp.stack(
        [np.interpn(points, values[..., i, j], xi, method=method) for i in range(2) for j in range(3)], axis=-1
    ).reshape(6, 2, 3)
    if method == "bspline":  # SciPy's "cubic" is the same spline
        assert alone == pytest.approx(expected, rel=1e-9, abs=1e-9)

    def f(x):
        return np.interpn(points, values, x, method=method, bounds_error=False)

    if library == "numpy":
        assert onp.array_equal(f(xi), alone)
        return
    if library == "opti":
        opti = asb.Opti()
        x = opti.parameter(xi)
        result, jacobian = opti.value(f(x)), opti.value(jacobian_of(f, x))
    elif library == "dual":
        result, jacobian = f(xi), jacobian_of(f, xi)
    else:
        torch = pytest.importorskip("torch")
        x = torch.tensor(xi, dtype=torch.float64)
        result, jacobian = f(x).numpy(), jacobian_of(f, x).numpy()
    assert onp.shape(result) == (6, 2, 3)
    assert result == pytest.approx(alone, rel=1e-12, abs=1e-12)
    h = 1e-6
    for k in range(2):
        step = onp.zeros_like(xi)
        step[:, k] = h
        differences = (f(xi + step) - f(xi - step)) / (2 * h)
        exact = onp.stack([onp.reshape(jacobian, (6, 2, 3, 6, 2))[i, ..., i, k] for i in range(6)])
        assert exact == pytest.approx(differences, rel=1e-6, abs=1e-6)
