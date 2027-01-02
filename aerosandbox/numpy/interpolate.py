"""Interpolation in tables with any number of dimensions.

For one dimension, see `numpy.interp()`.
"""

import bisect
import math
from functools import lru_cache as _lru_cache
from typing import Any, Literal, Sequence

import numpy as _numpy

from aerosandbox.numpy._dispatch import (
    get_value,
    is_symbolic,
    library_of,
    numpy as _onp,
    untraced as _untraced,
)
from aerosandbox.numpy import _unsolved
from aerosandbox.numpy._unsolved import Operation as _Operation
from aerosandbox.numpy.typing import (
    ArrayLike,
    ConcreteArray,
    ConcreteVector,
    Vectorizable,
)

_DEGREES = {"linear": 1, "bspline": 3}
_Spline = tuple[tuple[_onp.ndarray, ...], _onp.ndarray]  # The knots along each axis, and the coefficients
_FITS: dict[tuple[tuple[bytes, ...], bytes, int], _Spline] = {}  # Splines that SciPy fitted once: see `_store_fit()`


def _store_fit(axis: ConcreteVector, values: ConcreteVector, coefficients: ConcreteVector) -> None:
    """Keep the coefficients of the cubic spline through a table of one axis, as `_get_spline()` fits them, so that
    interpolating in that table needs no SciPy, which is slow to load: for the tables of AeroSandbox's own models."""
    axis, values = _onp.asarray(axis, dtype=float), _onp.asarray(values, dtype=float)
    knots = _onp.concatenate([axis[:1].repeat(4), axis[2:-2], axis[-1:].repeat(4)])  # "Not-a-knot", as SciPy's
    _FITS[(axis.tobytes(),), values.tobytes(order="F"), 3] = ((knots,), _onp.asarray(coefficients, dtype=float))


@_lru_cache(maxsize=16)
def _get_spline(axes: tuple[bytes, ...], values: bytes, degree: int, outputs: int = 1) -> _Spline:
    """Return the knots and coefficients of SciPy's spline through a table in Fortran's order, with `outputs` values at each
    point (along a last axis, if more than one)."""
    if outputs == 1 and (axes, values, degree) in _FITS:
        return _FITS[axes, values, degree]
    import scipy as _scipy  # Slow to load, so only when used
    grid = [_onp.frombuffer(axis) for axis in axes]
    coefficients = _onp.frombuffer(values).reshape(
        [len(axis) for axis in grid] + ([outputs] if outputs > 1 else []), order="F"
    )
    if degree == 3 and min(coefficients.shape[: len(grid)]) < 4:
        raise ValueError("A B-spline needs at least 4 points along each axis.")
    knots = []
    for i, axis in enumerate(grid):
        # (Untraced by `torch.compile()`: SciPy reads the read-only arrays above, which it would make writable, or raise for)
        spline = _untraced(_scipy.interpolate.make_interp_spline, axis, coefficients, k=degree, axis=i)
        knots.append(spline.t)
        coefficients = _onp.moveaxis(spline.c, 0, i)
    return tuple(knots), coefficients


@_lru_cache(maxsize=16)
def _bounds(axes: tuple[bytes, ...]) -> tuple[_numpy.ndarray, _numpy.ndarray]:
    """Return the smallest and the largest coordinate along each axis of a table (arrays that `interpn()` only reads)."""
    grid = [_numpy.frombuffer(axis) for axis in axes]
    lower, upper = _numpy.array([axis.min() for axis in grid]), _numpy.array([axis.max() for axis in grid])
    return lower, upper


@_lru_cache(maxsize=16)
def _get_nd_spline(*table):
    """Return SciPy's spline through a table of several axes."""
    import scipy as _scipy  # Slow to load, so only when used

    return _scipy.interpolate.NdBSpline(*_get_spline(*table), table[2])


def _evaluate(xi, *table):
    (knots, *others), coefficients = _get_spline(*table)
    if others:
        return _get_nd_spline(*table)(xi)
    # One axis, with the operations of SciPy's `NdBSpline` in its order (de Boor's recursion for the bases that are not zero,
    # then their sum), so the same numbers: without SciPy. These are NumPy arrays, so NumPy's functions are called directly.
    degree = table[2]
    n = len(knots) - degree - 1
    if len(xi) == 1:  # One point: the same operations on Python's floats, which take a tenth of the time of NumPy's on arrays
        return _numpy.array([_evaluate_at(float(xi[0, 0]), knots.tolist(), coefficients, degree, n)])
    x = _numpy.asarray(xi[:, 0], dtype=float)
    i = _numpy.clip(_numpy.searchsorted(knots, x, side="right") - 1, degree, n - 1)
    bases = [_numpy.ones_like(x)]
    for j in range(1, degree + 1):
        before, bases = bases, [_numpy.zeros_like(x)] + [_numpy.zeros(0)] * j
        for m in range(1, j + 1):
            right, left = knots[i + m], knots[i + m - j]
            same = right == left
            w = before[m - 1] / _numpy.where(same, 1.0, right - left)
            bases[m - 1] = _numpy.where(same, bases[m - 1], bases[m - 1] + w * (right - x))
            bases[m] = _numpy.where(same, 0.0, w * (x - left))
    result = _numpy.zeros((len(x),) + coefficients.shape[1:])
    for m, basis in enumerate(bases):
        result = result + coefficients[i - degree + m] * _numpy.reshape(basis, (-1,) + (1,) * (coefficients.ndim - 1))
    return result


def _evaluate_at(x: float, knots: list[float], coefficients: _numpy.ndarray, degree: int, n: int):
    """`_evaluate()` at one point `x`, with the same operations in the same order: the same numbers."""
    i = min(max(bisect.bisect_right(knots, x) - 1, degree), n - 1)  # As `searchsorted()`, also for NaN, which sorts last
    bases = [1.0]
    for j in range(1, degree + 1):
        before, bases = bases, [0.0] * (j + 1)
        for m in range(1, j + 1):
            right, left = knots[i + m], knots[i + m - j]
            if right != left:  # Else the bases stay, and the new one is 0
                w = before[m - 1] / (right - left)
                bases[m - 1] = bases[m - 1] + w * (right - x)
                bases[m] = w * (x - left)
    result = 0.0
    for m, basis in enumerate(bases):
        result = result + coefficients[i - degree + m] * basis
    return result


def _evaluate_formula(xi, *table):
    """Do the same with NumPy's functions only, and so for arrays of any library: one axis at a time, with polynomials."""
    import scipy as _scipy  # Slow to load, so only when used
    knots, result = _get_spline(*table)
    degree = table[2]
    if result.ndim > len(knots):  # Several values at each point: their axis first, so that it follows that of the points
        result = _onp.moveaxis(result, -1, 0)
    for axis in reversed(range(len(knots))):
        t = knots[axis]
        n = len(t) - degree - 1
        # Each spline in this basis is a polynomial between any two breaks
        basis = _scipy.interpolate.BSpline(t, _onp.eye(n), degree)
        breaks = t[degree : n + 1]
        x = xi[:, axis]
        i = _onp.clip(
            _onp.searchsorted(breaks, x, side="right") - 1, 0, len(breaks) - 2
        )
        dx = (x - _onp.take(breaks, i, axis=0))[:, None]
        weights = 0
        for m in range(degree, -1, -1):
            slope = basis(breaks[:-1], nu=m) / math.factorial(m)
            weights = weights * dx + _onp.take(slope, i, axis=0)
        # From here on, the first axis of the result is that of the points
        indices = "...j,ij->i..." if axis == len(knots) - 1 else "i...j,ij->i..."
        result = _onp.einsum(indices, result, weights)
    return result


def _to_casadi(xi, *table):
    return _unsolved.load_engine().make_interpolant(*table)(xi.T).T


_interpolate = _Operation("interpn", _evaluate, _to_casadi, _evaluate_formula)


_ENDS = {"not-a-knot": ("not-a-knot", None), "clamped": (1, 0.0), "natural": (2, 0.0)}  # Of `interpolate_cubic()`


def _end_equation(order, value, h, slopes, at_start: bool, is_parabola: bool, flat: bool, one) -> tuple:
    """
    The equation of the condition of `interpolate_cubic()` at the start or the end, in the derivatives there and at the
    next point inward: the coefficient of its own, that of the next one (both of shape (1,)), and its right side, as in
    SciPy's `CubicSpline`.
    """
    i, inward = (0, 1) if at_start else (-1, -2)
    slope = slopes[i]
    if order == "not-a-knot":
        if len(h) == 1:  # Two points: a line
            return one, 0 * one, slope
        if is_parabola:  # Three points, with "not-a-knot" at both ends
            return one, one, 2 * slope
        own = h[1:2] if at_start else h[-2:-1]  # The step next to the end, as an array of the library of `xp`
        h_end, h_next = h[i], h[inward]
        d = h_end + h_next
        return own, own * 0 + d, ((h_end + 2 * d) * h_next * slope + h_end**2 * slopes[inward]) / d
    value = slope * 0 + (_onp.reshape(value, (-1,)) if flat else _onp.asarray(value))  # A row of `fp`, or what broadcasts
    if order == 1:
        return one, 0 * one, value
    return one + 1.0, one, 3 * slope - (1 if at_start else -1) * h[i] * value / 2


def interpolate_cubic(
    x: ArrayLike,
    xp: ArrayLike,
    fp: ArrayLike,
    bc_type: Literal["not-a-knot", "natural", "clamped"] | tuple[Any, Any] = "not-a-knot",
) -> ArrayLike:
    """Interpolate with a cubic spline through some points.

    This gives the values of ``scipy.interpolate.CubicSpline(xp, fp, bc_type=bc_type)(x)``, but the
    points may also be arrays of PyTorch or JAX. In an `Opti`, and where JAX or PyTorch trace it, each point takes its piece
    of the spline where it is, at each evaluation, so the result is exact there too, and C2 across the knots.

    Parameters
    ----------
    x : ArrayLike
        The coordinates at which to evaluate the spline: a number, or an array of any shape.
    xp : ArrayLike
        The coordinates of the points, 1D and increasing.
    fp : ArrayLike
        The values at the points: a 1D array, or one row for each point.
    bc_type : {"not-a-knot", "natural", "clamped"} or tuple, optional
        The conditions at the ends, as in SciPy: one for both ends, or a tuple ``(start, end)`` of two. Each is
        ``"not-a-knot"`` (the default: the first two pieces are one cubic, and so are the last two), ``"natural"`` (a
        second derivative of zero), ``"clamped"`` (a first derivative of zero), ``(1, value)`` to set the first
        derivative, or ``(2, value)`` to set the second derivative. Through two points, "not-a-knot" sets the slope of
        the line through them, and through three, at both ends, gives the parabola through them.

    Returns
    -------
    ArrayLike
        The interpolated values, one row for each ``x``: of shape ``x.shape + fp.shape[1:]``.
    """
    x, xp, fp = _onp.asarray(x), _onp.asarray(xp), _onp.asarray(fp)  # Also of lists and pandas
    if tuple(fp.shape[:1]) != tuple(xp.shape):
        raise ValueError(
            f"`fp` needs one value, or one row, for each point of `xp`, which is 1D: `xp` has the shape {tuple(xp.shape)}, "
            f"`fp` {tuple(fp.shape)}."
        )
    values_shape = tuple(fp.shape[1:])
    shape = tuple(x.shape) + values_shape
    if len(values_shape) != 1:  # A column for each value at a point
        fp = _onp.reshape(fp, (fp.shape[0], -1))
    h = _onp.diff(xp)
    slopes = _onp.diff(fp, axis=0) / h[:, None]

    if len(h) < 1:
        raise ValueError(f"A cubic spline needs at least 2 points, as SciPy's `CubicSpline`; `xp` has {len(h) + 1}.")

    ends = []
    for condition in (bc_type, bc_type) if isinstance(bc_type, str) else bc_type if isinstance(bc_type, (tuple, list)) else ():
        if isinstance(condition, str) and condition in _ENDS:
            ends.append(_ENDS[condition])
        elif isinstance(condition, (tuple, list)) and len(condition) == 2 and condition[0] in (1, 2):
            ends.append(condition)
        else:
            break
    if len(ends) != 2:
        raise ValueError(
            f'`bc_type` must be "not-a-knot", "natural", "clamped", (1, value) or (2, value), or a tuple of two of these '
            f"for the start and the end, not {bc_type!r}."
        )
    is_parabola = len(h) == 2 and ends[0][0] == ends[1][0] == "not-a-knot"
    one, flat = _onp.ones(1), len(values_shape) > 1

    ### Solve for the derivative at each point, so that the second derivative does not jump
    on_0, above_0, start = _end_equation(*ends[0], h, slopes, True, is_parabola, flat, one)
    on_1, below_1, finish = _end_equation(*ends[1], h, slopes, False, is_parabola, flat, one)
    diagonal, right, left = 2 * (h[1:] + h[:-1]), h[:-1], h[1:]
    rhs = 3 * (left[:, None] * slopes[:-1] + right[:, None] * slopes[1:])
    above, on, below = (  # The diagonals of the tridiagonal system
        _onp.concatenate([above_0, right]),
        _onp.concatenate([on_0, diagonal, on_1]),
        _onp.concatenate([left, below_1]),
    )
    b = _onp.concatenate([start[None], rhs, finish[None]])
    if library_of([above, on, below, b]) is None:  # Numbers: in O(n), as SciPy's `CubicSpline`
        import scipy.linalg as _linalg  # Slow to load, so only when used

        zero = _onp.zeros(1)
        bands = _onp.stack([_onp.concatenate([zero, above]), on, _onp.concatenate([below, zero])])
        d = _linalg.solve_banded((1, 1), bands, b, check_finite=False)
    else:
        d = _onp.linalg.solve(_onp.diag(on) + _onp.diag(above, 1) + _onp.diag(below, -1), b)

    ### Evaluate the polynomials
    curvature = (3 * slopes - 2 * d[:-1] - d[1:]) / h[:, None]
    third = (d[:-1] + d[1:] - 2 * slopes) / h[:, None] ** 2

    def piece(i):
        t = (x - xp[i])[..., None]
        return t * (t * (t * third[i] + curvature[i]) + d[i]) + fp[i]  # `t` first: NumPy's arrays don't add tensors

    if not is_symbolic([xp, x]):
        i = _onp.searchsorted(get_value(xp), get_value(x), side="right") - 1
        result = piece(_onp.clip(i, 0, len(h) - 1))
        return result if len(values_shape) == 1 else _onp.reshape(result, shape)
    # Without values (an `Opti`, or tracing), each point takes its piece where it is, at each evaluation, and not a held one:
    # the spline is C2 across its knots by construction, so this switch has no jump in value, slope or curvature. The pieces
    # not taken are cubics of finite numbers, so they give no NaN or overflow. The first and last ones extrapolate.
    result = piece(0)
    for i in range(1, len(h)):
        result = _onp.where((x >= xp[i])[..., None], piece(i), result)
    return result if len(values_shape) == 1 else _onp.reshape(result, shape)


def is_data_structured(
    x_data_coordinates: Sequence[ConcreteVector], y_data_structured: ConcreteArray
) -> bool:
    """Determine if a dataset's shapes are consistent with "structured" (gridded) data.

    For this to evaluate True, the inputs should match the descriptions below.

    Parameters
    ----------
    x_data_coordinates : Sequence[ConcreteVector]
        A tuple or list of 1D ndarrays that represent coordinates along each axis
        of an N-dimensional hypercube.
    y_data_structured : ConcreteArray
        The values of some scalar defined on that N-dimensional hypercube,
        expressed as an N-dimensional array. In other words, ``y_data_structured``
        is evaluated at ``np.meshgrid(*x_data_coordinates, indexing="ij")``.

    Returns
    -------
    bool
        Whether the above description is true.
    """
    try:
        for coordinates in x_data_coordinates:
            if len(coordinates.shape) != 1:
                return False

        implied_y_data_shape = tuple(
            len(coordinates) for coordinates in x_data_coordinates
        )
        if not y_data_structured.shape == implied_y_data_shape:
            return False
    except TypeError:  # if x_data_coordinates is not iterable, for instance
        return False
    except AttributeError:  # if y_data_structured has no shape, for instance
        return False

    return True


def interpn(
    points: Sequence[ArrayLike],
    values: ConcreteArray,
    xi: Vectorizable,
    method: Literal["linear", "bspline", "nearest"] = "linear",
    bounds_error: bool | None = True,
    fill_value: float | None = _onp.nan,
) -> Vectorizable:
    """Perform multidimensional interpolation on regular grids.

    Analogous to scipy.interpolate.interpn().

    Parameters
    ----------
    points : Sequence[ArrayLike]
        The points defining the regular grid in n dimensions. Tuple of coordinates
        of each axis, each ascending or descending. Shapes (m1,), ..., (mn,).
    values : ConcreteArray
        The data on the regular grid in n dimensions. Shape (m1, ..., mn), or (m1, ..., mn, ...) for several values at
        each point, as in SciPy: then the result has these trailing axes too, and one evaluation of the basis serves all.
    xi : Vectorizable
        The coordinates to sample the gridded data at. Shape (..., ndim).
    method : {"linear", "bspline", "nearest"}, optional
        The method of interpolation to perform. One of:

        - "bspline" (Note: differentiable and suitable for optimization - made of
          piecewise-cubics. For other applications, other interpolators may be
          faster. Not monotonicity-preserving - may overshoot.)
        - "linear" (Note: differentiable, but not suitable for use in optimization
          w/o subgradient treatment due to C1-discontinuity.)
        - "nearest" (Note: NOT differentiable, don't use in optimization. Fast.)
    bounds_error : bool, optional
        If True, when interpolated values are requested outside of the domain of
        the input data, a ValueError is raised. If False, then ``fill_value`` is
        used.
    fill_value : float, optional
        If provided, the value to use for points outside of the interpolation
        domain. If None, "linear" and "nearest" extrapolate, and "bspline" returns
        the value at the nearest point of the domain.

    Returns
    -------
    Vectorizable
        Interpolated values at input coordinates.

    See Also
    --------
    scipy.interpolate.interpn : https://docs.scipy.org/doc/scipy/reference/generated/scipy.interpolate.interpn.html
    """
    if library_of([points, values]):
        raise TypeError(
            "The underlying dataset (points, values) must consist of NumPy arrays."
        )
    if method not in ("linear", "bspline", "nearest"):
        raise ValueError(
            f"{method=!r} is not a valid option. "
            f"Valid options are: 'linear', 'bspline', 'nearest'."
        )
    points = [_numpy.asarray(axis, dtype=float) for axis in points]  # NumPy arrays, see above
    if any(axis.ndim != 1 for axis in points):
        raise ValueError(
            "`points` must consist of a tuple of 1D ndarrays defining the coordinates of each axis."
        )
    values = _numpy.asarray(values, dtype=float)
    if values.shape[: len(points)] != tuple(len(axis) for axis in points):
        raise ValueError(
            f"The shape of `values` should be {tuple(len(axis) for axis in points)}."
        )
    trailing = values.shape[len(points) :]
    for i, axis in enumerate(points):  # A descending axis, as SciPy takes it too: ascending, with its values
        if len(axis) > 1 and axis[0] > axis[-1]:
            points[i], values = axis[::-1], _numpy.flip(values, axis=i)

    ### Find the points in `xi`, whose shape should be (..., n_dimensions)
    n_dimensions = len(points)
    xi = _onp.asarray(xi)
    if xi.ndim == 2 and xi.shape[0] == n_dimensions != xi.shape[1]:
        xi = xi.T
    is_flat = xi.ndim < 2 and n_dimensions == 1
    shape = tuple(xi.shape) if is_flat else tuple(xi.shape[:-1])
    if not is_flat and (xi.ndim == 0 or xi.shape[-1] != n_dimensions):
        raise ValueError("`xi` must have the shape (n_points, n_dimensions)!")
    xi = _onp.reshape(xi, (-1, n_dimensions))

    if method == "nearest":
        if library_of(xi):
            raise TypeError(
                "The 'nearest' method is not differentiable. Use 'bspline' or 'linear' instead."
            )
        import scipy as _scipy  # Slow to load, so only when used

        result = _scipy.interpolate.interpn(
            points, values, xi, method, bounds_error, fill_value
        )
        return _onp.reshape(result, shape + trailing)

    ### Look for points outside of the table
    axes = tuple(axis.tobytes() for axis in points)
    lower, upper = _bounds(axes)
    is_outside = _onp.any((xi < lower) | (xi > upper), axis=1)
    if bounds_error:
        if is_symbolic(xi):
            raise ValueError(
                "Can't have the `bounds_error` flag as True if the values of `xi` are not known yet."
            )
        if _onp.any(is_outside):
            raise ValueError("One of the requested xi is out of bounds")

    ### Do the interpolation. Splines hold their value outside of the table, but linear interpolation extrapolates.
    xi = _onp.clip(xi, lower, upper) if method == "bspline" else xi
    if not trailing:  # One value at each point: the table's bytes and steps as they always were
        result = _interpolate(xi, axes, values.tobytes(order="F"), _DEGREES[method])
        if fill_value is not None:
            result = _onp.where(is_outside, fill_value, result)
        return _onp.reshape(result, shape)[()]
    outputs = math.prod(trailing)
    table = values.reshape(values.shape[: len(points)] + (outputs,)).tobytes(order="F")
    result = _interpolate(xi, axes, table, _DEGREES[method], *((outputs,) if outputs > 1 else ()))
    if fill_value is not None:
        result = _onp.where(_onp.reshape(is_outside, (-1,) + (1,) * (outputs > 1)), fill_value, result)
    return _onp.reshape(result, shape + trailing)[()]
