"""Interpolation functions for the AeroSandbox NumPy-like interface.

This module provides 1D and multidimensional interpolation functions that
work with both NumPy arrays and CasADi symbolic arrays.
"""

from functools import lru_cache as _lru_cache
import numpy as _onp
import casadi as _cas
from aerosandbox.numpy.determine_type import is_casadi_type
from aerosandbox.numpy.arithmetic_monadic import abs
from aerosandbox.numpy.array import (
    _to_casadi,
    array,
    asarray,
    concatenate,
    length,
    ravel,
    reshape,
    zeros_like,
)
from aerosandbox.numpy.arithmetic_dyadic import mod as _mod
from aerosandbox.numpy.conditionals import where
from aerosandbox.numpy.logicals import all, any, clip, logical_or
from aerosandbox.numpy.typing import (
    Vectorizable,
    Array,
    ArrayLike,
    ConcreteVector,
    ConcreteArray,
)
from typing import Literal, Sequence
import scipy as _scipy  # Loads its submodules when they are used, since that is slow


def interp(
    x: Vectorizable,
    xp: Vectorizable,
    fp: Vectorizable,
    left: float | None = None,
    right: float | None = None,
    period: float | None = None,
) -> Vectorizable:
    """Perform one-dimensional linear interpolation, analogous to numpy.interp().

    Returns the one-dimensional piecewise linear interpolant to a function with
    given discrete data points (xp, fp), evaluated at x.

    Outside the table, the first and last values are held, as in NumPy. There, the
    derivative with respect to ``x`` is zero, so give ``x`` bounds if you optimize it.

    Parameters
    ----------
    x : Vectorizable
        The x-coordinates at which to evaluate the interpolated values.
    xp : Vectorizable
        The x-coordinates of the data points; assumed to be sorted. If ``period``
        is given and these are symbolic, they must also be within one period.
    fp : Vectorizable
        The y-coordinates of the data points, same length as ``xp``.
    left : float, optional
        Value to return for ``x < xp[0]``. Default is ``fp[0]``.
    right : float, optional
        Value to return for ``x > xp[-1]``. Default is ``fp[-1]``.
    period : float, optional
        A period for the x-coordinates. If given, the last data point connects to
        the first one, and ``left`` and ``right`` are ignored.

    Returns
    -------
    Vectorizable
        The interpolated values.

    See Also
    --------
    numpy.interp : https://numpy.org/doc/stable/reference/generated/numpy.interp.html
    """
    if not is_casadi_type([x, xp, fp], recursive=True):
        return _onp.interp(x=x, xp=xp, fp=fp, left=left, right=right, period=period)

    else:
        xp = array(xp, dtype=float)
        if isinstance(xp, _cas.DM):
            xp = _onp.array(xp).reshape(-1)
        fp = ravel(_to_casadi(fp))
        x = asarray(x)
        if not is_casadi_type(x):
            x = _onp.asarray(x, dtype=float)

        shape = _onp.shape(x)

        ### Wrap everything into the period, and close the loop with one more point at each end.
        if period is not None:
            period = abs(period)
            x = _mod(x, period)
            if not is_casadi_type(xp):  # Symbolic `xp` can't be sorted.
                xp = _onp.mod(xp, period)
                order = [int(i) for i in _onp.argsort(xp)]
                xp = xp[order]
                fp = fp[order]
            xp = concatenate([xp[-1:] - period, xp, xp[:1] + period])
            fp = concatenate([fp[-1:], fp, fp[:1]])

        ### Do the interpolation.
        if not is_casadi_type([x, xp], recursive=True):
            # The result is linear in `fp`, with weights for the two data points around each `x`.
            # NumPy finds these: it interpolates the index of the data points.
            index = _onp.interp(x.reshape(-1), xp, _onp.arange(len(xp)))
            weight = index - _onp.floor(index)  # Stays NaN if `x` is NaN
            index = _onp.nan_to_num(index)
            weights = _scipy.sparse.csc_matrix(
                (
                    _onp.concatenate([1 - weight, weight]),
                    (
                        _onp.tile(_onp.arange(len(index)), 2),
                        _onp.concatenate([_onp.floor(index), _onp.ceil(index)]).astype(
                            int
                        ),
                    ),
                ),
                shape=(len(index), len(xp)),
            )
            f = _cas.DM(weights) @ fp

        else:
            cas_interp = _cas.interpolant(
                "cs_interp", "linear", [length(xp)], 1, {"inline": True}
            )
            f = cas_interp(  # Reads each column as one point to interpolate at.
                reshape(
                    clip(x, xp[0], xp[-1]),  # CasADi extrapolates, but NumPy does not.
                    (1, -1),
                ),
                xp,
                fp,
            )

        f = reshape(f, shape)

        ### Handle left/right
        if left is not None and period is None:
            f = where(x < xp[0], left, f)
        if right is not None and period is None:
            f = where(x > xp[-1], right, f)

        ### Return
        return f


def polyval(p: ArrayLike, x: ArrayLike) -> Array:
    """Evaluate a polynomial, such as a fit from ``numpy.polyfit()``.

    Parameters
    ----------
    p : ArrayLike
        The coefficients of the polynomial, from that of the highest power to the constant term.
    x : ArrayLike
        Where to evaluate the polynomial. For NumPy types, this can also be a ``numpy.poly1d``.

    Returns
    -------
    Array
        The values of the polynomial, with the shape of ``x``.

    See Also
    --------
    numpy.polyval : https://numpy.org/doc/stable/reference/generated/numpy.polyval.html

    Examples
    --------
    >>> print(polyval([1, 0, 2], 3))  # 3**2 + 2
    11
    """
    if not is_casadi_type([p, x], recursive=True):
        return _onp.polyval(p, x)

    p, x = _to_casadi(p), _to_casadi(x)
    y = zeros_like(x)
    for i in range(length(p)):
        y = y * x + p[i]
    return y


@_lru_cache(maxsize=16)
def _get_interpolator(
    method: str, points: tuple[bytes, ...], values: bytes
) -> _cas.Function:
    """Build a CasADi interpolant, or return the one that was built before for the same data.

    The data (float64, with the values in Fortran order) are given as bytes, since those
    can be compared.
    """
    points = [_onp.frombuffer(axis) for axis in points]
    values = _onp.frombuffer(values)

    if method == "linear":
        return _cas.interpolant("Interpolator", method, points, values)

    if _onp.min([len(axis) for axis in points]) < 4:
        raise ValueError("A B-spline needs at least 4 points along each axis.")

    ### CasADi can fit B-splines, too, but it takes seconds for a table where SciPy takes
    ### milliseconds. The splines are the same: cubic, with not-a-knot end conditions.
    coefficients = values.reshape([len(axis) for axis in points], order="F")
    knots = []
    for i, axis in enumerate(points):
        spline = _scipy.interpolate.make_interp_spline(axis, coefficients, k=3, axis=i)
        knots.append(spline.t)
        coefficients = _onp.moveaxis(spline.c, 0, i)

    return _cas.Function.bspline(
        "Interpolator", knots, coefficients.ravel(order="F"), [3] * len(points), 1
    )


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
        of each axis. Shapes (m1,), ..., (mn,).
    values : ConcreteArray
        The data on the regular grid in n dimensions. Shape (m1, ..., mn).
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
    ### Check input types for points and values
    if is_casadi_type([points, values], recursive=True):
        raise TypeError(
            "The underlying dataset (points, values) must consist of NumPy arrays."
        )

    ### Check dimensions of points
    for points_axis in points:
        points_axis = array(points_axis)
        if not len(points_axis.shape) == 1:
            raise ValueError(
                "`points` must consist of a tuple of 1D ndarrays defining the coordinates of each axis."
            )

    ### Check dimensions of values
    implied_values_shape = tuple(len(points_axis) for points_axis in points)
    if not values.shape == implied_values_shape:
        raise ValueError(
            f"""
        The shape of `values` should be {implied_values_shape}. 
        """
        )

    if (  ### NumPy implementation
        not is_casadi_type([points, values, xi], recursive=True)
    ) and ((method == "linear") or (method == "nearest")):
        xi = _onp.array(xi)
        result = _scipy.interpolate.interpn(
            points=points,
            values=values,
            xi=xi.reshape((-1, len(implied_values_shape))),
            method=method,
            bounds_error=bounds_error,
            fill_value=fill_value,
        )
        return result.reshape(xi.shape[:-1]) if xi.ndim > 2 else result

    elif (method == "linear") or (method == "bspline"):  ### CasADi implementation
        ### If xi is an int or float, promote it to an array
        if isinstance(xi, int) or isinstance(xi, float):
            xi = array([xi])

        ### If xi is a NumPy array and 1D, convert it to 2D for this.
        if not is_casadi_type(xi, recursive=False) and len(xi.shape) != 2:
            xi = _onp.reshape(xi, (-1, 1))

        ### Check that xi is now 2D
        if not len(xi.shape) == 2:
            raise ValueError("`xi` must have the shape (n_points, n_dimensions)!")

        ### Transpose xi so that xi.shape is [n_points, n_dimensions].
        n_dimensions = len(points)
        if len(points) not in xi.shape:
            raise ValueError("`xi` must have the shape (n_points, n_dimensions)!")

        if not xi.shape[1] == n_dimensions:
            xi = xi.T
            assert xi.shape[1] == n_dimensions

        ### Add handling to patch a specific bug in CasADi that occurs when `values` is all zeros.
        ### For more information, see: https://github.com/casadi/casadi/issues/2837
        if method == "bspline" and all(values == 0):
            ### The result is identically zero; return it with the same shape
            ### that the normal code path below would produce.
            if isinstance(xi, (_cas.MX, _cas.SX)):
                return zeros_like(xi[:, 0])
            elif xi.shape[0] == 1:  # Single query point: normal path returns a float.
                return 0.0
            else:
                return _onp.zeros(xi.shape[0])

        ### Calculate the minimum and maximum values along each axis.
        axis_values_min = [_onp.min(axis_values) for axis_values in points]
        axis_values_max = [_onp.max(axis_values) for axis_values in points]

        ### If fill_value is None, project the xi back onto the nearest point in the domain,
        ### since CasADi's B-splines are zero outside of it. (Its linear interpolants extrapolate.)
        if fill_value is None and method == "bspline":
            ### Build a clamped copy of xi, rather than assigning into it, so
            ### that the caller's array is not mutated in-place.
            clamped_columns = []
            for axis in range(n_dimensions):
                column = xi[:, axis]
                column = where(
                    column > axis_values_max[axis],
                    axis_values_max[axis],
                    column,
                )
                column = where(
                    column < axis_values_min[axis],
                    axis_values_min[axis],
                    column,
                )
                clamped_columns.append(column)
            if is_casadi_type(xi, recursive=False):
                xi = _cas.horzcat(*clamped_columns)
            else:
                xi = _onp.stack(clamped_columns, axis=1)

        ### Check bounds_error
        if bounds_error:
            if isinstance(xi, _cas.MX):
                raise ValueError(
                    "Can't have the `bounds_error` flag as True if `xi` is of cas.MX type."
                )

            for axis in range(n_dimensions):
                if any(
                    logical_or(
                        xi[:, axis] > axis_values_max[axis],
                        xi[:, axis] < axis_values_min[axis],
                    )
                ):
                    raise ValueError(
                        f"One of the requested xi is out of bounds in dimension {axis}"
                    )

        ### Do the interpolation
        interpolator = _get_interpolator(
            method,
            points=tuple(_onp.asarray(axis, dtype=float).tobytes() for axis in points),
            values=_onp.asarray(values, dtype=float).tobytes(order="F"),
        )

        fi = interpolator(xi.T).T
        if isinstance(fi, _cas.DM):  # Numbers, so go on with NumPy, which is faster
            fi = _onp.asarray(fi, dtype=float).reshape(-1)
            xi = _onp.asarray(xi, dtype=float)

        ### If fill_value is a scalar, replace all out-of-bounds xi with that value.
        if fill_value is not None:
            for axis in range(n_dimensions):
                fi = where(xi[:, axis] > axis_values_max[axis], fill_value, fi)
                fi = where(xi[:, axis] < axis_values_min[axis], fill_value, fi)

        if isinstance(fi, _onp.ndarray) and len(fi) == 1:
            return float(fi[0])

        return fi

    elif method == "nearest":
        raise TypeError(
            "The 'nearest' method is not differentiable, so it does not support CasADi types. "
            "Use 'bspline' or 'linear' instead."
        )

    else:
        raise ValueError(
            f"{method=!r} is not a valid option. "
            f"Valid options are: 'linear', 'bspline', 'nearest'."
        )
