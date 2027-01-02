"""Discrete integration functions for the AeroSandbox NumPy-like interface.

This module provides reconstruction-based integration of discretely sampled
functions.
"""

import functools
import warnings
from aerosandbox._callers import _user_stacklevel
from aerosandbox._renamed import with_guide
from typing import Callable, Literal, ParamSpec, TypeVar, cast
import numpy as _numpy
from aerosandbox.numpy._dispatch import known_value, numpy as _onp
from aerosandbox.numpy.array import length
from aerosandbox.numpy.typing import Array, ArrayLike

asarray, concatenate = _onp.asarray, _onp.concatenate


_P = ParamSpec("_P")
_R = TypeVar("_R")


def _points_last(f, x) -> tuple[int, tuple[int, ...]]:
    """
    For samples `f` of shape `(..., N)` at the points `x`, of shape `(N,)` or one that broadcasts with `f`: the number of
    points `N`, and the shape of the batch. What AeroSandbox 4 laid out as columns, with the points first, raises an error
    here, rather than give an empty or a constant result.
    """
    if _onp.ndim(f) == 0 and _onp.ndim(x) == 0:
        raise ValueError(
            "`f` is one number, where it must be the samples of a function at its points, along the last axis: an array "
            "of shape (N,), or (..., N) for a batch."
        )
    n = _onp.shape(f)[-1] if _onp.ndim(f) else _onp.shape(x)[-1]
    columns = "For the columns of an array `f` of shape (N, B), as AeroSandbox 4 took them, pass `f.T` (and `x.T`)."
    if x is not None and _onp.shape(x)[-1:] != (n,):
        raise ValueError(
            f"`x` must have the {n} points of `f` along its last axis, but has the shape {_onp.shape(x)}. The points go "
            f"along the last axis, and a batch first. {columns}"
        )
    if n < 2:
        raise ValueError(
            f"`f` has {n} point{'' if n == 1 else 's'} along its last axis, where the points go (a batch goes first), so "
            f"it has no interval. {columns}"
        )
    known = None if x is None else known_value(x)
    if known is not None and not _numpy.all(_numpy.diff(known, axis=-1) > 0):
        raise ValueError(f"`x` must increase along its last axis, where the points go (a batch goes first). {columns}")
    return n, _onp.broadcast_shapes(_onp.shape(f)[:-1], _onp.shape(x)[:-1] if x is not None else ())


def _along_last_axis(integrate: Callable[_P, _R]) -> Callable[_P, _R]:
    """
    Let a function of the samples `f` at the points `x`, each a vector, take batches: `f` of shape `(..., N)`, and `x` of
    shape `(N,)` or one that broadcasts with `f`. Each row of the batch goes through the function, and the results have
    the batch first, `(..., M)`, as if each were integrated alone.
    """

    call = cast(Callable[..., _R], integrate)

    @functools.wraps(integrate)
    def wrapped(f, x=None, *args, **kwargs):
        if _onp.ndim(f) == 1 and _onp.ndim(x) <= 1:
            return call(f, x, *args, **kwargs)
        f, x = asarray(f), None if x is None else asarray(x)
        n, batch = _points_last(f, x)
        rows = _onp.reshape(f * _onp.ones(batch + (n,)), (-1, n))
        xs = None if x is None else _onp.reshape(x * _onp.ones(batch + (n,)), (-1, n))
        if len(rows) == 0:  # An empty batch: the shape of one result, from a row of zeros
            one = call(_onp.zeros(n), None if xs is None else _onp.arange(n), *args, **kwargs)
            return _onp.reshape(_onp.zeros_like(rows), batch + _onp.shape(one))  # Of the library and precision of `f`
        results = [call(rows[i], None if xs is None else xs[i], *args, **kwargs) for i in range(len(rows))]
        stacked = _onp.stack(results)
        return _onp.reshape(stacked, batch + _onp.shape(stacked)[1:])

    return cast(Callable[_P, _R], wrapped)


IntegrationMethod = Literal[
    # Primary method names
    "forward_euler",
    "backward_euler",
    "trapezoidal",
    "forward_simpson",
    "backward_simpson",
    "cubic",
    "hermite_simpson",
    # Aliases for forward_euler
    "forward",
    "euler_forward",
    "left",
    "left_riemann",
    # Aliases for backward_euler
    "backward",
    "euler_backward",
    "right",
    "right_riemann",
    # Aliases for trapezoidal
    "trapezoid",
    "trapz",
    "midpoint",
    # Aliases for forward_simpson
    "simpson_forward",
    "simpson",
    # Aliases for backward_simpson
    "simpson_backward",
    # Aliases for cubic
    "cubic_spline",
    # With spaces for underscores, as `Opti.constrain_derivative()` writes them
    "forward euler",
    "backward euler",
    "forward simpson",
    "backward simpson",
    "cubic spline",
    "hermite simpson",
]
"""The methods of `integrate_discrete_intervals()` and `Opti.constrain_derivative()`, also accepted in any case."""


def integrate_discrete_intervals(
    f: ArrayLike,
    x: ArrayLike | None = None,
    multiply_by_dx: bool = True,
    method: IntegrationMethod = "trapezoidal",
    method_endpoints: Literal["lower_order", "ignore", "periodic"] = "lower_order",
):
    """Integrate a discretely sampled function over each interval between points.

    Given a set of sampled points (x_i, f_i) from a function, computes the integral
    of that function over each set of adjacent points ("intervals"). Does this via a
    reconstruction approach, with several methods available.

    In general, N points will yield N-1 integrals (one for each "interval" between
    points).

    Parameters
    ----------
    f : ArrayLike
        The function values, along the last axis. Leading axes are a batch, each
        integrated alone. An ``f`` of two or more axes needs ``x`` and
        ``multiply_by_dx=True``: without them, AeroSandbox 4 integrated its columns, so
        this raises an error.
    x : ArrayLike, optional
        The x-values where the function was evaluated, along the last axis: a 1D array, or
        one that broadcasts with ``f``. If not specified,
        defaults to the indices of ``f``, for ``f`` of one axis. Should be the same length as ``f`` and
        should be monotonically increasing (i.e., x[i] < x[i+1], with no duplicated
        points).
    multiply_by_dx : bool, optional
        Whether to multiply the integral by the width of the segment. Defaults to
        True.

        - If True, summing the integrals will yield the integral of the function
          over the entire domain (x[0] to x[-1]).
        - If False, you can think of the output as the "average function value"
          over each interval.
    method : str, optional
        The integration method to use. Options are:

        - "forward_euler"
        - "backward_euler"
        - "trapezoidal" (default)
        - "forward_simpson"
        - "backward_simpson"
        - "cubic"
        - "hermite_simpson"

        Note that some methods, like "cubic", approximate each segment interval by
        looking beyond just the interval itself (i.e., f(a) and f(b)), and so are
        not possible near the endpoints of the array.

        "hermite_simpson" takes the points in groups of three, (x[0], x[1], x[2]),
        (x[2], x[3], x[4]), etc., and integrates the parabola through each group, so
        it needs an odd number of points (at least 3) but no special treatment of the
        endpoints. As a collocation method (see `Opti.constrain_derivative()`), it is
        the separated form of Hermite-Simpson collocation, which is fourth-order
        accurate; "simpson" and "cubic" are not, because of their endpoints. If the
        dynamics use this method, use it for an objective that is an integral, too. With
        another one, such as `np.trapezoid()`, the optimizer exploits the difference.

        The fourth order needs the middle point of each group to be at its center, or
        nearly so, as on evenly spaced grids; otherwise, it drops to second order.
        Avoid grids where one half of a group is more than twice as wide as the other,
        such as `np.cosspace()`: there, one of the three points gets a negative weight,
        so that an optimizer can exploit an objective that is integrated this way.

        Citation: M. Kelly, "An Introduction to Trajectory Optimization: How to Do Your
        Own Direct Collocation", SIAM Review 59(4), 2017, Section 4.
    method_endpoints : {"lower_order", "ignore", "periodic"}, optional
        The integration method to use at the endpoints, for those higher-order
        methods that require handling. Options are:

        - "lower_order" (default)
        - "ignore" (i.e., return the integral of the interior points only - note
          that this may result in a different number of integrals than segments!)
        - "periodic" (i.e., the function repeats itself, and the last point is the
          first point of the next period: f[-1] == f[0], and the period is
          x[-1] - x[0])

    Returns
    -------
    Array
        The integral over each interval, along the last axis (or the average function
        value over each interval, if ``multiply_by_dx`` is False).
    """
    f = asarray(f)
    dtype = getattr(f, "dtype", None)
    kind = getattr(dtype, "kind", None)  # Of NumPy's and JAX's dtypes; PyTorch's have none
    if kind == "b" or kind is None and repr(dtype) == "torch.bool":  # As numbers, 0 and 1: `True + True` is `True`
        f = asarray(f, dtype=float)
    if _onp.ndim(f) == 1 and _onp.ndim(x) <= 1:
        return _integrate_intervals(f, x, multiply_by_dx, method, method_endpoints)
    if _onp.ndim(f) >= 2 and (x is None or not multiply_by_dx):
        # Version 4 took these along the first axis, without an error, as it used no `x` in them. 5.x may allow them.
        if x is None:
            what, cure = "without `x`", (
                "For the rows, pass `x`, such as `np.integrate_discrete_intervals(f, np.arange(f.shape[-1]))`; for the "
                "columns, `np.integrate_discrete_intervals(f.T, np.arange(f.shape[0])).T`."
            )
        else:
            what, cure = "with `multiply_by_dx=False`", (
                "For the averages of the rows, divide their integrals by the widths of the intervals: "
                "`np.integrate_discrete_intervals(f, x) / np.diff(x)`; for the columns, "
                "`(np.integrate_discrete_intervals(f.T, x) / np.diff(x)).T`."
            )
        raise with_guide(ValueError(
            f"`f` has the shape {_onp.shape(f)}: {what}, this would go along its rows (the last axis), where AeroSandbox "
            f"4 went along its columns (the first axis). {cure}"
        ))
    # A batch: the points along the last axis, where the computation below takes them first, with the batch after
    x = None if x is None else asarray(x)
    n, batch = _points_last(f, x)
    f = _onp.moveaxis(f * _onp.ones(batch + (n,)), -1, 0)
    if x is not None:
        x = _onp.reshape(x, (n,) + (1,) * len(batch)) if _onp.ndim(x) == 1 else _onp.moveaxis(x * _onp.ones(batch + (n,)), -1, 0)
    return _onp.moveaxis(_integrate_intervals(f, x, multiply_by_dx, method, method_endpoints), 0, -1)


def _integrate_intervals(
    f: ArrayLike,
    x: ArrayLike | None,
    multiply_by_dx: bool,
    method: IntegrationMethod,
    method_endpoints: Literal["lower_order", "ignore", "periodic"],
):
    """`integrate_discrete_intervals()` along the first axis of `f`, with any axes of a batch after it."""
    # Convert inputs to arrays for subscripting
    f = asarray(f)

    # Determine if an x-array was specified, and calculate dx.
    x_is_specified = x is not None
    if not x_is_specified:
        x = _onp.reshape(_onp.arange(length(f)), (-1,) + (1,) * (_onp.ndim(f) - 1))  # Along the first axis, as `f`
    else:
        x = asarray(x)

    dx = x[1:] - x[:-1]

    # Any case, and spaces for underscores; an invalid name raises below
    method = cast(IntegrationMethod, str(method).lower().replace(" ", "_"))

    if (
        method in ["cubic", "cubic_spline"]
        and method_endpoints == "lower_order"
        and length(f) == 2  # Neither a cubic nor a parabola fits two points.
    ):
        method = "trapezoidal"

    # Implement integration methods
    if method in ["forward_euler", "forward", "euler_forward", "left", "left_riemann"]:
        avg_f = f[:-1]

        degree = 0  # Refers to the highest degree of the polynomial that the method is exact for.
        remaining_endpoint_intervals = (0, 0)

    elif method in [
        "backward_euler",
        "backward",
        "euler_backward",
        "right",
        "right_riemann",
    ]:
        avg_f = f[1:]

        degree = 0
        remaining_endpoint_intervals = (0, 0)

    elif method in ["trapezoidal", "trapezoid", "trapz", "midpoint"]:
        if method == "midpoint":
            warnings.warn(
                'The method "midpoint" is the trapezoidal rule: write `method="trapezoidal"`. The old name works until '
                "version 6.",
                DeprecationWarning,
                stacklevel=_user_stacklevel(),
            )

        avg_f = (f[1:] + f[:-1]) / 2

        degree = 1
        remaining_endpoint_intervals = (0, 0)

    elif method in ["forward_simpson", "simpson_forward", "simpson"]:
        x1 = x[:-2]
        x2 = x[1:-1]
        x3 = x[2:]

        f1 = f[:-2]
        f2 = f[1:-1]
        f3 = f[2:]

        h = x2 - x1
        hp = x3 - x2

        # q1 = 0  # Integration lower bound
        # q2 = 1  # Integration upper bound
        q3 = 1 + hp / h

        avg_f = (f1 - f3 + 3 * q3**2 * (f1 + f2) - 2 * q3 * (2 * f1 + f2)) / (
            6 * q3 * (q3 - 1)
        )

        degree = 2
        remaining_endpoint_intervals = (0, 1)

    elif method in ["backward_simpson", "simpson_backward"]:
        x1 = x[:-2]
        x2 = x[1:-1]
        x3 = x[2:]

        f1 = f[:-2]
        f2 = f[1:-1]
        f3 = f[2:]

        h = x3 - x2
        hm = x2 - x1

        q1 = -hm / h
        # q2 = 0  # Integration lower bound
        # q3 = 1  # Integration upper bound

        avg_f = (f2 - f1 + 3 * q1**2 * (f2 + f3) - 2 * q1 * (2 * f2 + f3)) / (
            6 * q1 * (q1 - 1)
        )

        degree = 2
        remaining_endpoint_intervals = (1, 0)

    elif method in ["cubic", "cubic_spline"]:
        x1 = x[:-3]
        x2 = x[1:-2]
        x3 = x[2:-1]
        x4 = x[3:]

        f1 = f[:-3]
        f2 = f[1:-2]
        f3 = f[2:-1]
        f4 = f[3:]

        h = x3 - x2
        hm = x2 - x1
        hp = x4 - x3

        q1 = -hm / h
        # q2 = 0  # Integration lower bound
        # q3 = 1  # Integration upper bound
        q4 = 1 + hp / h

        avg_f = (
            6 * q1**3 * q4**2 * (f2 + f3)
            - 4 * q1**3 * q4 * (2 * f2 + f3)
            + 2 * q1**3 * (f2 - f4)
            - 6 * q1**2 * q4**3 * (f2 + f3)
            + 3 * q1**2 * q4 * (3 * f2 + f3)
            + 3 * q1**2 * (f4 - f2)
            + 4 * q1 * q4**3 * (2 * f2 + f3)
            - 3 * q1 * q4**2 * (3 * f2 + f3)
            + q1 * (f2 - f4)
            + 2 * q4**3 * (f1 - f2)
            + 3 * q4**2 * (f2 - f1)
            + q4 * (f1 - f2)
        ) / (12 * q1 * q4 * (q1 - 1) * (q1 - q4) * (q4 - 1))

        degree = 3
        remaining_endpoint_intervals = (1, 1)

    elif method == "hermite_simpson":
        N = length(f)
        if N < 3 or N % 2 == 0:
            raise ValueError(
                f"The 'hermite_simpson' method takes the points in groups of three that share their end points, "
                f"so it needs an odd number of points (at least 3); you gave {N}."
            )

        # The first half of each group is an interval of "forward_simpson"; the second half, of "backward_simpson".
        first_halves, second_halves = (
            _integrate_intervals(
                f=f,
                x=x,
                multiply_by_dx=False,
                method=half_method,
                method_endpoints="ignore",
            )[::2]
            for half_method in ("forward_simpson", "backward_simpson")
        )
        interleaved_order = _onp.arange(N - 1).reshape(2, -1).T.flatten()
        avg_f = concatenate((first_halves, second_halves))[interleaved_order]

        degree = 2
        remaining_endpoint_intervals = (0, 0)

    else:
        raise ValueError(f"Invalid method '{method}'.")

    if method_endpoints == "lower_order":
        if degree >= 3:
            endpoints = "simpson"
        else:
            endpoints = "trapezoidal"

        if endpoints == "simpson":
            if remaining_endpoint_intervals[0] != 0:
                avg_f_left_intervals = _integrate_intervals(
                    f=f[: 2 + remaining_endpoint_intervals[0]],
                    x=x[: 2 + remaining_endpoint_intervals[0]],
                    multiply_by_dx=False,
                    method="forward_simpson",
                    method_endpoints="ignore",
                )
                avg_f = concatenate((avg_f_left_intervals, avg_f))

            if remaining_endpoint_intervals[1] != 0:
                avg_f_right_intervals = _integrate_intervals(
                    f=f[-(2 + remaining_endpoint_intervals[1]) :],
                    x=x[-(2 + remaining_endpoint_intervals[1]) :],
                    multiply_by_dx=False,
                    method="backward_simpson",
                    method_endpoints="ignore",
                )
                avg_f = concatenate(
                    (
                        avg_f,
                        avg_f_right_intervals,
                    )
                )

        elif endpoints == "trapezoidal":
            if remaining_endpoint_intervals[0] != 0:
                avg_f_left_intervals = _integrate_intervals(
                    f=f[: 1 + remaining_endpoint_intervals[0]],
                    x=x[: 1 + remaining_endpoint_intervals[0]],
                    multiply_by_dx=False,
                    method="trapezoidal",
                    method_endpoints="ignore",
                )

                avg_f = concatenate((avg_f_left_intervals, avg_f))

            if remaining_endpoint_intervals[1] != 0:
                avg_f_right_intervals = _integrate_intervals(
                    f=f[-(1 + remaining_endpoint_intervals[1]) :],
                    x=x[-(1 + remaining_endpoint_intervals[1]) :],
                    multiply_by_dx=False,
                    method="trapezoidal",
                    method_endpoints="ignore",
                )

                avg_f = concatenate(
                    (
                        avg_f,
                        avg_f_right_intervals,
                    )
                )

        else:
            raise ValueError(f"Invalid method_endpoints '{endpoints}'.")

    elif method_endpoints == "ignore":
        ### When ignoring endpoints, dx must be sliced to match the intervals computed
        ### Forward methods miss the last interval(s), backward methods miss the first interval(s)
        if remaining_endpoint_intervals[0] > 0:
            dx = dx[remaining_endpoint_intervals[0] :]
        if remaining_endpoint_intervals[1] > 0:
            dx = dx[: -remaining_endpoint_intervals[1]]

    elif method_endpoints == "periodic":
        values = known_value(f)  # Of any library, where they are known
        if values is not None and not _onp.all(  # Of each row of a batch
            _onp.isclose(values[0], values[-1], rtol=0, atol=1e-6 * _onp.max(_onp.abs(values)))
        ):
            raise ValueError(
                "With `method_endpoints='periodic'`, the last point must be the first point of the next period, so "
                f"`f[-1]` must equal `f[0]`; you gave {values[-1]} and {values[0]}."
            )

        n_left, n_right = remaining_endpoint_intervals
        if n_left != 0 or n_right != 0:
            # Continue the data by one point from the neighboring periods, on each side that needs it.
            period = x[-1:] - x[:1]
            f_parts, x_parts = [f], [x]
            if n_left != 0:
                f_parts.insert(0, f[-2:-1])
                x_parts.insert(0, x[-2:-1] - period)
            if n_right != 0:
                f_parts.append(f[1:2])
                x_parts.append(x[1:2] + period)

            avg_f = _integrate_intervals(
                f=concatenate(f_parts),
                x=concatenate(x_parts),
                multiply_by_dx=False,
                method=method,
                method_endpoints="ignore",
            )

    else:
        raise ValueError(
            f"{method_endpoints=!r} is not a valid option. "
            f"Valid options are: 'lower_order', 'ignore', 'periodic'."
        )

    if multiply_by_dx:
        if x_is_specified:
            return avg_f * dx
        else:
            return avg_f
    else:
        return avg_f


@_along_last_axis
def integrate_discrete_squared_curvature(
    f: ArrayLike,
    x: ArrayLike | None = None,
    method: Literal[
        "cubic", "cubic_spline", "simpson", "hybrid_simpson_cubic"
    ] = "hybrid_simpson_cubic",
):
    """Compute the integral of the squared curvature of a discretely sampled function.

    Given a set of sampled points (x_i, f_i) from a function f(x), computes the
    following quantity:

        int_{x[0]}^{x[-1]} (f''(x))^2 dx

    This is useful for regularization of smooth curves (i.e., encouraging smooth
    functions as optimization results).

    Performs this through one of several reconstruction-based methods, specified by
    ``method``:

    - "cubic": On each interval, reconstructs a piecewise cubic polynomial. This
      cubic is the unique polynomial that passes through the two points at the
      endpoints of the interval, plus the next point beyond each endpoint of the
      interval (i.e., 4 points in total). Numerically, this cubic is obtained using
      Bernstein polynomial reconstruction, so it is numerically stable. This cubic
      is then analytically differentiated twice, squared, and integrated over the
      interval. At the ends of the overall array, where this "look beyond" strategy
      is not possible, a one-sided cubic is used instead (i.e., looks beyond the
      interval at one end only and uses two extra points from this side).

    - "simpson": On each interval, makes two unique quadratic reconstructions:

      - One reconstruction that uses the two points at the endpoints of the
        interval, plus the next point beyond the right endpoint of the interval
        (i.e., 3 points in total).
      - One reconstruction that uses the two points at the endpoints of the
        interval, plus the next point beyond the left endpoint of the interval
        (i.e., 3 points in total).

      These two quadratics are then analytically differentiated twice, squared,
      and integrated over the interval. This requires much less calculation, since
      the quadratics have uniform curvature over the interval, causing a lot of
      things to simplify. The result is then computed by combining the results of
      this process for the two quadratic reconstructions.

      This is similar to a Simpson's rule integration, balanced between the two
      sides of the interval. In frequency-domain testing, this method appears to
      be more accurate than the "cubic" strategy at every frequency, with less
      computational effort. Thus, it should be preferred to the "cubic" strategy.

    - "hybrid_simpson_cubic": First, starts out by estimating the first derivative
      of the function at each point in the array (including endpoints) using a
      quadratic reconstruction. (See `numpy.gradient()` for more information or
      source code on this; this code uses `numpy.gradient()` directly for this
      step.) Then, reconstructs a cubic polynomial on each interval, with the
      following boundary conditions:

      - The cubic passes through the two points at the endpoints of the interval.
      - The cubic has the same first derivative as the precomputed derivatives at
        the endpoints of the interval.

      This cubic is then analytically differentiated twice, squared, and
      integrated over the interval.

      In frequency-domain testing, this method is also more accurate than the
      "cubic" strategy at every frequency. Compared to the "simpson" strategy, it
      is more accurate at high frequencies and less accurate at low frequencies.
      Because the goal of this function is to be used as a regularization term,
      which should be more sensitive to high-frequency oscillations, this method
      is preferred to the "simpson" strategy. This method is also preferred as its
      estimate tends to err high rather than low, which serves well as a
      regularization strategy. (It is still convergent to the true value in the
      high-sample-rate limit.)

    Parameters
    ----------
    f : ArrayLike
        The function values, along the last axis. Leading axes are a batch, each
        integrated alone.
    x : ArrayLike, optional
        The x-values where the function was evaluated, along the last axis: a 1D array, or
        one that broadcasts with ``f``. If not specified,
        defaults to the indices of ``f``.
    method : {"cubic", "simpson", "hybrid_simpson_cubic"}, optional
        The reconstruction-based method to use, as described above. Default is
        "hybrid_simpson_cubic".

    Returns
    -------
    Array
        The integral of squared curvature over each interval, along the last axis.
    """
    # Convert inputs to arrays for subscripting
    f = asarray(f)

    # Determine if an x-array was specified, and calculate dx.
    x_is_specified = x is not None
    if not x_is_specified:
        x = _onp.arange(length(f))
    else:
        x = asarray(x)

    if length(f) < 3:
        raise ValueError("The curvature is only defined for 3 or more points.")

    if method in ["cubic", "cubic_spline"] and length(f) == 3:
        method = "simpson"  # The only parabola through three points

    if method in ["cubic", "cubic_spline"]:
        x1 = x[:-3]
        x2 = x[1:-2]
        x3 = x[2:-1]
        x4 = x[3:]

        f1 = f[:-3]
        f2 = f[1:-2]
        f3 = f[2:-1]
        f4 = f[3:]

        h = x3 - x2
        hm = x2 - x1
        hp = x4 - x3

        dfm = f2 - f1
        df = f3 - f2
        dfp = f4 - f3

        ### The following section computes the integral of the squared second derivative of the cubic spline interpolant
        ### for the "middle" intervals (i.e. not the first or last intervals).
        ### Code is generated by sympy; here s_i variables represent common subexpressions.
        s0 = hm**2
        s1 = hp**2
        s2 = h + hm
        s3 = h**2
        s4 = hp**6
        s5 = h**6
        s6 = hp**5
        s7 = h**3
        s8 = 3 * s7
        s9 = hp**4
        s10 = h**4
        s11 = 4 * s10
        s12 = hp**3
        s13 = 3 * h**5
        s14 = hm**6
        s15 = hm**5
        s16 = hm**4
        s17 = hm**3
        s18 = hm * s10 * s12
        s19 = hp * s10 * s17
        s20 = s12 * s17
        s21 = s0 * s12 * s8
        s22 = s1 * s17 * s8
        s23 = 3 * s0 * s1 * s10 + s21 + s22
        s24 = 2 * h
        s25 = 6 * s3
        s26 = 7 * s7
        s27 = 3 * s3
        s28 = -s20 * s27
        s29 = 3 * h
        middle_intervals = (
            4
            * (
                df**2
                * (
                    s0 * s27 * s9
                    + s0 * s29 * s6
                    + s0 * s4
                    + s1 * s14
                    + s1 * s15 * s29
                    + s1 * s16 * s27
                    - s12 * s16 * s29
                    - 2 * s16 * s9
                    - s17 * s29 * s9
                    + s23
                    + s28
                )
                + df
                * dfm
                * (
                    2 * h * s17 * s9
                    - hm * s1 * s13
                    - hm * s24 * s4
                    - hm * s25 * s6
                    - hm * s26 * s9
                    + 3 * s0 * s3 * s9
                    + s1 * s17 * s7
                    - 6 * s18
                    + s21
                    - s28
                )
                + df
                * dfp
                * (
                    2 * h * s12 * s16
                    - hp * s0 * s13
                    - hp * s14 * s24
                    - hp * s15 * s25
                    - hp * s16 * s26
                    + s0 * s12 * s7
                    + 3 * s1 * s16 * s3
                    - 6 * s19
                    + s22
                    - s28
                )
                + dfm**2 * (s1 * s5 + s11 * s9 + s12 * s13 + s3 * s4 + s6 * s8)
                + dfm * dfp * (hm * hp * s5 - s18 - s19 - 2 * s20 * s3 - s23)
                + dfp**2 * (s0 * s5 + s11 * s16 + s13 * s17 + s14 * s3 + s15 * s8)
            )
            / (h * s0 * s1 * s2**2 * (h + hp) ** 2 * (hp + s2) ** 2)
        )

        ### Now we compute the integral for the first interval.
        h_f = h[slice(0, 1)]
        hm_f = hm[slice(0, 1)]
        hp_f = hp[slice(0, 1)]
        df_f = df[slice(0, 1)]
        dfm_f = dfm[slice(0, 1)]
        dfp_f = dfp[slice(0, 1)]

        s0 = h_f**2
        s1 = hp_f**2
        s2 = h_f + hm_f
        s3 = hp_f**6
        s4 = df_f * dfm_f
        s5 = hm_f**6
        s6 = 2 * dfp_f
        s7 = df_f * s6
        s8 = h_f**6
        s9 = dfm_f * dfp_f
        s10 = 4 * s9
        s11 = df_f**2
        s12 = hm_f**2
        s13 = dfm_f**2
        s14 = dfp_f**2
        s15 = hm_f**3
        s16 = hp_f**5
        s17 = 3 * s11
        s18 = hp_f**4
        s19 = hm_f**4
        s20 = 4 * s19
        s21 = hm_f**5
        s22 = hp_f**3
        s23 = h_f**3
        s24 = 6 * s13
        s25 = h_f**4
        s26 = h_f**5
        s27 = 3 * s14
        s28 = df_f * dfp_f
        s29 = -dfm_f
        s30 = df_f * h_f
        s31 = 15 * df_f
        s32 = 2 * df_f
        s33 = dfm_f * hm_f
        s34 = 3 * dfm_f
        s35 = -s34
        s36 = dfp_f * hp_f
        s37 = 3 * s12
        s38 = 5 * s11
        s39 = 3 * s0
        s40 = -3 * s28 + s9
        s41 = 18 * s11
        s42 = -s7
        first_interval = (
            4
            * (
                -2 * h_f * hm_f * s3 * s4
                - h_f * hp_f * s5 * s7
                + hm_f * hp_f * s10 * s8
                - hm_f * s0 * s16 * s34 * (4 * df_f + s29)
                - 9 * hp_f * s0 * s21 * s28
                + s0 * s13 * s3
                + s0 * s14 * s5
                + s0 * s15 * s22 * (27 * s11 - 21 * s4 + s40)
                + s1 * s11 * s5
                + 4 * s1 * s13 * s8
                + s1 * s15 * s23 * (-12 * s28 - 14 * s4 + s41 + 9 * s9)
                + s1 * s19 * s39 * (s38 - s4 + s40)
                + 3 * s1 * s21 * s30 * (-dfp_f + s32)
                + s1 * s25 * s37 * (s10 + s13 + s17 - 7 * s4 + s42)
                + 6 * s1 * s26 * s33 * (dfm_f + dfp_f - s32)
                + s11 * s12 * s3
                + s11 * s18 * s20
                + s12 * s14 * s8
                + 6 * s12 * s16 * s30 * (df_f + s29)
                + s12 * s18 * s39 * (s13 + s38 - 9 * s4)
                + s12 * s22 * s23 * (s24 - 42 * s4 + s41 + s42 + 3 * s9)
                + 13 * s13 * s18 * s25
                + 12 * s13 * s22 * s26
                + s14 * s20 * s25
                + s15 * s16 * s17
                + s15 * s18 * s30 * (-7 * dfm_f + s31)
                - s15 * s25 * s36 * (-8 * dfm_f + s31)
                + s15 * s26 * s27
                + s16 * s23 * s24
                + s17 * s21 * s22
                - 4 * s18 * s23 * s33 * (7 * df_f + s35)
                - s19 * s22 * s30 * (dfp_f - s31 + s34)
                - s19 * s23 * s36 * (16 * df_f + s35)
                + s21 * s23 * s27
                + s22 * s25 * s33 * (-30 * df_f + 15 * dfm_f + s6)
                - s26 * s36 * s37 * (s32 + s35)
            )
            / (hm_f * s0 * s1 * s2**2 * (h_f + hp_f) ** 2 * (hp_f + s2) ** 2)
        )

        ### Now we compute the integral for the last interval.
        h_l = h[slice(-1, None)]
        hm_l = hm[slice(-1, None)]
        hp_l = hp[slice(-1, None)]
        df_l = df[slice(-1, None)]
        dfm_l = dfm[slice(-1, None)]
        dfp_l = dfp[slice(-1, None)]

        s0 = h_l**2
        s1 = hm_l**2
        s2 = h_l + hm_l
        s3 = hp_l**6
        s4 = 2 * dfm_l
        s5 = df_l * s4
        s6 = hm_l**6
        s7 = df_l * dfp_l
        s8 = h_l**6
        s9 = dfm_l * dfp_l
        s10 = 4 * s9
        s11 = df_l**2
        s12 = hp_l**2
        s13 = dfm_l**2
        s14 = dfp_l**2
        s15 = hm_l**3
        s16 = hp_l**5
        s17 = 3 * s11
        s18 = hm_l**4
        s19 = hp_l**4
        s20 = 4 * s19
        s21 = hm_l**5
        s22 = hp_l**3
        s23 = h_l**3
        s24 = 3 * s13
        s25 = h_l**4
        s26 = h_l**5
        s27 = 6 * s14
        s28 = df_l * dfm_l
        s29 = -dfp_l
        s30 = df_l * h_l
        s31 = 15 * df_l
        s32 = 2 * df_l
        s33 = dfp_l * hp_l
        s34 = 3 * dfp_l
        s35 = -s34
        s36 = dfm_l * hm_l
        s37 = 3 * s12
        s38 = 5 * s11
        s39 = 3 * s0
        s40 = -3 * s28 + s9
        s41 = 18 * s11
        s42 = -s5
        last_interval = (
            4
            * (
                -h_l * hm_l * s3 * s5
                - 2 * h_l * hp_l * s6 * s7
                + hm_l * hp_l * s10 * s8
                - 9 * hm_l * s0 * s16 * s28
                - hp_l * s0 * s21 * s34 * (4 * df_l + s29)
                + s0 * s13 * s3
                + s0 * s14 * s6
                + s0 * s15 * s22 * (27 * s11 + s40 - 21 * s7)
                + s1 * s11 * s3
                + 4 * s1 * s14 * s8
                + 3 * s1 * s16 * s30 * (-dfm_l + s32)
                + s1 * s19 * s39 * (s38 + s40 - s7)
                + s1 * s22 * s23 * (-12 * s28 + s41 - 14 * s7 + 9 * s9)
                + s1 * s25 * s37 * (s10 + s14 + s17 + s42 - 7 * s7)
                + 6 * s1 * s26 * s33 * (dfm_l + dfp_l - s32)
                + s11 * s12 * s6
                + s11 * s18 * s20
                + s12 * s13 * s8
                + s12 * s15 * s23 * (s27 + s41 + s42 - 42 * s7 + 3 * s9)
                + s12 * s18 * s39 * (s14 + s38 - 9 * s7)
                + 6 * s12 * s21 * s30 * (df_l + s29)
                + s13 * s20 * s25
                + 12 * s14 * s15 * s26
                + 13 * s14 * s18 * s25
                + s15 * s16 * s17
                - s15 * s19 * s30 * (dfm_l - s31 + s34)
                + s15 * s25 * s33 * (-30 * df_l + 15 * dfp_l + s4)
                + s16 * s23 * s24
                + s17 * s21 * s22
                + s18 * s22 * s30 * (-7 * dfp_l + s31)
                - 4 * s18 * s23 * s33 * (7 * df_l + s35)
                - s19 * s23 * s36 * (16 * df_l + s35)
                + s21 * s23 * s27
                + s22 * s24 * s26
                - s22 * s25 * s36 * (-8 * dfp_l + s31)
                - s26 * s36 * s37 * (s32 + s35)
            )
            / (hp_l * s0 * s1 * s2**2 * (h_l + hp_l) ** 2 * (hp_l + s2) ** 2)
        )

        ### Now, we stitch together the intervals.
        res = concatenate(
            (
                first_interval,
                middle_intervals,
                last_interval,
            )
        )

        return res

    elif method == "simpson":
        ### Forward Simpson for intervals 0 to N-2
        x2 = x[:-2]
        x3 = x[1:-1]
        x4 = x[2:]

        f2 = f[:-2]
        f3 = f[1:-1]
        f4 = f[2:]

        h = x3 - x2
        hp = x4 - x3

        df = f3 - f2
        dfp = f4 - f3

        res_forward_simpson = 4 * (df * hp - dfp * h) ** 2 / (h * hp**2 * (h + hp) ** 2)

        ### Backward Simpson for intervals 1 to N-1
        x1 = x[:-2]
        x2 = x[1:-1]
        x3 = x[2:]

        f1 = f[:-2]
        f2 = f[1:-1]
        f3 = f[2:]

        h = x3 - x2
        hm = x2 - x1

        dfm = f2 - f1
        df = f3 - f2

        res_backward_simpson = (
            4 * (df * hm - dfm * h) ** 2 / (h * hm**2 * (h + hm) ** 2)
        )

        ### Fuse them together
        first_interval = res_forward_simpson[slice(0, 1)]

        a = res_backward_simpson[slice(None, -1)]
        b = res_forward_simpson[slice(1, None)]

        # middle_intervals = (a + b) / 2
        middle_intervals = (
            (a**2 + b**2) / 2 + 1e-30
        ) ** 0.5  # This is more accurate across all frequencies

        last_interval = res_backward_simpson[slice(-1, None)]

        res = concatenate(
            (
                first_interval,
                middle_intervals,
                last_interval,
            )
        )

        return res

    elif method == "hybrid_simpson_cubic":
        from aerosandbox.numpy.calculus import gradient

        dfdx: Array = gradient(f, x, edge_order=2)  # Of one axis, so not a list

        h = x[1:] - x[:-1]
        df = f[1:] - f[:-1]
        dfdx1 = dfdx[:-1]
        dfdx2 = dfdx[1:]

        res = 4 * (dfdx1**2 + dfdx1 * dfdx2 + dfdx2**2) / h + 12 * df / h**2 * (
            df / h - dfdx1 - dfdx2
        )

        return res

    else:
        raise ValueError(f"Invalid method '{method}'.")


if __name__ == "__main__":
    import aerosandbox.numpy as np
    from scipy import integrate, interpolate
    import sympy as s

    np.random.seed(0)

    # degree = 4
    # coeffs = np.random.randn(degree + 1)
    # a = 1
    # b = 3
    #
    #
    # def f(x):
    #     out = 0
    #     for i in range(degree + 1):
    #         out += coeffs[i] * x ** i
    #
    #     return out

    a = 0
    b = 2

    def f(x):
        sin = np.sin if isinstance(x, np.ndarray) else s.sin
        return sin(2 * np.pi * x * 1) + 1

    print("\n\nTest 1: Integration")
    exact = integrate.quad(
        f,
        a,
        b,
        epsrel=1e-15,
    )[0]

    x_vals = np.cosspace(a, b, 100)
    f_vals = f(x_vals)

    approx_intervals = integrate_discrete_intervals(
        f=f_vals,
        x=x_vals,
        multiply_by_dx=True,
        # method="trapz",
        method="cubic",
        # method_endpoints="ignore",
    )

    integral = np.sum(approx_intervals)

    print(f"exact: {exact}")
    print(f"approx: {integral}")
    print(f"error: {integral - exact}")

    print("\n\nTest 2: Squared curvature")

    x_sym = s.symbols("x")
    f_sym = f(x_sym)
    df2dx_func = s.lambdify(x_sym, s.diff(f_sym, x_sym, 2))

    exact = integrate.quad(
        lambda x: df2dx_func(x) ** 2,
        a,
        b,
        epsrel=1e-15,
    )[0]
    print(f"exact: {exact}")

    approx = integrate_discrete_squared_curvature(
        f=f_vals,
        x=x_vals,
        # method="simpson"
        method="hybrid_simpson_cubic",
    )
    integral = np.sum(approx)
    print(f"\nintegrate_discrete_squared_curvature: {integral}")
    print(f"error: {integral - exact}")

    d2fdx2: np.Array = np.gradient(f_vals, x_vals, n=2)
    approx = integrate_discrete_intervals(
        f=d2fdx2**2,
        x=x_vals,
    )
    integral = np.sum(approx)

    print(f"\nintegrate_discrete_intervals + np.gradient: {integral}")
    print(f"error: {integral - exact}")

    print("\n\nTest 3: Squared curvature with global-spline reconstruction")

    x = np.arange(0, 100 + 1)
    f_vals = np.cos(np.pi * x / 2)

    f_interp = interpolate.InterpolatedUnivariateSpline(x=x, y=f_vals, k=3)
    exact = integrate.quad(
        lambda x: f_interp.derivative(2)(x) ** 2,
        x[0],
        x[-1],
        epsrel=1e-8,
    )[0]

    approx = integrate_discrete_squared_curvature(
        f=f_vals,
        x=x,
        method="hybrid_simpson_cubic",
        # method="simpson"
    )
    integral = np.sum(approx)

    print(f"exact: {exact}")
    print(f"\nintegrate_discrete_squared_curvature: {integral}")
    print(f"error: {integral - exact}")

    x_plot = np.linspace(x[0], x[-1], 10000)

    # p.qp(x_plot, f_interp.derivative(2)(x_plot) ** 2)
