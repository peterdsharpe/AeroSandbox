"""Calculus functions for the AeroSandbox NumPy-like interface.

This module provides numerical differentiation and integration functions.
"""

from typing import Any, Callable, Literal
from aerosandbox._callers import _user_stacklevel

from aerosandbox.numpy._dispatch import (
    _FirstRun,
    _precision,
    convert_like,
    gradient_of,
    library_of,
    root as _root,
    numpy as _onp,
    stop_derivatives,
)
from aerosandbox._renamed import with_guide
from aerosandbox.numpy import _unsolved
from aerosandbox.numpy.array import centered_mod as _centered_mod
from aerosandbox.numpy.typing import ArrayLike, Array, Scalar

__all__ = ["diff", "gradient", "trapz", "differentiate_root"]  # What `aerosandbox.numpy` takes from here

asarray = _onp.asarray


def diff(
    a: ArrayLike,
    n: int = 1,
    axis: int = -1,
    *args,
    period: float | None = None,
    **kwargs,
) -> Array:
    """Calculate the n-th discrete difference along the given axis.

    Parameters
    ----------
    a : ArrayLike
        Input array.
    n : int, optional
        The number of times values are differenced. Default is 1.
    axis : int, optional
        The axis along which the difference is taken. Default is -1.
    period : float, optional
        The period of the data. If provided, the difference is taken assuming
        the data "wraps around" at the period (i.e., modulo the period). By
        name only.
    **kwargs
        Other arguments of `numpy.diff()`, `prepend` and `append`, by name only:
        NumPy takes `prepend` as the fourth argument, and AeroSandbox 4 took
        `period` there, so a fourth argument by position raises a `TypeError`.

    Returns
    -------
    Array
        The n-th differences. The shape along the given axis is reduced by n.

    See Also
    --------
    numpy.diff : https://numpy.org/doc/stable/reference/generated/numpy.diff.html

    Examples
    --------
    >>> diff([345, 355, 5, 15], period=360)
    array([10, 10, 10])
    """
    if args:
        error = TypeError(
            "np.diff(): give `prepend`, `append` and `period` by name, such as `period=360`, not by position. NumPy "
            "takes `prepend` as the fourth argument, and AeroSandbox 4 took `period` there."
        )
        raise with_guide(error)
    result = _onp.diff(asarray(a), n=n, axis=axis, **kwargs)
    return result if period is None else _centered_mod(result, period)


def gradient(
    f: ArrayLike,
    *varargs: Scalar | ArrayLike,
    axis: int | tuple[int, ...] | None = None,
    edge_order: Literal[1, 2] = 1,
    n: Literal[1, 2] = 1,
    period: float | None = None,
) -> Any:  # An array, or a list of them for several axes: as NumPy's own `gradient()`, whose results are indexed as either
    """Return the gradient of an N-dimensional array.

    Compute the gradient using second-order accurate central differences in
    the interior and first- or second-order one-sided differences at the
    boundaries. The returned gradient has the same shape as the input array.

    Parameters
    ----------
    f : ArrayLike
        The array-like object to take the gradient of.
    *varargs : Scalar | ArrayLike
        The spacing between the points of ``f``, as a scalar, or the
        coordinates of the points, as a 1D array. Give one for all axes, or
        one for each axis.
    axis : int or tuple of int, optional
        The axis or axes along which the gradient is taken. If None, the
        gradient is computed for all axes.
    edge_order : {1, 2}, optional
        The order of accuracy at the boundaries. 1 means first order
        (forward/backward difference), 2 means second order. Default is 1.
        With ``n=2``, the second order takes four points at each end.
    n : int, optional
        Order of the derivative to compute. Default is 1. Using ``n=2``
        results in less discretization error than ``gradient(gradient(f))``.
    period : float, optional
        The period of the data for periodic boundary conditions. If provided,
        the gradient assumes the data wraps around at this period.

    Returns
    -------
    Array | list[Array]
        The gradient of ``f``. If there are several axes, a list with an
        array for each.

    See Also
    --------
    numpy.gradient : https://numpy.org/doc/stable/reference/generated/numpy.gradient.html
    """
    if n == 1 and period is None and library_of([f, *varargs]) is None:
        return _onp.gradient(f, *varargs, axis=axis, edge_order=edge_order)
    if n not in (1, 2) or edge_order not in (1, 2):
        raise ValueError("`n` and `edge_order` must be 1 or 2.")
    f = asarray(f)
    axes = range(f.ndim) if axis is None else _onp.atleast_1d(axis) % f.ndim
    spacings = varargs or (1.0,)
    if len(spacings) == 1:
        spacings = spacings * len(axes)
    if len(spacings) != len(axes):
        raise ValueError("Give no spacing, one for all axes, or one for each axis.")

    results = []
    for i, h in zip(axes, spacings):
        n_points = n + edge_order
        if f.shape[i] < n_points:
            raise ValueError(f"This gradient needs at least {n_points} points.")
        df = _onp.diff(_onp.moveaxis(f, int(i), -1))
        if period is not None:
            df = _centered_mod(df, period)
        h = _onp.diff(h) if _onp.size(h) > 1 else h * _onp.ones(df.shape[-1])
        slopes = df / h  # Between the points
        curvatures = 2 * (slopes[..., 1:] - slopes[..., :-1]) / (h[1:] + h[:-1])
        if n == 2:
            first, last = curvatures[..., :1], curvatures[..., -1:]
            if edge_order == 2:  # Of the cubic through the four points at each end
                first = first - (curvatures[..., 1:2] - first) * (2 * h[0] + h[1]) / (h[0] + h[1] + h[2])
                last = last + (last - curvatures[..., -2:-1]) * (2 * h[-1] + h[-2]) / (h[-1] + h[-2] + h[-3])
            parts = [first, curvatures, last]
        else:
            first, last = slopes[..., :1], slopes[..., -1:]
            if edge_order == 2:
                first = first - h[0] / 2 * curvatures[..., :1]
                last = last + h[-1] / 2 * curvatures[..., -1:]
            parts = [first, slopes[..., :-1] + h[:-1] / 2 * curvatures, last]
        results.append(_onp.moveaxis(_onp.concatenate(parts, axis=-1), -1, int(i)))
    return results if len(results) > 1 else results[0]


def trapz(
    y: ArrayLike,
    x: ArrayLike | None = None,
    modify_endpoints: bool = False,
    **kwargs,
) -> Array:
    """Compute trapezoidal integration pieces with unit spacing.

    Compute each piece of the approximate integral of ``y`` via the
    trapezoidal method with unit spacing. Can be viewed as the opposite of
    ``diff()``.

    This differs from ``numpy.trapz``, which gives the total integral. To get that, call
    ``trapezoid``. For compatibility with NumPy, ``trapz(y, x)`` gives the total integral,
    too, and so do calls with the keywords ``dx`` or ``axis``.

    .. deprecated::
        Use ``integrate_discrete_intervals(f, method="trapz")`` instead, or
        ``trapezoid(y, x)`` for the total integral.
        NumPy plans to remove ``trapz`` in NumPy 2.0.

    Parameters
    ----------
    y : ArrayLike
        The 1D array to be integrated.
    x : ArrayLike, optional
        The coordinates of the samples, for the total integral.
    modify_endpoints : bool, optional
        If True, add half the endpoint values to the first and last
        intervals. Default is False.

    Returns
    -------
    Array
        A vector of length N-1 with each element corresponding to the mean
        value of the function on the interval starting at index i.

    See Also
    --------
    numpy.trapz : https://numpy.org/doc/stable/reference/generated/numpy.trapz.html
    integrate_discrete_intervals : Preferred alternative.
    """
    import warnings

    warnings.warn(
        "`np.trapz()` is deprecated, as in NumPy 2, and works until version 6. For the integral of each interval, "
        'write `np.integrate_discrete_intervals(y, method="trapezoidal")`; for the total, `np.trapezoid(y, x)`.',
        DeprecationWarning,
        stacklevel=_user_stacklevel(),
    )

    if isinstance(x, bool):
        error = TypeError(
            "np.trapz(): the second argument is `x`, as in NumPy: give `modify_endpoints` by name. AeroSandbox 4 took "
            "`modify_endpoints` there."
        )
        raise with_guide(error)
    if x is not None or kwargs:
        return _onp.trapezoid(y, x, **kwargs)

    y = asarray(y)  # Convert to Array for subscripting
    integral = (y[1:] + y[:-1]) / 2
    if modify_endpoints:
        integral[0] = integral[0] + y[0] * 0.5
        integral[-1] = integral[-1] + y[-1] * 0.5

    return integral


def _find_root_near(
    get_residual: Callable, start: _onp.ndarray, inverse: Array | None, scale: float, n_steps: int = 8
) -> Array:
    """
    Return a root of `get_residual` near `start`, for arrays without values, as while a CUDA graph is captured, so that
    nothing can depend on how fast this converges: always `n_steps` steps of Broyden's method, which run the residual once
    each. `inverse` is the inverse of its Jacobian at the start, `(..., n, n)`, or None if each element of the residual
    depends on the same element of the root only (then this is the secant method). Near the root, each step is much shorter
    than the one before, so it takes one more, but where that is longer than the root of the machine precision times
    `scale`, the size of the unknowns, the root is NaN. It has no derivatives, see `differentiate_root()`.
    """
    x = start
    residual = get_residual(x)
    by_element = inverse is None
    if inverse is None:
        inverse = 1 / gradient_of(lambda x: _onp.sum(get_residual(x)), x, like=residual)
    x, inverse, residual = convert_like(x, residual), stop_derivatives(inverse), stop_derivatives(residual)
    tolerance = scale * _precision(residual) ** 0.5

    def times(residual):
        return inverse * residual if by_element else (inverse @ residual[..., None])[..., 0]

    for _ in range(n_steps):
        step = -times(residual)
        x = x + step
        new_residual = stop_derivatives(get_residual(x))
        # No update from a step so short that rounding decides it
        if by_element:
            change = new_residual - residual
            is_long = (_onp.abs(step) > tolerance) & (change != 0)
            inverse = _onp.where(is_long, step / _onp.where(is_long, change, 1), inverse)
        else:
            change = times(new_residual - residual)
            size = _onp.sum(step * change, axis=-1)[..., None, None]
            is_long = (_onp.max(_onp.abs(step), axis=-1)[..., None, None] > tolerance) & (size != 0)
            update = (step - change)[..., None] * (step[..., None, :] @ inverse)
            inverse = inverse + _onp.where(is_long, update / _onp.where(is_long, size, 1), 0)
        residual = new_residual
    step = -times(residual)
    size = _onp.abs(step) if by_element else _onp.max(_onp.abs(step), axis=-1)[..., None]
    return _onp.where(size <= tolerance, x + step, _onp.nan)


def differentiate_root(
    get_residual: Callable, root: _onp.ndarray, *, jacobian: _onp.ndarray | None = None
) -> Array:
    """
    Give derivatives to a root that a solver found with plain numbers, by the implicit function theorem.

    The values stay those of the solver. For tensors of PyTorch and arrays of JAX, the derivatives of each order are exact,
    in both modes and under `jax.jit()`: the derivatives come from the equations at the root, and those of the
    derivatives again, as far as they are taken. So `get_residual` may run again whenever derivatives are taken: it must
    change nothing, and give the same results then (a variable of its closure that changes later would change them).
    Nor may it refer to what stores the root, or results of it, such as the analysis that computes it: the results hold
    `get_residual` through PyTorch's graph, which Python's garbage collector does not see, so both would stay in memory
    for good. Let it refer to a copy of that made before, or only to the values that it needs.
    For unknowns of an `Opti`, this takes Newton steps with a fixed Jacobian, one for each order that is exact: two, as an
    optimizer needs, and one more for each `gradient_of()` or `jacobian_of()` that runs, such as for stability
    derivatives. A derivative of an expression that uses the root, such as `opti.jacobian()`, takes one more step for
    itself, so that derivatives of each order are exact there, too. `root` may also be unknowns whose values come from a
    solver wherever an `Opti` evaluates them, as `np.call_later()` gives them; then so may `jacobian`.

    Parameters
    ----------
    get_residual : Callable
        A function that is zero at the root. It may depend on arrays of PyTorch or JAX.
    root : ndarray
        The solution.
    jacobian : ndarray, optional
        The derivatives of the residual, with the shape `(..., n, n)`, for systems of `n` equations along the last axis. If
        not given, each element of the residual depends on the same element of the root only.

    Returns
    -------
    Array
        The same root, as an array of that library. For plain NumPy, `root` itself.
    """
    first = _FirstRun(get_residual, root)  # Which `_root()` takes on, with what it found
    residual = first.residual
    library = library_of(residual)
    if library is None:
        return root
    if jacobian is None:
        slopes = stop_derivatives(gradient_of(lambda x: _onp.sum(get_residual(x)), root, like=residual))
    if library in ("torch", "jax"):
        if jacobian is None:
            return _root(get_residual, convert_like(root, residual), slopes, lambda b, slopes, _: b / slopes, first=first)

        def solve(b, matrix, transposed):
            matrix = _onp.swapaxes(matrix, -1, -2) if transposed else matrix
            return _onp.linalg.solve(matrix, b[..., None])[..., 0]

        return _root(get_residual, convert_like(root, residual), convert_like(jacobian, residual), solve, first=first)
    # Unknowns of an `Opti`, and numbers with derivatives (of the first order only)
    if jacobian is not None and library_of(jacobian) != "unsolved":  # (Unknowns of `call_later()` have none)
        jacobian = stop_derivatives(jacobian)
    inverse = 1 / slopes if jacobian is None else _onp.linalg.inv(jacobian)
    start = root

    def take_steps(n: int):
        root = start
        for _ in range(n):
            residual = get_residual(root)
            change = residual - stop_derivatives(residual)
            if jacobian is None:
                root = root - inverse * change
            else:
                root = root - (inverse @ change[..., None])[..., 0]
        # With k more steps, for a derivative of an expression that uses it, such as by `opti.jacobian()`
        return _unsolved.redo_later(root, lambda k, _: take_steps(n + k), start)

    return _onp.asarray(take_steps(_unsolved.n_newton_steps() if library == "unsolved" else 2))
