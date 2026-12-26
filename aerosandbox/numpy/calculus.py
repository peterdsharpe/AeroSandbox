"""Calculus functions for the AeroSandbox NumPy-like interface.

This module provides numerical differentiation and integration functions.
"""

from typing import Any, Callable

from aerosandbox.numpy._dispatch import (
    get_value,
    library_of,
    numpy as _onp,
    stop_derivatives,
)
from aerosandbox.numpy.array import centered_mod as _centered_mod
from aerosandbox.numpy.typing import ArrayLike, Array, Scalar

array, asarray = _onp.array, _onp.asarray
concatenate, reshape = _onp.concatenate, _onp.reshape


def diff(
    a: ArrayLike,
    n: int = 1,
    axis: int = -1,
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
        the data "wraps around" at the period (i.e., modulo the period).
    **kwargs
        Other arguments of `numpy.diff()`.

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
    result = _onp.diff(asarray(a), n=n, axis=axis, **kwargs)
    return result if period is None else _centered_mod(result, period)


def gradient(
    f: ArrayLike,
    *varargs: Scalar | ArrayLike,
    axis: int | None = None,
    edge_order: int = 1,
    n: int = 1,
    period: float | None = None,
) -> Array | list[Array]:
    """Return the gradient of an N-dimensional array.

    Compute the gradient using second-order accurate central differences in
    the interior and first- or second-order one-sided differences at the
    boundaries. The returned gradient has the same shape as the input array.

    Parameters
    ----------
    f : ArrayLike
        The array-like object to take the gradient of.
    *varargs : Scalar | ArrayLike
        The spacing between the points of ``f``. If a scalar, spacing is
        assumed to be uniform in all dimensions. If an array, it must have
        the same shape as ``f``.
    axis : int, optional
        The axis along which the gradient is taken. If None, the gradient
        is computed for all axes.
    edge_order : {1, 2}, optional
        The order of accuracy at the boundaries. 1 means first order
        (forward/backward difference), 2 means second order. Default is 1.
    n : int, optional
        Order of the derivative to compute. Default is 1. Using ``n=2``
        results in less discretization error than ``gradient(gradient(f))``.
    period : float, optional
        The period of the data for periodic boundary conditions. If provided,
        the gradient assumes the data wraps around at this period.

    Returns
    -------
    Array | list[Array]
        The gradient of ``f``. If ``axis`` is None and ``f`` is N-dimensional,
        returns a list of N arrays. Otherwise, returns a single array.

    See Also
    --------
    numpy.gradient : https://numpy.org/doc/stable/reference/generated/numpy.gradient.html
    """
    if (
        n == 1
        and period is None
        and library_of([f, *varargs]) is None  # Others lack some of the arguments
    ):
        return _onp.gradient(f, *varargs, axis=axis, edge_order=edge_order)
    else:
        f = array(f)
        shape = f.shape

        # Handle the varargs argument - use a separate list variable
        varargs_list: list[Any]
        if len(varargs) == 0:
            varargs_list = [1.0 for _ in range(len(shape))]
        elif len(varargs) == 1:
            varargs_list = [varargs[0] for _ in range(len(shape))]
        else:
            varargs_list = list(varargs)

        if len(varargs_list) != len(shape):
            raise ValueError(
                "You must specify either 0, 1, or N varargs, where N is the number of dimensions of f."
            )

        dxes: list[Any] = []
        for i, vararg in enumerate(varargs_list):
            if (
                _onp.prod(array(vararg).shape) == 1
            ):  # If it's a scalar, you have dx values
                dxes.append(vararg * _onp.ones(shape[i] - 1))
            else:
                dxes.append(
                    diff(
                        vararg,
                    )
                )

        # Handle the axis argument - use a separate variable for processed axis
        axis_processed: int | tuple[int, ...]
        if axis is None:
            if len(shape) <= 1:
                axis_processed = 0
            else:
                axis_processed = tuple(int(i) for i in _onp.arange(len(shape)))
        else:
            axis_processed = axis

        # Use isinstance check instead of try/except
        if isinstance(axis_processed, tuple):
            return [
                gradient(
                    f,
                    varargs_list[axis_i],
                    axis=axis_i,
                    edge_order=edge_order,
                    n=n,
                    period=period,
                )
                for axis_i in axis_processed
            ]

        else:
            # axis_processed is an int
            axis_int: int = axis_processed
            # Check validity of axis
            if axis_int < 0:
                axis_int = len(shape) + axis_int

            dx = dxes[axis_int]
            dx_shape: list[int] = [1] * len(shape)
            dx_shape[axis_int] = shape[axis_int] - 1
            dx = reshape(dx, tuple(dx_shape))

            def get_slice(slice_obj: slice) -> tuple[slice, ...]:
                slices: list[slice] = [slice(None)] * len(shape)
                slices[axis_int] = slice_obj
                return tuple(slices)

            hm = dx[get_slice(slice(None, -1))]
            hp = dx[get_slice(slice(1, None))]

            df = f[get_slice(slice(1, None))] - f[get_slice(slice(None, -1))]
            if period is not None:
                df = _centered_mod(df, period)

            dfm = df[get_slice(slice(None, -1))]
            dfp = df[get_slice(slice(1, None))]

            if n == 1:
                grad_f = (hm**2 * dfp + hp**2 * dfm) / (hm * hp * (hm + hp))

                if edge_order == 1:
                    # First point
                    df_f = df[get_slice(slice(0, 1))]
                    h_f = dx[get_slice(slice(0, 1))]
                    grad_f_first = df_f / h_f

                    # Last point
                    df_l = df[get_slice(slice(-1, None))]
                    h_l = dx[get_slice(slice(-1, None))]
                    grad_f_last = df_l / h_l

                elif edge_order == 2:
                    # First point
                    dfm_f = dfm[get_slice(slice(0, 1))]
                    dfp_f = dfp[get_slice(slice(0, 1))]
                    hm_f = hm[get_slice(slice(0, 1))]
                    hp_f = hp[get_slice(slice(0, 1))]
                    grad_f_first = (
                        2 * dfm_f * hm_f * hp_f + dfm_f * hp_f**2 - dfp_f * hm_f**2
                    ) / (hm_f * hp_f * (hm_f + hp_f))

                    # Last point
                    dfm_l = dfm[get_slice(slice(-1, None))]
                    dfp_l = dfp[get_slice(slice(-1, None))]
                    hm_l = hm[get_slice(slice(-1, None))]
                    hp_l = hp[get_slice(slice(-1, None))]
                    grad_f_last = (
                        -dfm_l * hp_l**2 + dfp_l * hm_l**2 + 2 * dfp_l * hm_l * hp_l
                    ) / (hm_l * hp_l * (hm_l + hp_l))

                else:
                    raise ValueError("Invalid edge_order.")

                grad_f = concatenate((grad_f_first, grad_f, grad_f_last), axis=axis_int)

                return grad_f

            elif n == 2:
                grad_grad_f = 2 / (hm + hp) * (dfp / hp - dfm / hm)

                grad_grad_f_first = grad_grad_f[get_slice(slice(0, 1))]
                grad_grad_f_last = grad_grad_f[get_slice(slice(-1, None))]

                grad_grad_f = concatenate(
                    (grad_grad_f_first, grad_grad_f, grad_grad_f_last), axis=axis_int
                )

                return grad_grad_f

            else:
                raise ValueError(
                    "A second-order reconstructor only supports first derivatives (n=1) and second derivatives (n=2)."
                )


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
        "trapz() will eventually be deprecated, since NumPy plans to remove it in the upcoming NumPy 2.0 release (2024). \n"
        'For discrete intervals, use asb.numpy.integrate_discrete_intervals(f, method="trapz") instead.',
        PendingDeprecationWarning,
    )

    if x is not None or kwargs:
        return _onp.trapezoid(y, x, **kwargs)

    y = asarray(y)  # Convert to Array for subscripting
    integral = (y[1:] + y[:-1]) / 2
    if modify_endpoints:
        integral[0] = integral[0] + y[0] * 0.5
        integral[-1] = integral[-1] + y[-1] * 0.5

    return integral


def differentiate_root(
    get_residual: Callable, root: _onp.ndarray, jacobian: _onp.ndarray | None = None
) -> Array:
    """
    Give derivatives to a root that a solver found with plain numbers, by the implicit function theorem.

    This takes two Newton steps, with a fixed Jacobian: the first gives the right first derivatives, and the second one the
    second derivatives. The values stay those of the solver.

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
    residual = get_residual(root)
    if library_of(residual) is None:
        return root
    if jacobian is None:
        step = 1e-6 * _onp.maximum(1, _onp.abs(root))
        change = get_value(get_residual(root + step)) - get_value(
            get_residual(root - step)
        )
        inverse = (2 * step / change)[..., None, None]
    else:
        inverse = _onp.linalg.inv(jacobian)
    for _ in range(2):
        residual = get_residual(root)
        change = residual - stop_derivatives(residual)
        if jacobian is None:
            root = root - change * inverse[..., 0, 0]
        else:
            root = root - (inverse @ change[..., None])[..., 0]
    return _onp.asarray(root)
