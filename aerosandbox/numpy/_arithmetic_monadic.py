"""Monadic (single-operand) arithmetic functions for AeroSandbox.

This module provides reduction and aggregation functions that work with both
NumPy arrays and CasADi symbolic arrays.
"""

import numpy as _onp
import casadi as _cas
from aerosandbox.numpy._determine_type import (
    _accepts_numpy_arguments,
    _casadi_axis,
    _renamed_arguments,
    is_symbolic,
)
from aerosandbox.numpy.array import asarray, ravel
from aerosandbox.numpy.typing import Array, ArrayLike, Scalar


@_renamed_arguments(x="a")
@_accepts_numpy_arguments(_onp.sum)
def sum(a: ArrayLike, axis: int | None = None) -> Scalar | Array:
    """Compute the sum of array elements over a given axis.

    Parameters
    ----------
    a : ArrayLike
        Input array.
    axis : int, optional
        Axis along which to sum. By default (None), sum over all elements.
        For CasADi arrays, only None, 0, 1, -1, or -2 are valid.

    Returns
    -------
    Scalar | Array
        Sum of the elements. If ``axis`` is None, a scalar is returned.

    Raises
    ------
    ValueError
        If CasADi arrays are used with an invalid axis.

    See Also
    --------
    numpy.sum : https://numpy.org/doc/stable/reference/generated/numpy.sum.html
    """
    a = asarray(a)
    if not is_symbolic(a):
        return _onp.sum(a, axis=axis)

    else:
        if axis is None:
            return sum(sum(a, axis=0), axis=0)
        elif _casadi_axis(a.shape, axis) == 0:
            return _cas.sum1(a).T
        else:
            return _cas.sum2(a)


@_renamed_arguments(x="a")
@_accepts_numpy_arguments(_onp.mean)
def mean(a: ArrayLike, axis: int | None = None) -> Scalar | Array:
    """Compute the arithmetic mean along the specified axis.

    Parameters
    ----------
    a : ArrayLike
        Input array.
    axis : int, optional
        Axis along which to compute the mean. By default (None), compute over
        all elements. For CasADi arrays, only None, 0, 1, -1, or -2 are valid.

    Returns
    -------
    Scalar | Array
        Mean of the elements. If ``axis`` is None, a scalar is returned.

    Raises
    ------
    ValueError
        If CasADi arrays are used with an invalid axis.

    See Also
    --------
    numpy.mean : https://numpy.org/doc/stable/reference/generated/numpy.mean.html
    """
    a = asarray(a)
    if not is_symbolic(a):
        return _onp.mean(a, axis=axis)

    else:
        if axis is None:
            return sum(a, axis=None) / (a.shape[0] * a.shape[1])
        else:
            return sum(a, axis=axis) / a.shape[_casadi_axis(a.shape, axis)]


@_accepts_numpy_arguments(_onp.abs)
def abs(x: ArrayLike) -> Array:
    """Compute the absolute value element-wise.

    Parameters
    ----------
    x : ArrayLike
        Input array.

    Returns
    -------
    Array
        An array containing the absolute value of each element in ``x``.

    See Also
    --------
    numpy.abs : https://numpy.org/doc/stable/reference/generated/numpy.absolute.html
    """
    x = asarray(x)
    if not is_symbolic(x):
        return _onp.abs(x)

    else:
        return _cas.fabs(x)


@_accepts_numpy_arguments(_onp.round)
def round(a: ArrayLike, decimals: int = 0, out: _onp.ndarray | None = None) -> Array:
    """Evenly round to the given number of decimals.

    Parameters
    ----------
    a : ArrayLike
        Input array.
    decimals : int, optional
        Number of decimal places to round to. Default is 0.
    out : ndarray, optional
        Alternative output array (NumPy backend only).

    Returns
    -------
    Array
        An array of the same type as ``a``, containing the rounded values.

    See Also
    --------
    numpy.round : https://numpy.org/doc/stable/reference/generated/numpy.round.html

    Notes
    -----
    For CasADi types, halfway values are rounded towards positive infinity
    (CasADi has no round-half-to-even primitive), whereas NumPy rounds
    halfway values to the nearest even integer.
    """
    if not is_symbolic(a):
        return _onp.round(a, decimals=decimals, out=out)

    else:
        if out is not None:
            raise NotImplementedError(
                "`out` is not supported for CasADi types; use the return value instead."
            )
        if decimals != 0:
            factor = 10.0**decimals
            return _cas.floor(a * factor + 0.5) / factor
        else:
            return _cas.floor(a + 0.5)


# TODO trace()


@_renamed_arguments(x="a")
@_accepts_numpy_arguments(_onp.cumsum)
def cumsum(a: ArrayLike, axis: int | None = None) -> Array:
    """Compute the cumulative sum of array elements over a given axis.

    Parameters
    ----------
    a : ArrayLike
        Input array.
    axis : int, optional
        Axis along which to sum. By default (None), sum over the flattened array.
        For CasADi arrays, only None, 0, 1, -1, or -2 are valid.

    Returns
    -------
    Array
        The cumulative sum, with the same shape as ``a``, or 1D if ``axis`` is None.

    See Also
    --------
    numpy.cumsum : https://numpy.org/doc/stable/reference/generated/numpy.cumsum.html
    cumulative_trapezoid : The cumulative integral of a sampled function.
    """
    if not is_symbolic(a):
        return _onp.cumsum(a, axis=axis)

    else:
        a = asarray(a)
        if axis is None:
            a = ravel(a)
            axis = 0
        # CasADi up to 3.8.2 loses elements of matrices with structural zeros, such as from `np.diag()`:
        # https://github.com/casadi/casadi/pull/4569
        return _cas.cumsum(_cas.densify(a), _casadi_axis(a.shape, axis))


@_renamed_arguments(x="a")
@_accepts_numpy_arguments(_onp.prod)
def prod(a: ArrayLike, axis: int | None = None) -> Scalar | Array:
    """Compute the product of array elements over a given axis.

    Parameters
    ----------
    a : ArrayLike
        Input array.
    axis : int, optional
        Axis along which to compute the product. By default (None), compute
        over all elements. For CasADi arrays, only None, 0, 1, -1, or -2 are valid.

    Returns
    -------
    Scalar | Array
        Product of the elements. If ``axis`` is None, a scalar is returned.

    See Also
    --------
    numpy.prod : https://numpy.org/doc/stable/reference/generated/numpy.prod.html

    Notes
    -----
    For CasADi types, this multiplies the elements one after another, so that the
    gradient is right for zeros and negative numbers, too.
    """
    a = asarray(a)
    if not is_symbolic(a):
        return _onp.prod(a, axis=axis)

    else:
        if axis is None:
            a = _cas.vec(a)
        elif _casadi_axis(a.shape, axis) == 1:
            a = a.T

        result = type(a).ones(1, a.shape[1])
        for i in range(a.shape[0]):
            result = result * a[i, :]
        return result.T
